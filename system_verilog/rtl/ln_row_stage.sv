// ============================================================================
// ln_row_stage.sv
//
// The transformer's one LayerNorm and the sequencer that runs it row by row.
// It serves three passes that never overlap: the embedding rows, LN1 after
// attention and LN2 after the FFN. For each of num_rows rows:
//   1. gather   : read the row's DM_GROUPS packed groups from the source
//   2. normalize: run layernorm over the full D_MODEL-wide row
//   3. scatter  : emit the normalized row one P-lane group per cycle (wr_*)
//
// Handshake with the parent FSM:
//   clear  - pulse on the edge the parent enters a pass; resets the row and
//            group counters.
//   en     - high during a pass; the sequencer only steps while en is high.
//   finish - combinational; high in the cycle that emits the last group of
//            the last row, so the parent leaves its pass on that same edge.
//   sel_embed, sel_ln2, layer_id - pick the pass's gamma/beta table (LN1 when
//            neither select is high); stable during the pass.
// ============================================================================
`timescale 1ns / 1ps

module ln_row_stage #(
    parameter int D_MODEL    = 64,
    parameter int P          = 16,
    parameter int NUM_LAYERS = 2,
    parameter int AW         = 16,
    parameter logic signed [16:0] MULT  = 17'sd1,
    parameter logic        [5:0]  SHIFT = 6'd8,
    parameter LN1_GAMMA_FILE   = "",
    parameter LN1_BETA_FILE    = "",
    parameter LN2_GAMMA_FILE   = "",
    parameter LN2_BETA_FILE    = "",
    parameter EMBED_GAMMA_FILE = "",
    parameter EMBED_BETA_FILE  = ""
)(
    input  logic                     clk,
    input  logic                     reset,
    input  logic                     clear,
    input  logic                     en,
    input  logic                     sel_embed,
    input  logic                     sel_ln2,
    input  logic                     layer_id,
    input  logic [15:0]              num_rows,

    // source rows (synchronous read, one cycle latency)
    output logic [AW-1:0]            rd_addr,
    input  logic [P-1:0][7:0]        rd_data,

    // normalized output, one group per cycle while wr_en is high
    output logic                     wr_en,
    output logic [15:0]              wr_row,
    output logic [15:0]              wr_grp,
    output logic signed [P-1:0][7:0] wr_data,

    output logic                     finish
);
    localparam int DM_GROUPS = (D_MODEL + P - 1) / P;

    typedef enum logic [2:0] {
        RD_ADDR,
        RD_WAIT,
        RD_CAPTURE,
        LN_START,
        LN_WAIT,
        SCATTER
    } sub_t;

    sub_t sub;
    logic [15:0] row_cnt, grp_cnt, wr_cnt;
    logic signed [D_MODEL-1:0][7:0] row_buf;

    // ─── Learned gamma/beta tables, one set per pass ─────────────────────────
    // Distributed: each lane reads only a few entries, and a registered read
    // would otherwise be inferred as one block ROM per lane.
    (* rom_style = "distributed" *) logic signed [7:0]  ln1_gamma   [0:NUM_LAYERS*D_MODEL-1];
    (* rom_style = "distributed" *) logic signed [31:0] ln1_beta    [0:NUM_LAYERS*D_MODEL-1];
    (* rom_style = "distributed" *) logic signed [7:0]  ln2_gamma   [0:NUM_LAYERS*D_MODEL-1];
    (* rom_style = "distributed" *) logic signed [31:0] ln2_beta    [0:NUM_LAYERS*D_MODEL-1];
    (* rom_style = "distributed" *) logic signed [7:0]  embed_gamma [0:D_MODEL-1];
    (* rom_style = "distributed" *) logic signed [31:0] embed_beta  [0:D_MODEL-1];

    initial begin
        // Defaults: Q3.4 identity scaling (1.0 = 16) and zero bias (Q20.12)
        for (int i = 0; i < NUM_LAYERS * D_MODEL; i++) begin
            ln1_gamma[i] = 8'sd16;
            ln1_beta[i]  = 32'sd0;
            ln2_gamma[i] = 8'sd16;
            ln2_beta[i]  = 32'sd0;
        end
        for (int i = 0; i < D_MODEL; i++) begin
            embed_gamma[i] = 8'sd16;
            embed_beta[i]  = 32'sd0;
        end
        if (LN1_GAMMA_FILE != "")   $readmemh(LN1_GAMMA_FILE,   ln1_gamma,   0, NUM_LAYERS * D_MODEL - 1);
        if (LN1_BETA_FILE != "")    $readmemh(LN1_BETA_FILE,    ln1_beta,    0, NUM_LAYERS * D_MODEL - 1);
        if (LN2_GAMMA_FILE != "")   $readmemh(LN2_GAMMA_FILE,   ln2_gamma,   0, NUM_LAYERS * D_MODEL - 1);
        if (LN2_BETA_FILE != "")    $readmemh(LN2_BETA_FILE,    ln2_beta,    0, NUM_LAYERS * D_MODEL - 1);
        if (EMBED_GAMMA_FILE != "") $readmemh(EMBED_GAMMA_FILE, embed_gamma, 0, D_MODEL - 1);
        if (EMBED_BETA_FILE != "")  $readmemh(EMBED_BETA_FILE,  embed_beta,  0, D_MODEL - 1);
    end

    logic layer;
    assign layer = layer_id && (NUM_LAYERS > 1);

    logic signed [D_MODEL-1:0][7:0]  ln_gamma;
    logic signed [D_MODEL-1:0][31:0] ln_beta;
    always_comb begin
        for (int i = 0; i < D_MODEL; i++) begin
            if (sel_embed) begin
                ln_gamma[i] = embed_gamma[i];
                ln_beta[i]  = embed_beta[i];
            end else if (sel_ln2) begin
                ln_gamma[i] = ln2_gamma[(layer * D_MODEL) + i];
                ln_beta[i]  = ln2_beta[(layer * D_MODEL) + i];
            end else begin
                ln_gamma[i] = ln1_gamma[(layer * D_MODEL) + i];
                ln_beta[i]  = ln1_beta[(layer * D_MODEL) + i];
            end
        end
    end

    // ─── LayerNorm over one full row ─────────────────────────────────────────
    logic                            ln_start;
    logic                            ln_out_valid;
    logic signed [D_MODEL-1:0][7:0]  ln_out_data;

    layernorm #(
        .D(D_MODEL),
        .MULT(MULT),
        .SHIFT(SHIFT)
    ) u_ln (
        .clk, .reset, .start(ln_start),
        .in_data(row_buf),
        .in_gamma(ln_gamma),
        .in_beta(ln_beta),
        .out_valid(ln_out_valid),
        .out_data(ln_out_data),
        .busy(),
        .done()
    );

    // ─── Sequencer ───────────────────────────────────────────────────────────
    assign finish = en && (sub == SCATTER) && (wr_cnt + 1 >= DM_GROUPS)
                       && (row_cnt + 1 >= num_rows);

    always_ff @(posedge clk) begin
        if (reset) begin
            sub      <= RD_ADDR;
            row_cnt  <= '0;
            grp_cnt  <= '0;
            wr_cnt   <= '0;
            wr_en    <= 1'b0;
            row_buf  <= '0;
            rd_addr  <= '0;
            ln_start <= 1'b0;
        end else begin
            ln_start <= 1'b0;
            if (clear) begin
                sub     <= RD_ADDR;
                row_cnt <= '0;
                grp_cnt <= '0;
                wr_en   <= 1'b0;
            end else if (en) begin
                case (sub)
                    RD_ADDR: begin
                        rd_addr <= AW'(row_cnt * DM_GROUPS + grp_cnt);
                        sub     <= RD_WAIT;
                    end
                    RD_WAIT: sub <= RD_CAPTURE;   // synchronous read latency
                    RD_CAPTURE: begin
                        for (int l = 0; l < P; l++)
                            row_buf[grp_cnt * P + l] <= rd_data[l];
                        if (grp_cnt + 1 < DM_GROUPS) begin
                            grp_cnt <= grp_cnt + 1;
                            sub     <= RD_ADDR;
                        end else begin
                            sub <= LN_START;
                        end
                    end
                    LN_START: begin
                        ln_start <= 1'b1;
                        sub      <= LN_WAIT;
                    end
                    LN_WAIT: begin
                        if (ln_out_valid) begin
                            wr_cnt  <= '0;
                            wr_en   <= 1'b1;
                            sub     <= SCATTER;
                        end
                    end
                    SCATTER: begin
                        if (wr_cnt + 1 < DM_GROUPS) begin
                            wr_cnt <= wr_cnt + 1;
                        end else begin
                            wr_en <= 1'b0;
                            if (row_cnt + 1 < num_rows) begin
                                row_cnt <= row_cnt + 1;
                                grp_cnt <= '0;
                                sub     <= RD_ADDR;
                            end
                        end
                    end
                    default: begin
                        sub     <= RD_ADDR;
                        grp_cnt <= '0;
                        wr_cnt  <= '0;
                        wr_en   <= 1'b0;
                    end
                endcase
            end
        end
    end

    assign wr_row = row_cnt;
    assign wr_grp = wr_cnt;
    always_comb
        for (int l = 0; l < P; l++) wr_data[l] = ln_out_data[wr_cnt * P + l];
endmodule
