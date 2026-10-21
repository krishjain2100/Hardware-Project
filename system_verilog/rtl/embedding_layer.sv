// ============================================================================
// embedding_layer.sv
//
// On-Chip Embedding Layer for INT8 SST-2 Sentiment Analysis Transformer.
//
// Features:
//   - Parameterized for VOCAB_SIZE=2048, SEQ_LEN=32, D_MODEL=64, P=16 (or 64).
//   - On-chip TOKEN_EMBED_ROM (2048 × D_MODEL, signed INT8) initialized via $readmemh.
//   - On-chip POS_EMBED_ROM (SEQ_LEN × D_MODEL, signed INT8) initialized via $readmemh.
//   - For each token index i in [0, SEQ_LEN-1]:
//       1. Fetches token_vec and pos_vec.
//       2. Performs element-wise signed addition with saturation.
//       3. Passes each row through layernorm.sv to produce the normalized INT8 X_embed.
//   - Asserts embed_done when all SEQ_LEN rows are written.
// ============================================================================
`timescale 1ns / 1ps

module embedding_layer #(
    parameter int VOCAB_SIZE       = 2048,
    parameter int SEQ_LEN          = 32,
    parameter int D_MODEL          = 64,
    parameter int P                = 16,
    parameter int VOCAB_AW         = (VOCAB_SIZE > 1) ? $clog2(VOCAB_SIZE) : 1, // 11 bits
    parameter logic signed [16:0] LN_MULT  = 17'sd1,
    parameter logic        [5:0]  LN_SHIFT = 6'd8,
    parameter TOKEN_EMBED_FILE     = "token_embed.mem",
    parameter POS_EMBED_FILE       = "pos_embed.mem",
    parameter LN_GAMMA_FILE        = "",
    parameter LN_BETA_FILE         = ""
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      start,
    input  logic                      single_token_en = 1'b0,
    input  logic [15:0]               cur_pos = 16'd0,

    // ── Input: Token IDs (array of SEQ_LEN IDs) ─────────────────────────────
    input  logic [VOCAB_AW-1:0]       token_ids [0:SEQ_LEN-1],

    // Optional serial write interface
    input  logic                      token_we,
    input  logic [15:0]               token_waddr,
    input  logic [VOCAB_AW-1:0]       token_wdata,

    // ── Output: Embedded & Normalized Matrix X (SEQ_LEN × D_MODEL, INT8) ────
    output logic                      out_valid,
    output logic [15:0]               out_row,
    output logic [15:0]               out_base_col,
    output logic [P-1:0]              out_mask,
    output logic signed [P-1:0][7:0]  out_data,

    output logic                      busy,
    output logic                      embed_done
);

    localparam int AW        = 16;
    localparam int LP        = (P > 1) ? $clog2(P) : 1;
    localparam int DM_GROUPS = (D_MODEL + P - 1) / P;

    // ─── Token IDs Storage ──────────────────────────────────────────────────
    logic [VOCAB_AW-1:0] token_id_mem [0:SEQ_LEN-1];

    always_ff @(posedge clk) begin
        if (token_we && (token_waddr < SEQ_LEN)) begin
            token_id_mem[token_waddr] <= token_wdata;
        end else if (start) begin
            for (int i = 0; i < SEQ_LEN; i++) begin
                token_id_mem[i] <= token_ids[i];
            end
        end
    end

    // ─── Token Embedding ROM & Positional Embedding ROM ─────────────────────
    logic [AW-1:0]     token_rom_addr;
    logic [P-1:0][7:0] token_vec;

    packed_row_rom #(
        .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
        .NUM_ROWS(VOCAB_SIZE * DM_GROUPS), .ADDR_WIDTH(AW),
        .INIT_FILE(TOKEN_EMBED_FILE)
    ) u_token_rom (
        .clk, .row_addr(token_rom_addr), .row_data(token_vec)
    );

    logic [AW-1:0]     pos_rom_addr;
    logic [P-1:0][7:0] pos_vec;

    packed_row_rom #(
        .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
        .NUM_ROWS(SEQ_LEN * DM_GROUPS), .ADDR_WIDTH(AW),
        .INIT_FILE(POS_EMBED_FILE)
    ) u_pos_rom (
        .clk, .row_addr(pos_rom_addr), .row_data(pos_vec)
    );

    // ─── LayerNorm Instance ─────────────────────────────────────────────────
    logic                            ln_start, ln_busy, ln_done;
    logic [D_MODEL-1:0]              ln_in_mask;
    logic signed [D_MODEL-1:0][7:0]  ln_in_data;
    logic                            ln_out_valid;
    logic [D_MODEL-1:0]              ln_out_mask;
    logic signed [D_MODEL-1:0][7:0]  ln_out_data;
    logic signed [D_MODEL-1:0][31:0] ln_out_raw;

    layernorm #(
        .D(D_MODEL),
        .P(D_MODEL),
        .MULT(LN_MULT),
        .SHIFT(LN_SHIFT),
        .GAMMA_FILE(LN_GAMMA_FILE),
        .BETA_FILE(LN_BETA_FILE)
    ) u_ln (
        .clk, .reset, .start(ln_start),
        .in_data(ln_in_data),
        .in_mask(ln_in_mask),
        .weights_override(1'b0),
        .gamma_in('0),
        .beta_in('0),
        .out_valid(ln_out_valid),
        .out_mask(ln_out_mask),
        .out_data(ln_out_data),
        .out_raw(ln_out_raw),
        .busy(ln_busy),
        .done(ln_done)
    );

    // ─── Sequencer FSM ──────────────────────────────────────────────────────
    typedef enum logic [2:0] {
        IDLE,
        FETCH_ROM,
        WAIT_ROM,
        ADD_STAGE,
        LN_RUN,
        WAIT_LN,
        STREAM_OUT,
        FINISH
    } state_t;

    state_t state;
    logic [15:0] row_cnt;
    logic [15:0] grp_cnt;
    logic [15:0] grp_out_cnt;

    // Buffer to gather full D_MODEL row when DM_GROUPS > 1
    logic signed [D_MODEL-1:0][7:0] row_accum;
    logic signed [D_MODEL-1:0][7:0] ln_out_buf;

    logic                      out_valid_reg;
    logic [15:0]               out_base_col_reg;
    logic [P-1:0]              out_mask_reg;
    logic signed [P-1:0][7:0]  out_data_reg;

    assign token_rom_addr = AW'(token_id_mem[row_cnt] * DM_GROUPS + grp_cnt);
    assign pos_rom_addr   = AW'(row_cnt * DM_GROUPS + grp_cnt);

    always_ff @(posedge clk) begin
        if (reset) begin
            state            <= IDLE;
            busy             <= 1'b0;
            embed_done       <= 1'b0;
            row_cnt          <= '0;
            grp_cnt          <= '0;
            grp_out_cnt      <= '0;
            ln_start         <= 1'b0;
            ln_in_data       <= '0;
            ln_in_mask       <= '0;
            row_accum        <= '0;
            ln_out_buf       <= '0;
            out_valid_reg    <= 1'b0;
            out_base_col_reg <= '0;
            out_mask_reg     <= '0;
            out_data_reg     <= '0;
        end else begin
            ln_start      <= 1'b0;
            embed_done    <= 1'b0;
            out_valid_reg <= 1'b0;

            case (state)
                IDLE: begin
                    if (start) begin
                        busy    <= 1'b1;
                        row_cnt <= single_token_en ? cur_pos : 16'd0;
                        grp_cnt <= '0;
                        state   <= FETCH_ROM;
                    end else begin
                        busy    <= 1'b0;
                    end
                end

                FETCH_ROM: begin
                    state <= WAIT_ROM;
                end

                WAIT_ROM: begin
                    // 1 cycle wait for synchronous packed_row_rom read
                    state <= ADD_STAGE;
                end

                ADD_STAGE: begin
                    // Add token_vec + pos_vec with saturation
                    for (int l = 0; l < P; l++) begin
                        logic signed [8:0] s;
                        s = $signed(token_vec[l]) + $signed(pos_vec[l]);
                        if (s > 9'sd127)
                            row_accum[grp_cnt * P + l] <= 8'sd127;
                        else if (s < -9'sd128)
                            row_accum[grp_cnt * P + l] <= -8'sd128;
                        else
                            row_accum[grp_cnt * P + l] <= s[7:0];
                    end

                    if (grp_cnt + 1 < DM_GROUPS) begin
                        grp_cnt <= grp_cnt + 1;
                        state   <= FETCH_ROM;
                    end else begin
                        // Full row gathered, feed to LayerNorm
                        grp_cnt <= '0;
                        state   <= LN_RUN;
                    end
                end

                LN_RUN: begin
                    // Drive LayerNorm inputs
                    ln_in_data <= row_accum;
                    ln_in_mask <= {D_MODEL{1'b1}};
                    ln_start   <= 1'b1;
                    state      <= WAIT_LN;
                end

                WAIT_LN: begin
                    if (ln_out_valid) begin
                        ln_out_buf  <= ln_out_data;
                        grp_out_cnt <= '0;
                        state       <= STREAM_OUT;
                    end
                end

                STREAM_OUT: begin
                    if (grp_out_cnt + 1 < DM_GROUPS) begin
                        grp_out_cnt <= grp_out_cnt + 1;
                    end else begin
                        grp_out_cnt <= '0;
                        if (!single_token_en && (row_cnt + 1 < SEQ_LEN)) begin
                            row_cnt <= row_cnt + 1;
                            grp_cnt <= '0;
                            state   <= FETCH_ROM;
                        end else begin
                            state <= FINISH;
                        end
                    end
                end

                FINISH: begin
                    embed_done <= 1'b1;
                    busy       <= 1'b0;
                    state      <= IDLE;
                end
            endcase
        end
    end

    // ─── Output Wiring ──────────────────────────────────────────────────────
    assign out_valid    = (state == STREAM_OUT);
    assign out_row      = single_token_en ? 16'd0 : row_cnt;
    assign out_base_col = grp_out_cnt * P;
    assign out_mask     = {P{1'b1}};

    always_comb begin
        for (int l = 0; l < P; l++) begin
            out_data[l] = ln_out_buf[grp_out_cnt * P + l];
        end
    end

endmodule
