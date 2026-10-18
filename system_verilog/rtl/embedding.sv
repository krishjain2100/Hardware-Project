// ============================================================================
// embedding.sv
//
// Synthesizable On-Chip Embedding & Positional Encoding for INT8 Transformer.
//
// Complete Datapath:
//   For each sequence position i in [0, SEQ_LEN-1]:
//     1. Lookup Token Embedding:
//        token_vec = TOKEN_ROM[token_id[i]] (shape: 1 × D_MODEL, signed INT8)
//     2. Lookup Positional Embedding:
//        pos_vec   = POS_ROM[i]             (shape: 1 × D_MODEL, signed INT8)
//     3. Element-wise Addition:
//        sum_vec   = clip(token_vec + pos_vec, -128, 127)
//     4. LayerNorm & Requantization:
//        X[i]      = layernorm(sum_vec)      (via layernorm.sv + post_proc.sv)
//
// Outputs the initial SEQ_LEN × D_MODEL INT8 input matrix X for Encoder Layer 0.
//
// Reuses existing modules:
//   - packed_row_rom.sv (for TOKEN_ROM and POS_ROM)
//   - layernorm.sv (includes rsqrt_rom.sv and post_proc.sv)
//   - packed_row_ram.sv
// ============================================================================
`timescale 1ns / 1ps

module embedding #(
    parameter int VOCAB_SIZE       = 2048,   // Compact on-chip vocabulary size
    parameter int SEQ_LEN          = 16,     // Sequence length N (e.g. 16 or 32)
    parameter int D_MODEL          = 16,     // Hidden dimension d (e.g. 16 or 64)
    parameter int P                = 16,     // Parallel lanes (must equal D_MODEL)
    parameter int VOCAB_AW         = (VOCAB_SIZE > 1) ? $clog2(VOCAB_SIZE) : 1, // 11 bits for 2048
    // LayerNorm requantization parameters
    parameter logic signed [16:0] LN_MULT       = 17'sd1,
    parameter logic        [5:0]  LN_SHIFT      = 6'd8,
    // Memory initialization hex files
    parameter TOKEN_ROM_FILE       = "",
    parameter POS_ROM_FILE         = "",
    parameter LN_GAMMA_FILE        = "",
    parameter LN_BETA_FILE         = ""
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      start,

    // ── Input: Token IDs ────────────────────────────────────────────────────
    // Standalone write interface to buffer token IDs
    input  logic                      token_we,
    input  logic [15:0]               token_waddr,
    input  logic [VOCAB_AW-1:0]       token_wdata,

    // Optional direct parallel bus override
    input  logic                      token_parallel_valid,
    input  logic [VOCAB_AW-1:0]       token_parallel [0:SEQ_LEN-1],

    // ── Output: Embedded & Normalized Matrix X (SEQ_LEN × D_MODEL) ──────────
    output logic                      out_valid,
    output logic [15:0]               out_row,
    output logic [15:0]               out_base_col,
    output logic [P-1:0]              out_mask,
    output logic signed [P-1:0][31:0] out_data,
    output logic signed [P-1:0][7:0]  out_data_q,

    output logic                      busy,
    output logic                      done
);

    localparam int AW        = 16;
    localparam int LP        = (P > 1) ? $clog2(P) : 1;
    localparam int DM_GROUPS = (D_MODEL + P - 1) / P;

    // ─── Token ID Storage ───────────────────────────────────────────────────
    logic [VOCAB_AW-1:0] token_id_reg [0:SEQ_LEN-1];

    always_ff @(posedge clk) begin
        if (token_we && (token_waddr < SEQ_LEN)) begin
            token_id_reg[token_waddr] <= token_wdata;
        end else if (token_parallel_valid) begin
            for (int i = 0; i < SEQ_LEN; i++) begin
                token_id_reg[i] <= token_parallel[i];
            end
        end
    end

    // ─── Token Embedding ROM ────────────────────────────────────────────────
    logic [AW-1:0]     token_rom_addr;
    logic [P-1:0][7:0] token_vec;

    packed_row_rom #(
        .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
        .NUM_ROWS(VOCAB_SIZE * DM_GROUPS), .ADDR_WIDTH(AW),
        .INIT_FILE(TOKEN_ROM_FILE)
    ) u_token_rom (
        .clk,
        .row_addr(token_rom_addr),
        .row_data(token_vec)
    );

    // ─── Positional Embedding ROM ───────────────────────────────────────────
    logic [AW-1:0]     pos_rom_addr;
    logic [P-1:0][7:0] pos_vec;

    packed_row_rom #(
        .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
        .NUM_ROWS(SEQ_LEN * DM_GROUPS), .ADDR_WIDTH(AW),
        .INIT_FILE(POS_ROM_FILE)
    ) u_pos_rom (
        .clk,
        .row_addr(pos_rom_addr),
        .row_data(pos_vec)
    );

    // ─── LayerNorm Instance ─────────────────────────────────────────────────
    logic                      ln_start, ln_busy, ln_done;
    logic [P-1:0]              ln_in_mask;
    logic signed [P-1:0][7:0]  ln_in_data;
    logic                      ln_out_valid;
    logic [P-1:0]              ln_out_mask;
    logic signed [P-1:0][7:0]  ln_out_data;
    logic signed [P-1:0][31:0] ln_out_raw;

    layernorm #(
        .D(D_MODEL),
        .P(P),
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

    // ─── Control FSM ────────────────────────────────────────────────────────
    typedef enum logic [2:0] {
        IDLE,
        FETCH_ROMS,
        WAIT_ROMS,
        ADD_VECS,
        LN_WAIT,
        NEXT_POS,
        FINISH
    } state_t;

    state_t state;
    logic [15:0] pos_cnt;

    // Issue synchronous read addresses to TOKEN_ROM and POS_ROM
    assign token_rom_addr = AW'(token_id_reg[pos_cnt] * DM_GROUPS);
    assign pos_rom_addr   = AW'(pos_cnt * DM_GROUPS);

    // Element-wise addition: clip(token_vec + pos_vec, -128, 127)
    logic signed [P-1:0][7:0] sum_vec;
    always_comb begin
        for (int l = 0; l < P; l++) begin
            logic signed [8:0] s;
            s = $signed(token_vec[l]) + $signed(pos_vec[l]);
            if (s > 9'sd127)
                sum_vec[l] = 8'sd127;
            else if (s < -9'sd128)
                sum_vec[l] = -8'sd128;
            else
                sum_vec[l] = s[7:0];
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state      <= IDLE;
            busy       <= 1'b0;
            done       <= 1'b0;
            pos_cnt    <= '0;
            ln_start   <= 1'b0;
            ln_in_data <= '0;
            ln_in_mask <= '0;
        end else begin
            ln_start <= 1'b0;
            done     <= 1'b0;

            case (state)
                IDLE: begin
                    if (start) begin
                        busy    <= 1'b1;
                        pos_cnt <= '0;
                        state   <= FETCH_ROMS;
                    end else begin
                        busy    <= 1'b0;
                    end
                end

                FETCH_ROMS: begin
                    // Addresses issued to TOKEN_ROM and POS_ROM combinationally
                    state <= WAIT_ROMS;
                end

                WAIT_ROMS: begin
                    // 1 cycle wait for synchronous BRAM read to complete
                    state <= ADD_VECS;
                end

                ADD_VECS: begin
                    // Feed sum into LayerNorm
                    ln_in_data <= sum_vec;
                    ln_in_mask <= {P{1'b1}};
                    ln_start   <= 1'b1;
                    state      <= LN_WAIT;
                end

                LN_WAIT: begin
                    // Wait for LayerNorm to finish normalizing this token row
                    if (ln_done) begin
                        state <= NEXT_POS;
                    end
                end

                NEXT_POS: begin
                    if (pos_cnt + 1 < SEQ_LEN) begin
                        pos_cnt <= pos_cnt + 1;
                        state   <= FETCH_ROMS;
                    end else begin
                        state   <= FINISH;
                    end
                end

                FINISH: begin
                    done  <= 1'b1;
                    busy  <= 1'b0;
                    state <= IDLE;
                end
            endcase
        end
    end

    // ─── Output Wiring ──────────────────────────────────────────────────────
    assign out_valid    = ln_out_valid;
    assign out_row      = pos_cnt;
    assign out_base_col = 16'd0;
    assign out_mask     = ln_out_mask;
    assign out_data     = ln_out_raw;
    assign out_data_q   = ln_out_data;

endmodule
