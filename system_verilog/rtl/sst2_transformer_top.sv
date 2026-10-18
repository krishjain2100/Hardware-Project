// ============================================================================
// sst2_transformer_top.sv
//
// Complete Synthesizable Top-Level Architecture for INT8 SST-2 Sentiment Transformer.
//
// Features & Specifications:
//   - Parameterized for power-of-two golden specifications:
//       VOCAB_SIZE  = 2048 (11-bit Token IDs)
//       SEQ_LEN (N) = 32   (Token sequence length; index 0 is [CLS])
//       D_MODEL (d) = 64   (Hidden embedding dimension)
//       NUM_HEADS   = 4    (Head dimension d_k = 16, sqrt(d_k) = 4, shift = 2)
//       D_FF        = 256  (FFN intermediate dimension = 4 * d)
//       NUM_LAYERS  = 2    (Folded onto 1 physical encoder_block)
//       NUM_CLASSES = 2    (0 = Negative, 1 = Positive)
//
// Hardware Architecture:
//   - On-Chip Embedding Layer (embedding_layer.sv) with TOKEN_EMBED_ROM & POS_EMBED_ROM
//   - Ping-Pong Activation Buffers (BUF_A and BUF_B, each SEQ_LEN × D_MODEL INT8)
//   - Single Reused Physical Encoder Block (encoder_block.sv)
//   - [CLS] Last-Layer Optimization (is_last_layer flag skips rows 1..N-1 in Layer 1)
//   - Terminal Classification Head (classifier_head.sv) mapping [CLS] vector to logits
//
// 100% pure SystemVerilog (no vendor IP blocks) synthesizable & verifiable on macOS.
// ============================================================================
`timescale 1ns / 1ps

module sst2_transformer_top #(
    parameter int VOCAB_SIZE       = 2048,
    parameter int SEQ_LEN          = 32,
    parameter int D_MODEL          = 64,
    parameter int NUM_HEADS        = 4,
    parameter int D_K              = D_MODEL / NUM_HEADS, // 16
    parameter int D_V              = D_MODEL / NUM_HEADS, // 16
    parameter int D_FF             = 256,                 // 4 * D_MODEL
    parameter int P                = 16,                  // Hardware lane width
    parameter int NUM_LAYERS       = 2,
    parameter int NUM_CLASSES      = 2,
    parameter int VOCAB_AW         = (VOCAB_SIZE > 1) ? $clog2(VOCAB_SIZE) : 1, // 11
    // Requantization parameters
    parameter logic signed [16:0] PROJ_MULT    = 17'sd1,
    parameter logic        [5:0]  PROJ_SHIFT   = 6'd1,
    parameter int                 SCALE_SHIFT  = 2,       // sqrt(16) = 4 -> shift >> 2
    parameter logic signed [16:0] WO_MULT      = 17'sd1,
    parameter logic        [5:0]  WO_SHIFT     = 6'd3,
    parameter logic signed [16:0] LN1_MULT     = 17'sd1,
    parameter logic        [5:0]  LN1_SHIFT    = 6'd8,
    parameter logic signed [16:0] FC1_MULT     = 17'sd1,
    parameter logic        [5:0]  FC1_SHIFT    = 6'd3,
    parameter logic signed [16:0] FC2_MULT     = 17'sd1,
    parameter logic        [5:0]  FC2_SHIFT    = 6'd3,
    parameter logic signed [16:0] LN2_MULT     = 17'sd1,
    parameter logic        [5:0]  LN2_SHIFT    = 6'd8,
    // File paths
    parameter TOKEN_EMBED_FILE     = "token_embed.mem",
    parameter POS_EMBED_FILE       = "pos_embed.mem",
    parameter W_CLS_FILE           = "w_cls.mem",
    parameter B_CLS_FILE           = "b_cls.mem",
    parameter WQ_FILE              = "",
    parameter WK_FILE              = "",
    parameter WV_FILE              = "",
    parameter WO_FILE              = "",
    parameter LN1_GAMMA_FILE       = "",
    parameter LN1_BETA_FILE        = "",
    parameter W1_FILE              = "",
    parameter B1_FILE              = "",
    parameter W2_FILE              = "",
    parameter B2_FILE              = "",
    parameter LN2_GAMMA_FILE       = "",
    parameter LN2_BETA_FILE        = ""
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      ap_start,

    // ── Input: Token IDs (array of SEQ_LEN IDs) ─────────────────────────────
    input  logic [VOCAB_AW-1:0]       token_ids [0:SEQ_LEN-1],

    // Optional serial write interface for token IDs
    input  logic                      token_we,
    input  logic [15:0]               token_waddr,
    input  logic [VOCAB_AW-1:0]       token_wdata,

    // ── Output: Handshake & Classification Result ───────────────────────────
    output logic                      ap_done,
    output logic                      ap_idle,
    output logic                      ap_ready,
    output logic                      prediction, // 1 = Positive, 0 = Negative
    output logic signed [31:0]        logit_pos,
    output logic signed [31:0]        logit_neg,
    output logic [2:0]                fsm_state
);

    localparam int TOTAL_ELEMENTS = SEQ_LEN * D_MODEL;
    localparam int AW             = 16;
    localparam int LP             = (P > 1) ? $clog2(P) : 1;
    localparam int DM_GROUPS      = (D_MODEL + P - 1) / P;
    localparam int BUF_DEPTH      = SEQ_LEN * DM_GROUPS;

    // ─── Top-Level Ping-Pong FSM States ─────────────────────────────────────
    typedef enum logic [2:0] {
        S_IDLE      = 3'd0,
        S_EMBED     = 3'd1,
        S_ENC_L0_LD = 3'd2,
        S_ENC_L0    = 3'd3,
        S_ENC_L1_LD = 3'd4,
        S_ENC_L1    = 3'd5,
        S_CLASSIFY  = 3'd6,
        S_DONE      = 3'd7
    } top_state_t;

    top_state_t state;
    assign fsm_state = state;

    assign ap_idle  = (state == S_IDLE);
    assign ap_ready = (state == S_DONE);
    assign ap_done  = (state == S_DONE);

    // ─── Ping-Pong Buffers (BUF_A & BUF_B) ──────────────────────────────────
    // Each buffer stores SEQ_LEN rows of D_MODEL elements (INT8)
    logic [AW-1:0]     buf_a_raddr, buf_a_waddr;
    logic              buf_a_we;
    logic [P-1:0][7:0] buf_a_wdata, buf_a_rdata;

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(BUF_DEPTH), .ADDR_WIDTH(AW)
    ) u_buf_a (
        .clk,
        .we      (buf_a_we),
        .row_addr(buf_a_we ? buf_a_waddr : buf_a_raddr),
        .row_in  (buf_a_wdata),
        .row_out (buf_a_rdata)
    );

    logic [AW-1:0]     buf_b_raddr, buf_b_waddr;
    logic              buf_b_we;
    logic [P-1:0][7:0] buf_b_wdata, buf_b_rdata;

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(BUF_DEPTH), .ADDR_WIDTH(AW)
    ) u_buf_b (
        .clk,
        .we      (buf_b_we),
        .row_addr(buf_b_we ? buf_b_waddr : buf_b_raddr),
        .row_in  (buf_b_wdata),
        .row_out (buf_b_rdata)
    );

    // Flat byte memories for single-cycle flat loading into encoder_block
    logic signed [7:0] buf_a_flat_mem [0:TOTAL_ELEMENTS-1];
    logic signed [7:0] buf_b_flat_mem [0:TOTAL_ELEMENTS-1];

    // ─── Module 1: Embedding Layer ──────────────────────────────────────────
    logic                      embed_start, embed_busy, embed_done;
    logic                      embed_out_valid;
    logic [15:0]               embed_out_row, embed_out_base_col;
    logic [P-1:0]              embed_out_mask;
    logic signed [P-1:0][7:0]  embed_out_data;

    embedding_layer #(
        .VOCAB_SIZE(VOCAB_SIZE),
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .P(P),
        .VOCAB_AW(VOCAB_AW),
        .LN_MULT(LN1_MULT),
        .LN_SHIFT(LN1_SHIFT),
        .TOKEN_EMBED_FILE(TOKEN_EMBED_FILE),
        .POS_EMBED_FILE(POS_EMBED_FILE),
        .LN_GAMMA_FILE(LN1_GAMMA_FILE),
        .LN_BETA_FILE(LN1_BETA_FILE)
    ) u_embed (
        .clk, .reset, .start(embed_start),
        .token_ids(token_ids),
        .token_we(token_we),
        .token_waddr(token_waddr),
        .token_wdata(token_wdata),
        .out_valid(embed_out_valid),
        .out_row(embed_out_row),
        .out_base_col(embed_out_base_col),
        .out_mask(embed_out_mask),
        .out_data(embed_out_data),
        .busy(embed_busy),
        .embed_done(embed_done)
    );

    // ─── Module 2: Single Reused Physical Encoder Block ─────────────────────
    logic                      enc_start, enc_busy, enc_done;
    logic                      enc_layer_id;
    logic                      enc_is_last_layer;
    logic                      enc_x_we;
    logic [15:0]               enc_x_waddr;
    logic signed [7:0]         enc_x_wdata;

    logic                      enc_out_valid;
    logic [15:0]               enc_out_row, enc_out_base_col;
    logic [P-1:0]              enc_out_mask;
    logic signed [P-1:0][31:0] enc_out_data;
    logic signed [P-1:0][7:0]  enc_out_data_q;

    encoder_block #(
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .NUM_HEADS(NUM_HEADS),
        .D_K(D_K),
        .D_V(D_V),
        .D_FF(D_FF),
        .P(P),
        .PROJ_MULT(PROJ_MULT),
        .PROJ_SHIFT(PROJ_SHIFT),
        .SCALE_SHIFT(SCALE_SHIFT),
        .WO_MULT(WO_MULT),
        .WO_SHIFT(WO_SHIFT),
        .LN1_MULT(LN1_MULT),
        .LN1_SHIFT(LN1_SHIFT),
        .FC1_MULT(FC1_MULT),
        .FC1_SHIFT(FC1_SHIFT),
        .FC2_MULT(FC2_MULT),
        .FC2_SHIFT(FC2_SHIFT),
        .LN2_MULT(LN2_MULT),
        .LN2_SHIFT(LN2_SHIFT),
        .WQ_FILE(WQ_FILE),
        .WK_FILE(WK_FILE),
        .WV_FILE(WV_FILE),
        .WO_FILE(WO_FILE),
        .LN1_GAMMA_FILE(LN1_GAMMA_FILE),
        .LN1_BETA_FILE(LN1_BETA_FILE),
        .W1_FILE(W1_FILE),
        .B1_FILE(B1_FILE),
        .W2_FILE(W2_FILE),
        .B2_FILE(B2_FILE),
        .LN2_GAMMA_FILE(LN2_GAMMA_FILE),
        .LN2_BETA_FILE(LN2_BETA_FILE)
    ) u_encoder (
        .clk, .reset, .start(enc_start),
        .layer_id(enc_layer_id),
        .is_last_layer(enc_is_last_layer),
        .x_we(enc_x_we),
        .x_waddr(enc_x_waddr),
        .x_wdata(enc_x_wdata),
        .out_valid(enc_out_valid),
        .out_row(enc_out_row),
        .out_base_col(enc_out_base_col),
        .out_mask(enc_out_mask),
        .out_data(enc_out_data),
        .out_data_q(enc_out_data_q),
        .busy(enc_busy),
        .done(enc_done)
    );

    // ─── Module 3: Classification Head ──────────────────────────────────────
    logic                      cls_start, cls_busy, cls_done;
    logic signed [D_MODEL-1:0][7:0] cls_vec;
    logic signed [31:0]        cls_logit_neg, cls_logit_pos;
    logic                      cls_pred;

    classifier_head #(
        .D_MODEL(D_MODEL),
        .P(D_MODEL),
        .W_FILE(W_CLS_FILE),
        .B_FILE(B_CLS_FILE)
    ) u_cls_head (
        .clk, .reset, .start(cls_start),
        .in_valid(cls_start),
        .in_data(cls_vec),
        .cls_vec(cls_vec),
        .x_we(1'b0),
        .x_waddr('0),
        .x_wdata('0),
        .logit_neg(cls_logit_neg),
        .logit_pos(cls_logit_pos),
        .prediction(cls_pred),
        .out_valid(),
        .busy(cls_busy),
        .done(),
        .cls_done(cls_done)
    );

    // ─── Ping-Pong Write Connections ────────────────────────────────────────
    always_ff @(posedge clk) begin
        if (state == S_EMBED && embed_out_valid) begin
            for (int l = 0; l < P; l++) begin
                buf_a_flat_mem[embed_out_row * D_MODEL + embed_out_base_col + l] <= embed_out_data[l];
            end
        end else if (state == S_ENC_L1 && enc_out_valid && enc_out_row == 0) begin
            // Layer 1 [CLS] optimization: write Row 0 into BUF_A
            for (int l = 0; l < P; l++) begin
                buf_a_flat_mem[enc_out_base_col + l] <= enc_out_data_q[l];
            end
        end

        if (state == S_ENC_L0 && enc_out_valid) begin
            for (int l = 0; l < P; l++) begin
                buf_b_flat_mem[enc_out_row * D_MODEL + enc_out_base_col + l] <= enc_out_data_q[l];
            end
        end
    end

    // ─── Loading Counters & Datapath Control ────────────────────────────────
    logic [15:0] ld_cnt;

    always_ff @(posedge clk) begin
        if (reset) begin
            state             <= S_IDLE;
            embed_start       <= 1'b0;
            enc_start         <= 1'b0;
            enc_layer_id      <= 1'b0;
            enc_is_last_layer <= 1'b0;
            enc_x_we          <= 1'b0;
            enc_x_waddr       <= '0;
            enc_x_wdata       <= '0;
            cls_start         <= 1'b0;
            ld_cnt            <= '0;
            prediction        <= 1'b0;
            logit_pos         <= 32'sd0;
            logit_neg         <= 32'sd0;
        end else begin
            embed_start <= 1'b0;
            enc_start   <= 1'b0;
            enc_x_we    <= 1'b0;
            cls_start   <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (ap_start) begin
                        embed_start <= 1'b1;
                        state       <= S_EMBED;
                    end
                end

                S_EMBED: begin
                    // Embedding layer writes matrix X into BUF_A
                    if (embed_done) begin
                        ld_cnt <= '0;
                        state  <= S_ENC_L0_LD;
                    end
                end

                S_ENC_L0_LD: begin
                    // Transfer BUF_A (all 32 rows) into encoder_block
                    enc_x_we    <= 1'b1;
                    enc_x_waddr <= ld_cnt;
                    enc_x_wdata <= buf_a_flat_mem[ld_cnt];

                    if (ld_cnt + 1 < TOTAL_ELEMENTS) begin
                        ld_cnt <= ld_cnt + 1;
                    end else begin
                        enc_layer_id      <= 1'b0; // Layer 0
                        enc_is_last_layer <= 1'b0; // Compute full 32 rows
                        enc_start         <= 1'b1;
                        state             <= S_ENC_L0;
                    end
                end

                S_ENC_L0: begin
                    // Layer 0 executes on full 32 rows, writes into BUF_B
                    if (enc_done && !enc_busy) begin
                        ld_cnt <= '0;
                        state  <= S_ENC_L1_LD;
                    end
                end

                S_ENC_L1_LD: begin
                    // Transfer BUF_B (all 32 rows) into encoder_block
                    enc_x_we    <= 1'b1;
                    enc_x_waddr <= ld_cnt;
                    enc_x_wdata <= buf_b_flat_mem[ld_cnt];

                    if (ld_cnt + 1 < TOTAL_ELEMENTS) begin
                        ld_cnt <= ld_cnt + 1;
                    end else begin
                        enc_layer_id      <= 1'b1; // Layer 1
                        enc_is_last_layer <= 1'b1; // [CLS] Optimization: only compute Row 0!
                        enc_start         <= 1'b1;
                        state             <= S_ENC_L1;
                    end
                end

                S_ENC_L1: begin
                    // Layer 1 executes with [CLS] optimization (only Row 0 emitted)
                    if (enc_done && !enc_busy) begin
                        // Load Row 0 of BUF_A into classifier cls_vec
                        for (int i = 0; i < D_MODEL; i++) begin
                            cls_vec[i] <= buf_a_flat_mem[i];
                        end
                        cls_start <= 1'b1;
                        state     <= S_CLASSIFY;
                    end
                end

                S_CLASSIFY: begin
                    // Classifier head runs on cls_vec
                    if (cls_done && !cls_busy) begin
                        prediction <= cls_pred;
                        logit_pos  <= cls_logit_pos;
                        logit_neg  <= cls_logit_neg;
                        state      <= S_DONE;
                    end
                end

                S_DONE: begin
                    // Hold results until next ap_start
                    if (ap_start) begin
                        embed_start <= 1'b1;
                        state       <= S_EMBED;
                    end
                end
            endcase
        end
    end

endmodule
