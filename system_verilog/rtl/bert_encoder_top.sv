// ============================================================================
// bert_encoder_top.sv
//
// Complete Synthesizable Top-Level Architecture for INT8 BERT Transformer.
// (Configured for SST-2 Sentiment Classification).
//
// Features & Specifications:
//   - Parameterized for power-of-two golden specifications:
//       VOCAB_SIZE  = 2048 (11-bit Token IDs)
//       SEQ_LEN (N) = 32   (Token sequence length; index 0 is [CLS])
//       D_MODEL (d) = 64   (Hidden embedding dimension)
//       NUM_HEADS   = 4    (Head dimension d_k = 16, sqrt(d_k) = 4, score shift = 7)
//       D_FF        = 256  (FFN intermediate dimension = 4 * d)
//       NUM_LAYERS  = 2    (Folded onto 1 physical transformer_block)
//       NUM_CLASSES = 2    (0 = Negative, 1 = Positive)
//
// Hardware Architecture:
//   - On-Chip Embedding Layer (embedding_layer.sv) with TOKEN_EMBED_ROM & POS_EMBED_ROM
//   - Single Reused Physical Block (transformer_block.sv, CAUSAL=0) with per-head & per-layer offsets
//   - [CLS] Last-Layer Optimization (is_last_layer flag skips rows 1..N-1 in Layer 1)
//   - Terminal Classification Head (classifier_head.sv) mapping [CLS] vector to logits
//
// 100% pure SystemVerilog (no vendor IP blocks) synthesizable & verifiable on macOS.
// ============================================================================
`timescale 1ns / 1ps
`include "bert_params.svh"

module bert_encoder_top #(
    parameter int VOCAB_SIZE       = `BERT_VOCAB_SIZE,
    parameter int SEQ_LEN          = `BERT_SEQ_LEN,
    parameter int D_MODEL          = `BERT_D_MODEL,
    parameter int NUM_HEADS        = `BERT_NUM_HEADS,
    parameter int D_K              = `BERT_D_K,
    parameter int D_V              = `BERT_D_V,
    parameter int D_FF             = `BERT_D_FF,
    parameter int P                = `BERT_P,
    parameter int NUM_LAYERS       = `BERT_NUM_LAYERS,
    parameter int NUM_CLASSES      = `BERT_NUM_CLASSES,
    parameter int VOCAB_AW         = `BERT_VOCAB_AW,
    // Requantization parameters
    parameter logic signed [16:0] PROJ_MULT    = `BERT_PROJ_MULT,
    parameter logic        [5:0]  PROJ_SHIFT   = `BERT_PROJ_SHIFT,
    parameter int                 SCALE_SHIFT  = `BERT_SCALE_SHIFT,
    parameter logic signed [16:0] WO_MULT      = `BERT_WO_MULT,
    parameter logic        [5:0]  WO_SHIFT     = `BERT_WO_SHIFT,
    parameter logic signed [16:0] LN_MULT      = `BERT_LN_MULT,
    parameter logic        [5:0]  LN_SHIFT     = `BERT_LN_SHIFT,
    parameter logic signed [16:0] FC1_MULT     = `BERT_FC1_MULT,
    parameter logic        [5:0]  FC1_SHIFT    = `BERT_FC1_SHIFT,
    parameter logic signed [16:0] FC2_MULT     = `BERT_FC2_MULT,
    parameter logic        [5:0]  FC2_SHIFT    = `BERT_FC2_SHIFT,
    // File paths
    parameter TOKEN_EMBED_FILE     = `BERT_TOKEN_EMBED_FILE,
    parameter POS_EMBED_FILE       = `BERT_POS_EMBED_FILE,
    parameter W_CLS_FILE           = `BERT_W_CLS_FILE,
    parameter B_CLS_FILE           = `BERT_B_CLS_FILE,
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
    parameter EMBED_LN_GAMMA_FILE = "",
    parameter EMBED_LN_BETA_FILE  = "",
    parameter LN2_GAMMA_FILE       = "",
    parameter LN2_BETA_FILE        = ""
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      ap_start,

    // ── Input: Token IDs (array of SEQ_LEN IDs) ─────────────────────────────
    input  logic [VOCAB_AW-1:0]       token_ids [0:SEQ_LEN-1],

    // ── Output: Handshake & Classification Result ───────────────────────────
    output logic                      ap_done,
    output logic                      ap_idle,
    output logic                      ap_ready,
    output logic                      prediction, // 1 = Positive, 0 = Negative
    output logic signed [31:0]        logit_pos,
    output logic signed [31:0]        logit_neg,
    output logic [2:0]                fsm_state
);

    // ─── Top-Level FSM States ───────────────────────────────────────────────
    typedef enum logic [2:0] {
        S_IDLE      = 3'd0,
        S_EMBED     = 3'd1,
        S_ENC_L0    = 3'd2,
        S_ENC_L1    = 3'd3,
        S_CLASSIFY  = 3'd4,
        S_DONE      = 3'd5
    } top_state_t;

    top_state_t state;
    assign fsm_state = state;

    assign ap_idle  = (state == S_IDLE);
    assign ap_ready = (state == S_DONE);
    assign ap_done  = (state == S_DONE);

    // ─── Module 1: Embedding ROMs ───────────────────────────────────────────
    logic                      embed_start, embed_busy;
    logic [15:0]               embed_rd_addr;
    logic signed [P-1:0][7:0]  embed_rd_data;

    assign embed_busy = (state == S_EMBED);

    embedding_layer #(
        .VOCAB_SIZE(VOCAB_SIZE),
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .P(P),
        .VOCAB_AW(VOCAB_AW),
        .TOKEN_EMBED_FILE(TOKEN_EMBED_FILE),
        .POS_EMBED_FILE(POS_EMBED_FILE)
    ) u_embed (
        .clk,
        .token_ids(token_ids),
        .rd_addr(embed_rd_addr),
        .rd_data(embed_rd_data)
    );

    // ─── Module 2: Single Reused Physical Encoder Block ─────────────────────
    logic                      enc_start, enc_busy, enc_done;
    logic                      enc_layer_id;
    logic                      enc_is_last_layer;

    logic                      enc_out_valid;
    logic [15:0]               enc_out_row, enc_out_base_col;
    logic signed [P-1:0][7:0]  enc_out_data_q;

    transformer_block #(
        .CAUSAL(1'b0),
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .NUM_HEADS(NUM_HEADS),
        .D_K(D_K),
        .D_V(D_V),
        .D_FF(D_FF),
        .P(P),
        .NUM_LAYERS(NUM_LAYERS),
        .PROJ_MULT(PROJ_MULT),
        .PROJ_SHIFT(PROJ_SHIFT),
        .SCALE_SHIFT(SCALE_SHIFT),
        .WO_MULT(WO_MULT),
        .WO_SHIFT(WO_SHIFT),
        .LN_MULT(LN_MULT),
        .LN_SHIFT(LN_SHIFT),
        .FC1_MULT(FC1_MULT),
        .FC1_SHIFT(FC1_SHIFT),
        .FC2_MULT(FC2_MULT),
        .FC2_SHIFT(FC2_SHIFT),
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
        .LN2_BETA_FILE(LN2_BETA_FILE),
        .EMBED_LN_GAMMA_FILE(EMBED_LN_GAMMA_FILE),
        .EMBED_LN_BETA_FILE(EMBED_LN_BETA_FILE)
    ) u_encoder (
        .clk, .reset, .start(enc_start),
        .embed_start(embed_start),
        .embed_rd_addr(embed_rd_addr),
        .embed_rd_data(embed_rd_data),
        .layer_id(enc_layer_id),
        .is_last_layer(enc_is_last_layer),
        .out_valid(enc_out_valid),
        .out_row(enc_out_row),
        .out_base_col(enc_out_base_col),
        .out_mask(),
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
        .W_FILE(W_CLS_FILE),
        .B_FILE(B_CLS_FILE)
    ) u_cls_head (
        .clk, .reset, .start(cls_start),
        .in_data(cls_vec),
        .logit_neg(cls_logit_neg),
        .logit_pos(cls_logit_pos),
        .prediction(cls_pred),
        .out_valid(),
        .busy(cls_busy),
        .done(cls_done)
    );

    // The final BERT layer only emits row zero. Capture those packed groups
    // directly for the classifier instead of creating asynchronous BRAM reads.
    always_ff @(posedge clk) begin
        if (reset) begin
            cls_vec <= '0;
        end else if ((state == S_ENC_L1) && enc_out_valid && (enc_out_row == 0)) begin
            for (int l = 0; l < P; l++) begin
                if ((enc_out_base_col + l) < D_MODEL)
                    cls_vec[enc_out_base_col + l] <= enc_out_data_q[l];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state             <= S_IDLE;
            embed_start       <= 1'b0;
            enc_start         <= 1'b0;
            enc_layer_id      <= 1'b0;
            enc_is_last_layer <= 1'b0;
            cls_start         <= 1'b0;
            prediction        <= 1'b0;
            logit_pos         <= 32'sd0;
            logit_neg         <= 32'sd0;
        end else begin
            embed_start <= 1'b0;
            enc_start   <= 1'b0;
            cls_start   <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (ap_start) begin
                        embed_start <= 1'b1;
                        state       <= S_EMBED;
                    end
                end

                S_EMBED: begin
                    if (enc_done) begin
                        enc_layer_id      <= 1'b0;
                        enc_is_last_layer <= 1'b0;
                        enc_start         <= 1'b1;
                        state             <= S_ENC_L0;
                    end
                end

                S_ENC_L0: begin
                    if (enc_done && !enc_busy) begin
                        // Layer 1 only computes row 0 ([CLS] optimization)
                        enc_layer_id      <= 1'b1;
                        enc_is_last_layer <= 1'b1;
                        enc_start         <= 1'b1;
                        state             <= S_ENC_L1;
                    end
                end

                S_ENC_L1: begin
                    if (enc_done && !enc_busy) begin
                        cls_start <= 1'b1;
                        state     <= S_CLASSIFY;
                    end
                end

                S_CLASSIFY: begin
                    if (cls_done && !cls_busy) begin
                        prediction <= cls_pred;
                        logit_pos  <= cls_logit_pos;
                        logit_neg  <= cls_logit_neg;
                        state      <= S_DONE;
                    end
                end

                S_DONE: begin
                    if (ap_start) begin
                        embed_start <= 1'b1;
                        state       <= S_EMBED;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule

