// ============================================================================
// gpt_decoder_top.sv
//
// Complete Synthesizable Top-Level TinyStories GPT Decoder Architecture.
//
// Features:
//   - Parameterized for TinyStories GPT:
//       VOCAB_SIZE = 512, SEQ_LEN = 32, D_MODEL = 64, NUM_HEADS = 4,
//       D_K = 16, D_V = 16, D_FF = 256, NUM_LAYERS = 2, P = 16.
//   - Autoregressive Generation FSM with support for:
//       1. kv_cache_en = 0: Full Sequence Recomputation (re-embeds and recomputes all tokens)
//       2. kv_cache_en = 1: KV-Cache Fast Decode (1-token incremental step, O(1) per token)
//   - On-chip Embedding Layer (token + learned positional + LayerNorm)
//   - Single Reused Physical Block (transformer_block.sv, CAUSAL=1; Layer 0 & Layer 1 folded)
//   - Language Model Head (lm_head.sv) with matmul_v2 and streaming argmax
//   - Built-in hardware cycle counter for benchmarking speedup
// ============================================================================
`timescale 1ns / 1ps
`include "gpt_params.svh"

module gpt_decoder_top #(
    parameter int VOCAB_SIZE       = `GPT_VOCAB_SIZE,
    parameter int SEQ_LEN          = `GPT_SEQ_LEN,
    parameter int D_MODEL          = `GPT_D_MODEL,
    parameter int NUM_HEADS        = `GPT_NUM_HEADS,
    parameter int D_K              = `GPT_D_K,
    parameter int D_V              = `GPT_D_V,
    parameter int D_FF             = `GPT_D_FF,
    parameter int NUM_LAYERS       = `GPT_NUM_LAYERS,
    parameter int P                = `GPT_P,
    parameter int VOCAB_AW         = `GPT_VOCAB_AW,
    parameter int PROMPT_LEN       = `GPT_PROMPT_LEN,
    // Requantization parameters
    parameter logic signed [16:0] PROJ_MULT    = `GPT_PROJ_MULT,
    parameter logic        [5:0]  PROJ_SHIFT   = `GPT_PROJ_SHIFT,
    parameter int                 SCALE_SHIFT  = `GPT_SCALE_SHIFT,
    parameter logic signed [16:0] WO_MULT      = `GPT_WO_MULT,
    parameter logic        [5:0]  WO_SHIFT     = `GPT_WO_SHIFT,
    parameter logic signed [16:0] LN1_MULT     = `GPT_LN1_MULT,
    parameter logic        [5:0]  LN1_SHIFT    = `GPT_LN1_SHIFT,
    parameter logic signed [16:0] FC1_MULT     = `GPT_FC1_MULT,
    parameter logic        [5:0]  FC1_SHIFT    = `GPT_FC1_SHIFT,
    parameter logic signed [16:0] FC2_MULT     = `GPT_FC2_MULT,
    parameter logic        [5:0]  FC2_SHIFT    = `GPT_FC2_SHIFT,
    parameter logic signed [16:0] LN2_MULT     = `GPT_LN2_MULT,
    parameter logic        [5:0]  LN2_SHIFT    = `GPT_LN2_SHIFT,
    // Memory hex files
    parameter TOKEN_EMBED_FILE    = `GPT_TOKEN_EMBED_FILE,
    parameter POS_EMBED_FILE      = `GPT_POS_EMBED_FILE,
    parameter EMBED_LN_GAMMA_FILE = `GPT_EMBED_LN_GAMMA_FILE,
    parameter EMBED_LN_BETA_FILE  = `GPT_EMBED_LN_BETA_FILE,
    parameter WQ_FILE             = `GPT_WQ_FILE,
    parameter WK_FILE             = `GPT_WK_FILE,
    parameter WV_FILE             = `GPT_WV_FILE,
    parameter WO_FILE             = `GPT_WO_FILE,
    parameter LN1_GAMMA_FILE      = `GPT_LN1_GAMMA_FILE,
    parameter LN1_BETA_FILE       = `GPT_LN1_BETA_FILE,
    parameter W1_FILE             = `GPT_W1_FILE,
    parameter B1_FILE             = `GPT_B1_FILE,
    parameter W2_FILE             = `GPT_W2_FILE,
    parameter B2_FILE             = `GPT_B2_FILE,
    parameter LN2_GAMMA_FILE      = `GPT_LN2_GAMMA_FILE,
    parameter LN2_BETA_FILE       = `GPT_LN2_BETA_FILE,
    parameter W_LM_FILE           = `GPT_W_LM_FILE,
    parameter B_LM_FILE           = `GPT_B_LM_FILE
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      start,
    input  logic                      kv_cache_en,
    input  logic [15:0]               prompt_len_in,
    input  logic [15:0]               max_gen_len_in,

    // ── Input: Initial Prompt Tokens ────────────────────────────────────────
    input  logic [VOCAB_AW-1:0]       prompt_token_ids [0:SEQ_LEN-1],

    // Serial write interface for prompt tokens
    input  logic                      prompt_token_we,
    input  logic [15:0]               prompt_token_waddr,
    input  logic [VOCAB_AW-1:0]       prompt_token_wdata,

    // ── Output: Autoregressively Generated Tokens ───────────────────────────
    output logic [VOCAB_AW-1:0]       gen_token_ids [0:SEQ_LEN-1],
    output logic [15:0]               gen_tokens_count,
    output logic [15:0]               last_gen_token,
    output logic [63:0]               total_cycles,
    output logic [15:0]               cur_pos_out,
    output logic [3:0]                fsm_state,

    // Status handshakes
    output logic                      ap_idle,
    output logic                      ap_ready,
    output logic                      ap_done
);

    localparam int TOTAL_ELEMENTS = SEQ_LEN * D_MODEL;
    localparam int AW             = 16;
    localparam int DM_GROUPS      = (D_MODEL + P - 1) / P;
    localparam int BUF_DEPTH      = SEQ_LEN * DM_GROUPS;
    localparam int BUF_AW         = (BUF_DEPTH > 1) ? $clog2(BUF_DEPTH) : 1;

    typedef enum logic [3:0] {
        S_IDLE        = 4'd0,
        S_INIT_POS    = 4'd1,
        S_EMBED       = 4'd2,
        S_DEC_L0_LD   = 4'd3,
        S_DEC_L0      = 4'd4,
        S_DEC_L1_LD   = 4'd5,
        S_DEC_L1      = 4'd6,
        S_LM_HEAD_LD  = 4'd7,
        S_LM_HEAD     = 4'd8,
        S_STEP_TOKEN  = 4'd9,
        S_ADVANCE_POS = 4'd10,
        S_DONE        = 4'd11
    } top_state_t;

    top_state_t state;
    assign fsm_state = state;

    assign ap_idle  = (state == S_IDLE);
    assign ap_ready = (state == S_DONE);
    assign ap_done  = (state == S_DONE);

    // ─── Token Memory & Configuration Registers ─────────────────────────────
    logic [15:0] prompt_len_reg;
    logic [15:0] max_gen_len_reg;
    logic [15:0] cur_pos;

    assign cur_pos_out = cur_pos;

    // ─── Ping-Pong Activation Buffers (BUF_A & BUF_B) ───────────────────────
    logic                      buf_a_we, buf_b_we;
    logic [BUF_AW-1:0]         buf_a_addr, buf_b_addr;
    logic signed [P-1:0][7:0]  buf_a_row_in, buf_b_row_in;
    logic signed [P-1:0][7:0]  buf_a_row_out, buf_b_row_out;

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(BUF_DEPTH), .ADDR_WIDTH(BUF_AW)
    ) u_buf_a (
        .clk(clk), .we(buf_a_we), .row_addr(buf_a_addr),
        .row_in(buf_a_row_in), .row_out(buf_a_row_out)
    );

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(BUF_DEPTH), .ADDR_WIDTH(BUF_AW)
    ) u_buf_b (
        .clk(clk), .we(buf_b_we), .row_addr(buf_b_addr),
        .row_in(buf_b_row_in), .row_out(buf_b_row_out)
    );

    // ─── Module 1: Embedding Layer ──────────────────────────────────────────
    logic                      embed_start, embed_busy, embed_done;
    logic                      embed_single_token;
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
        .LN_GAMMA_FILE(EMBED_LN_GAMMA_FILE),
        .LN_BETA_FILE(EMBED_LN_BETA_FILE)
    ) u_embed (
        .clk(clk),
        .reset(reset),
        .start(embed_start),
        .single_token_en(embed_single_token),
        .cur_pos(cur_pos),
        .token_ids(gen_token_ids),
        .token_we(prompt_token_we),
        .token_waddr(prompt_token_waddr),
        .token_wdata(prompt_token_wdata),
        .out_valid(embed_out_valid),
        .out_row(embed_out_row),
        .out_base_col(embed_out_base_col),
        .out_mask(embed_out_mask),
        .out_data(embed_out_data),
        .busy(embed_busy),
        .embed_done(embed_done)
    );

    // ─── Module 2: Single Reused Physical Decoder Block ─────────────────────
    logic                      dec_start, dec_busy, dec_done;
    logic                      dec_layer_id;
    logic                      dec_x_we;
    logic [15:0]               dec_x_waddr;
    logic signed [7:0]         dec_x_wdata;

    logic                      dec_out_valid;
    logic [15:0]               dec_out_row, dec_out_base_col;
    logic [P-1:0]              dec_out_mask;
    logic signed [P-1:0][31:0] dec_out_data;
    logic signed [P-1:0][7:0]  dec_out_data_q;

    transformer_block #(
        .CAUSAL(1'b1),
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
    ) u_decoder (
        .clk(clk),
        .reset(reset),
        .start(dec_start),
        .layer_id(dec_layer_id),
        .is_last_layer(1'b0),
        .kv_cache_en(kv_cache_en),
        .cur_pos(cur_pos),
        .x_we(dec_x_we),
        .x_waddr(dec_x_waddr),
        .x_wdata(dec_x_wdata),
        .out_valid(dec_out_valid),
        .out_row(dec_out_row),
        .out_base_col(dec_out_base_col),
        .out_mask(dec_out_mask),
        .out_data(dec_out_data),
        .out_data_q(dec_out_data_q),
        .busy(dec_busy),
        .done(dec_done)
    );

    // ─── Module 3: Language Model Head (LM Head) ────────────────────────────
    logic                      lm_start, lm_busy, lm_done;
    logic                      lm_x_we;
    logic [15:0]               lm_x_waddr;
    logic signed [7:0]         lm_x_wdata;
    logic [15:0]               next_token_id;
    logic signed [31:0]        best_logit;

    assign last_gen_token = next_token_id;

    lm_head #(
        .D_MODEL(D_MODEL),
        .VOCAB_SIZE(VOCAB_SIZE),
        .P(P),
        .W_LM_FILE(W_LM_FILE),
        .B_LM_FILE(B_LM_FILE)
    ) u_lm_head (
        .clk(clk),
        .reset(reset),
        .start(lm_start),
        .in_valid(1'b0),
        .in_data('0),
        .x_we(lm_x_we),
        .x_waddr(lm_x_waddr),
        .x_wdata(lm_x_wdata),
        .next_token_id(next_token_id),
        .best_logit(best_logit),
        .out_valid(),
        .busy(lm_busy),
        .done(lm_done)
    );

    // ─── Loading Counters & Datapath Control ────────────────────────────────
    logic [15:0] ld_cnt;
    logic        ld_row_ready;
    logic [15:0] active_elements;
    assign active_elements = kv_cache_en ? 16'(D_MODEL) : 16'(TOTAL_ELEMENTS);

    // Store one complete P-lane activation group per RAM word. Reads remain
    // synchronous; ld_row_ready inserts the required read cycle before lanes
    // are serialized into the decoder and LM-head scalar write interfaces.
    always_comb begin
        buf_a_we     = 1'b0;
        buf_a_addr   = BUF_AW'(ld_cnt / P);
        buf_a_row_in = '0;
        buf_b_we     = 1'b0;
        buf_b_addr   = BUF_AW'(ld_cnt / P);
        buf_b_row_in = '0;

        if (state == S_LM_HEAD_LD) begin
            if (kv_cache_en)
                buf_a_addr = BUF_AW'(ld_cnt / P);
            else
                buf_a_addr = BUF_AW'(((cur_pos * D_MODEL) + ld_cnt) / P);
        end

        if ((state == S_EMBED) && embed_out_valid) begin
            buf_a_we     = 1'b1;
            buf_a_addr   = BUF_AW'((embed_out_row * DM_GROUPS) + (embed_out_base_col / P));
            buf_a_row_in = embed_out_data;
        end else if ((state == S_DEC_L1) && dec_out_valid) begin
            buf_a_we     = 1'b1;
            buf_a_addr   = BUF_AW'((dec_out_row * DM_GROUPS) + (dec_out_base_col / P));
            buf_a_row_in = dec_out_data_q;
        end

        if ((state == S_DEC_L0) && dec_out_valid) begin
            buf_b_we     = 1'b1;
            buf_b_addr   = BUF_AW'((dec_out_row * DM_GROUPS) + (dec_out_base_col / P));
            buf_b_row_in = dec_out_data_q;
        end
    end

    // Cycle benchmark counter
    always_ff @(posedge clk) begin
        if (reset) begin
            total_cycles <= 64'd0;
        end else if (state != S_IDLE && state != S_DONE) begin
            total_cycles <= total_cycles + 64'd1;
        end
    end

    // Main Control FSM
    always_ff @(posedge clk) begin
        if (reset) begin
            state            <= S_IDLE;
            prompt_len_reg   <= 16'(PROMPT_LEN);
            max_gen_len_reg  <= 16'(SEQ_LEN);
            cur_pos          <= 16'd0;
            embed_start      <= 1'b0;
            embed_single_token <= 1'b0;
            dec_start        <= 1'b0;
            dec_layer_id     <= 1'b0;
            dec_x_we         <= 1'b0;
            dec_x_waddr      <= '0;
            dec_x_wdata      <= '0;
            lm_start         <= 1'b0;
            lm_x_we          <= 1'b0;
            lm_x_waddr       <= '0;
            lm_x_wdata       <= '0;
            ld_cnt           <= '0;
            ld_row_ready     <= 1'b0;
            gen_tokens_count <= '0;
        end else begin
            embed_start <= 1'b0;
            dec_start   <= 1'b0;
            dec_x_we    <= 1'b0;
            lm_start    <= 1'b0;
            lm_x_we     <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        prompt_len_reg   <= (prompt_len_in != 0) ? prompt_len_in : 16'(PROMPT_LEN);
                        max_gen_len_reg  <= (max_gen_len_in != 0) ? max_gen_len_in : 16'(SEQ_LEN);
                        gen_tokens_count <= 16'd0;

                        // Latch prompt token IDs
                        for (int i = 0; i < SEQ_LEN; i++) begin
                            gen_token_ids[i] <= prompt_token_ids[i];
                        end

                        if (kv_cache_en) begin
                            cur_pos <= 16'd0;
                        end else begin
                            cur_pos <= (prompt_len_in != 0 ? prompt_len_in : 16'(PROMPT_LEN)) - 16'd1;
                        end

                        state <= S_INIT_POS;
                    end
                end

                S_INIT_POS: begin
                    embed_single_token <= kv_cache_en;
                    embed_start        <= 1'b1;
                    state              <= S_EMBED;
                end

                S_EMBED: begin
                    if (embed_done) begin
                        ld_cnt <= '0;
                        ld_row_ready <= 1'b0;
                        state  <= S_DEC_L0_LD;
                    end
                end

                S_DEC_L0_LD: begin
                    if (!ld_row_ready) begin
                        ld_row_ready <= 1'b1;
                    end else begin
                        dec_x_we    <= 1'b1;
                        dec_x_waddr <= ld_cnt;
                        dec_x_wdata <= buf_a_row_out[ld_cnt % P];

                        if (ld_cnt + 1 < active_elements) begin
                            ld_cnt <= ld_cnt + 1'b1;
                            if (((ld_cnt + 1) % P) == 0)
                                ld_row_ready <= 1'b0;
                        end else begin
                            ld_cnt       <= '0;
                            ld_row_ready <= 1'b0;
                            dec_layer_id <= 1'b0; // Layer 0
                            dec_start    <= 1'b1;
                            state        <= S_DEC_L0;
                        end
                    end
                end

                S_DEC_L0: begin
                    if (dec_done && !dec_busy) begin
                        ld_cnt <= '0;
                        ld_row_ready <= 1'b0;
                        state  <= S_DEC_L1_LD;
                    end
                end

                S_DEC_L1_LD: begin
                    if (!ld_row_ready) begin
                        ld_row_ready <= 1'b1;
                    end else begin
                        dec_x_we    <= 1'b1;
                        dec_x_waddr <= ld_cnt;
                        dec_x_wdata <= buf_b_row_out[ld_cnt % P];

                        if (ld_cnt + 1 < active_elements) begin
                            ld_cnt <= ld_cnt + 1'b1;
                            if (((ld_cnt + 1) % P) == 0)
                                ld_row_ready <= 1'b0;
                        end else begin
                            ld_cnt       <= '0;
                            ld_row_ready <= 1'b0;
                            dec_layer_id <= 1'b1; // Layer 1
                            dec_start    <= 1'b1;
                            state        <= S_DEC_L1;
                        end
                    end
                end

                S_DEC_L1: begin
                    if (dec_done && !dec_busy) begin
                        // In KV cache mode during prefill (before prompt end), skip LM head
                        if (kv_cache_en && (cur_pos < prompt_len_reg - 16'd1)) begin
                            cur_pos <= cur_pos + 1'b1;
                            state   <= S_ADVANCE_POS;
                        end else begin
                            ld_cnt <= '0;
                            ld_row_ready <= 1'b0;
                            state  <= S_LM_HEAD_LD;
                        end
                    end
                end

                S_LM_HEAD_LD: begin
                    if (!ld_row_ready) begin
                        ld_row_ready <= 1'b1;
                    end else begin
                        lm_x_we    <= 1'b1;
                        lm_x_waddr <= ld_cnt;
                        lm_x_wdata <= buf_a_row_out[ld_cnt % P];

                        if (ld_cnt + 1 < 16'(D_MODEL)) begin
                            ld_cnt <= ld_cnt + 1'b1;
                            if (((ld_cnt + 1) % P) == 0)
                                ld_row_ready <= 1'b0;
                        end else begin
                            ld_cnt       <= '0;
                            ld_row_ready <= 1'b0;
                            lm_start     <= 1'b1;
                            state        <= S_LM_HEAD;
                        end
                    end
                end

                S_LM_HEAD: begin
                    if (lm_done && !lm_busy) begin
                        // Append generated token to the externally visible
                        // token memory. Using one unpacked array avoids an
                        // Icarus array-to-array output alias resolving to X.
                        if (cur_pos + 1 < SEQ_LEN) begin
                            gen_token_ids[cur_pos + 1] <= next_token_id[VOCAB_AW-1:0];
                        end
                        gen_tokens_count <= gen_tokens_count + 1'b1;
                        state <= S_STEP_TOKEN;
                    end
                end

                S_STEP_TOKEN: begin
                    if ((cur_pos + 16'd2 < max_gen_len_reg) &&
                        (cur_pos + 16'd1 < 16'(SEQ_LEN)) &&
                        (next_token_id != `GPT_EOS_ID)) begin
                        cur_pos <= cur_pos + 1'b1;
                        state   <= S_ADVANCE_POS;
                    end else begin
                        state <= S_DONE;
                    end
                end

                S_ADVANCE_POS: begin
                    embed_single_token <= kv_cache_en;
                    embed_start        <= 1'b1;
                    state              <= S_EMBED;
                end

                S_DONE: begin
                    if (!start) begin
                        state <= S_IDLE;
                    end
                end

                default: begin
                    state        <= S_IDLE;
                    ld_row_ready <= 1'b0;
                end
            endcase
        end
    end

endmodule
