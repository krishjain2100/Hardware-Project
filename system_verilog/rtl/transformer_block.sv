// ============================================================================
// transformer_block.sv
//
// One physical transformer layer for signed INT8, shared by the BERT encoder
// (CAUSAL = 0) and the GPT decoder (CAUSAL = 1, with KV-cache support).
// Logical layers are folded onto it with layer_id.
//
// Datapath:
//   1. Multi-Head Self-Attention:
//      Att(X) = mhsa_core(X, layer_id, kv_cache_en, is_causal = CAUSAL, cur_pos)
//   2. First residual:   Res1  = sat(X + Att(X))
//   3. LayerNorm 1:      X_mid = layernorm(Res1, gamma1, beta1)
//   4. Feed-forward:     FFN(X_mid) = ffn_core(X_mid, layer_id, kv_cache_en)
//   5. Second residual:  Res2  = sat(X_mid + FFN(X_mid))
//   6. LayerNorm 2:      Y     = layernorm(Res2, gamma2, beta2)
//
// Rows processed: all SEQ_LEN rows, or only row 0 when is_last_layer (BERT
// [CLS]) or kv_cache_en (GPT, one new token).
//
// embed_start instead runs an embedding pass: rows read from embedding_layer
// go through the block's LayerNorm, the only one in the model, into X. Each
// layer's output Y also lands in X, ready to be the next layer's input.
// ============================================================================
`timescale 1ns / 1ps

module transformer_block #(
    parameter bit CAUSAL            = 1'b0,   // 1: causal mask (decoder)
    parameter int SEQ_LEN           = 32,     // Sequence length N
    parameter int D_MODEL           = 64,     // Hidden embedding dimension d
    parameter int NUM_HEADS         = 4,      // Number of attention heads
    parameter int D_K               = D_MODEL / NUM_HEADS, // Key/query dimension
    parameter int D_V               = D_MODEL / NUM_HEADS, // Value dimension
    parameter int D_FF              = 256,    // FFN intermediate dimension
    parameter int P                 = 16,     // Parallel lanes
    parameter int NUM_LAYERS        = 2,      // Logical layers sharing the weight ROMs
    // MHSA requantization parameters
    parameter logic signed [16:0] PROJ_MULT    = 17'sd1,
    parameter logic        [5:0]  PROJ_SHIFT   = 6'd1,
    parameter int                 SCALE_SHIFT  = 7,
    parameter logic signed [16:0] WO_MULT      = 17'sd1,
    parameter logic        [5:0]  WO_SHIFT     = 6'd3,
    // LayerNorm requantization parameters
    parameter logic signed [16:0] LN_MULT      = 17'sd1,
    parameter logic        [5:0]  LN_SHIFT     = 6'd8,
    // FFN requantization parameters
    parameter logic signed [16:0] FC1_MULT     = 17'sd1,
    parameter logic        [5:0]  FC1_SHIFT    = 6'd3,
    parameter logic signed [16:0] FC2_MULT     = 17'sd1,
    parameter logic        [5:0]  FC2_SHIFT    = 6'd3,
    // Memory initialization hex files
    parameter WQ_FILE               = "",
    parameter WK_FILE               = "",
    parameter WV_FILE               = "",
    parameter WO_FILE               = "",
    parameter LN1_GAMMA_FILE        = "",
    parameter LN1_BETA_FILE         = "",
    parameter W1_FILE               = "",
    parameter B1_FILE               = "",
    parameter W2_FILE               = "",
    parameter B2_FILE               = "",
    parameter LN2_GAMMA_FILE        = "",
    parameter LN2_BETA_FILE         = "",
    parameter EMBED_LN_GAMMA_FILE   = "",
    parameter EMBED_LN_BETA_FILE    = ""
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      start,
    input  logic                      layer_id      = 1'b0,
    input  logic                      is_last_layer = 1'b0,
    input  logic                      kv_cache_en   = 1'b0,
    input  logic [15:0]               cur_pos       = 16'd0,

    // ── Embedding pass: reads rows from embedding_layer ──────────────────────
    input  logic                      embed_start   = 1'b0,
    output logic [15:0]               embed_rd_addr,
    input  logic signed [P-1:0][7:0]  embed_rd_data = '0,

    // ── Direct X load, one P-lane group per write (testbenches) ─────────────
    input  logic                      x_we          = 1'b0,
    input  logic [15:0]               x_waddr       = 16'd0,   // row * DM_GROUPS + group
    input  logic [P-1:0][7:0]         x_wdata       = '0,

    // ── Output: block output Y, one P-lane group per cycle ──────────────────
    output logic                      out_valid,
    output logic [15:0]               out_row,
    output logic [15:0]               out_base_col,
    output logic [P-1:0]              out_mask,
    output logic signed [P-1:0][7:0]  out_data_q,

    output logic                      busy,
    output logic                      done
);

    localparam int AW        = 16;
    localparam int LP        = (P > 1) ? $clog2(P) : 1;
    localparam int DM_GROUPS = (D_MODEL + P - 1) / P;

    // ─── FSM States ─────────────────────────────────────────────────────────
    typedef enum logic [2:0] {
        IDLE,
        MHSA_STAGE,
        LN1_STAGE,
        FFN_STAGE,
        LN2_STAGE,
        FINISH,
        EMBED_STAGE
    } state_t;

    state_t state;

    logic [15:0] num_rows;
    assign num_rows = (is_last_layer || kv_cache_en) ? 16'd1 : 16'(SEQ_LEN);

    // Shared LayerNorm output, used by X, the FFN input and the block output
    logic              ln_wr_en;
    logic [15:0]       ln_wr_row, ln_wr_grp;
    logic [P-1:0][7:0] ln_wr_data;
    logic [AW-1:0]     ln_wr_addr;
    assign ln_wr_addr = AW'(ln_wr_row * DM_GROUPS + ln_wr_grp);

    // ─── Input X: read by the attention heads, then by Residual 1 ───────────
    // Only one user at a time: nothing reads X during a pass that writes it.
    logic [15:0]       x_raddr;
    logic [P-1:0][7:0] x_rdata;
    logic              ln_writes_x;
    assign ln_writes_x = ln_wr_en && (state != LN1_STAGE);

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(SEQ_LEN * DM_GROUPS), .ADDR_WIDTH(AW)
    ) u_x (
        .clk,
        .we      (x_we || ln_writes_x),
        .row_addr(x_we ? x_waddr : ln_writes_x ? ln_wr_addr : x_raddr),
        .row_in  (x_we ? x_wdata : ln_wr_data),
        .row_out (x_rdata)
    );

    // ─── Multi-Head Self-Attention (MHSA) ───────────────────────────────────
    logic                      mhsa_start, mhsa_busy, mhsa_done;
    logic                      mhsa_out_valid;
    logic [AW-1:0]             mhsa_out_addr;
    logic signed [P-1:0][7:0]  mhsa_out_data_q;

    mhsa_core #(
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .NUM_HEADS(NUM_HEADS),
        .D_K(D_K),
        .D_V(D_V),
        .P(P),
        .NUM_LAYERS(NUM_LAYERS),
        .PROJ_MULT(PROJ_MULT),
        .PROJ_SHIFT(PROJ_SHIFT),
        .SCALE_SHIFT(SCALE_SHIFT),
        .WO_MULT(WO_MULT),
        .WO_SHIFT(WO_SHIFT),
        .WQ_FILE(WQ_FILE),
        .WK_FILE(WK_FILE),
        .WV_FILE(WV_FILE),
        .WO_FILE(WO_FILE)
    ) u_mhsa (
        .clk, .reset, .start(mhsa_start),
        .layer_id(layer_id),
        .is_last_layer(is_last_layer),
        .kv_cache_en(kv_cache_en),
        .is_causal(CAUSAL),
        .cur_pos(cur_pos),
        .x_raddr(x_raddr),
        .x_rdata(x_rdata),
        .out_valid(mhsa_out_valid),
        .out_addr(mhsa_out_addr),
        .out_mask(),
        .out_data_q(mhsa_out_data_q),
        .busy(mhsa_busy),
        .done(mhsa_done)
    );

    // ─── First Residual Addition (X + Att(X)) ───────────────────────────────
    logic [AW-1:0]     ln_rd_addr;
    logic [P-1:0][7:0] res1_sum_rdata;
    logic              res1_busy;

    residual_add #(.P(P), .NUM_ROWS(SEQ_LEN * DM_GROUPS), .AW(AW)) u_res1 (
        .clk, .reset,
        .in_valid(mhsa_out_valid), .in_addr(mhsa_out_addr), .in_data(mhsa_out_data_q),
        .x_rdata(x_rdata),
        .rd_addr(ln_rd_addr), .rd_data(res1_sum_rdata),
        .busy(res1_busy)
    );

    // ─── Shared LayerNorm ───────────────────────────────────────────────────
    // Embedding rows → X, Res1 → X_mid (to the FFN and the Res2 buffer), Res2 → Y
    logic              embed_clear, ln1_clear, ln2_clear;
    logic              ln_finish;
    logic [15:0]       ln_rows;
    logic [P-1:0][7:0] ln_rd_data;
    logic [P-1:0][7:0] res2_sum_rdata;
    logic              res2_busy, ffn_done, ffn_busy;

    assign embed_clear = (state == IDLE) && embed_start;
    assign ln1_clear   = (state == MHSA_STAGE) && mhsa_done && !mhsa_busy && !res1_busy;
    assign ln2_clear   = (state == FFN_STAGE) && ffn_done && !ffn_busy && !res2_busy;

    assign embed_rd_addr = ln_rd_addr;
    assign ln_rd_data = (state == EMBED_STAGE) ? embed_rd_data
                      : (state == LN2_STAGE)   ? res2_sum_rdata
                      :                          res1_sum_rdata;
    assign ln_rows    = (state != EMBED_STAGE) ? num_rows
                      : kv_cache_en            ? 16'd1
                      :                          16'(SEQ_LEN);

    ln_row_stage #(
        .D_MODEL(D_MODEL), .P(P), .NUM_LAYERS(NUM_LAYERS), .AW(AW),
        .MULT(LN_MULT), .SHIFT(LN_SHIFT),
        .LN1_GAMMA_FILE(LN1_GAMMA_FILE), .LN1_BETA_FILE(LN1_BETA_FILE),
        .LN2_GAMMA_FILE(LN2_GAMMA_FILE), .LN2_BETA_FILE(LN2_BETA_FILE),
        .EMBED_GAMMA_FILE(EMBED_LN_GAMMA_FILE), .EMBED_BETA_FILE(EMBED_LN_BETA_FILE)
    ) u_ln (
        .clk, .reset,
        .clear(embed_clear || ln1_clear || ln2_clear),
        .en((state == EMBED_STAGE) || (state == LN1_STAGE) || (state == LN2_STAGE)),
        .sel_embed(state == EMBED_STAGE), .sel_ln2(state == LN2_STAGE),
        .layer_id(layer_id), .num_rows(ln_rows),
        .rd_addr(ln_rd_addr), .rd_data(ln_rd_data),
        .wr_en(ln_wr_en), .wr_row(ln_wr_row), .wr_grp(ln_wr_grp), .wr_data(ln_wr_data),
        .finish(ln_finish)
    );

    // ─── Feed-Forward Network (FFN) ─────────────────────────────────────────
    logic                      ffn_start;
    logic                      ffn_out_valid;
    logic [AW-1:0]             ffn_out_addr;
    logic signed [P-1:0][7:0]  ffn_out_data_q;
    logic [P-1:0][7:0]         ffn_x_rdata;

    ffn_core #(
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .D_FF(D_FF),
        .P(P),
        .NUM_LAYERS(NUM_LAYERS),
        .FC1_MULT(FC1_MULT),
        .FC1_SHIFT(FC1_SHIFT),
        .FC2_MULT(FC2_MULT),
        .FC2_SHIFT(FC2_SHIFT),
        .W1_FILE(W1_FILE),
        .B1_FILE(B1_FILE),
        .W2_FILE(W2_FILE),
        .B2_FILE(B2_FILE)
    ) u_ffn (
        .clk, .reset, .start(ffn_start),
        .layer_id(layer_id),
        .num_rows(num_rows),
        .in_row_we(ln_wr_en && (state == LN1_STAGE)),
        .in_row_addr(ln_wr_addr),
        .in_row_data(ln_wr_data),
        .out_valid(ffn_out_valid),
        .out_addr(ffn_out_addr),
        .out_mask(),
        .out_data_q(ffn_out_data_q),
        .out_x_rdata(ffn_x_rdata),
        .busy(ffn_busy),
        .done(ffn_done)
    );

    // ─── Second Residual Addition (X_mid + FFN(X_mid)) ──────────────────────
    // X_mid is the FFN's own input buffer: FC1 reads it, then FC2 outputs read it here.
    residual_add #(.P(P), .NUM_ROWS(SEQ_LEN * DM_GROUPS), .AW(AW)) u_res2 (
        .clk, .reset,
        .in_valid(ffn_out_valid), .in_addr(ffn_out_addr), .in_data(ffn_out_data_q),
        .x_rdata(ffn_x_rdata),
        .rd_addr(ln_rd_addr), .rd_data(res2_sum_rdata),
        .busy(res2_busy)
    );

    // ─── Block output: LN2's Y ──────────────────────────────────────────────
    assign out_valid    = ln_wr_en && (state == LN2_STAGE);
    assign out_row      = ln_wr_row;
    assign out_base_col = 16'(ln_wr_grp * P);
    assign out_mask     = {P{1'b1}};
    assign out_data_q   = ln_wr_data;

    // ─── Stage sequencer ────────────────────────────────────────────────────
    always_ff @(posedge clk) begin
        if (reset) begin
            state      <= IDLE;
            mhsa_start <= 1'b0;
            ffn_start  <= 1'b0;
            done       <= 1'b0;
        end else begin
            mhsa_start <= 1'b0;
            ffn_start  <= 1'b0;
            done       <= 1'b0;

            case (state)
                IDLE:       if (embed_start)  state <= EMBED_STAGE;
                            else if (start) begin state <= MHSA_STAGE; mhsa_start <= 1'b1; end
                EMBED_STAGE: if (ln_finish)       state <= FINISH;
                MHSA_STAGE: if (ln1_clear)        state <= LN1_STAGE;
                LN1_STAGE:  if (ln_finish)  begin state <= FFN_STAGE;  ffn_start  <= 1'b1; end
                FFN_STAGE:  if (ln2_clear)        state <= LN2_STAGE;
                LN2_STAGE:  if (ln_finish)        state <= FINISH;
                FINISH:                     begin state <= IDLE;       done       <= 1'b1; end
                default:                          state <= IDLE;
            endcase
        end
    end

    assign busy = (state != IDLE);

endmodule
