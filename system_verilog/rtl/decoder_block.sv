// ============================================================================
// decoder_block.sv
//
// Complete Synthesizable Transformer Decoder Block with Causal Masking
// and KV-Cache Support for Signed INT8.
//
// Datapath:
//   1. Masked Multi-Head Self-Attention (MHSA):
//      Att(X) = mhsa_core(X, layer_id, kv_cache_en, is_causal=1, cur_pos)
//   2. First Residual Addition:
//      Res1 = X + Att(X) (element-wise addition, INT8 aligned & clamped)
//   3. First LayerNorm (LN1):
//      X_mid = layernorm(Res1, gamma1^(layer_id), beta1^(layer_id))
//   4. Feed-Forward Network (FFN):
//      FFN(X_mid) = ffn_core(X_mid, layer_id, kv_cache_en)
//   5. Second Residual Addition:
//      Res2 = X_mid + FFN(X_mid) (element-wise addition, INT8 aligned & clamped)
//   6. Second LayerNorm (LN2):
//      Y = layernorm(Res2, gamma2^(layer_id), beta2^(layer_id))
// ============================================================================
`timescale 1ns / 1ps

module decoder_block #(
    parameter int SEQ_LEN           = 32,     // Sequence length N
    parameter int D_MODEL           = 64,     // Hidden embedding dimension d
    parameter int NUM_HEADS         = 4,      // Number of attention heads
    parameter int D_K               = D_MODEL / NUM_HEADS, // Key/query dimension
    parameter int D_V               = D_MODEL / NUM_HEADS, // Value dimension
    parameter int D_FF              = 256,    // FFN intermediate dimension
    parameter int P                 = 16,     // Parallel lanes
    parameter int NUM_LAYERS        = 2,      // Number of logical decoder layers sharing ROM
    // MHSA requantization parameters
    parameter logic signed [16:0] PROJ_MULT    = 17'sd1,
    parameter logic        [5:0]  PROJ_SHIFT   = 6'd1,
    parameter int                 SCALE_SHIFT  = 2,
    parameter logic signed [16:0] WO_MULT      = 17'sd1,
    parameter logic        [5:0]  WO_SHIFT     = 6'd3,
    // LayerNorm 1 requantization parameters
    parameter logic signed [16:0] LN1_MULT     = 17'sd1,
    parameter logic        [5:0]  LN1_SHIFT    = 6'd8,
    // FFN requantization parameters
    parameter logic signed [16:0] FC1_MULT     = 17'sd1,
    parameter logic        [5:0]  FC1_SHIFT    = 6'd3,
    parameter logic signed [16:0] FC2_MULT     = 17'sd1,
    parameter logic        [5:0]  FC2_SHIFT    = 6'd3,
    // LayerNorm 2 requantization parameters
    parameter logic signed [16:0] LN2_MULT     = 17'sd1,
    parameter logic        [5:0]  LN2_SHIFT    = 6'd8,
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
    parameter LN2_BETA_FILE         = ""
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      start,
    input  logic                      layer_id      = 1'b0,
    input  logic                      is_last_layer = 1'b0,
    input  logic                      kv_cache_en   = 1'b0,
    input  logic [15:0]               cur_pos       = 16'd0,

    // ── Input: write X (SEQ_LEN × D_MODEL or 1 × D_MODEL, signed int8) ───
    input  logic                      x_we,
    input  logic [15:0]               x_waddr,
    input  logic signed [7:0]         x_wdata,

    // ── Output: final decoder output Y (SEQ_LEN × D_MODEL or 1 × D_MODEL) ───
    output logic                      out_valid,
    output logic [15:0]               out_row,
    output logic [15:0]               out_base_col,
    output logic [P-1:0]              out_mask,
    output logic signed [P-1:0][31:0] out_data,
    output logic signed [P-1:0][7:0]  out_data_q,

    output logic                      busy,
    output logic                      done
);

    localparam int TOTAL_ELEMENTS = SEQ_LEN * D_MODEL;
    localparam int AW             = 16;
    localparam int LP             = (P > 1) ? $clog2(P) : 1;
    localparam int DM_GROUPS      = (D_MODEL + P - 1) / P;

    // ─── FSM States ─────────────────────────────────────────────────────────
    typedef enum logic [2:0] {
        IDLE,
        MHSA_STAGE,
        LN1_STAGE,
        FFN_STAGE,
        LN2_STAGE,
        FINISH
    } state_t;

    state_t state;

    // ─── Buffer 1: Original Input X (for Residual 1 Addition) ───────────────
    logic [AW-1:0]     res1_x_raddr, res1_x_waddr;
    logic              res1_x_we;
    logic [P-1:0][7:0] res1_x_wdata, res1_x_rdata;

    logic signed [P-2:0][7:0] x_gather;
    always_ff @(posedge clk) begin
        if (x_we && (state == IDLE)) begin
            if (x_waddr[LP-1:0] < P - 1) begin
                x_gather[x_waddr[LP-1:0]] <= x_wdata;
            end
        end
    end

    assign res1_x_we    = x_we && (state == IDLE) && (x_waddr[LP-1:0] == P - 1);
    assign res1_x_waddr = AW'(x_waddr >> LP);

    always_comb begin
        for (int l = 0; l < P - 1; l++) res1_x_wdata[l] = x_gather[l];
        res1_x_wdata[P - 1] = x_wdata;
    end

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(SEQ_LEN * DM_GROUPS), .ADDR_WIDTH(AW)
    ) u_res1_x_buf (
        .clk,
        .we      (res1_x_we),
        .row_addr(res1_x_we ? res1_x_waddr : res1_x_raddr),
        .row_in  (res1_x_wdata),
        .row_out (res1_x_rdata)
    );

    // ─── Multi-Head Self-Attention (MHSA) ───────────────────────────────────
    logic                      mhsa_start, mhsa_busy, mhsa_done;
    logic                      mhsa_out_valid;
    logic [15:0]               mhsa_out_row, mhsa_out_base_col;
    logic [P-1:0]              mhsa_out_mask;
    logic signed [P-1:0][31:0] mhsa_out_data;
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
        .is_causal(1'b1),
        .cur_pos(cur_pos),
        .x_we(x_we && (state == IDLE)),
        .x_waddr(x_waddr),
        .x_wdata(x_wdata),
        .out_valid(mhsa_out_valid),
        .out_row(mhsa_out_row),
        .out_base_col(mhsa_out_base_col),
        .out_mask(mhsa_out_mask),
        .out_data(mhsa_out_data),
        .out_data_q(mhsa_out_data_q),
        .busy(mhsa_busy),
        .done(mhsa_done)
    );

    // ─── First Residual Addition (X + Att(X)) ───────────────────────────────
    logic [AW-1:0]     res1_sum_raddr, res1_sum_waddr;
    logic              res1_sum_we;
    logic [P-1:0][7:0] res1_sum_wdata, res1_sum_rdata;

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(SEQ_LEN * DM_GROUPS), .ADDR_WIDTH(AW)
    ) u_res1_sum_ram (
        .clk,
        .we      (res1_sum_we),
        .row_addr(res1_sum_we ? res1_sum_waddr : res1_sum_raddr),
        .row_in  (res1_sum_wdata),
        .row_out (res1_sum_rdata)
    );

    assign res1_x_raddr = (state == MHSA_STAGE) ? AW'(mhsa_out_row * DM_GROUPS + (mhsa_out_base_col >> LP)) : '0;

    logic                      res1_add_pipe_valid;
    logic [15:0]               res1_add_pipe_row, res1_add_pipe_base;
    logic [P-1:0]              res1_add_pipe_mask;
    logic signed [P-1:0][7:0]  res1_add_pipe_mhsa;

    always_ff @(posedge clk) begin
        if (reset) begin
            res1_add_pipe_valid <= 1'b0;
        end else begin
            res1_add_pipe_valid <= mhsa_out_valid;
        end
        res1_add_pipe_row   <= mhsa_out_row;
        res1_add_pipe_base  <= mhsa_out_base_col;
        res1_add_pipe_mask  <= mhsa_out_mask;
        res1_add_pipe_mhsa  <= mhsa_out_data_q;
    end

    always_comb begin
        res1_sum_we    = res1_add_pipe_valid;
        res1_sum_waddr = AW'(res1_add_pipe_row * DM_GROUPS + (res1_add_pipe_base >> LP));
        for (int l = 0; l < P; l++) begin
            logic signed [8:0] s;
            s = $signed(res1_add_pipe_mhsa[l]) + $signed(res1_x_rdata[l]);
            if (s > 9'sd127)
                res1_sum_wdata[l] = 8'sd127;
            else if (s < -9'sd128)
                res1_sum_wdata[l] = -8'sd128;
            else
                res1_sum_wdata[l] = s[7:0];
        end
    end

    // ─── LayerNorm 1 (LN1) ──────────────────────────────────────────────────
    logic                            ln1_start, ln1_busy, ln1_done;
    logic [D_MODEL-1:0]              ln1_in_mask;
    logic signed [D_MODEL-1:0][7:0]  ln1_in_data;
    logic                            ln1_out_valid;
    logic [D_MODEL-1:0]              ln1_out_mask;
    logic signed [D_MODEL-1:0][7:0]  ln1_out_data;
    logic signed [D_MODEL-1:0][31:0] ln1_out_raw;

    layernorm #(
        .D(D_MODEL),
        .P(D_MODEL),
        .NUM_LAYERS(NUM_LAYERS),
        .MULT(LN1_MULT),
        .SHIFT(LN1_SHIFT),
        .GAMMA_FILE(LN1_GAMMA_FILE),
        .BETA_FILE(LN1_BETA_FILE)
    ) u_ln1 (
        .clk, .reset, .start(ln1_start),
        .layer_id(layer_id),
        .in_data(ln1_in_data),
        .in_mask(ln1_in_mask),
        .weights_override(1'b0),
        .gamma_in('0),
        .beta_in('0),
        .out_valid(ln1_out_valid),
        .out_mask(ln1_out_mask),
        .out_data(ln1_out_data),
        .out_raw(ln1_out_raw),
        .busy(ln1_busy),
        .done(ln1_done)
    );

    // ─── Buffer 2: X_mid Buffer (for Residual 2 Addition) ───────────────────
    logic [AW-1:0]     res2_x_raddr, res2_x_waddr;
    logic              res2_x_we;
    logic [P-1:0][7:0] res2_x_wdata, res2_x_rdata;

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(SEQ_LEN * DM_GROUPS), .ADDR_WIDTH(AW)
    ) u_res2_x_buf (
        .clk,
        .we      (res2_x_we),
        .row_addr(res2_x_we ? res2_x_waddr : res2_x_raddr),
        .row_in  (res2_x_wdata),
        .row_out (res2_x_rdata)
    );

    // ─── Feed-Forward Network (FFN) ─────────────────────────────────────────
    logic                      ffn_start, ffn_busy, ffn_done;
    logic                      ffn_in_row_we;
    logic [15:0]               ffn_in_row_addr;
    logic [P-1:0][7:0]         ffn_in_row_data;
    logic                      ffn_out_valid;
    logic [15:0]               ffn_out_row, ffn_out_base_col;
    logic [P-1:0]              ffn_out_mask;
    logic signed [P-1:0][31:0] ffn_out_data;
    logic signed [P-1:0][7:0]  ffn_out_data_q;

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
        .is_last_layer(is_last_layer),
        .kv_cache_en(kv_cache_en),
        .in_row_we(ffn_in_row_we),
        .in_row_addr(ffn_in_row_addr),
        .in_row_data(ffn_in_row_data),
        .out_valid(ffn_out_valid),
        .out_row(ffn_out_row),
        .out_base_col(ffn_out_base_col),
        .out_mask(ffn_out_mask),
        .out_data(ffn_out_data),
        .out_data_q(ffn_out_data_q),
        .busy(ffn_busy),
        .done(ffn_done)
    );

    // ─── Second Residual Addition (X_mid + FFN(X_mid)) ──────────────────────
    logic [AW-1:0]     res2_sum_raddr, res2_sum_waddr;
    logic              res2_sum_we;
    logic [P-1:0][7:0] res2_sum_wdata, res2_sum_rdata;

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(SEQ_LEN * DM_GROUPS), .ADDR_WIDTH(AW)
    ) u_res2_sum_ram (
        .clk,
        .we      (res2_sum_we),
        .row_addr(res2_sum_we ? res2_sum_waddr : res2_sum_raddr),
        .row_in  (res2_sum_wdata),
        .row_out (res2_sum_rdata)
    );

    assign res2_x_raddr = (state == FFN_STAGE) ? AW'(ffn_out_row * DM_GROUPS + (ffn_out_base_col >> LP)) : '0;

    logic                      res2_add_pipe_valid;
    logic [15:0]               res2_add_pipe_row, res2_add_pipe_base;
    logic [P-1:0]              res2_add_pipe_mask;
    logic signed [P-1:0][7:0]  res2_add_pipe_ffn;

    always_ff @(posedge clk) begin
        if (reset) begin
            res2_add_pipe_valid <= 1'b0;
        end else begin
            res2_add_pipe_valid <= ffn_out_valid;
        end
        res2_add_pipe_row   <= ffn_out_row;
        res2_add_pipe_base  <= ffn_out_base_col;
        res2_add_pipe_mask  <= ffn_out_mask;
        res2_add_pipe_ffn   <= ffn_out_data_q;
    end

    always_comb begin
        res2_sum_we    = res2_add_pipe_valid;
        res2_sum_waddr = AW'(res2_add_pipe_row * DM_GROUPS + (res2_add_pipe_base >> LP));
        for (int l = 0; l < P; l++) begin
            logic signed [8:0] s;
            s = $signed(res2_add_pipe_ffn[l]) + $signed(res2_x_rdata[l]);
            if (s > 9'sd127)
                res2_sum_wdata[l] = 8'sd127;
            else if (s < -9'sd128)
                res2_sum_wdata[l] = -8'sd128;
            else
                res2_sum_wdata[l] = s[7:0];
        end
    end

    // ─── LayerNorm 2 (LN2) ──────────────────────────────────────────────────
    logic                            ln2_start, ln2_busy, ln2_done;
    logic [D_MODEL-1:0]              ln2_in_mask;
    logic signed [D_MODEL-1:0][7:0]  ln2_in_data;
    logic                            ln2_out_valid;
    logic [D_MODEL-1:0]              ln2_out_mask;
    logic signed [D_MODEL-1:0][7:0]  ln2_out_data;
    logic signed [D_MODEL-1:0][31:0] ln2_out_raw;

    layernorm #(
        .D(D_MODEL),
        .P(D_MODEL),
        .NUM_LAYERS(NUM_LAYERS),
        .MULT(LN2_MULT),
        .SHIFT(LN2_SHIFT),
        .GAMMA_FILE(LN2_GAMMA_FILE),
        .BETA_FILE(LN2_BETA_FILE)
    ) u_ln2 (
        .clk, .reset, .start(ln2_start),
        .layer_id(layer_id),
        .in_data(ln2_in_data),
        .in_mask(ln2_in_mask),
        .weights_override(1'b0),
        .gamma_in('0),
        .beta_in('0),
        .out_valid(ln2_out_valid),
        .out_mask(ln2_out_mask),
        .out_data(ln2_out_data),
        .out_raw(ln2_out_raw),
        .busy(ln2_busy),
        .done(ln2_done)
    );

    // ─── Sequencer Control FSM ──────────────────────────────────────────────
    logic [15:0] ln1_row_cnt;
    logic [2:0]  ln1_substate;
    logic [15:0] ln1_grp_cnt;
    logic [15:0] ln1_wr_cnt;
    logic        ln1_wr_en;
    logic signed [D_MODEL-1:0][7:0] ln1_row_buf;
    logic signed [D_MODEL-1:0][7:0] ln1_out_buf;

    logic [15:0] ln2_row_cnt;
    logic [2:0]  ln2_substate;
    logic [15:0] ln2_grp_cnt;
    logic [15:0] ln2_out_cnt;
    logic        ln2_out_en;
    logic signed [D_MODEL-1:0][7:0] ln2_row_buf;
    logic signed [D_MODEL-1:0][7:0] ln2_out_buf;

    assign res2_x_we       = ln1_wr_en;
    assign res2_x_waddr    = AW'(ln1_row_cnt * DM_GROUPS + ln1_wr_cnt);

    assign ffn_in_row_we   = ln1_wr_en;
    assign ffn_in_row_addr = AW'(ln1_row_cnt * DM_GROUPS + ln1_wr_cnt);

    always_comb begin
        for (int l = 0; l < P; l++) begin
            res2_x_wdata[l]    = ln1_out_buf[ln1_wr_cnt * P + l];
            ffn_in_row_data[l] = ln1_out_buf[ln1_wr_cnt * P + l];
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state        <= IDLE;
            mhsa_start   <= 1'b0;
            ffn_start    <= 1'b0;
            ln1_start    <= 1'b0;
            ln2_start    <= 1'b0;
            ln1_row_cnt  <= '0;
            ln1_substate <= '0;
            ln1_grp_cnt  <= '0;
            ln1_wr_cnt   <= '0;
            ln1_wr_en    <= 1'b0;
            ln1_row_buf  <= '0;
            ln1_out_buf  <= '0;
            ln2_row_cnt  <= '0;
            ln2_substate <= '0;
            ln2_grp_cnt  <= '0;
            ln2_out_cnt  <= '0;
            ln2_out_en   <= 1'b0;
            ln2_row_buf  <= '0;
            ln2_out_buf  <= '0;
            res1_sum_raddr <= '0;
            res2_sum_raddr <= '0;
            done         <= 1'b0;
        end else begin
            mhsa_start <= 1'b0;
            ffn_start  <= 1'b0;
            ln1_start  <= 1'b0;
            ln2_start  <= 1'b0;
            done       <= 1'b0;

            case (state)
                IDLE: begin
                    if (start) begin
                        state      <= MHSA_STAGE;
                        mhsa_start <= 1'b1;
                    end
                end

                MHSA_STAGE: begin
                    if (mhsa_done && !mhsa_busy && !res1_add_pipe_valid) begin
                        state        <= LN1_STAGE;
                        ln1_row_cnt  <= '0;
                        ln1_grp_cnt  <= '0;
                        ln1_wr_en    <= 1'b0;
                        ln1_substate <= 3'd0;
                    end
                end

                LN1_STAGE: begin
                    case (ln1_substate)
                        3'd0: begin
                            res1_sum_raddr <= AW'(ln1_row_cnt * DM_GROUPS + ln1_grp_cnt);
                            ln1_substate   <= 3'd1;
                        end
                        3'd1: begin
                            ln1_substate   <= 3'd2;
                        end
                        3'd2: begin
                            for (int l = 0; l < P; l++) begin
                                ln1_row_buf[ln1_grp_cnt * P + l] <= res1_sum_rdata[l];
                            end
                            if (ln1_grp_cnt + 1 < DM_GROUPS) begin
                                ln1_grp_cnt  <= ln1_grp_cnt + 1;
                                ln1_substate <= 3'd0;
                            end else begin
                                ln1_substate <= 3'd3;
                            end
                        end
                        3'd3: begin
                            ln1_in_data  <= ln1_row_buf;
                            ln1_in_mask  <= {D_MODEL{1'b1}};
                            ln1_start    <= 1'b1;
                            ln1_substate <= 3'd4;
                        end
                        3'd4: begin
                            if (ln1_out_valid) begin
                                ln1_out_buf  <= ln1_out_data;
                                ln1_wr_cnt   <= '0;
                                ln1_wr_en    <= 1'b1;
                                ln1_substate <= 3'd5;
                            end
                        end
                        3'd5: begin
                            if (ln1_wr_cnt + 1 < DM_GROUPS) begin
                                ln1_wr_cnt <= ln1_wr_cnt + 1;
                            end else begin
                                ln1_wr_en <= 1'b0;
                                if (ln1_row_cnt + 1 < ((is_last_layer || kv_cache_en) ? 16'd1 : 16'(SEQ_LEN))) begin
                                    ln1_row_cnt  <= ln1_row_cnt + 1;
                                    ln1_grp_cnt  <= '0;
                                    ln1_substate <= 3'd0;
                                end else begin
                                    state     <= FFN_STAGE;
                                    ffn_start <= 1'b1;
                                end
                            end
                        end
                        default: begin
                            ln1_substate <= 3'd0;
                            ln1_grp_cnt  <= '0;
                            ln1_wr_cnt   <= '0;
                            ln1_wr_en    <= 1'b0;
                        end
                    endcase
                end

                FFN_STAGE: begin
                    if (ffn_done && !ffn_busy && !res2_add_pipe_valid) begin
                        state        <= LN2_STAGE;
                        ln2_row_cnt  <= '0;
                        ln2_grp_cnt  <= '0;
                        ln2_out_en   <= 1'b0;
                        ln2_substate <= 3'd0;
                    end
                end

                LN2_STAGE: begin
                    case (ln2_substate)
                        3'd0: begin
                            res2_sum_raddr <= AW'(ln2_row_cnt * DM_GROUPS + ln2_grp_cnt);
                            ln2_substate   <= 3'd1;
                        end
                        3'd1: begin
                            ln2_substate   <= 3'd2;
                        end
                        3'd2: begin
                            for (int l = 0; l < P; l++) begin
                                ln2_row_buf[ln2_grp_cnt * P + l] <= res2_sum_rdata[l];
                            end
                            if (ln2_grp_cnt + 1 < DM_GROUPS) begin
                                ln2_grp_cnt  <= ln2_grp_cnt + 1;
                                ln2_substate <= 3'd0;
                            end else begin
                                ln2_substate <= 3'd3;
                            end
                        end
                        3'd3: begin
                            ln2_in_data  <= ln2_row_buf;
                            ln2_in_mask  <= {D_MODEL{1'b1}};
                            ln2_start    <= 1'b1;
                            ln2_substate <= 3'd4;
                        end
                        3'd4: begin
                            if (ln2_out_valid) begin
                                ln2_out_buf  <= ln2_out_data;
                                ln2_out_cnt  <= '0;
                                ln2_out_en   <= 1'b1;
                                ln2_substate <= 3'd5;
                            end
                        end
                        5: begin
                            if (ln2_out_cnt + 1 < DM_GROUPS) begin
                                ln2_out_cnt <= ln2_out_cnt + 1;
                            end else begin
                                ln2_out_en <= 1'b0;
                                if (ln2_row_cnt + 1 < ((is_last_layer || kv_cache_en) ? 16'd1 : 16'(SEQ_LEN))) begin
                                    ln2_row_cnt  <= ln2_row_cnt + 1;
                                    ln2_grp_cnt  <= '0;
                                    ln2_substate <= 3'd0;
                                end else begin
                                    state <= FINISH;
                                end
                            end
                        end
                        default: begin
                            ln2_substate <= 3'd0;
                            ln2_grp_cnt  <= '0;
                            ln2_out_cnt  <= '0;
                            ln2_out_en   <= 1'b0;
                        end
                    endcase
                end

                FINISH: begin
                    done  <= 1'b1;
                    state <= IDLE;
                end

                default: begin
                    state        <= IDLE;
                    ln1_substate <= 3'd0;
                    ln1_wr_en    <= 1'b0;
                    ln2_substate <= 3'd0;
                    ln2_out_en   <= 1'b0;
                end
            endcase
        end
    end

    // ─── Top-Level Output Assignment ────────────────────────────────────────
    assign out_valid    = ln2_out_en;
    assign out_row      = ln2_row_cnt;
    assign out_base_col = ln2_out_cnt * P;
    assign out_mask     = {P{1'b1}};
    assign out_data     = '0;

    always_comb begin
        for (int l = 0; l < P; l++) begin
            out_data_q[l] = ln2_out_buf[ln2_out_cnt * P + l];
        end
    end

    assign busy = (state != IDLE);

endmodule
