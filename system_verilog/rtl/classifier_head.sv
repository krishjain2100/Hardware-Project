// ============================================================================
// classifier_head.sv
//
// Binary Sentiment Classification Head for INT8 Transformer Encoder.
//
// Computes logits for the normalized [CLS] token vector (Row 0, shape 1 × D):
//   Logit_neg = sum_{i=0}^{D-1} (X_CLS[i] * W_cls[i, 0]) + B_neg
//   Logit_pos = sum_{i=0}^{D-1} (X_CLS[i] * W_cls[i, 1]) + B_pos
//
// Hardware Specifications:
//   - Input: X_CLS (shape 1 × D, signed INT8 [-128, 127])
//   - Weights: W_cls (shape D × 2, signed INT8 [-128, 127])
//   - Biases:  B_cls (shape 1 × 2, signed INT32)
//   - Final Layer Shortcut: No post_proc required! Logits remain raw INT32.
//   - Prediction Comparator:
//       assign prediction = (logit_pos > logit_neg) ? 1'b1 : 1'b0;
//       (1 = Positive, 0 = Negative)
//
// Synthesizable, pure SystemVerilog without proprietary external IP cores.
// ============================================================================
`timescale 1ns / 1ps

module classifier_head #(
    parameter int D_MODEL     = 64,     // Dimension of [CLS] token vector
    parameter int P           = 64,     // Parallel lanes (must equal D_MODEL)
    parameter W_FILE          = "w_cls.mem", // Weights file (2*D INT8 hex values)
    parameter B_FILE          = "b_cls.mem"  // Biases file (2 INT32 hex values: B_neg, B_pos)
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      start,

    // ── Input: [CLS] token vector ───────────────────────────────────────────
    input  logic                      in_valid,
    input  logic signed [D_MODEL-1:0][7:0] in_data,
    input  logic signed [D_MODEL-1:0][7:0] cls_vec,

    // Optional standalone byte-write interface for loading X_CLS
    input  logic                      x_we,
    input  logic [15:0]               x_waddr,
    input  logic signed [7:0]         x_wdata,

    // ── Output: Logits & Prediction ─────────────────────────────────────────
    output logic signed [31:0]        logit_neg,
    output logic signed [31:0]        logit_pos,
    output logic                      prediction, // 1 = Positive, 0 = Negative
    output logic                      out_valid,
    output logic                      busy,
    output logic                      done,
    output logic                      cls_done
);

    // ─── Weights and Biases Storage ─────────────────────────────────────────
    logic signed [7:0]  w_mem [0:2*D_MODEL-1];
    logic signed [31:0] b_mem [0:1];

    logic signed [D_MODEL-1:0][7:0] w_neg;
    logic signed [D_MODEL-1:0][7:0] w_pos;
    logic signed [31:0]             b_neg;
    logic signed [31:0]             b_pos;

    initial begin
        for (int i = 0; i < 2 * D_MODEL; i++) w_mem[i] = 8'sd0;
        b_mem[0] = 32'sd0;
        b_mem[1] = 32'sd0;

        if (W_FILE != "") $readmemh(W_FILE, w_mem);
        if (B_FILE != "") $readmemh(B_FILE, b_mem);
    end

    for (genvar i = 0; i < D_MODEL; i++) begin : g_w
        assign w_neg[i] = w_mem[i];
        assign w_pos[i] = w_mem[D_MODEL + i];
    end
    assign b_neg = b_mem[0];
    assign b_pos = b_mem[1];

    // ─── Input X_CLS Storage ────────────────────────────────────────────────
    logic signed [D_MODEL-1:0][7:0] x_cls_reg;

    always_ff @(posedge clk) begin
        if (x_we && (x_waddr < D_MODEL)) begin
            x_cls_reg[x_waddr] <= x_wdata;
        end else if (in_valid) begin
            x_cls_reg <= in_data;
        end else if (start && (^cls_vec !== 1'bx)) begin
            x_cls_reg <= cls_vec;
        end
    end

    assign cls_done = done;

    // ─── FSM & Pipelined Multiply-Accumulate ─────────────────────────────────
    typedef enum logic [2:0] {
        IDLE,
        MULT_STAGE,
        ACCUM_STAGE,
        ACCUM2_STAGE,
        DONE_STAGE
    } state_t;

    state_t state;

    logic signed [D_MODEL-1:0][15:0] prod_neg;
    logic signed [D_MODEL-1:0][15:0] prod_pos;

    logic signed [31:0] acc_neg;
    logic signed [31:0] acc_pos;

    // The D_MODEL-term dot products are summed as trees over two cycles
    // (groups of GRP, then the group sums plus bias) instead of one
    // D_MODEL-long carry chain; integer addition is associative.
    localparam int GRP    = 8;
    localparam int NGRP   = (D_MODEL + GRP - 1) / GRP;
    localparam int PART_W = 16 + $clog2(GRP) + 1;

    logic signed [PART_W-1:0] part_neg [NGRP];
    logic signed [PART_W-1:0] part_pos [NGRP];

    logic signed [NGRP-1:0][PART_W-1:0] grp_neg, grp_pos;
    logic signed [31:0]                 tot_neg, tot_pos;

    always_comb begin
        for (int g = 0; g < NGRP; g++) begin
            logic signed [PART_W-1:0] tn [GRP];
            logic signed [PART_W-1:0] tp [GRP];
            for (int i = 0; i < GRP; i++) begin
                tn[i] = (g * GRP + i < D_MODEL) ? PART_W'($signed(prod_neg[g * GRP + i])) : '0;
                tp[i] = (g * GRP + i < D_MODEL) ? PART_W'($signed(prod_pos[g * GRP + i])) : '0;
            end
            for (int st = 1; st < GRP; st = st * 2)
                for (int i = 0; i + st < GRP; i = i + 2 * st) begin
                    tn[i] = tn[i] + tn[i + st];
                    tp[i] = tp[i] + tp[i + st];
                end
            grp_neg[g] = tn[0];
            grp_pos[g] = tp[0];
        end
    end

    always_comb begin
        logic signed [31:0] tn [NGRP];
        logic signed [31:0] tp [NGRP];
        for (int g = 0; g < NGRP; g++) begin
            tn[g] = 32'(part_neg[g]);
            tp[g] = 32'(part_pos[g]);
        end
        for (int st = 1; st < NGRP; st = st * 2)
            for (int g = 0; g + st < NGRP; g = g + 2 * st) begin
                tn[g] = tn[g] + tn[g + st];
                tp[g] = tp[g] + tp[g + st];
            end
        tot_neg = tn[0] + b_neg;
        tot_pos = tp[0] + b_pos;
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state       <= IDLE;
            busy        <= 1'b0;
            done        <= 1'b0;
            out_valid   <= 1'b0;
            logit_neg   <= 32'sd0;
            logit_pos   <= 32'sd0;
            prediction  <= 1'b0;
            prod_neg    <= '0;
            prod_pos    <= '0;
            acc_neg     <= 32'sd0;
            acc_pos     <= 32'sd0;
        end else begin
            out_valid <= 1'b0;
            done      <= 1'b0;

            case (state)
                IDLE: begin
                    if (start || in_valid) begin
                        busy  <= 1'b1;
                        state <= MULT_STAGE;
                    end else begin
                        busy  <= 1'b0;
                    end
                end

                MULT_STAGE: begin
                    // Parallel multiply: INT8 x INT8 -> INT16
                    for (int i = 0; i < D_MODEL; i++) begin
                        prod_neg[i] <= $signed(x_cls_reg[i]) * $signed(w_neg[i]);
                        prod_pos[i] <= $signed(x_cls_reg[i]) * $signed(w_pos[i]);
                    end
                    state <= ACCUM_STAGE;
                end

                ACCUM_STAGE: begin
                    // Sum products within each group of GRP lanes
                    for (int g = 0; g < NGRP; g++) begin
                        part_neg[g] <= grp_neg[g];
                        part_pos[g] <= grp_pos[g];
                    end
                    state <= ACCUM2_STAGE;
                end

                ACCUM2_STAGE: begin
                    // Sum the group partials and add the INT32 bias
                    acc_neg <= tot_neg;
                    acc_pos <= tot_pos;
                    state   <= DONE_STAGE;
                end

                DONE_STAGE: begin
                    logit_neg  <= acc_neg;
                    logit_pos  <= acc_pos;
                    // Binary prediction comparator: 1 = Positive, 0 = Negative
                    prediction <= (acc_pos > acc_neg) ? 1'b1 : 1'b0;
                    out_valid  <= 1'b1;
                    done       <= 1'b1;
                    busy       <= 1'b0;
                    state      <= IDLE;
                end
            endcase
        end
    end

endmodule
