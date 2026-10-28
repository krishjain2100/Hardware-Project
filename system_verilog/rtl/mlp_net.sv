// ==============================================================================
// mlp_net.sv
//
// 3-Layer Multilayer Perceptron for FashionMNIST Classification
// Architecture: 784 (Input) -> 256 (FC1+ReLU) -> 128 (FC2+ReLU) -> 10 (Logits)
// Hardware: 3 cascaded mlp_core instances with P=16 parallel SIMD lanes
// ==============================================================================
`timescale 1ns / 1ps
`include "mlp_params.svh"

module mlp_net #(
    parameter int P = 16,
    parameter int IN_DIM = `MLP_D0,     // 784
    parameter int HIDDEN1 = `MLP_D1,    // 256
    parameter int HIDDEN2 = `MLP_D2,    // 128
    parameter int OUT_DIM = `MLP_D3,    // 10
    parameter int IN_GROUPS = (IN_DIM + P - 1) / P,
    parameter int OUT_GROUPS = (OUT_DIM + P - 1) / P,
    parameter int IN_GAW = (IN_GROUPS > 1) ? $clog2(IN_GROUPS) : 1,
    parameter int OUT_GAW = (OUT_GROUPS > 1) ? $clog2(OUT_GROUPS) : 1,
    parameter L0_W_FILE = "system_verilog/mem/mlp/l0_weights.hex",
    parameter L0_B_FILE = "system_verilog/mem/mlp/l0_bias.hex",
    parameter L1_W_FILE = "system_verilog/mem/mlp/l1_weights.hex",
    parameter L1_B_FILE = "system_verilog/mem/mlp/l1_bias.hex",
    parameter L2_W_FILE = "system_verilog/mem/mlp/l2_weights.hex",
    parameter L2_B_FILE = "system_verilog/mem/mlp/l2_bias.hex"
)(
    input  logic                          clk,
    input  logic                          reset,
    input  logic                          start,
    // Input image stream (packed 16 bytes per row)
    input  logic                          in_group_we,
    input  logic [IN_GAW-1:0]             in_group_addr,
    input  logic [P-1:0]                  in_group_mask,
    input  logic signed [P-1:0][7:0]      in_group_data,
    // Status & Result
    output logic                          busy,
    output logic                          done,
    input  logic [OUT_GAW-1:0]            out_group_addr,
    output logic signed [P-1:0][31:0]     out_group_data,
    output logic [P-1:0]                  out_group_mask,
    output logic [3:0]                    pred_class
);

    typedef enum logic [2:0] {
        ST_IDLE,
        ST_L0_START,
        ST_L0_RUN,
        ST_L1_START,
        ST_L1_RUN,
        ST_L2_START,
        ST_L2_RUN,
        ST_DONE
    } state_t;
    state_t state, next_state;

    // Layer 0 signals
    logic l0_start, l0_busy, l0_done, l0_out_we;
    localparam int L0_OGAW = (((HIDDEN1 + P - 1) / P) > 1) ? $clog2((HIDDEN1 + P - 1) / P) : 1;
    logic [L0_OGAW-1:0] l0_out_addr;
    logic [P-1:0] l0_out_mask;
    logic signed [P-1:0][31:0] l0_out_raw;
    logic signed [P-1:0][7:0]  l0_out_data;

    // Layer 1 signals
    logic l1_start, l1_busy, l1_done, l1_out_we;
    localparam int L1_OGAW = (((HIDDEN2 + P - 1) / P) > 1) ? $clog2((HIDDEN2 + P - 1) / P) : 1;
    logic [L1_OGAW-1:0] l1_out_addr;
    logic [P-1:0] l1_out_mask;
    logic signed [P-1:0][31:0] l1_out_raw;
    logic signed [P-1:0][7:0]  l1_out_data;

    // Layer 2 signals
    logic l2_start, l2_busy, l2_done, l2_out_we;
    logic [OUT_GAW-1:0] l2_out_addr;
    logic [P-1:0] l2_out_mask;
    logic signed [P-1:0][31:0] l2_out_raw;
    logic signed [P-1:0][7:0]  l2_out_data;

    // The logits are deliberately kept as one packed register vector.  An
    // unpacked array of packed lanes is interpreted as an unsupported 3-D RAM
    // by Vivado (Synth 8-5856/8-10225), even though this storage is tiny.
    localparam int LOGIT_ROW_W = P * 32;
    logic signed [OUT_GROUPS*LOGIT_ROW_W-1:0] logits_flat;
    logic        [OUT_GROUPS*P-1:0]           logits_mask_flat;

    // Instantiate Layer 0 (784 -> 256, ReLU, M0, S0)
    mlp_core #(
        .IN_DIM(IN_DIM), .OUT_DIM(HIDDEN1), .P(P),
        .RELU(1'b1), .MULT(17'sd24809), .SHIFT(6'd25),
        .W_FILE(L0_W_FILE), .B_FILE(L0_B_FILE)
    ) u_layer0 (
        .clk(clk), .reset(reset),
        .start(l0_start),
        .in_group_we(in_group_we),
        .in_group_addr(in_group_addr),
        .in_group_mask(in_group_mask),
        .in_group_data(in_group_data),
        .busy(l0_busy), .done(l0_done),
        .out_group_we(l0_out_we),
        .out_group_addr(l0_out_addr),
        .out_group_mask(l0_out_mask),
        .out_group_raw(l0_out_raw),
        .out_group_data(l0_out_data)
    );

    // Instantiate Layer 1 (256 -> 128, ReLU, M1, S1)
    mlp_core #(
        .IN_DIM(HIDDEN1), .OUT_DIM(HIDDEN2), .P(P),
        .RELU(1'b1), .MULT(17'sd26006), .SHIFT(6'd24),
        .W_FILE(L1_W_FILE), .B_FILE(L1_B_FILE)
    ) u_layer1 (
        .clk(clk), .reset(reset),
        .start(l1_start),
        .in_group_we(l0_out_we),
        .in_group_addr(l0_out_addr),
        .in_group_mask(l0_out_mask),
        .in_group_data(l0_out_data),
        .busy(l1_busy), .done(l1_done),
        .out_group_we(l1_out_we),
        .out_group_addr(l1_out_addr),
        .out_group_mask(l1_out_mask),
        .out_group_raw(l1_out_raw),
        .out_group_data(l1_out_data)
    );

    // Instantiate Layer 2 (128 -> 10, Linear logits)
    mlp_core #(
        .IN_DIM(HIDDEN2), .OUT_DIM(OUT_DIM), .P(P),
        .RELU(1'b0), .MULT(17'sd1), .SHIFT(6'd0),
        .W_FILE(L2_W_FILE), .B_FILE(L2_B_FILE)
    ) u_layer2 (
        .clk(clk), .reset(reset),
        .start(l2_start),
        .in_group_we(l1_out_we),
        .in_group_addr(l1_out_addr),
        .in_group_mask(l1_out_mask),
        .in_group_data(l1_out_data),
        .busy(l2_busy), .done(l2_done),
        .out_group_we(l2_out_we),
        .out_group_addr(l2_out_addr),
        .out_group_mask(l2_out_mask),
        .out_group_raw(l2_out_raw),
        .out_group_data(l2_out_data)
    );

    // Control FSM
    always_comb begin
        next_state = state;
        l0_start = 1'b0;
        l1_start = 1'b0;
        l2_start = 1'b0;
        case (state)
            ST_IDLE:     if (start) next_state = ST_L0_START;
            ST_L0_START: begin l0_start = 1'b1; next_state = ST_L0_RUN; end
            ST_L0_RUN:   if (l0_done) next_state = ST_L1_START;
            ST_L1_START: begin l1_start = 1'b1; next_state = ST_L1_RUN; end
            ST_L1_RUN:   if (l1_done) next_state = ST_L2_START;
            ST_L2_START: begin l2_start = 1'b1; next_state = ST_L2_RUN; end
            ST_L2_RUN:   if (l2_done) next_state = ST_DONE;
            ST_DONE:     if (!start) next_state = ST_IDLE;
            default:     next_state = ST_IDLE;
        endcase
    end

    always_ff @(posedge clk) begin
        if (reset) state <= ST_IDLE;
        else state <= next_state;
    end

    // Argmax and output capture
    logic signed [31:0] best_logit;
    always_ff @(posedge clk) begin
        if (reset) begin
            logits_flat      <= '0;
            logits_mask_flat <= '0;
            best_logit <= '0;
            pred_class <= 4'd0;
        end else if (l2_out_we) begin
            logic signed [31:0] next_best;
            logic [3:0] next_class;
            logits_flat[l2_out_addr*LOGIT_ROW_W +: LOGIT_ROW_W] <= l2_out_raw;
            logits_mask_flat[l2_out_addr*P +: P] <= l2_out_mask;
            // Streaming argmax for 10 classes. The running best is carried
            // through the lanes of this group (blocking), so it never compares
            // against logits left over from the previous image.
            next_best = best_logit;
            next_class = pred_class;
            for (int lane = 0; lane < P; lane++) begin
                if (l2_out_mask[lane] && (l2_out_addr * P + lane < OUT_DIM) &&
                    ((l2_out_addr == 0 && lane == 0) || $signed(l2_out_raw[lane]) > next_best)) begin
                    next_best = l2_out_raw[lane];
                    next_class = 4'(l2_out_addr * P + lane);
                end
            end
            best_logit <= next_best;
            pred_class <= next_class;
        end
    end

    assign busy = (state != ST_IDLE) && (state != ST_DONE);
    assign done = (state == ST_DONE);
    assign out_group_data =
        logits_flat[out_group_addr*LOGIT_ROW_W +: LOGIT_ROW_W];
    assign out_group_mask = logits_mask_flat[out_group_addr*P +: P];

endmodule
