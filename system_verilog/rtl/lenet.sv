`include "lenet_params.svh"

// LeNet top. Each conv reads its input once through line buffers and a
// sliding window. Conv1 and Conv2 results stream through requantize -> ReLU
// -> 2x2 max pool (pool_stream) straight into the buffer the next conv
// reads, so there is no separate pooling pass and no full conv map.
//
//   input RAM -> Conv1 -> pool -> p1Buffer -> Conv2 -> pool -> p2Buffer
//             -> Conv3 -> FC1 -> FC2 -> logits
//
// Every layer uses its own lane count, lanes = ceil(C / ceil(C/P)): the
// fewest lanes that keep the group count, and so the cycle count, of a P-lane
// layer. For example Conv1 (6 channels) runs 6 lanes at P=8 and P=16, and
// FC2 (10 classes) 10 lanes at P=16, instead of carrying dead lanes.
module lenet #(
    parameter int DATA_WIDTH=8,
    parameter int P=16,
    // conv reduction terms per cycle
    parameter int K_PAR=5,
    // kept for the benchmark scripts; only the line-buffer front end is built
    parameter bit LINE_BUF=1'b1,
    parameter int IN_GROUP_AW=(((`CNN_IN_DEPTH+P-1)/P)>1)?$clog2((`CNN_IN_DEPTH+P-1)/P):1,
    parameter int OUT_GROUP_AW=(((`CNN_CLASSES+P-1)/P)>1)?$clog2((`CNN_CLASSES+P-1)/P):1,
    parameter int MATMUL_IMPL=2,
    parameter bit ZERO_SKIP=1'b0,
    parameter C1_W_FILE="",
    parameter C1_B_FILE="",
    parameter C2_W_FILE="",
    parameter C2_B_FILE="",
    parameter C3_W_FILE="",
    parameter C3_B_FILE="",
    parameter FC1_W_FILE="",
    parameter FC1_B_FILE="",
    parameter FC2_W_FILE="",
    parameter FC2_B_FILE=""
) (
    input logic clk, reset,
    input logic in_group_we,
    input logic [IN_GROUP_AW-1:0] in_group_addr,
    input logic [P-1:0] in_group_mask,
    input logic signed [P-1:0][DATA_WIDTH-1:0] in_group_data,
    input logic start,
    output logic busy, done,
    input logic [OUT_GROUP_AW-1:0] out_group_addr,
    output logic signed [P-1:0][31:0] out_group_data,
    output logic [P-1:0] out_group_mask,
    output logic [OUT_GROUP_AW-1:0] pred_group_addr,
    output logic [P-1:0] pred_group_lane
);
    localparam int IN_DEPTH=`CNN_IN_DEPTH;
    localparam int IN_GROUPS=(IN_DEPTH+P-1)/P;
    localparam bit P_IS_POW2 = (P & (P-1)) == 0;
    localparam int P_SHIFT = $clog2(P);
    localparam int CLASSES=`CNN_CLASSES;

    // groups and lanes of every layer
    localparam int G1=(`CNN_C1_OUT_C+P-1)/P,  PC1=(`CNN_C1_OUT_C+G1-1)/G1;
    localparam int G2=(`CNN_C2_OUT_C+P-1)/P,  PC2=(`CNN_C2_OUT_C+G2-1)/G2;
    localparam int G3=(`CNN_C3_OUT_C+P-1)/P,  PC3=(`CNN_C3_OUT_C+G3-1)/G3;
    localparam int GF1=(`CNN_FC1_OUT+P-1)/P,  PF1=(`CNN_FC1_OUT+GF1-1)/GF1;
    localparam int GF2=(`CNN_FC2_OUT+P-1)/P,  PF2=(`CNN_FC2_OUT+GF2-1)/GF2;

    // pooled maps: one row per (position, channel group), no unused lanes
    // when the lane count divides the channel count
    localparam int P1_ROWS=`CNN_P1_OUT_H*`CNN_P1_OUT_W*G1;
    localparam int P2_ROWS=`CNN_P2_OUT_H*`CNN_P2_OUT_W*G2;
    localparam int P1_AW=(P1_ROWS>1)?$clog2(P1_ROWS):1;
    localparam int P2_AW=(P2_ROWS>1)?$clog2(P2_ROWS):1;
    localparam int C1_OUT_AW=($clog2(`CNN_C1_OUT_H*`CNN_C1_OUT_W*G1)>0)?$clog2(`CNN_C1_OUT_H*`CNN_C1_OUT_W*G1):1;
    localparam int C2_OUT_AW=($clog2(`CNN_C2_OUT_H*`CNN_C2_OUT_W*G2)>0)?$clog2(`CNN_C2_OUT_H*`CNN_C2_OUT_W*G2):1;
    localparam int C3_OUT_AW=(G3>1)?$clog2(G3):1;
    localparam int FC1_OUT_GAW=(GF1>1)?$clog2(GF1):1;
    localparam int FC2_OUT_GAW=(GF2>1)?$clog2(GF2):1;
    // line-buffer row addresses (conv_line_buffer IN_ROWS)
    localparam int C1_IN_ROWS=(P % `CNN_IN_C == 0) ? IN_GROUPS : IN_DEPTH*((`CNN_IN_C+P-1)/P);
    localparam int C1_RAW=(C1_IN_ROWS>1)?$clog2(C1_IN_ROWS):1;

    initial if (!LINE_BUF) $fatal(1, "lenet: only LINE_BUF = 1 is supported");

    // ---------------- buffers ----------------
    logic signed [P-1:0][DATA_WIDTH-1:0] input_row;
    logic [IN_GROUP_AW-1:0] input_read_addr;
    logic [C1_RAW-1:0] c1_row_addr;
    packed_row_ram #(.ELEMENT_WIDTH(DATA_WIDTH),.P(P),.NUM_ROWS(IN_GROUPS),.ADDR_WIDTH(IN_GROUP_AW))
    input_ram(.clk(clk),.we(in_group_we&&!busy),.row_addr(input_read_addr),.row_in(in_group_data),.row_out(input_row));

    // Pool1 writes p1Buffer while Conv1 runs; Conv2 then reads it.
    logic p1_we;
    logic [P1_AW-1:0] p1_addr, pool1_addr, c2_row_addr;
    logic signed [PC1-1:0][DATA_WIDTH-1:0] p1_in, p1_out;
    packed_row_ram #(.ELEMENT_WIDTH(DATA_WIDTH),.P(PC1),.NUM_ROWS(P1_ROWS),.ADDR_WIDTH(P1_AW))
    p1Buffer(.clk(clk),.we(p1_we),.row_addr(p1_addr),.row_in(p1_in),.row_out(p1_out));

    // Pool2 writes p2Buffer while Conv2 runs; Conv3 then reads it.
    logic p2_we;
    logic [P2_AW-1:0] p2_addr, pool2_addr, c3_row_addr;
    logic signed [PC2-1:0][DATA_WIDTH-1:0] p2_in, p2_out;
    packed_row_ram #(.ELEMENT_WIDTH(DATA_WIDTH),.P(PC2),.NUM_ROWS(P2_ROWS),.ADDR_WIDTH(P2_AW))
    p2Buffer(.clk(clk),.we(p2_we),.row_addr(p2_addr),.row_in(p2_in),.row_out(p2_out));

    //conv1
    logic c1_start,c1_done,c1_busy,c1_we;
    logic [C1_OUT_AW-1:0] c1_out_addr;
    logic signed [PC1-1:0][31:0] c1_odata;
    logic [PC1-1:0] c1_mask;
    //pp
    logic pp_valid, pp_busy;
    logic [C1_OUT_AW-1:0] pp_addr;
    logic [PC1-1:0] pp_mask;
    logic signed [PC1-1:0][31:0] pp_raw;
    logic signed [PC1-1:0][7:0] pp_q;
    //c1 relu
    logic signed [PC1-1:0][7:0] c1_relu_data;
    //pool1
    logic pool1_we, pool1_busy;
    //conv2
    logic c2_start,c2_done,c2_busy,c2_we;
    logic [C2_OUT_AW-1:0] c2_out_addr;
    logic signed [PC2-1:0][31:0] c2_odata;
    logic [PC2-1:0] c2_mask;
    //pp2
    logic c2_pp_valid, c2_pp_busy;
    logic [C2_OUT_AW-1:0] c2_pp_addr;
    logic [PC2-1:0] c2_pp_mask;
    logic signed [PC2-1:0][31:0] c2_pp_raw;
    logic signed [PC2-1:0][7:0] c2_pp_q;
    //relu
    logic signed [PC2-1:0][7:0] c2_relu_data;
    //pool2
    logic pool2_we, pool2_busy;
    // Conv3 and its post-processing output directly load FC1's input RAM.
    logic c3_start,c3_done,c3_busy,c3_we;
    logic [C3_OUT_AW-1:0] c3_out_addr,c3_pp_addr;
    logic signed [PC3-1:0][31:0] c3_odata,c3_pp_raw;
    logic [PC3-1:0] c3_mask,c3_pp_mask;
    logic c3_pp_valid,c3_pp_busy;
    logic signed [PC3-1:0][7:0] c3_pp_q,c3_relu_data;
    logic fc1_start,fc1_busy,fc1_done,fc1_we;
    logic [FC1_OUT_GAW-1:0] fc1_addr;
    logic [PF1-1:0] fc1_mask;
    logic signed [PF1-1:0][31:0] fc1_raw;
    logic signed [PF1-1:0][7:0] fc1_data;
    logic fc2_start,fc2_busy,fc2_done,fc2_we;
    logic [FC2_OUT_GAW-1:0] fc2_addr;
    logic [PF2-1:0] fc2_mask;
    logic signed [PF2-1:0][31:0] fc2_raw;
    logic signed [PF2-1:0][7:0] fc2_data;
    // one 32-bit logit per class, flattened so no RAM is inferred
    logic signed [CLASSES*32-1:0] logits_flat;
    logic [CLASSES-1:0] logits_valid;
    logic signed [31:0] best_logit;
    logic [3:0] best_class;

    convLayer #(.DATA_WIDTH(DATA_WIDTH),.IN_H(`CNN_IN_H),.IN_W(`CNN_IN_W),.IN_C(`CNN_IN_C),
      .OUT_C(`CNN_C1_OUT_C),.KERNEL(`CNN_C1_KERNEL),.STRIDE(`CNN_C1_STRIDE),
      .PADDING(`CNN_C1_PADDING),.P(PC1),.K_PAR(K_PAR),.LINE_BUF(1'b1),.IN_P(P),
      .W_FILE(C1_W_FILE),.B_FILE(C1_B_FILE))
      conv1(
      .clk(clk),.reset(reset),.start(c1_start),.in_addr(),.in_data('0),
      .in_row_addr(c1_row_addr),.in_row_data(input_row),
      .out_group_we(c1_we),.out_group_addr(c1_out_addr),.out_group_mask(c1_mask),
      .out_group_data(c1_odata),.done(c1_done),.busy(c1_busy));

    post_proc #(.P(PC1), .NW(C1_OUT_AW)) c1_post_proc (
        .clk(clk), .reset(reset),
        .in_group_valid(c1_we), .in_group_base(c1_out_addr),
        .in_group_mask(c1_mask), .in_group_data(c1_odata),
        .mult(17'sd1), .shift(6'd0),
        .out_group_valid(pp_valid), .out_group_base(pp_addr),
        .out_group_mask(pp_mask), .out_group_raw(pp_raw),
        .out_group_q(pp_q), .busy(pp_busy)
    );

    packedRelu #(.ELEMENT_WIDTH(DATA_WIDTH), .P(PC1)) c1_relu (
        .in_data(pp_q), .out_data(c1_relu_data)
    );

    pool_stream #(.DATA_WIDTH(DATA_WIDTH), .P(PC1), .IN_H(`CNN_C1_OUT_H),
      .IN_W(`CNN_C1_OUT_W), .GROUPS(G1), .OUT_AW(P1_AW)) pool1 (
      .clk(clk), .reset(reset), .start(c1_start), .in_valid(pp_valid),
      .in_data(c1_relu_data), .out_we(pool1_we), .out_addr(pool1_addr),
      .out_data(p1_in), .busy(pool1_busy));

    convLayer #(.DATA_WIDTH(DATA_WIDTH),.IN_H(`CNN_P1_OUT_H),.IN_W(`CNN_P1_OUT_W),.IN_C(`CNN_P1_OUT_C),
      .OUT_C(`CNN_C2_OUT_C),.KERNEL(`CNN_C2_KERNEL),.STRIDE(`CNN_C2_STRIDE),
      .PADDING(`CNN_C2_PADDING),.P(PC2),.K_PAR(K_PAR),.LINE_BUF(1'b1),.IN_P(PC1),
      .W_FILE(C2_W_FILE),.B_FILE(C2_B_FILE))
      conv2(
      .clk(clk),.reset(reset),.start(c2_start),.in_addr(),.in_data('0),
      .in_row_addr(c2_row_addr),.in_row_data(p1_out),
      .out_group_we(c2_we),.out_group_addr(c2_out_addr),.out_group_mask(c2_mask),
      .out_group_data(c2_odata),.done(c2_done),.busy(c2_busy));

    post_proc #(.P(PC2), .NW(C2_OUT_AW)) c2_post_proc (
        .clk(clk), .reset(reset),
        .in_group_valid(c2_we), .in_group_base(c2_out_addr),
        .in_group_mask(c2_mask), .in_group_data(c2_odata),
        .mult(17'sd1), .shift(6'd0),
        .out_group_valid(c2_pp_valid), .out_group_base(c2_pp_addr),
        .out_group_mask(c2_pp_mask), .out_group_raw(c2_pp_raw),
        .out_group_q(c2_pp_q), .busy(c2_pp_busy)
    );

    packedRelu #(.ELEMENT_WIDTH(DATA_WIDTH), .P(PC2)) c2_relu (
        .in_data(c2_pp_q), .out_data(c2_relu_data)
    );

    pool_stream #(.DATA_WIDTH(DATA_WIDTH), .P(PC2), .IN_H(`CNN_C2_OUT_H),
      .IN_W(`CNN_C2_OUT_W), .GROUPS(G2), .OUT_AW(P2_AW)) pool2 (
      .clk(clk), .reset(reset), .start(c2_start), .in_valid(c2_pp_valid),
      .in_data(c2_relu_data), .out_we(pool2_we), .out_addr(pool2_addr),
      .out_data(p2_in), .busy(pool2_busy));

    convLayer #(.DATA_WIDTH(DATA_WIDTH),.IN_H(`CNN_P2_OUT_H),.IN_W(`CNN_P2_OUT_W),
      .IN_C(`CNN_P2_OUT_C),.OUT_C(`CNN_C3_OUT_C),.KERNEL(`CNN_C3_KERNEL),
      .STRIDE(`CNN_C3_STRIDE),.PADDING(`CNN_C3_PADDING),.P(PC3),.K_PAR(K_PAR),
      .LINE_BUF(1'b1),.IN_P(PC2),.W_FILE(C3_W_FILE),.B_FILE(C3_B_FILE)) conv3 (
      .clk(clk),.reset(reset),.start(c3_start),.in_addr(),.in_data('0),
      .in_row_addr(c3_row_addr),.in_row_data(p2_out),
      .out_group_we(c3_we),
      .out_group_addr(c3_out_addr),.out_group_mask(c3_mask),
      .out_group_data(c3_odata),.done(c3_done),.busy(c3_busy));

    post_proc #(.P(PC3),.NW(C3_OUT_AW)) c3_post_proc (
      .clk(clk),.reset(reset),.in_group_valid(c3_we),.in_group_base(c3_out_addr),
      .in_group_mask(c3_mask),.in_group_data(c3_odata),.mult(17'sd1),.shift(6'd0),
      .out_group_valid(c3_pp_valid),.out_group_base(c3_pp_addr),
      .out_group_mask(c3_pp_mask),.out_group_raw(c3_pp_raw),
      .out_group_q(c3_pp_q),.busy(c3_pp_busy));

    packedRelu #(.ELEMENT_WIDTH(DATA_WIDTH),.P(PC3)) c3_relu (
      .in_data(c3_pp_q),.out_data(c3_relu_data));

    mlp_core #(.IN_DIM(`CNN_FC1_IN),.OUT_DIM(`CNN_FC1_OUT),.P(PF1),.IN_P(PC3),.RELU(1'b1),
      .W_FILE(FC1_W_FILE),.B_FILE(FC1_B_FILE)) fc1 (
      .clk(clk),.reset(reset),.start(fc1_start),
      .in_group_we(c3_pp_valid),.in_group_addr(c3_pp_addr),
      .in_group_mask(c3_pp_mask),.in_group_data(c3_relu_data),
      .busy(fc1_busy),.done(fc1_done),.out_group_we(fc1_we),
      .out_group_addr(fc1_addr),.out_group_mask(fc1_mask),
      .out_group_raw(fc1_raw),.out_group_data(fc1_data));

    mlp_core #(.IN_DIM(`CNN_FC2_IN),.OUT_DIM(`CNN_FC2_OUT),.P(PF2),.IN_P(PF1),.RELU(1'b0),
      .W_FILE(FC2_W_FILE),.B_FILE(FC2_B_FILE)) fc2 (
      .clk(clk),.reset(reset),.start(fc2_start),
      .in_group_we(fc1_we),.in_group_addr(fc1_addr),
      .in_group_mask(fc1_mask),.in_group_data(fc1_data),
      .busy(fc2_busy),.done(fc2_done),.out_group_we(fc2_we),
      .out_group_addr(fc2_addr),.out_group_mask(fc2_mask),
      .out_group_raw(fc2_raw),.out_group_data(fc2_data));

    typedef enum logic [4:0] {S_IDLE, S_START_C1, S_RUN_C1, S_DRAIN_C1,
                               S_START_C2, S_RUN_C2, S_DRAIN_C2,
                               S_START_C3,S_RUN_C3,S_DRAIN_C3,
                               S_START_FC1,S_RUN_FC1,S_START_FC2,S_RUN_FC2,
                               S_DONE, S_WAIT} state_t;
    state_t state, next_state;

    // During loading, expose the host address; during inference Conv1's
    // line buffer reads the image rows in order.
    assign input_read_addr = !busy ? in_group_addr : IN_GROUP_AW'(c1_row_addr);

    always_comb begin
        next_state = state;
        case (state)
            S_IDLE: if (start) next_state = S_START_C1;
            S_START_C1: next_state = S_RUN_C1;
            S_RUN_C1:if (c1_done) next_state = S_DRAIN_C1;
            // the last pooled row is written one cycle after post_proc empties
            S_DRAIN_C1: if (!pp_busy && !pool1_busy) next_state = S_START_C2;
            S_START_C2: next_state = S_RUN_C2;
            S_RUN_C2: if (c2_done) next_state = S_DRAIN_C2;
            S_DRAIN_C2: if (!c2_pp_busy && !pool2_busy) next_state = S_START_C3;
            S_START_C3: next_state = S_RUN_C3;
            S_RUN_C3: if (c3_done) next_state = S_DRAIN_C3;
            S_DRAIN_C3: if (!c3_pp_busy) next_state = S_START_FC1;
            S_START_FC1: next_state = S_RUN_FC1;
            S_RUN_FC1: if (fc1_done) next_state = S_START_FC2;
            S_START_FC2: next_state = S_RUN_FC2;
            S_RUN_FC2: if (fc2_done) next_state = S_DONE;
            S_DONE: next_state = S_WAIT;
            S_WAIT: if (!start)  next_state = S_IDLE;
            default: next_state = S_IDLE;
        endcase
    end

    always_ff @(posedge clk) begin
        if (reset) state <= S_IDLE;
        else state <= next_state;
    end

    assign c1_start = (state == S_START_C1);
    assign c2_start = (state == S_START_C2);
    assign c3_start = (state == S_START_C3);
    assign fc1_start = (state == S_START_FC1);
    assign fc2_start = (state == S_START_FC2);

    // each pooled buffer is written by its pool, then read by the next conv
    assign p1_we   = pool1_we;
    assign p1_addr = (state == S_RUN_C2) ? c2_row_addr : pool1_addr;
    assign p2_we   = pool2_we;
    assign p2_addr = (state == S_RUN_C3) ? c3_row_addr : pool2_addr;

    always_ff @(posedge clk) begin
        if (reset) begin
            logits_flat <= '0;
            logits_valid <= '0;
            best_logit <= '0;
            best_class <= '0;
        end else if (start) begin
            best_logit <= '0;
            best_class <= '0;
        end else if (fc2_we) begin
            logic signed [31:0] next_best;
            logic [3:0] next_class;
            for (int c = 0; c < CLASSES; c++) begin
                if (fc2_addr == c/PF2 && fc2_mask[c%PF2]) begin
                    logits_flat[c*32 +: 32] <= fc2_raw[c%PF2];
                    logits_valid[c] <= 1'b1;
                end
            end
            next_best = best_logit;
            next_class = best_class;
            for (int lane = 0; lane < PF2; lane++) begin
                if (fc2_mask[lane] &&
                    (((fc2_addr == 0) && (lane == 0)) ||
                     ($signed(fc2_raw[lane]) > next_best))) begin
                    next_best = fc2_raw[lane];
                    next_class = 4'(fc2_addr * PF2 + lane);
                end
            end
            best_logit <= next_best;
            best_class <= next_class;
        end
    end

    assign busy = (state != S_IDLE) && (state != S_DONE);
    assign done = (state == S_DONE);
    // the host still reads P-lane groups: class = out_group_addr*P + lane
    always_comb begin
        for (int lane = 0; lane < P; lane++) begin
            int c;
            c = out_group_addr*P + lane;
            out_group_data[lane] = (c < CLASSES) ? logits_flat[(c % CLASSES)*32 +: 32] : '0;
            out_group_mask[lane] = (c < CLASSES) ? logits_valid[c % CLASSES] : 1'b0;
        end
    end
    assign pred_group_addr = P_IS_POW2 ? (best_class >> P_SHIFT) : (best_class / P);
    always_comb begin
        pred_group_lane = '0;
        pred_group_lane[P_IS_POW2 ? (best_class & (P-1)) : (best_class % P)] = 1'b1;
    end
endmodule
