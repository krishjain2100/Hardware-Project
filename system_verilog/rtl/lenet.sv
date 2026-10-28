`include "lenet_params.svh"

// Structural LeNet shell.  The controller currently implements the first
// pipeline slice (input buffer -> Conv1 -> ping buffer); later layer states
// will extend the same FSM and ping/pong interfaces.
module lenet #(
    parameter int DATA_WIDTH=8, 
    parameter int P=16,
    // conv reduction terms per cycle (capped at P+1 without LINE_BUF, see KP)
    parameter int K_PAR=5,
    // 1: convs read their input once through line buffers and a 5x5 window
    // (conv_line_buffer); 0: random im2col reads from two-port RAMs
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
    localparam int IN_AW=(IN_DEPTH>1)?$clog2(IN_DEPTH):1;
    localparam int IN_GROUPS=(IN_DEPTH+P-1)/P;
    localparam bit P_IS_POW2 = (P & (P-1)) == 0;
    localparam int P_SHIFT = $clog2(P);
    localparam int OUT_GROUPS=(`CNN_CLASSES+P-1)/P;
    // a RAM-read conv request reads K_PAR contiguous values from two adjacent
    // packed rows, so at most P+1 values can be fetched in one cycle. The
    // line-buffer window holds every term, so it has no such limit.
    localparam int KP = (LINE_BUF || K_PAR < P+1) ? K_PAR : P+1;
    // The line buffer reads whole pixels: Conv2's input must keep one pixel
    // per row group (pool COMPACT_OUT = 0) unless P/6 pixels fit a row exactly.
    localparam bit P1_COMPACT = !LINE_BUF || (P % `CNN_P1_OUT_C == 0);
    // Reusable ping/pong buffers use the maximum activation capacity in the
    // model.  Each layer occupies only the prefix needed by its tensor; this
    // keeps the top-level architecture unchanged when layer sizes evolve.
    // Conv outputs (ping) use one packed row per spatial position and channel
    // group, so Conv1 needs 28*28 rows although only 6 lanes are valid.  The
    // pools write compact HWC rows (row = scalar address / P) into pong,
    // which is the layout the next conv layer reads.
    localparam int C1_ROWS=`CNN_C1_OUT_H*`CNN_C1_OUT_W*((`CNN_C1_OUT_C+P-1)/P);
    localparam int P1_ROWS=`CNN_P1_OUT_H*`CNN_P1_OUT_W*((`CNN_P1_OUT_C+P-1)/P);
    localparam int C2_ROWS=`CNN_C2_OUT_H*`CNN_C2_OUT_W*((`CNN_C2_OUT_C+P-1)/P);
    localparam int P2_ROWS=`CNN_P2_OUT_H*`CNN_P2_OUT_W*((`CNN_P2_OUT_C+P-1)/P);
    localparam int C3_ROWS=`CNN_C3_OUT_H*`CNN_C3_OUT_W*((`CNN_C3_OUT_C+P-1)/P);
    localparam int MAX_ACT_ROWS = (C1_ROWS > P1_ROWS && C1_ROWS > C2_ROWS &&
                                   C1_ROWS > P2_ROWS && C1_ROWS > C3_ROWS) ? C1_ROWS :
                                  ((C2_ROWS > P1_ROWS && C2_ROWS > P2_ROWS &&
                                    C2_ROWS > C3_ROWS) ? C2_ROWS :
                                  ((P1_ROWS > P2_ROWS && P1_ROWS > C3_ROWS) ? P1_ROWS :
                                  ((P2_ROWS > C3_ROWS) ? P2_ROWS : C3_ROWS)));
    localparam int PING_ROWS=MAX_ACT_ROWS;
    localparam int PONG_ROWS=PING_ROWS;
    localparam int PING_AW=(PING_ROWS>1)?$clog2(PING_ROWS):1;
    localparam int PONG_AW=(PONG_ROWS>1)?$clog2(PONG_ROWS):1;
    localparam int C1_GROUPS=(`CNN_C1_OUT_C+P-1)/P;
    localparam int C1_GROUP_DEPTH=`CNN_C1_OUT_H*`CNN_C1_OUT_W*C1_GROUPS;
    localparam int C1_OUT_AW=(C1_GROUP_DEPTH>1)?$clog2(C1_GROUP_DEPTH):1;
    localparam int C1_WEIGHT_ROWS=C1_GROUPS*`CNN_C1_KERNEL*`CNN_C1_KERNEL*`CNN_IN_C;
    localparam int C1_W_AW=(C1_WEIGHT_ROWS>1)?$clog2(C1_WEIGHT_ROWS):1;
    localparam int C1_B_AW=(C1_GROUPS>1)?$clog2(C1_GROUPS):1;
    localparam int C2_GROUP_DEPTH=`CNN_C2_OUT_H*`CNN_C2_OUT_W*((`CNN_C2_OUT_C+P-1)/P);
    localparam int C2_OUT_AW=(C2_GROUP_DEPTH>1)?$clog2(C2_GROUP_DEPTH):1;
    localparam int C2_IN_DEPTH=`CNN_P1_OUT_H*`CNN_P1_OUT_W*`CNN_P1_OUT_C;
    localparam int C2_IN_AW=(C2_IN_DEPTH>1)?$clog2(C2_IN_DEPTH):1;
    localparam int C3_IN_DEPTH=`CNN_P2_OUT_DEPTH;
    localparam int C3_IN_AW=(C3_IN_DEPTH>1)?$clog2(C3_IN_DEPTH):1;
    localparam int C3_GROUP_DEPTH=`CNN_C3_OUT_H*`CNN_C3_OUT_W*((`CNN_C3_OUT_C+P-1)/P);
    localparam int C3_OUT_AW=(C3_GROUP_DEPTH>1)?$clog2(C3_GROUP_DEPTH):1;
    localparam int FC1_OUT_GROUPS=(`CNN_FC1_OUT+P-1)/P;
    localparam int FC1_OUT_GAW=(FC1_OUT_GROUPS>1)?$clog2(FC1_OUT_GROUPS):1;

    logic signed [P-1:0][DATA_WIDTH-1:0] input_row, input_row_b;
    logic [(P>1?$clog2(P):1)-1:0] input_lane_q;
    logic [IN_GROUP_AW-1:0] input_read_addr;

    logic ping_we,pong_we;
    logic [PING_AW-1:0] ping_addr;
    logic [PONG_AW-1:0] pong_addr;
    logic signed [P-1:0][DATA_WIDTH-1:0] ping_in,pong_in,ping_out,pong_out,pong_out_b;

    packed_row_ram #(.ELEMENT_WIDTH(DATA_WIDTH),.P(P),.NUM_ROWS(PING_ROWS),.ADDR_WIDTH(PING_AW))
    pingBuffer(.clk(clk),.we(ping_we),.row_addr(ping_addr),.row_in(ping_in),.row_out(ping_out));

    // conv layers read the input image (conv1) and the pong buffer (conv2/3).
    // with KP > 1 they also need the row after the addressed one. The line
    // buffer reads rows sequentially, so one port is enough.
    if (KP > 1 && !LINE_BUF) begin : g_two_rows
        packed_row_ram_2r #(.ELEMENT_WIDTH(DATA_WIDTH),.P(P),.NUM_ROWS(IN_GROUPS),.ADDR_WIDTH(IN_GROUP_AW))
        input_ram(.clk(clk),.we(in_group_we&&!busy),.row_addr(input_read_addr),.row_in(in_group_data),
                  .row_out(input_row),.row_addr_b(input_read_addr+1'b1),.row_out_b(input_row_b));

        packed_row_ram_2r #(.ELEMENT_WIDTH(DATA_WIDTH),.P(P),.NUM_ROWS(PONG_ROWS),.ADDR_WIDTH(PONG_AW))
        pongBuffer(.clk(clk),.we(pong_we),.row_addr(pong_addr),.row_in(pong_in),
                   .row_out(pong_out),.row_addr_b(pong_addr+1'b1),.row_out_b(pong_out_b));
    end else begin : g_one_row
        packed_row_ram #(.ELEMENT_WIDTH(DATA_WIDTH),.P(P),.NUM_ROWS(IN_GROUPS),.ADDR_WIDTH(IN_GROUP_AW))
        input_ram(.clk(clk),.we(in_group_we&&!busy),.row_addr(input_read_addr),.row_in(in_group_data),.row_out(input_row));

        packed_row_ram #(.ELEMENT_WIDTH(DATA_WIDTH),.P(P),.NUM_ROWS(PONG_ROWS),.ADDR_WIDTH(PONG_AW))
        pongBuffer(.clk(clk),.we(pong_we),.row_addr(pong_addr),.row_in(pong_in),.row_out(pong_out));

        assign input_row_b = '0;
        assign pong_out_b = '0;
    end

    // pick KP values starting at lane input_lane_q of {row_b, row}
    logic [KP-1:0][DATA_WIDTH-1:0] c1_window, pong_window;
    always_comb begin
        for (int i = 0; i < KP; i++) begin
            if (input_lane_q + i < P) begin
                c1_window[i] = input_row[input_lane_q + i];
                pong_window[i] = pong_out[input_lane_q + i];
            end else begin
                c1_window[i] = input_row_b[input_lane_q + i - P];
                pong_window[i] = pong_out_b[input_lane_q + i - P];
            end
        end
    end
    
    logic [IN_AW-1:0] currentCLayer;
    // line-buffer row addresses; conv1 reads the input RAM, conv2/3 pong
    localparam int C1_IN_ROWS=(P % `CNN_IN_C == 0) ? IN_GROUPS : IN_DEPTH*((`CNN_IN_C+P-1)/P);
    localparam int C2_IN_ROWS=(P % `CNN_P1_OUT_C == 0) ? C2_IN_DEPTH/P :
                              `CNN_P1_OUT_H*`CNN_P1_OUT_W*((`CNN_P1_OUT_C+P-1)/P);
    localparam int C3_IN_ROWS=(P % `CNN_P2_OUT_C == 0) ? (C3_IN_DEPTH+P-1)/P :
                              `CNN_P2_OUT_H*`CNN_P2_OUT_W*((`CNN_P2_OUT_C+P-1)/P);
    logic [((C1_IN_ROWS>1)?$clog2(C1_IN_ROWS):1)-1:0] c1_row_addr;
    logic [((C2_IN_ROWS>1)?$clog2(C2_IN_ROWS):1)-1:0] c2_row_addr;
    logic [((C3_IN_ROWS>1)?$clog2(C3_IN_ROWS):1)-1:0] c3_row_addr;
    //conv1
    logic c1_start,c1_done,c1_busy,c1_we;
    logic [IN_AW-1:0] c1_in_addr;
    logic [(P>1?$clog2(P):1)-1:0] c1_input_lane;
    logic [C1_OUT_AW-1:0] c1_out_addr;
    logic signed [P-1:0][31:0] c1_odata;
    logic [P-1:0] c1_mask;
    //pp
    logic pp_valid, pp_busy;
    logic [C1_OUT_AW-1:0] pp_addr;
    logic [P-1:0] pp_mask;
    logic signed [P-1:0][31:0] pp_raw;
    logic signed [P-1:0][7:0] pp_q;
    //c1 relu
    logic signed [P-1:0][7:0] c1_relu_data;
    //pool
    logic pool_start, pool_done, pool_busy, pool_in_we, pool_out_we;
    logic [PING_AW-1:0] pool_in_addr;
    logic [PONG_AW-1:0] pool_out_addr;
    logic signed [P-1:0][DATA_WIDTH-1:0] pool_out_data;
    logic pool2_start, pool2_done, pool2_busy, pool2_out_we;
    logic [PING_AW-1:0] pool2_in_addr;
    logic [PONG_AW-1:0] pool2_out_addr;
    logic signed [P-1:0][DATA_WIDTH-1:0] pool2_out_data;
    //conv2
    logic c2_start,c2_done,c2_busy,c2_we;
    logic [C2_IN_AW-1:0] c2_in_addr;
    logic [(P>1?$clog2(P):1)-1:0] c2_input_lane;
    logic [C2_OUT_AW-1:0] c2_out_addr;
    logic signed [P-1:0][31:0] c2_odata;
    logic [P-1:0] c2_mask;
    //pp2
    logic c2_pp_valid, c2_pp_busy;
    logic [C2_OUT_AW-1:0] c2_pp_addr;
    logic [P-1:0] c2_pp_mask;
    logic signed [P-1:0][31:0] c2_pp_raw;
    logic signed [P-1:0][7:0] c2_pp_q;
    //relu
    logic signed [P-1:0][7:0] c2_relu_data;
    // Conv3 and its post-processing output directly load FC1's input RAM.
    logic c3_start,c3_done,c3_busy,c3_we;
    logic [C3_IN_AW-1:0] c3_in_addr;
    logic [(P>1?$clog2(P):1)-1:0] c3_input_lane;
    logic [C3_OUT_AW-1:0] c3_out_addr,c3_pp_addr;
    logic signed [P-1:0][31:0] c3_odata,c3_pp_raw;
    logic [P-1:0] c3_mask,c3_pp_mask;
    logic c3_pp_valid,c3_pp_busy;
    logic signed [P-1:0][7:0] c3_pp_q,c3_relu_data;
    logic fc1_start,fc1_busy,fc1_done,fc1_we;
    logic [FC1_OUT_GAW-1:0] fc1_addr;
    logic [P-1:0] fc1_mask;
    logic signed [P-1:0][31:0] fc1_raw;
    logic signed [P-1:0][7:0] fc1_data;
    logic fc2_start,fc2_busy,fc2_done,fc2_we;
    logic [OUT_GROUP_AW-1:0] fc2_addr;
    logic [P-1:0] fc2_mask;
    logic signed [P-1:0][31:0] fc2_raw;
    logic signed [P-1:0][7:0] fc2_data;
    // Flatten the small output store so Vivado does not try to infer an
    // unsupported 3-D RAM from unpacked groups of packed lanes.
    localparam int LOGIT_ROW_W=P*32;
    logic signed [OUT_GROUPS*LOGIT_ROW_W-1:0] logits_flat;
    logic [OUT_GROUPS*P-1:0] logits_mask_flat;
    logic signed [31:0] best_logit;
    logic [3:0] best_class;

    convLayer #(.DATA_WIDTH(DATA_WIDTH),.IN_H(`CNN_IN_H),.IN_W(`CNN_IN_W),.IN_C(`CNN_IN_C),
      .OUT_C(`CNN_C1_OUT_C),.KERNEL(`CNN_C1_KERNEL),.STRIDE(`CNN_C1_STRIDE),
      .PADDING(`CNN_C1_PADDING),.P(P),.K_PAR(KP),.LINE_BUF(LINE_BUF),.W_FILE(C1_W_FILE),.B_FILE(C1_B_FILE)) 
      conv1(
      .clk(clk),.reset(reset),.start(c1_start),.in_addr(c1_in_addr),.in_data(c1_window),
      .in_row_addr(c1_row_addr),.in_row_data(input_row),
      .out_group_we(c1_we),.out_group_addr(c1_out_addr),.out_group_mask(c1_mask),
      .out_group_data(c1_odata),.done(c1_done),.busy(c1_busy));

    post_proc #(.P(P), .NW(C1_OUT_AW)) c1_post_proc (
        .clk(clk), .reset(reset),
        .in_group_valid(c1_we), .in_group_base(c1_out_addr),
        .in_group_mask(c1_mask), .in_group_data(c1_odata),
        .mult(17'sd1), .shift(6'd0),
        .out_group_valid(pp_valid), .out_group_base(pp_addr),
        .out_group_mask(pp_mask), .out_group_raw(pp_raw),
        .out_group_q(pp_q), .busy(pp_busy)
    );

    packedRelu #(.ELEMENT_WIDTH(DATA_WIDTH), .P(P)) c1_relu (
        .in_data(pp_q), .out_data(c1_relu_data)
    );

    poolWrapper #(.DATA_WIDTH(DATA_WIDTH), .P(P), .IN_H(`CNN_C1_OUT_H),
      .IN_W(`CNN_C1_OUT_W), .CHANNELS(`CNN_C1_OUT_C), .COMPACT_OUT(P1_COMPACT),
      .OUT_ADDR_WIDTH(PONG_AW), .IN_ADDR_WIDTH(PING_AW)) pool1 (
      .clk(clk), .reset(reset), .start(pool_start), .busy(pool_busy), .done(pool_done),
      .in_addr(pool_in_addr), .in_data(ping_out), .out_we(pool_out_we),
      .out_addr(pool_out_addr), .out_data(pool_out_data));

    convLayer #(.DATA_WIDTH(DATA_WIDTH),.IN_H(`CNN_P1_OUT_H),.IN_W(`CNN_P1_OUT_W),.IN_C(`CNN_P1_OUT_C),
      .OUT_C(`CNN_C2_OUT_C),.KERNEL(`CNN_C2_KERNEL),.STRIDE(`CNN_C2_STRIDE),
      .PADDING(`CNN_C2_PADDING),.P(P),.K_PAR(KP),.LINE_BUF(LINE_BUF),.W_FILE(C2_W_FILE),.B_FILE(C2_B_FILE)) 
      conv2(
      .clk(clk),.reset(reset),.start(c2_start),.in_addr(c2_in_addr),.in_data(pong_window),
      .in_row_addr(c2_row_addr),.in_row_data(pong_out),
      .out_group_we(c2_we),.out_group_addr(c2_out_addr),.out_group_mask(c2_mask),
      .out_group_data(c2_odata),.done(c2_done),.busy(c2_busy));

    post_proc #(.P(P), .NW(C2_OUT_AW)) c2_post_proc (
        .clk(clk), .reset(reset),
        .in_group_valid(c2_we), .in_group_base(c2_out_addr),
        .in_group_mask(c2_mask), .in_group_data(c2_odata),
        .mult(17'sd1), .shift(6'd0),
        .out_group_valid(c2_pp_valid), .out_group_base(c2_pp_addr),
        .out_group_mask(c2_pp_mask), .out_group_raw(c2_pp_raw),
        .out_group_q(c2_pp_q), .busy(c2_pp_busy)
    );

    packedRelu #(.ELEMENT_WIDTH(DATA_WIDTH), .P(P)) c2_relu (
        .in_data(c2_pp_q), .out_data(c2_relu_data)
    );

    poolWrapper #(.DATA_WIDTH(DATA_WIDTH), .P(P), .IN_H(`CNN_C2_OUT_H),
      .IN_W(`CNN_C2_OUT_W), .CHANNELS(`CNN_C2_OUT_C), .COMPACT_OUT(1'b1),
      .OUT_ADDR_WIDTH(PONG_AW), .IN_ADDR_WIDTH(PING_AW)) pool2 (
      .clk(clk), .reset(reset), .start(pool2_start), .busy(pool2_busy), .done(pool2_done),
      .in_addr(pool2_in_addr), .in_data(ping_out), .out_we(pool2_out_we),
      .out_addr(pool2_out_addr), .out_data(pool2_out_data));

    convLayer #(.DATA_WIDTH(DATA_WIDTH),.IN_H(`CNN_P2_OUT_H),.IN_W(`CNN_P2_OUT_W),
      .IN_C(`CNN_P2_OUT_C),.OUT_C(`CNN_C3_OUT_C),.KERNEL(`CNN_C3_KERNEL),
      .STRIDE(`CNN_C3_STRIDE),.PADDING(`CNN_C3_PADDING),.P(P),.K_PAR(KP),
      .LINE_BUF(LINE_BUF),.W_FILE(C3_W_FILE),.B_FILE(C3_B_FILE)) conv3 (
      .clk(clk),.reset(reset),.start(c3_start),.in_addr(c3_in_addr),
      .in_row_addr(c3_row_addr),.in_row_data(pong_out),
      .in_data(pong_window),.out_group_we(c3_we),
      .out_group_addr(c3_out_addr),.out_group_mask(c3_mask),
      .out_group_data(c3_odata),.done(c3_done),.busy(c3_busy));

    post_proc #(.P(P),.NW(C3_OUT_AW)) c3_post_proc (
      .clk(clk),.reset(reset),.in_group_valid(c3_we),.in_group_base(c3_out_addr),
      .in_group_mask(c3_mask),.in_group_data(c3_odata),.mult(17'sd1),.shift(6'd0),
      .out_group_valid(c3_pp_valid),.out_group_base(c3_pp_addr),
      .out_group_mask(c3_pp_mask),.out_group_raw(c3_pp_raw),
      .out_group_q(c3_pp_q),.busy(c3_pp_busy));

    packedRelu #(.ELEMENT_WIDTH(DATA_WIDTH),.P(P)) c3_relu (
      .in_data(c3_pp_q),.out_data(c3_relu_data));

    mlp_core #(.IN_DIM(`CNN_FC1_IN),.OUT_DIM(`CNN_FC1_OUT),.P(P),.RELU(1'b1),
      .W_FILE(FC1_W_FILE),.B_FILE(FC1_B_FILE)) fc1 (
      .clk(clk),.reset(reset),.start(fc1_start),
      .in_group_we(c3_pp_valid),.in_group_addr(c3_pp_addr),
      .in_group_mask(c3_pp_mask),.in_group_data(c3_relu_data),
      .busy(fc1_busy),.done(fc1_done),.out_group_we(fc1_we),
      .out_group_addr(fc1_addr),.out_group_mask(fc1_mask),
      .out_group_raw(fc1_raw),.out_group_data(fc1_data));

    mlp_core #(.IN_DIM(`CNN_FC2_IN),.OUT_DIM(`CNN_FC2_OUT),.P(P),.RELU(1'b0),
      .W_FILE(FC2_W_FILE),.B_FILE(FC2_B_FILE)) fc2 (
      .clk(clk),.reset(reset),.start(fc2_start),
      .in_group_we(fc1_we),.in_group_addr(fc1_addr),
      .in_group_mask(fc1_mask),.in_group_data(fc1_data),
      .busy(fc2_busy),.done(fc2_done),.out_group_we(fc2_we),
      .out_group_addr(fc2_addr),.out_group_mask(fc2_mask),
      .out_group_raw(fc2_raw),.out_group_data(fc2_data));

    typedef enum logic [4:0] {S_IDLE, S_START_C1, S_RUN_C1, S_DRAIN_C1,
                               S_POOL,S_START_C2, S_RUN_C2, S_DRAIN_C2, S_POOL2,
                               S_START_C3,S_RUN_C3,S_DRAIN_C3,
                               S_START_FC1,S_RUN_FC1,S_START_FC2,S_RUN_FC2,
                               S_DONE, S_WAIT} state_t;
    state_t state, next_state;

    assign c1_input_lane=P_IS_POW2 ? (c1_in_addr & (P-1)) : (c1_in_addr%P);
    assign c2_input_lane=P_IS_POW2 ? (c2_in_addr & (P-1)) : (c2_in_addr%P);
    assign c3_input_lane=P_IS_POW2 ? (c3_in_addr & (P-1)) : (c3_in_addr%P);
    always_ff @(posedge clk) begin
        if (reset) input_lane_q <= '0;
        else if (state == S_RUN_C1) input_lane_q <= c1_input_lane;
        else if (state == S_RUN_C2) input_lane_q <= c2_input_lane;
        else if (state == S_RUN_C3) input_lane_q <= c3_input_lane;
    end
    // During loading, expose the host address. During inference, Conv1 owns
    // the read address so its im2col requests select the correct packed row.
    assign currentCLayer = (state == S_RUN_C1) ? c1_in_addr : c2_in_addr[IN_AW-1:0];
    assign input_read_addr = !busy ? in_group_addr :
        (LINE_BUF ? IN_GROUP_AW'(c1_row_addr) :
         (P_IS_POW2 ? (currentCLayer >> P_SHIFT) : (currentCLayer / P)));
    logic [P-1:0][DATA_WIDTH-1:0] c1_store_data;
    generate
        for (genvar lane = 0; lane < P; lane++) begin : gen_c1_store_lane
            assign c1_store_data[lane] = c1_odata[lane][DATA_WIDTH-1:0];
        end
    endgenerate

    always_comb begin
        next_state = state;
        case (state)
            S_IDLE: if (start) next_state = S_START_C1;
            S_START_C1: next_state = S_RUN_C1;
            S_RUN_C1:if (c1_done) next_state = S_DRAIN_C1;
            S_DRAIN_C1: if (!pp_busy) next_state = S_POOL;
            S_POOL: if (pool_done) next_state = S_START_C2;
            S_START_C2: next_state = S_RUN_C2;
            S_RUN_C2: if (c2_done) next_state = S_DRAIN_C2;
            S_DRAIN_C2: if (!c2_pp_busy) next_state = S_POOL2;
            S_POOL2: if (pool2_done) next_state = S_START_C3;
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

    // Conv1 receives a one-cycle start pulse in S_START_C1.  Its packed
    // outputs are written into pingBuffer as they become valid.
    assign c1_start = (state == S_START_C1);
    // Conv1 can finish before the two-stage post_proc pipeline has emitted
    // its final group, so continue accepting processed groups while draining.
    assign ping_we  = (((state == S_RUN_C1) || (state == S_DRAIN_C1)) && pp_valid) ||
                      (((state == S_RUN_C2) || (state == S_DRAIN_C2)) && c2_pp_valid);
    assign ping_addr = (state == S_POOL) ? pool_in_addr :
                       ((state == S_POOL2) ? pool2_in_addr :
                       ((state == S_RUN_C2 || state == S_DRAIN_C2) ?
                        PING_AW'(c2_pp_addr) : pp_addr[ PING_AW-1:0 ]));
    assign ping_in   = (state == S_RUN_C2 || state == S_DRAIN_C2) ?
                       c2_relu_data : c1_relu_data;
    assign pong_we   = ((state == S_POOL) && pool_out_we) ||
                       ((state == S_POOL2) && pool2_out_we);
    assign pong_addr = (state == S_RUN_C2) ?
                       (LINE_BUF ? PONG_AW'(c2_row_addr) :
                       (P_IS_POW2 ? (c2_in_addr >> P_SHIFT) : (c2_in_addr / P))) :
                       ((state == S_RUN_C3) ?
                       (LINE_BUF ? PONG_AW'(c3_row_addr) :
                       (P_IS_POW2 ? (c3_in_addr >> P_SHIFT) : (c3_in_addr / P))) :
                       ((state == S_POOL2) ? pool2_out_addr : pool_out_addr));
    assign pong_in   = (state == S_POOL2) ? pool2_out_data : pool_out_data;
    assign pool_start = (state == S_POOL) && !pool_busy;
    assign pool2_start = (state == S_POOL2) && !pool2_busy;
    assign c2_start = (state == S_START_C2);
    assign c3_start = (state == S_START_C3);
    assign fc1_start = (state == S_START_FC1);
    assign fc2_start = (state == S_START_FC2);

    always_ff @(posedge clk) begin
        if (reset) begin
            logits_flat <= '0;
            logits_mask_flat <= '0;
            best_logit <= '0;
            best_class <= '0;
        end else if (start) begin
            best_logit <= '0;
            best_class <= '0;
        end else if (fc2_we) begin
            logic signed [31:0] next_best;
            logic [3:0] next_class;
            logits_flat[fc2_addr*LOGIT_ROW_W +: LOGIT_ROW_W] <= fc2_raw;
            logits_mask_flat[fc2_addr*P +: P] <= fc2_mask;
            next_best = best_logit;
            next_class = best_class;
            for (int lane = 0; lane < P; lane++) begin
                if (fc2_mask[lane] &&
                    (((fc2_addr == 0) && (lane == 0)) ||
                     ($signed(fc2_raw[lane]) > next_best))) begin
                    next_best = fc2_raw[lane];
                    next_class = 4'(fc2_addr * P + lane);
                end
            end
            best_logit <= next_best;
            best_class <= next_class;
        end
    end

    assign busy = (state != S_IDLE) && (state != S_DONE);
    assign done = (state == S_DONE);
    assign out_group_data =
        logits_flat[out_group_addr*LOGIT_ROW_W +: LOGIT_ROW_W];
    assign out_group_mask = logits_mask_flat[out_group_addr*P +: P];
    assign pred_group_addr = P_IS_POW2 ? (best_class >> P_SHIFT) : (best_class / P);
    always_comb begin
        pred_group_lane = '0;
        pred_group_lane[P_IS_POW2 ? (best_class & (P-1)) : (best_class % P)] = 1'b1;
    end
endmodule
