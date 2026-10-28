// Audio spectrogram classifier:
// 40x100x1 -> Conv3x3x8 -> ReLU -> Pool2 -> Conv3x3x16 -> ReLU
// -> Pool2 -> HWC flatten -> FC64 -> FC10.
//
// Feature maps are stored as one P-lane channel group per RAM row. Masks do
// not need their own RAM: every layer's valid-lane mask is fixed by its known
// channel count. The final fixed mask is supplied to flatten_hwc.
module audioCNN #(
    parameter int P=16,
    parameter int IN_GROUP_AW=(((40*100+P-1)/P)>1)?$clog2((40*100+P-1)/P):1,
    parameter int OUT_GROUP_AW=(((10+P-1)/P)>1)?$clog2((10+P-1)/P):1,
    parameter C1_W_FILE="", C1_B_FILE="", C2_W_FILE="", C2_B_FILE="",
    parameter FC1_W_FILE="", FC1_B_FILE="", FC2_W_FILE="", FC2_B_FILE=""
)(
    input logic clk,reset,start,
    input logic in_group_we,
    input logic [IN_GROUP_AW-1:0] in_group_addr,
    input logic [P-1:0] in_group_mask,
    input logic signed [P-1:0][7:0] in_group_data,
    input logic [OUT_GROUP_AW-1:0] out_group_addr,
    output logic signed [P-1:0][31:0] out_group_data,
    output logic [P-1:0] out_group_mask,
    output logic [3:0] pred_class,
    output logic busy,done
);
    localparam int IH=40,IW=100,IC=1,C1C=8,C2C=16;
    localparam int C1H=38,C1W=98,P1H=19,P1W=49;
    localparam int C2H=17,C2W=47,P2H=8,P2W=23;
    localparam int FLAT=P2H*P2W*C2C, HIDDEN=64, CLASSES=10;
    localparam int ING=(IH*IW+P-1)/P, INAW=(ING>1)?$clog2(ING):1;
    localparam int C1G=(C1C+P-1)/P, C2G=(C2C+P-1)/P;
    localparam int C1R=C1H*C1W*C1G, P1R=P1H*P1W*C1G;
    localparam int C2R=C2H*C2W*C2G, P2R=P2H*P2W*C2G;
    localparam int C1AW=(C1R>1)?$clog2(C1R):1, P1AW=(P1R>1)?$clog2(P1R):1;
    localparam int C2AW=(C2R>1)?$clog2(C2R):1, P2AW=(P2R>1)?$clog2(P2R):1;
    localparam int FGAW=(((FLAT+P-1)/P)>1)?$clog2((FLAT+P-1)/P):1;
    localparam int HGAW=(((HIDDEN+P-1)/P)>1)?$clog2((HIDDEN+P-1)/P):1;
    localparam int OGAW=(((CLASSES+P-1)/P)>1)?$clog2((CLASSES+P-1)/P):1;
    localparam int LANE_AW=(P>1)?$clog2(P):1;

    typedef enum logic [4:0] {IDLE,C1_START,C1_RUN,C1_DRAIN,P1_START,P1_RUN,
      C2_START,C2_RUN,C2_DRAIN,P2_START,P2_RUN,FL_START,FL_RUN,
      F1_START,F1_RUN,F2_START,F2_RUN,FINISH,WAIT_LOW} state_t;
    state_t state;

    logic signed [P-1:0][7:0] input_q,c1_q,p1_q,c2_q,p2_q;
    logic signed [P-1:0][7:0] c1_store,p1_store,c2_store,p2_store;
    logic [INAW-1:0] input_ra;
    logic [C1AW-1:0] c1_ra,c1_wa;
    logic [P1AW-1:0] p1_ra,p1_wa;
    logic [C2AW-1:0] c2_ra,c2_wa;
    logic [P2AW-1:0] p2_ra,p2_wa;
    logic c1_mem_we,p1_mem_we,c2_mem_we,p2_mem_we;
    packed_row_ram #(.ELEMENT_WIDTH(8),.P(P),.NUM_ROWS(ING),.ADDR_WIDTH(INAW)) input_mem
      (.clk,.we(in_group_we&&!busy),.row_addr(input_ra),.row_in(in_group_data),.row_out(input_q));
    packed_row_ram #(.ELEMENT_WIDTH(8),.P(P),.NUM_ROWS(C1R),.ADDR_WIDTH(C1AW)) c1_mem
      (.clk,.we(c1_mem_we),.row_addr(c1_ra),.row_in(c1_store),.row_out(c1_q));
    packed_row_ram #(.ELEMENT_WIDTH(8),.P(P),.NUM_ROWS(P1R),.ADDR_WIDTH(P1AW)) p1_mem
      (.clk,.we(p1_mem_we),.row_addr(p1_ra),.row_in(p1_store),.row_out(p1_q));
    packed_row_ram #(.ELEMENT_WIDTH(8),.P(P),.NUM_ROWS(C2R),.ADDR_WIDTH(C2AW)) c2_mem
      (.clk,.we(c2_mem_we),.row_addr(c2_ra),.row_in(c2_store),.row_out(c2_q));
    packed_row_ram #(.ELEMENT_WIDTH(8),.P(P),.NUM_ROWS(P2R),.ADDR_WIDTH(P2AW)) p2_mem
      (.clk,.we(p2_mem_we),.row_addr(p2_ra),.row_in(p2_store),.row_out(p2_q));

    logic [$clog2(IH*IW)-1:0] c1_ia;
    assign input_ra=busy ? c1_ia/P : in_group_addr[INAW-1:0];

    logic c1_go,c1_done,c1_busy,c1_we,c1_ppv,c1_ppbusy;
    logic [C1AW-1:0] c1_oa,c1_ppa;
    logic [P-1:0] c1_om,c1_ppm;
    logic signed [P-1:0][31:0] c1_acc,c1_raw;
    logic signed [P-1:0][7:0] c1_ppq;
    logic [LANE_AW-1:0] c1_lane;
    always_ff @(posedge clk) if(state==C1_RUN) c1_lane<=c1_ia%P;
    convLayer #(.IN_H(IH),.IN_W(IW),.IN_C(IC),.OUT_C(C1C),.KERNEL(3),.P(P),
      .W_FILE(C1_W_FILE),.B_FILE(C1_B_FILE)) conv1(.clk,.reset,.start(c1_go),
      .stream_guard(1'b0),.committed_rows('0),
      .in_addr(c1_ia),.in_data(input_q[c1_lane]),.out_group_we(c1_we),
      .out_group_addr(c1_oa),.out_group_mask(c1_om),.out_group_data(c1_acc),
      .done(c1_done),.busy(c1_busy));
    post_proc #(.P(P),.NW(C1AW)) c1_post(.clk,.reset,.in_group_valid(c1_we),
      .in_group_base(c1_oa),.in_group_mask(c1_om),.in_group_data(c1_acc),
      .mult(17'sd1),.shift(6'd0),.out_group_valid(c1_ppv),.out_group_base(c1_ppa),
      .out_group_mask(c1_ppm),.out_group_raw(c1_raw),.out_group_q(c1_ppq),.busy(c1_ppbusy));
    packedRelu #(.P(P),.ELEMENT_WIDTH(8)) c1_relu(.in_data(c1_ppq),.out_data(c1_store));

    logic p1_go,p1_done,p1_busy,p1_we;
    logic [C1AW-1:0] p1_ia;
    logic [P1AW-1:0] p1_oa;
    poolWrapper #(.P(P),.IN_H(C1H),.IN_W(C1W),.CHANNELS(C1C),
      .IN_ADDR_WIDTH(C1AW),.OUT_ADDR_WIDTH(P1AW)) pool1(.clk,.reset,.start(p1_go),
      .busy(p1_busy),.done(p1_done),.in_addr(p1_ia),.in_data(c1_q),
      .out_we(p1_we),.out_addr(p1_oa),.out_data(p1_store));

    logic c2_go,c2_done,c2_busy,c2_we,c2_ppv,c2_ppbusy;
    logic [$clog2(P1H*P1W*C1C)-1:0] c2_ia;
    logic [C2AW-1:0] c2_oa,c2_ppa;
    logic [P-1:0] c2_om,c2_ppm;
    logic signed [P-1:0][31:0] c2_acc,c2_raw;
    logic signed [P-1:0][7:0] c2_ppq;
    logic [P1AW-1:0] c2_src_row;
    logic [LANE_AW-1:0] c2_src_lane_q;
    always_comb begin
      c2_src_row=((c2_ia/C1C)*C1G)+((c2_ia%C1C)/P);
    end
    always_ff @(posedge clk) if(state==C2_RUN) c2_src_lane_q<=(c2_ia%C1C)%P;
    convLayer #(.IN_H(P1H),.IN_W(P1W),.IN_C(C1C),.OUT_C(C2C),.KERNEL(3),.P(P),
      .W_FILE(C2_W_FILE),.B_FILE(C2_B_FILE)) conv2(.clk,.reset,.start(c2_go),
      .stream_guard(1'b0),.committed_rows('0),
      .in_addr(c2_ia),.in_data(p1_q[c2_src_lane_q]),.out_group_we(c2_we),
      .out_group_addr(c2_oa),.out_group_mask(c2_om),.out_group_data(c2_acc),
      .done(c2_done),.busy(c2_busy));
    post_proc #(.P(P),.NW(C2AW)) c2_post(.clk,.reset,.in_group_valid(c2_we),
      .in_group_base(c2_oa),.in_group_mask(c2_om),.in_group_data(c2_acc),
      .mult(17'sd1),.shift(6'd0),.out_group_valid(c2_ppv),.out_group_base(c2_ppa),
      .out_group_mask(c2_ppm),.out_group_raw(c2_raw),.out_group_q(c2_ppq),.busy(c2_ppbusy));
    packedRelu #(.P(P),.ELEMENT_WIDTH(8)) c2_relu(.in_data(c2_ppq),.out_data(c2_store));

    logic p2_go,p2_done,p2_busy,p2_we;
    logic [C2AW-1:0] p2_ia;
    logic [P2AW-1:0] p2_oa;
    poolWrapper #(.P(P),.IN_H(C2H),.IN_W(C2W),.CHANNELS(C2C),
      .IN_ADDR_WIDTH(C2AW),.OUT_ADDR_WIDTH(P2AW)) pool2(.clk,.reset,.start(p2_go),
      .busy(p2_busy),.done(p2_done),.in_addr(p2_ia),.in_data(c2_q),
      .out_we(p2_we),.out_addr(p2_oa),.out_data(p2_store));

    logic fl_go,fl_done,fl_busy,fl_we;
    logic [P2AW-1:0] fl_ia;
    logic [FGAW-1:0] fl_oa;
    logic [P-1:0] fl_im,fl_om;
    logic signed [P-1:0][7:0] fl_data;
    always_comb begin
      fl_im='0;
      for(int i=0;i<P;i++) if(i<C2C-(fl_ia%C2G)*P) fl_im[i]=1'b1;
    end
    flatten_hwc #(.HEIGHT(P2H),.WIDTH(P2W),.CHANNELS(C2C),.P(P)) flatten(
      .clk,.reset,.start(fl_go),.in_addr(fl_ia),.in_data(p2_q),.in_group_mask(fl_im),
      .out_group_we(fl_we),.out_group_addr(fl_oa),.out_group_mask(fl_om),
      .out_group_data(fl_data),.busy(fl_busy),.done(fl_done));

    logic f1_go,f1_done,f1_busy,f1_we;
    logic [HGAW-1:0] f1_oa;
    logic [P-1:0] f1_om;
    logic signed [P-1:0][31:0] f1_raw;
    logic signed [P-1:0][7:0] f1_data;
    mlp_core #(.IN_DIM(FLAT),.OUT_DIM(HIDDEN),.P(P),.RELU(1),
      .W_FILE(FC1_W_FILE),.B_FILE(FC1_B_FILE)) fc1(.clk,.reset,.start(f1_go),
      .in_group_we(fl_we),.in_group_addr(fl_oa),.in_group_mask(fl_om),.in_group_data(fl_data),
      .busy(f1_busy),.done(f1_done),.out_group_we(f1_we),.out_group_addr(f1_oa),
      .out_group_mask(f1_om),.out_group_raw(f1_raw),.out_group_data(f1_data));
    logic f2_go,f2_done,f2_busy,f2_we;
    logic [OGAW-1:0] f2_oa;
    logic [P-1:0] f2_om;
    logic signed [P-1:0][31:0] f2_raw;
    logic signed [P-1:0][7:0] f2_data;
    localparam int LOGIT_GROUPS=(CLASSES+P-1)/P;
    localparam int LOGIT_ROW_W=P*32;
    // Packed registers preserve the combinational output interface without
    // presenting Vivado with an unsupported 3-D RAM pattern.
    logic signed [LOGIT_GROUPS*LOGIT_ROW_W-1:0] logits_flat;
    logic [LOGIT_GROUPS*P-1:0] logit_masks_flat;
    logic signed [31:0] best_logit;
    mlp_core #(.IN_DIM(HIDDEN),.OUT_DIM(CLASSES),.P(P),.RELU(0),
      .W_FILE(FC2_W_FILE),.B_FILE(FC2_B_FILE)) fc2(.clk,.reset,.start(f2_go),
      .in_group_we(f1_we),.in_group_addr(f1_oa),.in_group_mask(f1_om),.in_group_data(f1_data),
      .busy(f2_busy),.done(f2_done),.out_group_we(f2_we),.out_group_addr(f2_oa),
      .out_group_mask(f2_om),.out_group_raw(f2_raw),.out_group_data(f2_data));

    assign c1_mem_we=c1_ppv&&(state==C1_RUN||state==C1_DRAIN);
    assign c1_wa=c1_ppa; assign c1_ra=(state==P1_RUN)?p1_ia:c1_wa;
    assign p1_mem_we=p1_we; assign p1_wa=p1_oa; assign p1_ra=(state==C2_RUN)?c2_src_row:p1_wa;
    assign c2_mem_we=c2_ppv&&(state==C2_RUN||state==C2_DRAIN);
    assign c2_wa=c2_ppa; assign c2_ra=(state==P2_RUN)?p2_ia:c2_wa;
    assign p2_mem_we=p2_we; assign p2_wa=p2_oa; assign p2_ra=(state==FL_RUN)?fl_ia:p2_wa;
    assign c1_go=state==C1_START; assign p1_go=state==P1_START;
    assign c2_go=state==C2_START; assign p2_go=state==P2_START;
    assign fl_go=state==FL_START; assign f1_go=state==F1_START; assign f2_go=state==F2_START;
    assign busy=state!=IDLE && state!=WAIT_LOW;
    assign out_group_data=logits_flat[out_group_addr*LOGIT_ROW_W +: LOGIT_ROW_W];
    assign out_group_mask=logit_masks_flat[out_group_addr*P +: P];

    always_ff @(posedge clk) begin
      if(reset) begin
        state<=IDLE; done<=0; logits_flat<='0; logit_masks_flat<='0;
        best_logit<='0; pred_class<='0;
      end
      else begin
        done<=0;
        if(start) begin best_logit<='0; pred_class<='0; end
        if(f2_we) begin
          logic signed [31:0] next_best;
          logic [3:0] next_class;
          logits_flat[f2_oa*LOGIT_ROW_W +: LOGIT_ROW_W]<=f2_raw;
          logit_masks_flat[f2_oa*P +: P]<=f2_om;
          next_best=best_logit; next_class=pred_class;
          for(int lane=0;lane<P;lane++) begin
            if(f2_om[lane] && (((f2_oa==0)&&(lane==0)) ||
                ($signed(f2_raw[lane])>next_best))) begin
              next_best=f2_raw[lane]; next_class=4'(f2_oa*P+lane);
            end
          end
          best_logit<=next_best; pred_class<=next_class;
        end
        case(state)
          IDLE:if(start)state<=C1_START; C1_START:state<=C1_RUN;
          C1_RUN:if(c1_done)state<=C1_DRAIN; C1_DRAIN:if(!c1_ppbusy)state<=P1_START;
          P1_START:state<=P1_RUN; P1_RUN:if(p1_done)state<=C2_START;
          C2_START:state<=C2_RUN; C2_RUN:if(c2_done)state<=C2_DRAIN;
          C2_DRAIN:if(!c2_ppbusy)state<=P2_START; P2_START:state<=P2_RUN;
          P2_RUN:if(p2_done)state<=FL_START; FL_START:state<=FL_RUN;
          FL_RUN:if(fl_done)state<=F1_START; F1_START:state<=F1_RUN;
          F1_RUN:if(f1_done)state<=F2_START; F2_START:state<=F2_RUN;
          F2_RUN:if(f2_done)state<=FINISH; FINISH:begin done<=1;state<=WAIT_LOW;end
          WAIT_LOW:if(!start)state<=IDLE; default:state<=IDLE;
        endcase
      end
    end
endmodule
