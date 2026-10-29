// Line-buffered audio CNN with concurrent convolutions and fused pooling.
module audioCNN #(
    parameter int P=16, C1_K_PAR=3, C2_K_PAR=3,
    parameter int IN_GROUP_AW=(((4000+P-1)/P)>1)?$clog2((4000+P-1)/P):1,
    parameter int OUT_GROUP_AW=(((10+P-1)/P)>1)?$clog2((10+P-1)/P):1,
    parameter C1_W_FILE="", C1_B_FILE="", C2_W_FILE="", C2_B_FILE="",
    parameter FC1_W_FILE="", FC1_B_FILE="", FC2_W_FILE="", FC2_B_FILE=""
)(
    input logic clk,reset,start,in_group_we,
    input logic [IN_GROUP_AW-1:0] in_group_addr,
    input logic [P-1:0] in_group_mask,
    input logic signed [P-1:0][7:0] in_group_data,
    input logic [OUT_GROUP_AW-1:0] out_group_addr,
    output logic signed [P-1:0][31:0] out_group_data,
    output logic [P-1:0] out_group_mask,
    output logic [3:0] pred_class,
    output logic busy,done
);
    localparam int C1C=8,C2C=16,PC1=(P<8)?P:8,PC2=(P<16)?P:16;
    localparam int PF1=(P<64)?P:64,PF2=(P<10)?P:10;
    localparam int G1=(C1C+PC1-1)/PC1,G2=(C2C+PC2-1)/PC2;
    localparam int ING=(4000+P-1)/P,P1R=19*49*G1,P2R=8*23*G2;
    localparam int INAW=(ING>1)?$clog2(ING):1,P1AW=(P1R>1)?$clog2(P1R):1;
    localparam int P2AW=(P2R>1)?$clog2(P2R):1;
    localparam int C1AW=(38*98*G1>1)?$clog2(38*98*G1):1;
    localparam int C2AW=(17*47*G2>1)?$clog2(17*47*G2):1;
    localparam int FGAW=((2944+PC2-1)/PC2>1)?$clog2((2944+PC2-1)/PC2):1;
    localparam int HGAW=((64+PF1-1)/PF1>1)?$clog2((64+PF1-1)/PF1):1;
    localparam int OGAW=((10+PF2-1)/PF2>1)?$clog2((10+PF2-1)/PF2):1;
    typedef enum logic [3:0] {IDLE,CONV_START,CONV_RUN,CONV_DRAIN,
      FL_START,FL_RUN,F1_START,F1_RUN,F2_START,F2_RUN,FINISH,WAIT_LOW} state_t;
    state_t state;
    assign busy=(state!=IDLE && state!=WAIT_LOW);

    logic [INAW-1:0] c1_row_addr,input_ra;
    logic signed [P-1:0][7:0] input_q;
    assign input_ra=busy ? c1_row_addr : in_group_addr[INAW-1:0];
    packed_row_ram #(.ELEMENT_WIDTH(8),.P(P),.NUM_ROWS(ING),.ADDR_WIDTH(INAW)) input_mem (
      .clk,.we(in_group_we&&!busy),.row_addr(input_ra),.row_in(in_group_data),.row_out(input_q));

    logic c1_go,c1_done,c1_busy,c1_we,c1_ppv,c1_ppbusy;
    logic [C1AW-1:0] c1_oa,c1_ppa;
    logic [PC1-1:0] c1_om,c1_ppm;
    logic signed [PC1-1:0][31:0] c1_acc,c1_raw;
    logic signed [PC1-1:0][7:0] c1_ppq,c1_relu_data;
    convLayer #(.IN_H(40),.IN_W(100),.IN_C(1),.OUT_C(C1C),.KERNEL(3),
      .P(PC1),.K_PAR(C1_K_PAR),.LINE_BUF(1'b1),.IN_P(P),
      .W_FILE(C1_W_FILE),.B_FILE(C1_B_FILE)) conv1 (
      .clk,.reset,.start(c1_go),.stream_guard(1'b0),.committed_rows('0),
      .in_addr(),.in_data('0),.in_row_addr(c1_row_addr),.in_row_data(input_q),
      .out_group_we(c1_we),.out_group_addr(c1_oa),.out_group_mask(c1_om),
      .out_group_data(c1_acc),.done(c1_done),.busy(c1_busy));
    post_proc #(.P(PC1),.NW(C1AW),.MULT_IS_ONE(1'b1)) c1_post (
      .clk,.reset,.in_group_valid(c1_we),.in_group_base(c1_oa),.in_group_mask(c1_om),
      .in_group_data(c1_acc),.mult(17'sd1),.shift(6'd0),
      .out_group_valid(c1_ppv),.out_group_base(c1_ppa),.out_group_mask(c1_ppm),
      .out_group_raw(c1_raw),.out_group_q(c1_ppq),.busy(c1_ppbusy));
    packedRelu #(.P(PC1),.ELEMENT_WIDTH(8)) c1_relu (
      .in_data(c1_ppq),.out_data(c1_relu_data));

    logic p1_mem_we,p1_busy;
    logic [P1AW-1:0] p1_wa,c2_row_addr;
    logic [P1AW:0] p1_committed;
    logic signed [PC1-1:0][7:0] p1_store,p1_q;
    pool_stream #(.P(PC1),.IN_H(38),.IN_W(98),.GROUPS(G1),.OUT_AW(P1AW)) pool1 (
      .clk,.reset,.start(c1_go),.in_valid(c1_ppv),.in_data(c1_relu_data),
      .out_we(p1_mem_we),.out_addr(p1_wa),.out_data(p1_store),.busy(p1_busy));
    packed_row_ram_rw #(.ELEMENT_WIDTH(8),.P(PC1),.NUM_ROWS(P1R),.ADDR_WIDTH(P1AW)) p1_mem (
      .clk,.we(p1_mem_we),.write_addr(p1_wa),.row_in(p1_store),
      .read_addr(c2_row_addr),.row_out(p1_q));
    always_ff @(posedge clk) begin
      if (reset || c1_go) p1_committed<='0;
      else if (p1_mem_we) p1_committed<=p1_committed+1'b1;
    end

    logic c2_go,c2_done,c2_busy,c2_we,c2_ppv,c2_ppbusy;
    logic [C2AW-1:0] c2_oa,c2_ppa;
    logic [PC2-1:0] c2_om,c2_ppm;
    logic signed [PC2-1:0][31:0] c2_acc,c2_raw;
    logic signed [PC2-1:0][7:0] c2_ppq,c2_relu_data;
    convLayer #(.IN_H(19),.IN_W(49),.IN_C(C1C),.OUT_C(C2C),.KERNEL(3),
      .P(PC2),.K_PAR(C2_K_PAR),.LINE_BUF(1'b1),.IN_P(PC1),
      .W_FILE(C2_W_FILE),.B_FILE(C2_B_FILE)) conv2 (
      .clk,.reset,.start(c2_go),.stream_guard(1'b1),.committed_rows(p1_committed),
      .in_addr(),.in_data('0),.in_row_addr(c2_row_addr),.in_row_data(p1_q),
      .out_group_we(c2_we),.out_group_addr(c2_oa),.out_group_mask(c2_om),
      .out_group_data(c2_acc),.done(c2_done),.busy(c2_busy));
    post_proc #(.P(PC2),.NW(C2AW),.MULT_IS_ONE(1'b1)) c2_post (
      .clk,.reset,.in_group_valid(c2_we),.in_group_base(c2_oa),.in_group_mask(c2_om),
      .in_group_data(c2_acc),.mult(17'sd1),.shift(6'd0),
      .out_group_valid(c2_ppv),.out_group_base(c2_ppa),.out_group_mask(c2_ppm),
      .out_group_raw(c2_raw),.out_group_q(c2_ppq),.busy(c2_ppbusy));
    packedRelu #(.P(PC2),.ELEMENT_WIDTH(8)) c2_relu (
      .in_data(c2_ppq),.out_data(c2_relu_data));

    logic p2_mem_we,p2_busy;
    logic [P2AW-1:0] p2_wa,p2_ra,fl_ia;
    logic signed [PC2-1:0][7:0] p2_store,p2_q;
    pool_stream #(.P(PC2),.IN_H(17),.IN_W(47),.GROUPS(G2),.OUT_AW(P2AW)) pool2 (
      .clk,.reset,.start(c2_go),.in_valid(c2_ppv),.in_data(c2_relu_data),
      .out_we(p2_mem_we),.out_addr(p2_wa),.out_data(p2_store),.busy(p2_busy));
    assign p2_ra=(state==FL_RUN) ? fl_ia : p2_wa;
    packed_row_ram #(.ELEMENT_WIDTH(8),.P(PC2),.NUM_ROWS(P2R),.ADDR_WIDTH(P2AW)) p2_mem (
      .clk,.we(p2_mem_we),.row_addr(p2_ra),.row_in(p2_store),.row_out(p2_q));

    logic fl_go,fl_done,fl_busy,fl_we;
    logic [FGAW-1:0] fl_oa;
    logic [PC2-1:0] fl_im,fl_om;
    logic signed [PC2-1:0][7:0] fl_data;
    always_comb begin
      fl_im='0;
      for (int i=0;i<PC2;i++) if (i<C2C-(fl_ia%G2)*PC2) fl_im[i]=1'b1;
    end
    flatten_hwc #(.HEIGHT(8),.WIDTH(23),.CHANNELS(C2C),.P(PC2)) flatten (
      .clk,.reset,.start(fl_go),.in_addr(fl_ia),.in_data(p2_q),.in_group_mask(fl_im),
      .out_group_we(fl_we),.out_group_addr(fl_oa),.out_group_mask(fl_om),
      .out_group_data(fl_data),.busy(fl_busy),.done(fl_done));

    logic f1_go,f1_done,f1_busy,f1_we;
    logic [HGAW-1:0] f1_oa;
    logic [PF1-1:0] f1_om;
    logic signed [PF1-1:0][31:0] f1_raw;
    logic signed [PF1-1:0][7:0] f1_data;
    mlp_core #(.IN_DIM(2944),.OUT_DIM(64),.P(PF1),.IN_P(PC2),.RELU(1),
      .W_FILE(FC1_W_FILE),.B_FILE(FC1_B_FILE)) fc1 (
      .clk,.reset,.start(f1_go),.in_group_we(fl_we),.in_group_addr(fl_oa),
      .in_group_mask(fl_om),.in_group_data(fl_data),.busy(f1_busy),.done(f1_done),
      .out_group_we(f1_we),.out_group_addr(f1_oa),.out_group_mask(f1_om),
      .out_group_raw(f1_raw),.out_group_data(f1_data));
    logic f2_go,f2_done,f2_busy,f2_we;
    logic [OGAW-1:0] f2_oa;
    logic [PF2-1:0] f2_om;
    logic signed [PF2-1:0][31:0] f2_raw;
    logic signed [PF2-1:0][7:0] f2_data;
    mlp_core #(.IN_DIM(64),.OUT_DIM(10),.P(PF2),.IN_P(PF1),.RELU(0),
      .W_FILE(FC2_W_FILE),.B_FILE(FC2_B_FILE)) fc2 (
      .clk,.reset,.start(f2_go),.in_group_we(f1_we),.in_group_addr(f1_oa),
      .in_group_mask(f1_om),.in_group_data(f1_data),.busy(f2_busy),.done(f2_done),
      .out_group_we(f2_we),.out_group_addr(f2_oa),.out_group_mask(f2_om),
      .out_group_raw(f2_raw),.out_group_data(f2_data));

    logic signed [319:0] logits_flat;
    logic [9:0] logits_valid;
    logic signed [31:0] best_logit;
    assign out_group_data = logits_flat >> (out_group_addr*P*32);
    assign out_group_mask = logits_valid >> (out_group_addr*P);
    logic c1_done_seen,c2_done_seen;
    assign c1_go=(state==CONV_START);
    assign c2_go=(state==CONV_START);
    assign fl_go=(state==FL_START);
    assign f1_go=(state==F1_START);
    assign f2_go=(state==F2_START);
    always_ff @(posedge clk) begin
      if (reset) begin
        state<=IDLE;done<=0;c1_done_seen<=0;c2_done_seen<=0;
        logits_flat<='0;logits_valid<='0;best_logit<='0;pred_class<='0;
      end else begin
        done<=0;
        if (c1_go) begin c1_done_seen<=0;c2_done_seen<=0; end
        else begin
          if (c1_done) c1_done_seen<=1;
          if (c2_done) c2_done_seen<=1;
        end
        if (f2_go) begin
          logits_flat<='0;logits_valid<='0;best_logit<='0;pred_class<='0;
        end else if (f2_we) begin
          logic signed [31:0] next_best;
          logic [3:0] next_class;
          next_best=best_logit;next_class=pred_class;
          for (int lane=0;lane<PF2;lane++) if (f2_om[lane]) begin
            logits_flat[(f2_oa*PF2+lane)*32 +: 32]<=f2_raw[lane];
            logits_valid[f2_oa*PF2+lane]<=1'b1;
            if ((f2_oa==0 && lane==0) || $signed(f2_raw[lane])>next_best) begin
              next_best=f2_raw[lane];next_class=4'(f2_oa*PF2+lane);
            end
          end
          best_logit<=next_best;pred_class<=next_class;
        end
        case (state)
          IDLE: if (start) state<=CONV_START;
          CONV_START: state<=CONV_RUN;
          CONV_RUN: if ((c1_done_seen||c1_done)&&(c2_done_seen||c2_done)) state<=CONV_DRAIN;
          CONV_DRAIN: if (!c1_ppbusy && !c2_ppbusy && !p1_busy && !p2_busy &&
                          !p1_mem_we && !p2_mem_we) state<=FL_START;
          FL_START: state<=FL_RUN;
          FL_RUN: if (fl_done) state<=F1_START;
          F1_START: state<=F1_RUN;
          F1_RUN: if (f1_done) state<=F2_START;
          F2_START: state<=F2_RUN;
          F2_RUN: if (f2_done) state<=FINISH;
          FINISH: begin done<=1;state<=WAIT_LOW;end
          WAIT_LOW: if (!start) state<=IDLE;
          default: state<=IDLE;
        endcase
      end
    end
endmodule
