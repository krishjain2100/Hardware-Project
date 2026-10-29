// Continuous ordered audio stream with independent convolution cursors and a serial FC tail.
// Each activation boundary shares one read/write RAM across reusable sample slots.
module audioCNN #(
    parameter int P=16, C1_K_PAR=3, C2_K_PAR=3,
    parameter int IMAGE_SLOTS=3, MEMORY_OPT=2,
    parameter bit OUTPUT_BACKPRESSURE=1'b0,
    parameter int C1_SHIFT=0, C2_SHIFT=0, FC1_SHIFT=0,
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
    output logic busy,done,input_ready,result_valid,
    input logic result_ready,
    output logic [31:0] result_id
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
    assign done=(state==FINISH);
    localparam int BANK_AW=(IMAGE_SLOTS>1)?$clog2(IMAGE_SLOTS):1;
    localparam B_STYLE=(MEMORY_OPT>=1)?"distributed":"block";
    localparam SMALL_W_STYLE=(MEMORY_OPT>=2)?"distributed":"block";
    initial if (IMAGE_SLOTS<2) $fatal(1,"audioCNN requires at least two slots");
    function automatic [BANK_AW-1:0] next_bank(input [BANK_AW-1:0] bank);
      next_bank=(bank==IMAGE_SLOTS-1)?'0:bank+1'b1;
    endfunction
    logic [BANK_AW-1:0] write_bank,c1_next,c2_next,tail_next,c1_bank,c2_bank,tail_bank;
    logic [IMAGE_SLOTS-1:0] allocated,c1_pending,c2_pending,tail_pending;
    assign busy=|allocated;   // after its declaration
    logic [31:0] sample_ids[IMAGE_SLOTS];
    logic [31:0] accept_id;
    logic accept,retire,c1_running,c2_running,c1_seen,c2_seen,c1_drained,c2_drained;
    assign input_ready=!reset && !allocated[write_bank];
    assign accept=start && input_ready;
    assign result_valid=(state==FINISH || state==WAIT_LOW);
    assign retire=result_valid && (!OUTPUT_BACKPRESSURE || result_ready);

    logic [INAW-1:0] c1_row_addr;
    logic signed [P-1:0][7:0] input_q;
    packed_row_ram_rw #(.ELEMENT_WIDTH(8),.P(P),.NUM_ROWS(IMAGE_SLOTS*(1<<INAW)),.ADDR_WIDTH(INAW+BANK_AW)) input_mem (
      .clk,.we(in_group_we && input_ready),.write_addr({write_bank,in_group_addr}),
      .row_in(in_group_data),.read_addr({c1_bank,c1_row_addr}),.row_out(input_q));

    logic c1_go,c1_done,c1_busy,c1_we,c1_ppv,c1_ppbusy;
    logic [C1AW-1:0] c1_oa,c1_ppa;
    logic [PC1-1:0] c1_om,c1_ppm;
    logic signed [PC1-1:0][31:0] c1_acc,c1_raw;
    logic signed [PC1-1:0][7:0] c1_ppq,c1_relu_data;
    convLayer #(.IN_H(40),.IN_W(100),.IN_C(1),.OUT_C(C1C),.KERNEL(3),
      .P(PC1),.K_PAR(C1_K_PAR),.LINE_BUF(1'b1),.IN_P(P),
      .W_MEMORY_STYLE(SMALL_W_STYLE),.B_MEMORY_STYLE(B_STYLE),
      .W_FILE(C1_W_FILE),.B_FILE(C1_B_FILE)) conv1 (
      .clk,.reset,.start(c1_go),.stream_guard(1'b0),.committed_rows('0),
      .in_addr(),.in_data('0),.in_row_addr(c1_row_addr),.in_row_data(input_q),
      .out_group_we(c1_we),.out_group_addr(c1_oa),.out_group_mask(c1_om),
      .out_group_data(c1_acc),.done(c1_done),.busy(c1_busy));
    post_proc #(.P(PC1),.NW(C1AW),.MULT_IS_ONE(1'b1)) c1_post (
      .clk,.reset,.in_group_valid(c1_we),.in_group_base(c1_oa),.in_group_mask(c1_om),
      .in_group_data(c1_acc),.mult(17'sd1),.shift(6'(C1_SHIFT)),
      .out_group_valid(c1_ppv),.out_group_base(c1_ppa),.out_group_mask(c1_ppm),
      .out_group_raw(c1_raw),.out_group_q(c1_ppq),.busy(c1_ppbusy));
    packedRelu #(.P(PC1),.ELEMENT_WIDTH(8)) c1_relu (
      .in_data(c1_ppq),.out_data(c1_relu_data));

    logic p1_mem_we,p1_busy;
    logic [P1AW-1:0] p1_wa,c2_row_addr;
    logic [P1AW:0] p1_committed[IMAGE_SLOTS];
    logic signed [PC1-1:0][7:0] p1_store,p1_q;
    pool_stream #(.P(PC1),.IN_H(38),.IN_W(98),.GROUPS(G1),.OUT_AW(P1AW)) pool1 (
      .clk,.reset,.start(c1_go),.in_valid(c1_ppv),.in_data(c1_relu_data),
      .out_we(p1_mem_we),.out_addr(p1_wa),.out_data(p1_store),.busy(p1_busy));
    packed_row_ram_rw #(.ELEMENT_WIDTH(8),.P(PC1),.NUM_ROWS(IMAGE_SLOTS*(1<<P1AW)),.ADDR_WIDTH(P1AW+BANK_AW)) p1_mem (
      .clk,.we(p1_mem_we),.write_addr({c1_bank,p1_wa}),.row_in(p1_store),
      .read_addr({c2_bank,c2_row_addr}),.row_out(p1_q));
    for(genvar b=0;b<IMAGE_SLOTS;b++) begin : g_committed
      always_ff @(posedge clk) begin
        if (reset) p1_committed[b]<='0;
        else if(c1_go && c1_next==b) p1_committed[b]<='0;
        else if(p1_mem_we && c1_bank==b) p1_committed[b]<=p1_committed[b]+1'b1;
      end
    end

    logic c2_go,c2_done,c2_busy,c2_we,c2_ppv,c2_ppbusy;
    logic [C2AW-1:0] c2_oa,c2_ppa;
    logic [PC2-1:0] c2_om,c2_ppm;
    logic signed [PC2-1:0][31:0] c2_acc,c2_raw;
    logic signed [PC2-1:0][7:0] c2_ppq,c2_relu_data;
    convLayer #(.IN_H(19),.IN_W(49),.IN_C(C1C),.OUT_C(C2C),.KERNEL(3),
      .P(PC2),.K_PAR(C2_K_PAR),.LINE_BUF(1'b1),.IN_P(PC1),
      .W_MEMORY_STYLE(SMALL_W_STYLE),.B_MEMORY_STYLE(B_STYLE),
      .W_FILE(C2_W_FILE),.B_FILE(C2_B_FILE)) conv2 (
      .clk,.reset,.start(c2_go),.stream_guard(1'b1),.committed_rows(p1_committed[c2_bank]),
      .in_addr(),.in_data('0),.in_row_addr(c2_row_addr),.in_row_data(p1_q),
      .out_group_we(c2_we),.out_group_addr(c2_oa),.out_group_mask(c2_om),
      .out_group_data(c2_acc),.done(c2_done),.busy(c2_busy));
    post_proc #(.P(PC2),.NW(C2AW),.MULT_IS_ONE(1'b1)) c2_post (
      .clk,.reset,.in_group_valid(c2_we),.in_group_base(c2_oa),.in_group_mask(c2_om),
      .in_group_data(c2_acc),.mult(17'sd1),.shift(6'(C2_SHIFT)),
      .out_group_valid(c2_ppv),.out_group_base(c2_ppa),.out_group_mask(c2_ppm),
      .out_group_raw(c2_raw),.out_group_q(c2_ppq),.busy(c2_ppbusy));
    packedRelu #(.P(PC2),.ELEMENT_WIDTH(8)) c2_relu (
      .in_data(c2_ppq),.out_data(c2_relu_data));

    logic p2_mem_we,p2_busy;
    logic [P2AW-1:0] p2_wa,fl_ia;
    logic signed [PC2-1:0][7:0] p2_store,p2_q;
    pool_stream #(.P(PC2),.IN_H(17),.IN_W(47),.GROUPS(G2),.OUT_AW(P2AW)) pool2 (
      .clk,.reset,.start(c2_go),.in_valid(c2_ppv),.in_data(c2_relu_data),
      .out_we(p2_mem_we),.out_addr(p2_wa),.out_data(p2_store),.busy(p2_busy));
    packed_row_ram_rw #(.ELEMENT_WIDTH(8),.P(PC2),.NUM_ROWS(IMAGE_SLOTS*(1<<P2AW)),.ADDR_WIDTH(P2AW+BANK_AW)) p2_mem (
      .clk,.we(p2_mem_we),.write_addr({c2_bank,p2_wa}),.row_in(p2_store),
      .read_addr({tail_bank,fl_ia}),.row_out(p2_q));

    logic fl_go,fl_done,fl_busy,fl_we;
    logic [FGAW-1:0] fl_oa;
    logic [PC2-1:0] fl_im,fl_om;
    logic signed [PC2-1:0][7:0] fl_data;
    always_comb begin
      fl_im='0;
      for (int i=0;i<PC2;i++) if (i<C2C-(fl_ia%G2)*PC2) fl_im[i]=1'b1;
    end
    // With no padding lanes, pooled HWC words already match FC1 input packing.
    // Copy one synchronous RAM word/cycle instead of scanning each byte.
    generate if ((C2C % PC2)==0) begin : g_copy
      logic active,valid;
      logic [FGAW-1:0] read_index,write_index;
      assign fl_ia=read_index;
      assign fl_we=valid;
      assign fl_oa=write_index;
      assign fl_om='1;
      assign fl_data=p2_q;
      assign fl_busy=active || valid;
      always_ff @(posedge clk) begin
        if(reset) begin active<=0;valid<=0;fl_done<=0;read_index<=0;write_index<=0;end
        else begin
          fl_done<=0;
          if(fl_go) begin active<=1;valid<=0;read_index<=0;end
          else begin
            valid<=active;
            write_index<=read_index;
            if(active) begin
              if(read_index==P2R-1) active<=0;
              else read_index<=read_index+1'b1;
            end
            if(valid && write_index==P2R-1) fl_done<=1;
          end
        end
      end
    end else begin : g_flatten
    flatten_hwc #(.HEIGHT(8),.WIDTH(23),.CHANNELS(C2C),.P(PC2)) flatten (
      .clk,.reset,.start(fl_go),.in_addr(fl_ia),.in_data(p2_q),.in_group_mask(fl_im),
      .out_group_we(fl_we),.out_group_addr(fl_oa),.out_group_mask(fl_om),
      .out_group_data(fl_data),.busy(fl_busy),.done(fl_done));
    end endgenerate

    logic f1_go,f1_done,f1_busy,f1_we;
    logic [HGAW-1:0] f1_oa;
    logic [PF1-1:0] f1_om;
    logic signed [PF1-1:0][31:0] f1_raw;
    logic signed [PF1-1:0][7:0] f1_data;
    mlp_core #(.IN_DIM(2944),.OUT_DIM(64),.SHIFT(6'(FC1_SHIFT)),.P(PF1),.IN_P(PC2),.RELU(1),
      .B_MEMORY_STYLE(B_STYLE),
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
      .W_MEMORY_STYLE(SMALL_W_STYLE),.B_MEMORY_STYLE(B_STYLE),.IN_MEMORY_STYLE(B_STYLE),
      .W_FILE(FC2_W_FILE),.B_FILE(FC2_B_FILE)) fc2 (
      .clk,.reset,.start(f2_go),.in_group_we(f1_we),.in_group_addr(f1_oa),
      .in_group_mask(f1_om),.in_group_data(f1_data),.busy(f2_busy),.done(f2_done),
      .out_group_we(f2_we),.out_group_addr(f2_oa),.out_group_mask(f2_om),
      .out_group_raw(f2_raw),.out_group_data(f2_data));

    logic group_max_valid;
    logic signed [31:0] group_max_value;
    logic [((PF2>1)?$clog2(PF2):1)-1:0] group_max_lane;
    argmax_tree #(.LANES(PF2)) output_max (
      .values(f2_raw),.mask(f2_om),.valid(group_max_valid),
      .value(group_max_value),.index(group_max_lane));

    logic signed [319:0] logits_flat;
    logic [9:0] logits_valid;
    logic signed [31:0] best_logit;
    assign out_group_data = logits_flat >> (out_group_addr*P*32);
    assign out_group_mask = logits_valid >> (out_group_addr*P);
    assign c1_go=!reset && !c1_running && c1_pending[c1_next];
    assign c2_go=!reset && !c2_running && c2_pending[c2_next];
    assign c1_drained=c1_running && c1_seen && !c1_busy && !c1_ppbusy && !p1_busy;
    assign c2_drained=c2_running && c2_seen && !c2_busy && !c2_ppbusy && !p2_busy;
    assign fl_go=(state==FL_START);
    assign f1_go=(state==F1_START);
    assign f2_go=(state==F2_START);
    always_ff @(posedge clk) begin
      if(reset) begin
        allocated<='0;c1_pending<='0;c2_pending<='0;tail_pending<='0;
        write_bank<=0;c1_next<=0;c2_next<=0;tail_next<=0;c1_bank<=0;c2_bank<=0;tail_bank<=0;
        c1_running<=0;c2_running<=0;c1_seen<=0;c2_seen<=0;accept_id<=0;result_id<=0;
        for(int b=0;b<IMAGE_SLOTS;b++)sample_ids[b]<=0;
      end else begin
        if(accept) begin
          allocated[write_bank]<=1;c1_pending[write_bank]<=1;sample_ids[write_bank]<=accept_id;
          accept_id<=accept_id+1'b1;write_bank<=next_bank(write_bank);
        end
        if(c1_go) begin
          c1_pending[c1_next]<=0;c2_pending[c1_next]<=1;c1_bank<=c1_next;c1_next<=next_bank(c1_next);
          c1_running<=1;c1_seen<=0;
        end
        if(c1_done)c1_seen<=1;
        if(c1_drained)c1_running<=0;
        if(c2_go) begin
          c2_pending[c2_next]<=0;c2_bank<=c2_next;c2_next<=next_bank(c2_next);
          c2_running<=1;c2_seen<=0;
        end
        if(c2_done)c2_seen<=1;
        if(c2_drained) begin c2_running<=0;tail_pending[c2_bank]<=1;end
        if(state==IDLE && tail_pending[tail_next]) begin
          tail_bank<=tail_next;result_id<=sample_ids[tail_next];tail_pending[tail_next]<=0;tail_next<=next_bank(tail_next);
        end
        if(retire)allocated[tail_bank]<=0;
      end
    end
    // synthesis translate_off
    always @(posedge clk) if(!reset) begin
      if(p1_mem_we && (!allocated[c1_bank] || {1'b0,p1_wa}!==p1_committed[c1_bank]))
        $fatal(1,"Audio Pool1 ownership/watermark");
      if(p2_mem_we && !allocated[c2_bank])$fatal(1,"Audio Pool2 write to free slot");
      if(retire && !allocated[tail_bank])$fatal(1,"Audio retirement of free slot");
    end
    // synthesis translate_on
    always_ff @(posedge clk) begin
      if (reset) begin
        state<=IDLE;
        logits_flat<='0;logits_valid<='0;best_logit<='0;pred_class<='0;
      end else begin
        if (f2_go) begin
          logits_flat<='0;logits_valid<='0;best_logit<='0;pred_class<='0;
        end else if (f2_we) begin
          for (int lane=0;lane<PF2;lane++) if (f2_om[lane]) begin
            logits_flat[(f2_oa*PF2+lane)*32 +: 32]<=f2_raw[lane];
            logits_valid[f2_oa*PF2+lane]<=1'b1;
          end
          if(group_max_valid && (f2_oa==0 || $signed(group_max_value)>best_logit)) begin
            best_logit<=group_max_value;
            pred_class<=4'(f2_oa*PF2+group_max_lane);
          end
        end
        case (state)
          IDLE: if (tail_pending[tail_next]) state<=FL_START;
          FL_START: state<=FL_RUN;
          FL_RUN: if (fl_done) state<=F1_START;
          F1_START: state<=F1_RUN;
          F1_RUN: if (f1_done) state<=F2_START;
          F2_START: state<=F2_RUN;
          F2_RUN: if (f2_done) state<=FINISH;
          FINISH,WAIT_LOW: if(retire)state<=IDLE;else state<=WAIT_LOW;
          default: state<=IDLE;
        endcase
      end
    end
endmodule
