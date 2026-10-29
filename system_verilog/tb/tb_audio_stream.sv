`timescale 1ns/1ps
module tb_audio_stream #(
  parameter int P=16,C1_K_PAR=3,C2_K_PAR=3,IMAGE_SLOTS=3,MEMORY_OPT=2,
  parameter int C1_SHIFT=0,C2_SHIFT=0,FC1_SHIFT=0,IMAGES=12,STALL=0,RESET_MID=0,
  parameter ROM_DIR="system_verilog/mem/audio/stream"
);
  localparam int ING=(4000+P-1)/P,IAW=$clog2(ING),OG=(10+P-1)/P,OAW=(OG>1)?$clog2(OG):1;
  localparam int PC1=(P<8)?P:8,PC2=(P<16)?P:16;
  localparam int P1R=19*49*((8+PC1-1)/PC1),P2R=8*23*((16+PC2-1)/PC2);
  logic clk=0,reset=1,start=0,in_group_we=0,result_ready=0;
  logic [IAW-1:0] in_group_addr=0;
  logic [OAW-1:0] out_group_addr=0;
  logic [P-1:0] in_group_mask='1,out_group_mask;
  logic signed [P-1:0][7:0] in_group_data=0;
  logic signed [P-1:0][31:0] out_group_data;
  logic [3:0] pred_class;
  logic busy,done,input_ready,result_valid;
  logic [31:0] result_id;
  logic [P*8-1:0] inputs[IMAGES*ING];
  logic [P*32-1:0] expected[IMAGES*OG];
  logic [PC1*8-1:0] expected_p1[IMAGES*P1R];
  logic [PC2*8-1:0] expected_p2[IMAGES*P2R];
  integer ticks=0,p1_count=0,p2_count=0,received=0,first_tick=0,last_done=0,overlap=0,tail_overlap=0;
  integer accepted_tick[IMAGES];
  bit checking=0;
  always #5 clk=~clk;
`ifdef AUDIO_BASELINE
  assign input_ready=!reset && !busy;
  assign result_valid=done;
  assign result_id=received;
`endif
  audioCNN #(.P(P),.C1_K_PAR(C1_K_PAR),.C2_K_PAR(C2_K_PAR),
    .C1_SHIFT(C1_SHIFT),.C2_SHIFT(C2_SHIFT),.FC1_SHIFT(FC1_SHIFT),
`ifndef AUDIO_BASELINE
    .IMAGE_SLOTS(IMAGE_SLOTS),.MEMORY_OPT(MEMORY_OPT),.OUTPUT_BACKPRESSURE(1),
`endif
    .C1_W_FILE({ROM_DIR,"/audio_c1_weights.hex"}),.C1_B_FILE({ROM_DIR,"/audio_c1_bias.hex"}),
    .C2_W_FILE({ROM_DIR,"/audio_c2_weights.hex"}),.C2_B_FILE({ROM_DIR,"/audio_c2_bias.hex"}),
    .FC1_W_FILE({ROM_DIR,"/audio_fc1_weights.hex"}),.FC1_B_FILE({ROM_DIR,"/audio_fc1_bias.hex"}),
    .FC2_W_FILE({ROM_DIR,"/audio_fc2_weights.hex"}),.FC2_B_FILE({ROM_DIR,"/audio_fc2_bias.hex"})) dut(.*);
  always @(posedge clk) begin
    if(reset)begin ticks<=0;p1_count=0;p2_count=0;overlap<=0;tail_overlap<=0;end
    else begin
      ticks<=ticks+1;
      if(ticks>(IMAGES+3)*300000)$fatal(1,"timeout");
`ifndef AUDIO_BASELINE
      if(dut.c1_busy && dut.c2_busy && dut.c1_bank!=dut.c2_bank)overlap<=overlap+1;
      if(dut.f1_busy && ((dut.c1_busy && dut.c1_bank!=dut.tail_bank) ||
                        (dut.c2_busy && dut.c2_bank!=dut.tail_bank)))tail_overlap<=tail_overlap+1;
`endif
      if(checking && dut.p1_mem_we) begin
        if(p1_count>=IMAGES*P1R || dut.p1_wa!==p1_count%P1R || dut.p1_store!==expected_p1[p1_count])
          $fatal(1,"Pool1 mismatch index=%0d addr=%0d got=%h expected=%h",p1_count,dut.p1_wa,dut.p1_store,expected_p1[p1_count]);
        p1_count++;
      end
      if(checking && dut.p2_mem_we) begin
        if(p2_count>=IMAGES*P2R || dut.p2_wa!==p2_count%P2R || dut.p2_store!==expected_p2[p2_count])
          $fatal(1,"Pool2 mismatch index=%0d",p2_count);
        p2_count++;
      end
    end
  end
  task automatic send_sample(input integer id);
    while(!input_ready)@(negedge clk);
    for(integer i=0;i<ING;i++) begin
      @(negedge clk);in_group_we=1;in_group_addr=IAW'(i);in_group_data=inputs[id*ING+i];
      if(STALL && i%43==0)begin @(negedge clk);in_group_we=0;repeat(2)@(negedge clk);end
    end
    @(negedge clk);in_group_we=0;start=1;
    @(negedge clk);start=0;accepted_tick[id]=ticks;
    if(id==0)first_tick=ticks;
  endtask
  task automatic receive_sample(input integer id);
    integer best,completed;
    logic signed [31:0] best_value;
    logic [319:0] held;
    logic [3:0] held_class;
    while(!result_valid)@(negedge clk);
    completed=ticks;
    if(result_id!==id)$fatal(1,"ID got %0d expected %0d",result_id,id);
    held=dut.logits_flat;held_class=pred_class;
    if(STALL && id%3==0) begin
      repeat(70000) begin
        @(negedge clk);
        if(!result_valid || result_id!==id || held!==dut.logits_flat || held_class!==pred_class)
          $fatal(1,"unstable stalled output");
      end
    end
    best=-1;best_value=0;
    for(integer g=0;g<OG;g++) begin
      out_group_addr=OAW'(g);#1;
      for(integer lane=0;lane<P;lane++)if(g*P+lane<10)begin
        if(!out_group_mask[lane] || out_group_data[lane]!==expected[id*OG+g][lane*32+:32])
          $fatal(1,"logit mismatch sample=%0d class=%0d got=%0d expected=%0d",id,g*P+lane,$signed(out_group_data[lane]),$signed(expected[id*OG+g][lane*32+:32]));
        $display("LOGIT sample=%0d class=%0d value=%0d",id,g*P+lane,$signed(out_group_data[lane]));
        if(best<0 || $signed(out_group_data[lane])>best_value)begin best=g*P+lane;best_value=$signed(out_group_data[lane]);end
      end
    end
    if(pred_class!==best)$fatal(1,"argmax mismatch");
    $display("RESULT sample=%0d class=%0d latency=%0d completed=%0d interval=%0d",id,best,completed-accepted_tick[id],completed-first_tick,id==0?0:completed-last_done);
    $fflush();
    last_done=completed;
    @(negedge clk);result_ready=1;
    @(negedge clk);result_ready=0;received++;
  endtask
  initial begin
    $readmemh({ROM_DIR,"/audio_input.hex"},inputs);
    $readmemh({ROM_DIR,"/audio_expected.hex"},expected);
    $readmemh({ROM_DIR,"/audio_pool1_expected.hex"},expected_p1);
    $readmemh({ROM_DIR,"/audio_pool2_expected.hex"},expected_p2);
    repeat(4)@(negedge clk);reset=0;
    if(RESET_MID) begin
      send_sample(0);repeat(10000)@(negedge clk);
      reset=1;repeat(4)@(negedge clk);reset=0;
    end
    checking=1;
    fork
      begin for(integer id=0;id<IMAGES;id++)send_sample(id);end
      begin for(integer id=0;id<IMAGES;id++)receive_sample(id);end
    join
    repeat(4)@(negedge clk);
    if(p1_count!=IMAGES*P1R || p2_count!=IMAGES*P2R || busy || result_valid)$fatal(1,"stream drain/count mismatch");
    `ifndef AUDIO_BASELINE
    if(IMAGES>=3 && tail_overlap==0)$fatal(1,"no cross-sample convolution/FC overlap");
`endif
    $display("PASS audio stream samples=%0d overlap=%0d tail_overlap=%0d stalls=%0d reset=%0d",IMAGES,overlap,tail_overlap,STALL,RESET_MID);$finish;
  end
endmodule
