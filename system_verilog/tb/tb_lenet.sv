`timescale 1ns/1ps
`include "lenet_params.svh"
module tb_lenet #(
 parameter int P=16,
 parameter int K_PAR=5,
 parameter int C1_K_PAR=K_PAR,
 parameter int C2_K_PAR=K_PAR,
 parameter int C3_K_PAR=K_PAR,
 parameter bit LINE_BUF=1'b1
);
 localparam int DW=8,IG=(`CNN_IN_DEPTH+P-1)/P,IAW=(IG>1)?$clog2(IG):1;
 localparam int OG=(`CNN_CLASSES+P-1)/P,OAW=(OG>1)?$clog2(OG):1;
 // pooled-map widths, as lenet derives them (lanes = ceil(C/ceil(C/P)))
 localparam int G1=(`CNN_C1_OUT_C+P-1)/P,PC1=(`CNN_C1_OUT_C+G1-1)/G1;
 localparam int G2=(`CNN_C2_OUT_C+P-1)/P,PC2=(`CNN_C2_OUT_C+G2-1)/G2;
 localparam int P1R=`CNN_P1_OUT_H*`CNN_P1_OUT_W*G1,P2R=`CNN_P2_OUT_H*`CNN_P2_OUT_W*G2;
 logic clk=0,reset=1,start=0,in_group_we=0; always #5 clk=~clk;
 logic [IAW-1:0] in_group_addr; logic [P-1:0] in_group_mask;
 logic signed [P-1:0][DW-1:0] in_group_data; logic busy,done;
 logic [OAW-1:0] out_group_addr,pred_group_addr;
 logic signed [P-1:0][31:0] out_group_data;
 logic [P-1:0] out_group_mask,pred_group_lane;
 logic [P*DW-1:0] image [0:IG-1];
 logic [P*32-1:0] expected [0:OG-1];
 logic [PC1*DW-1:0] exp_pool1 [0:P1R-1];
 logic [PC2*DW-1:0] exp_pool2 [0:P2R-1];
 integer errors=0,cycles=0;
 logic [4:0] last_state;
 lenet #(.P(P),.K_PAR(K_PAR),.C1_K_PAR(C1_K_PAR),
  .C2_K_PAR(C2_K_PAR),.C3_K_PAR(C3_K_PAR),.LINE_BUF(LINE_BUF),
  .C1_W_FILE("system_verilog/mem/lenet/tb_c1_weights.hex"),.C1_B_FILE("system_verilog/mem/lenet/tb_c1_bias.hex"),
  .C2_W_FILE("system_verilog/mem/lenet/tb_c2_weights.hex"),.C2_B_FILE("system_verilog/mem/lenet/tb_c2_bias.hex"),
  .C3_W_FILE("system_verilog/mem/lenet/tb_c3_weights.hex"),.C3_B_FILE("system_verilog/mem/lenet/tb_c3_bias.hex"),
  .FC1_W_FILE("system_verilog/mem/lenet/tb_fc1_weights.hex"),.FC1_B_FILE("system_verilog/mem/lenet/tb_fc1_bias.hex"),
  .FC2_W_FILE("system_verilog/mem/lenet/tb_fc2_weights.hex"),.FC2_B_FILE("system_verilog/mem/lenet/tb_fc2_bias.hex")) dut(.input_ready(),.result_valid(),.result_ready(1'b1),.result_id(),.*);
 // +dump=<file> writes every raw conv/fc output group, to compare two builds
 integer dump_fd=0; string dump_name;
 initial if($value$plusargs("dump=%s",dump_name))dump_fd=$fopen(dump_name,"w");
 always @(negedge clk) if(dump_fd) begin
  if(dut.c1_we)$fdisplay(dump_fd,"c1 %0d %h",dut.c1_out_addr,dut.c1_odata);
  if(dut.c2_we)$fdisplay(dump_fd,"c2 %0d %h",dut.c2_out_addr,dut.c2_odata);
  if(dut.c3_we)$fdisplay(dump_fd,"c3 %0d %h",dut.c3_out_addr,dut.c3_odata);
  if(dut.fc1_we)$fdisplay(dump_fd,"fc1 %0d %h",dut.fc1_addr,dut.fc1_raw);
  if(dut.fc2_we)$fdisplay(dump_fd,"fc2 %0d %h",dut.fc2_addr,dut.fc2_raw);
 end
 // Stage events accompany the legacy state trace: the new tail FSM can
 // be idle while the independent Conv1/Conv2 schedulers are working.
 integer trace_tick=0, trace_accept=0;
 always @(posedge clk) if(!reset) begin
  trace_tick=trace_tick+1;
  if(dut.accept)trace_accept=trace_tick;
  if(dut.c1_start)$display("EVENT c1_start cycle=%0d",trace_tick-trace_accept);
  if(dut.c1_drained)$display("EVENT c1_drained cycle=%0d",trace_tick-trace_accept);
  if(dut.c2_start)$display("EVENT c2_start cycle=%0d",trace_tick-trace_accept);
  if(dut.c2_drained)$display("EVENT c2_drained cycle=%0d",trace_tick-trace_accept);
  if(dut.c3_start)$display("EVENT c3_start cycle=%0d",trace_tick-trace_accept);
  if(dut.fc1_start)$display("EVENT fc1_start cycle=%0d",trace_tick-trace_accept);
  if(dut.fc2_start)$display("EVENT fc2_start cycle=%0d",trace_tick-trace_accept);
 end
 integer p1_writes=0,p2_writes=0;
 always @(posedge clk) if(!reset) begin
  if(dut.p1_we)begin
   if(dut.p1_in!==exp_pool1[dut.pool1_addr])$fatal(1,"Pool1 tensor mismatch row %0d",dut.pool1_addr);
   p1_writes++;
  end
  if(dut.p2_we)begin
   if(dut.p2_in!==exp_pool2[dut.pool2_addr])$fatal(1,"Pool2 tensor mismatch row %0d",dut.pool2_addr);
   p2_writes++;
  end
 end
 initial begin
  $readmemh("system_verilog/mem/lenet/tb_lenet_input.hex",image);
  $readmemh("system_verilog/mem/lenet/tb_lenet_expected_logits.hex",expected);
  $readmemh("system_verilog/mem/lenet/tb_lenet_pool1.hex",exp_pool1);
  $readmemh("system_verilog/mem/lenet/tb_lenet_pool2.hex",exp_pool2);
  in_group_mask='1;in_group_data='0;in_group_addr='0;last_state='1;
  repeat(3)@(negedge clk);reset=0;
  for(int i=0;i<IG;i++)begin @(negedge clk);in_group_we=1;in_group_addr=i;in_group_data=image[i];end
  @(negedge clk);in_group_we=0;start=1;@(negedge clk);start=0;
  while(!done)begin
   @(negedge clk);cycles++;
   if(dut.state!==last_state)begin
    $display("cycle %0d: LeNet state %0d",cycles,dut.state);
    last_state=dut.state;
   end
   if(cycles>3_000_000)$fatal(1,"LeNet timeout state=%0d",dut.state);
  end
  if(p1_writes!=P1R || p2_writes!=P2R)$fatal(1,"Incorrect pooled tensor lengths");
  $display("Final LeNet output logits:");
  for(int group=0;group<OG;group++)begin
   out_group_addr=group;
   #1;
   for(int lane=0;lane<P;lane++)if(group*P+lane<`CNN_CLASSES)begin
    $display("  logit[%0d] = %0d",group*P+lane,$signed(out_group_data[lane]));
    if(out_group_data[lane]!==$signed(expected[group][lane*32+:32]))begin
     $error("logit %0d got %0d expected %0d",group*P+lane,$signed(out_group_data[lane]),$signed(expected[group][lane*32+:32]));errors++;
    end
   end
  end
  if(dump_fd)$fclose(dump_fd);
  if(errors)$fatal(1,"LeNet failed: %0d pooled-map/logit errors",errors);
  $display("PASS LeNet final logits (%0d cycles)",cycles);$finish;
 end
endmodule
