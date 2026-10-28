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
  .FC2_W_FILE("system_verilog/mem/lenet/tb_fc2_weights.hex"),.FC2_B_FILE("system_verilog/mem/lenet/tb_fc2_bias.hex")) dut(.*);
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
  // the fused pools leave both pooled maps in their buffers
  for(int i=0;i<P1R;i++)if(dut.p1Buffer.myBram.memory[i]!==exp_pool1[i])begin
   if(errors<5)$error("pool1 row %0d got %h expected %h",i,dut.p1Buffer.myBram.memory[i],exp_pool1[i]);errors++;
  end
  for(int i=0;i<P2R;i++)if(dut.p2Buffer.myBram.memory[i]!==exp_pool2[i])begin
   if(errors<5)$error("pool2 row %0d got %h expected %h",i,dut.p2Buffer.myBram.memory[i],exp_pool2[i]);errors++;
  end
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
