`timescale 1ns/1ps
`include "lenet_params.svh"
module tb_lenet;
 localparam int P=16,DW=8,IG=(`CNN_IN_DEPTH+P-1)/P,IAW=(IG>1)?$clog2(IG):1;
 logic clk=0,reset=1,start=0,in_group_we=0; always #5 clk=~clk;
 logic [IAW-1:0] in_group_addr; logic [P-1:0] in_group_mask;
 logic signed [P-1:0][DW-1:0] in_group_data; logic busy,done;
 logic [0:0] out_group_addr,pred_group_addr;
 logic signed [P-1:0][31:0] out_group_data;
 logic [P-1:0] out_group_mask,pred_group_lane;
 logic [P*DW-1:0] image [0:IG-1];
 logic [P*32-1:0] expected [0:0];
 integer errors=0,cycles=0;
 logic [4:0] last_state;
 lenet #(.P(P),
  .C1_W_FILE("system_verilog/mem/c1_weights_p16.hex"),.C1_B_FILE("system_verilog/mem/c1_bias_p16.hex"),
  .C2_W_FILE("system_verilog/mem/c2_weights_p16.hex"),.C2_B_FILE("system_verilog/mem/c2_bias_p16.hex"),
  .C3_W_FILE("system_verilog/mem/c3_weights_p16.hex"),.C3_B_FILE("system_verilog/mem/c3_bias_p16.hex"),
  .FC1_W_FILE("system_verilog/mem/fc1_weights_p16.hex"),.FC1_B_FILE("system_verilog/mem/fc1_bias_p16.hex"),
  .FC2_W_FILE("system_verilog/mem/fc2_weights_p16.hex"),.FC2_B_FILE("system_verilog/mem/fc2_bias_p16.hex")) dut(.*);
 initial begin
  $readmemh("system_verilog/mem/tb_lenet_input.hex",image);
  $readmemh("system_verilog/mem/tb_lenet_expected_logits.hex",expected);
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
  for(int lane=0;lane<`CNN_CLASSES;lane++)begin
   if(out_group_data[lane]!==$signed(expected[0][lane*32+:32]))begin
    $error("logit %0d got %0d expected %0d",lane,$signed(out_group_data[lane]),$signed(expected[0][lane*32+:32]));errors++;
   end
  end
  if(errors)$fatal(1,"LeNet failed: %0d logit errors",errors);
  $display("PASS LeNet final logits (%0d cycles)",cycles);$finish;
 end
endmodule
