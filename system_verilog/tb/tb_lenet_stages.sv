`timescale 1ns/1ps
`include "lenet_params.svh"
module tb_lenet_stages;
 localparam int P=16,DW=8,IG=(`CNN_IN_DEPTH+P-1)/P,IAW=(IG>1)?$clog2(IG):1;
 logic clk=0,reset=1,start=0,in_group_we=0; always #5 clk=~clk;
 logic [IAW-1:0] in_group_addr; logic [P-1:0] in_group_mask;
 logic signed [P-1:0][DW-1:0] in_group_data; logic busy,done;
 logic [0:0] out_group_addr,pred_group_addr; logic signed [P-1:0][31:0] out_group_data;
 logic [P-1:0] out_group_mask,pred_group_lane;
 lenet #(.P(P),.C1_W_FILE("system_verilog/mem/lenet/tb_conv1_weights.hex"),.C1_B_FILE("system_verilog/mem/lenet/tb_conv1_bias.hex")) dut(.input_ready(),.result_valid(),.result_ready(1'b1),.result_id(),.*);
 initial begin
  in_group_mask='1; in_group_data='0; in_group_addr='0;
  repeat(3) @(negedge clk); reset=0; @(negedge clk); start=1; @(negedge clk); start=0;
  while(!done) begin @(negedge clk); if($time>5_000_000)$fatal(1,"LeNet stage timeout"); end
  $display("PASS stage sequencing; Pool2 complete"); $finish;
 end
endmodule
