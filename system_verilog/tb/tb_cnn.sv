`timescale 1ns/1ps
`include "cnn_params.svh"
module tb_cnn;
 parameter int P=4; logic clk=0,reset=1,in_we=0,start=0;
 logic [$clog2(784)-1:0] in_addr; logic signed [7:0] in_data;
 logic busy,done; logic [3:0] out_addr=0,pred_class; logic signed [31:0] out_data;
 cnn #(.P(P)) dut(.*); always #5 clk=~clk; integer i,cycles;
 initial begin
  repeat(3) @(posedge clk); @(negedge clk) reset=0;
  for(i=0;i<784;i=i+1) begin @(negedge clk);in_we=1;in_addr=i;in_data=(i%17)-8;end
  @(negedge clk);in_we=0;start=1;@(negedge clk);start=0;cycles=0;
  while(!done) begin @(negedge clk);cycles=cycles+1;if(cycles>1000000)$fatal(1,"timeout");end
  if(pred_class>9)$fatal(1,"invalid class");
  $display("PASS LeNet smoke test: prediction=%0d cycles=%0d",pred_class,cycles);$finish;
 end
endmodule
