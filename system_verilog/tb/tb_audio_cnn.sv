`timescale 1ns/1ps
module tb_audio_cnn;
  localparam int P=16,ING=(40*100+P-1)/P;
  logic clk=0,reset=1,start=0,in_group_we=0,out_group_addr=0;
  logic [7:0] in_group_addr; logic [P-1:0] in_group_mask;
  logic signed [P-1:0][7:0] in_group_data;
  logic signed [P-1:0][31:0] out_group_data;
  logic [P-1:0] out_group_mask; logic busy,done;
  logic [P*8-1:0] input_hex[0:ING-1];
  logic [P*32-1:0] expected[0:0];
  integer cycles=0,errors=0,fd;
  always #5 clk=~clk;
  audioCNN #(.P(P),
    .C1_W_FILE("system_verilog/mem/audio_c1_weights.hex"),.C1_B_FILE("system_verilog/mem/audio_c1_bias.hex"),
    .C2_W_FILE("system_verilog/mem/audio_c2_weights.hex"),.C2_B_FILE("system_verilog/mem/audio_c2_bias.hex"),
    .FC1_W_FILE("system_verilog/mem/audio_fc1_weights.hex"),.FC1_B_FILE("system_verilog/mem/audio_fc1_bias.hex"),
    .FC2_W_FILE("system_verilog/mem/audio_fc2_weights.hex"),.FC2_B_FILE("system_verilog/mem/audio_fc2_bias.hex")) dut(.*);
  initial begin
    $readmemh("system_verilog/mem/audio_input.hex",input_hex);
    $readmemh("system_verilog/mem/audio_expected.hex",expected);
    in_group_data='0;in_group_mask='1;in_group_addr='0;
    repeat(4)@(negedge clk);reset=0;
    for(int i=0;i<ING;i++)begin
      @(negedge clk);in_group_we=1;in_group_addr=i;in_group_data=input_hex[i];
      in_group_mask=(i==ING-1)?16'hffff:16'hffff;
    end
    @(negedge clk);in_group_we=0;start=1;@(negedge clk);start=0;
    while(!done)begin @(negedge clk);cycles++;if(cycles>5_000_000)$fatal(1,"audioCNN timeout state=%0d",dut.state);end
    fd=$fopen("system_verilog/mem/audio_rtl_logits.txt","w");
    for(int i=0;i<10;i++)begin
      $display("logit[%0d]=%0d",i,$signed(out_group_data[i]));
      $fdisplay(fd,"%0d",$signed(out_group_data[i]));
      if(out_group_data[i]!==$signed(expected[0][i*32+:32]))begin
        $error("logit %0d got %0d expected %0d",i,$signed(out_group_data[i]),$signed(expected[0][i*32+:32]));errors++;
      end
    end
    $fclose(fd);
    if(errors)$fatal(1,"audioCNN failed: %0d errors",errors);
    $display("PASS audioCNN Python/RTL logits in %0d cycles",cycles);$finish;
  end
endmodule
