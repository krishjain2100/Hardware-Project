`timescale 1ns/1ps
module tb_audio_cnn #(parameter int P=16);
  localparam int ING=(40*100+P-1)/P,IAW=(ING>1)?$clog2(ING):1;
  localparam int OG=(10+P-1)/P,OAW=(OG>1)?$clog2(OG):1;
  logic clk=0,reset=1,start=0,in_group_we=0;
  logic [IAW-1:0] in_group_addr; logic [OAW-1:0] out_group_addr;
  logic [P-1:0] in_group_mask;
  logic signed [P-1:0][7:0] in_group_data;
  logic signed [P-1:0][31:0] out_group_data;
  logic [P-1:0] out_group_mask; logic [3:0] pred_class; logic busy,done;
  logic [P*8-1:0] input_hex[0:ING-1];
  logic [P*32-1:0] expected[0:OG-1];
  integer cycles=0,errors=0,fd;
  logic [4:0] last_state='1;
  always #5 clk=~clk;
  audioCNN #(.P(P),
    .C1_W_FILE("system_verilog/mem/audio_c1_weights.hex"),.C1_B_FILE("system_verilog/mem/audio_c1_bias.hex"),
    .C2_W_FILE("system_verilog/mem/audio_c2_weights.hex"),.C2_B_FILE("system_verilog/mem/audio_c2_bias.hex"),
    .FC1_W_FILE("system_verilog/mem/audio_fc1_weights.hex"),.FC1_B_FILE("system_verilog/mem/audio_fc1_bias.hex"),
    .FC2_W_FILE("system_verilog/mem/audio_fc2_weights.hex"),.FC2_B_FILE("system_verilog/mem/audio_fc2_bias.hex")) dut(.*);
  function automatic string state_name(input logic [4:0] s);
    case(s)
      0:state_name="IDLE";1:state_name="C1_START";2:state_name="C1_RUN";
      3:state_name="C1_DRAIN";4:state_name="P1_START";5:state_name="P1_RUN";
      6:state_name="C2_START";7:state_name="C2_RUN";8:state_name="C2_DRAIN";
      9:state_name="P2_START";10:state_name="P2_RUN";11:state_name="FL_START";
      12:state_name="FL_RUN";13:state_name="F1_START";14:state_name="F1_RUN";
      15:state_name="F2_START";16:state_name="F2_RUN";17:state_name="FINISH";
      18:state_name="WAIT_LOW";default:state_name="UNKNOWN";
    endcase
  endfunction
  initial begin
    $readmemh("system_verilog/mem/audio_input.hex",input_hex);
    $readmemh("system_verilog/mem/audio_expected.hex",expected);
    in_group_data='0;in_group_mask='1;in_group_addr='0;out_group_addr='0;
    repeat(4)@(negedge clk);reset=0;
    for(int i=0;i<ING;i++)begin
      @(negedge clk);in_group_we=1;in_group_addr=i;in_group_data=input_hex[i];
      in_group_mask='0;
      for(int lane=0;lane<P;lane++) if(i*P+lane<40*100) in_group_mask[lane]=1'b1;
    end
    @(negedge clk);in_group_we=0;start=1;@(negedge clk);start=0;
    $display("cycle 0: audioCNN state %s (%0d)",state_name(dut.state),dut.state);
    last_state=dut.state;
    while(!done)begin
      @(negedge clk);cycles++;
      if(dut.state!==last_state)begin
        $display("cycle %0d: audioCNN state %s (%0d)",cycles,state_name(dut.state),dut.state);
        last_state=dut.state;
      end
      if(cycles>5_000_000)$fatal(1,"audioCNN timeout state=%0d",dut.state);
    end
    fd=$fopen("system_verilog/mem/audio_rtl_logits.txt","w");
    for(int group=0;group<OG;group++)begin
      out_group_addr=group;#1;
      for(int lane=0;lane<P;lane++)if(group*P+lane<10)begin
        $display("logit[%0d]=%0d",group*P+lane,$signed(out_group_data[lane]));
        $fdisplay(fd,"%0d",$signed(out_group_data[lane]));
        if(out_group_data[lane]!==$signed(expected[group][lane*32+:32]))begin
          $error("logit %0d got %0d expected %0d",group*P+lane,$signed(out_group_data[lane]),$signed(expected[group][lane*32+:32]));errors++;
        end
      end
    end
    $fclose(fd);
    if(errors)$fatal(1,"audioCNN failed: %0d errors",errors);
    $display("PASS audioCNN Python/RTL logits in %0d cycles",cycles);$finish;
  end
endmodule
