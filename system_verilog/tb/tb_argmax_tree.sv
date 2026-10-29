`timescale 1ns/1ps
module tb_argmax_tree #(parameter int LANES=10);
  localparam int AW=(LANES>1)?$clog2(LANES):1;
  logic signed [LANES-1:0][31:0] values;
  logic [LANES-1:0] mask;
  wire valid;
  wire signed [31:0] value;
  wire [AW-1:0] index;
  integer best;
  argmax_tree #(.LANES(LANES)) dut(.*);
  initial begin
    // All mask patterns at ten lanes, with tied, negative and random values.
    for(integer pattern=0;pattern<(1<<LANES);pattern++)begin
      mask=pattern;
      for(integer mode=0;mode<4;mode++)begin
        for(integer i=0;i<LANES;i++)begin
          case(mode)
            0:values[i]=-13;
            1:values[i]=(i%3)-5;
            2:values[i]=(i%2)?32'sh80000000:32'sh7fffffff;
            3:values[i]=$random;
          endcase
        end
        #1;best=-1;
        for(integer i=0;i<LANES;i++)if(mask[i])begin
          if(best<0 || $signed(values[i])>$signed(values[best]))best=i;
        end
        if(valid!==(best>=0))$fatal(1,"valid mismatch");
        if(best>=0 && (index!==AW'(best) || value!==values[best]))$fatal(1,"argmax/tie/mask mismatch");
      end
    end
    $display("PASS argmax_tree LANES=%0d",LANES);$finish;
  end
endmodule
