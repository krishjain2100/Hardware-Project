`timescale 1ns/1ps
module tb_mlp;
    parameter int P = 4;
    localparam int IN_DIM=11, OUT_DIM=7;
    localparam int IG=(IN_DIM+P-1)/P, OG=(OUT_DIM+P-1)/P;
    localparam int IAW=(IG>1)?$clog2(IG):1, OAW=(OG>1)?$clog2(OG):1;
    logic clk=0, reset=1, start=0, in_group_we=0;
    logic [IAW-1:0] in_group_addr;
    logic [P-1:0] in_group_mask;
    logic signed [P-1:0][7:0] in_group_data;
    logic busy,done,out_group_we;
    logic [OAW-1:0] out_group_addr;
    logic [P-1:0] out_group_mask;
    logic signed [P-1:0][31:0] out_group_raw;
    logic signed [P-1:0][7:0] out_group_data;
    logic signed [7:0] a[0:IN_DIM-1], w[0:IN_DIM*OUT_DIM-1];
    logic signed [31:0] b[0:OUT_DIM-1], expected[0:OUT_DIM-1], received[0:OUT_DIM-1];
    always #5 clk=~clk;
    mlp_core #(.IN_DIM(IN_DIM),.OUT_DIM(OUT_DIM),.P(P),.RELU(1'b1)) dut(.*);
    int errors=0, outputs=0, cycles=0;
    integer signed golden;
    always @(posedge clk) if(out_group_we) begin
        for(int lane=0;lane<P;lane++) if(out_group_mask[lane]) begin
            received[out_group_addr*P+lane]=out_group_raw[lane]; outputs++;
        end
    end
    initial begin
        for(int i=0;i<IN_DIM;i++) a[i]=(i%7)-3;
        for(int o=0;o<OUT_DIM;o++) begin
            b[o]=o-2; received[o]='x;
            for(int k=0;k<IN_DIM;k++) begin
                w[k*OUT_DIM+o]=((k*3+o*5)%7)-3;
            end
            golden=b[o];
            for(int k=0;k<IN_DIM;k++)
                golden=golden+$signed(a[k])*$signed(w[k*OUT_DIM+o]);
            expected[o]=golden;
        end
        for(int g=0;g<OG;g++) begin
            dut.u_bias.myBram.memory[g]='0;
            for(int lane=0;lane<P;lane++) if(g*P+lane<OUT_DIM)
                dut.u_bias.myBram.memory[g][lane*32 +: 32]=b[g*P+lane];
            for(int k=0;k<IN_DIM;k++) begin
                dut.u_weights.myBram.memory[g*IN_DIM+k]='0;
                for(int lane=0;lane<P;lane++) if(g*P+lane<OUT_DIM)
                    dut.u_weights.myBram.memory[g*IN_DIM+k][lane*8 +: 8]
                        =w[k*OUT_DIM+g*P+lane];
            end
        end
        repeat(3) @(posedge clk); @(negedge clk) reset=0;
        for(int g=0;g<IG;g++) begin
            @(negedge clk); in_group_we=1; in_group_addr=g;
            in_group_data='0; in_group_mask='0;
            for(int lane=0;lane<P;lane++) if(g*P+lane<IN_DIM) begin
                in_group_data[lane]=a[g*P+lane]; in_group_mask[lane]=1;
            end
        end
        @(negedge clk); in_group_we=0; start=1; @(negedge clk); start=0;
        while(!done) begin @(negedge clk); cycles++; if(cycles>10000)$fatal(1,"timeout"); end
        repeat(2) @(posedge clk);
        for(int o=0;o<OUT_DIM;o++) if(received[o]!==expected[o]) begin
            $error("FC[%0d] got %0d expected %0d",o,received[o],expected[o]); errors++;
        end
        if(outputs!=OUT_DIM) begin $error("outputs %0d expected %0d",outputs,OUT_DIM); errors++; end
        if(errors)$fatal(1,"FAIL %0d errors",errors);
        $display("PASS packed FC %0d -> %0d P=%0d (%0d cycles)",IN_DIM,OUT_DIM,P,cycles);
        $finish;
    end
endmodule
