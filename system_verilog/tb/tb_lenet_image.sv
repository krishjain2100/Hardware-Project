`timescale 1ns/1ps
`include "lenet_params.svh"
module tb_lenet_image #(
    parameter int IMAGES=1
);
    localparam int P=8, K_PAR=5, IG=(`CNN_IN_DEPTH+P-1)/P;
    localparam int IAW=$clog2(IG), OAW=1;
    logic clk=0, reset=1, start=0, in_group_we=0;
    always #5 clk=~clk;
    logic [IAW-1:0] in_group_addr;
    logic [P-1:0] in_group_mask;
    logic signed [P-1:0][7:0] in_group_data;
    logic busy,done;
    logic [OAW-1:0] out_group_addr,pred_group_addr;
    logic signed [P-1:0][31:0] out_group_data;
    logic [P-1:0] out_group_mask,pred_group_lane;
    logic [P*8-1:0] image0 [0:IG-1], image1 [0:IG-1];
    integer ticks=0, start_tick0=0, done_tick0=0;
    integer cross_overlap=0;
    always @(posedge clk) if (!reset) begin
        ticks <= ticks+1;
        if (dut.c1_busy && dut.c2_busy && dut.c1_bank != dut.c2_bank)
            cross_overlap <= cross_overlap+1;
    end
    lenet #(.P(P),.K_PAR(K_PAR),.C1_SHIFT(0),.C2_SHIFT(2),
      .C3_SHIFT(4),.FC1_SHIFT(3),
      .C1_W_FILE("system_verilog/mem/lenet/trained/p8_k5/tb_c1_weights.hex"),
      .C1_B_FILE("system_verilog/mem/lenet/trained/p8_k5/tb_c1_bias.hex"),
      .C2_W_FILE("system_verilog/mem/lenet/trained/p8_k5/tb_c2_weights.hex"),
      .C2_B_FILE("system_verilog/mem/lenet/trained/p8_k5/tb_c2_bias.hex"),
      .C3_W_FILE("system_verilog/mem/lenet/trained/p8_k5/tb_c3_weights.hex"),
      .C3_B_FILE("system_verilog/mem/lenet/trained/p8_k5/tb_c3_bias.hex"),
      .FC1_W_FILE("system_verilog/mem/lenet/trained/p8_k5/tb_fc1_weights.hex"),
      .FC1_B_FILE("system_verilog/mem/lenet/trained/p8_k5/tb_fc1_bias.hex"),
      .FC2_W_FILE("system_verilog/mem/lenet/trained/p8_k5/tb_fc2_weights.hex"),
      .FC2_B_FILE("system_verilog/mem/lenet/trained/p8_k5/tb_fc2_bias.hex")) dut(.*);
    task automatic load_image(input integer image_id);
        begin
            for (int i=0;i<IG;i++) begin
                @(negedge clk);
                in_group_we=1;
                in_group_addr=IAW'(i);
                in_group_data=(image_id==0)?image0[i]:image1[i];
            end
            @(negedge clk);in_group_we=0;start=1;
            @(negedge clk);start=0;
            if (image_id==0) start_tick0=ticks;
        end
    endtask

    task automatic report_image(input integer image_id);
        integer best_class;
        logic signed [31:0] best_logit;
        begin
            best_class=-1;
            best_logit='0;
            for(int group=0;group<2;group++) begin
                out_group_addr=OAW'(group);
                #1;
                for(int lane=0;lane<P;lane++) if(group*P+lane<10) begin
                    if(!out_group_mask[lane])$fatal(1,"missing image %0d logit %0d",image_id,group*P+lane);
                    $display("RESULT image=%0d class=%0d logit=%0d",image_id,group*P+lane,$signed(out_group_data[lane]));
                    if(best_class<0 || $signed(out_group_data[lane])>best_logit) begin
                        best_class=group*P+lane;
                        best_logit=out_group_data[lane];
                    end
                end
            end
            if (dut.best_class !== best_class)
                $fatal(1,"image %0d RTL prediction %0d != logit argmax %0d",image_id,dut.best_class,best_class);
            $display("PRED image=%0d class=%0d done_tick=%0d",image_id,best_class,ticks);
        end
    endtask

    initial begin
        if (IMAGES<1 || IMAGES>2) $fatal(1,"this top supports one or two images");
        $readmemh("system_verilog/mem/lenet/tb_custom_input0.hex",image0);
        if (IMAGES==2) $readmemh("system_verilog/mem/lenet/tb_custom_input1.hex",image1);
        in_group_addr='0;in_group_mask='1;in_group_data='0;out_group_addr='0;
        repeat(3) @(negedge clk);
        reset=0;
        load_image(0);
        if (IMAGES==2) load_image(1);
        while(!done) begin
            @(negedge clk);
            if(ticks>1000000)$fatal(1,"first image timeout");
        end
        done_tick0=ticks;
        report_image(0);
        $display("CYCLES first_latency=%0d",done_tick0-start_tick0);
        if (IMAGES==2) begin
            while(done) @(negedge clk);
            while(!done) begin
                @(negedge clk);
                if(ticks>2000000)$fatal(1,"second image timeout");
            end
            report_image(1);
            $display("CYCLES second_done_from_first_start=%0d completion_spacing=%0d cross_overlap=%0d",
                     ticks-start_tick0,ticks-done_tick0,cross_overlap);
            if(cross_overlap==0)$fatal(1,"images did not overlap in different stages");
        end
        $finish;
    end
endmodule
