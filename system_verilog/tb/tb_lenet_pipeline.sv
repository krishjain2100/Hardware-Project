`timescale 1ns/1ps
`include "lenet_params.svh"

// Two distinct images resident at once. Conv1 handles image 1 while Conv2
// handles image 0. Both pooled maps and all logits use separate Python goldens.
module tb_lenet_pipeline #(
    parameter int P=8,
    parameter int K_PAR=5,
    parameter int C1_K_PAR=K_PAR,
    parameter int C2_K_PAR=K_PAR,
    parameter int C3_K_PAR=K_PAR
);
    localparam int DW=8, IG=(`CNN_IN_DEPTH+P-1)/P;
    localparam int IAW=(IG>1)?$clog2(IG):1;
    localparam int OG=(`CNN_CLASSES+P-1)/P;
    localparam int OAW=(OG>1)?$clog2(OG):1;
    localparam int G1=(`CNN_C1_OUT_C+P-1)/P;
    localparam int PC1=(`CNN_C1_OUT_C+G1-1)/G1;
    localparam int G2=(`CNN_C2_OUT_C+P-1)/P;
    localparam int PC2=(`CNN_C2_OUT_C+G2-1)/G2;
    localparam int P1R=`CNN_P1_OUT_H*`CNN_P1_OUT_W*G1;
    localparam int P2R=`CNN_P2_OUT_H*`CNN_P2_OUT_W*G2;

    logic clk=0, reset=1, start=0, in_group_we=0;
    always #5 clk=~clk;
    logic [IAW-1:0] in_group_addr;
    logic [P-1:0] in_group_mask;
    logic signed [P-1:0][DW-1:0] in_group_data;
    logic busy, done;
    logic [OAW-1:0] out_group_addr, pred_group_addr;
    logic signed [P-1:0][31:0] out_group_data;
    logic [P-1:0] out_group_mask, pred_group_lane;
    logic [P*DW-1:0] image0 [0:IG-1], image1 [0:IG-1];
    logic [P*32-1:0] logits0 [0:OG-1], logits1 [0:OG-1];
    logic [PC1*DW-1:0] pool10 [0:P1R-1], pool11 [0:P1R-1];
    logic [PC2*DW-1:0] pool20 [0:P2R-1], pool21 [0:P2R-1];
    integer errors=0;
    integer ticks=0, start_tick0=0, start_tick1=0, done_tick0=0;
    integer overlap0=0, overlap1=0, cross_overlap=0;
    integer writes0=0, writes1=0;
    always @(posedge clk) if (!reset) begin
        ticks <= ticks+1;
        if (dut.c1_busy && dut.c2_busy) begin
            if (!dut.c1_bank && !dut.c2_bank) overlap0 <= overlap0+1;
            if (dut.c1_bank && dut.c2_bank) overlap1 <= overlap1+1;
            if (dut.c1_bank && !dut.c2_bank) cross_overlap <= cross_overlap+1;
        end
        if (dut.p1_we && dut.c2_busy) begin
            if (!dut.c1_bank) writes0 <= writes0+1;
            else writes1 <= writes1+1;
        end
    end

    lenet #(.P(P),.K_PAR(K_PAR),.C1_K_PAR(C1_K_PAR),
      .C2_K_PAR(C2_K_PAR),.C3_K_PAR(C3_K_PAR),
      .C1_W_FILE("system_verilog/mem/lenet/tb_c1_weights.hex"),.C1_B_FILE("system_verilog/mem/lenet/tb_c1_bias.hex"),
      .C2_W_FILE("system_verilog/mem/lenet/tb_c2_weights.hex"),.C2_B_FILE("system_verilog/mem/lenet/tb_c2_bias.hex"),
      .C3_W_FILE("system_verilog/mem/lenet/tb_c3_weights.hex"),.C3_B_FILE("system_verilog/mem/lenet/tb_c3_bias.hex"),
      .FC1_W_FILE("system_verilog/mem/lenet/tb_fc1_weights.hex"),.FC1_B_FILE("system_verilog/mem/lenet/tb_fc1_bias.hex"),
      .FC2_W_FILE("system_verilog/mem/lenet/tb_fc2_weights.hex"),.FC2_B_FILE("system_verilog/mem/lenet/tb_fc2_bias.hex")) dut(.*);

    task automatic load_image(input integer image_id);
        begin
            for (integer i=0; i<IG; i++) begin
                @(negedge clk);
                in_group_we=1;
                in_group_addr=IAW'(i);
                in_group_data=(image_id==0)?image0[i]:image1[i];
            end
            @(negedge clk);
            in_group_we=0;
            start=1;
            @(negedge clk);
            start=0;
            if (image_id==0) start_tick0=ticks;
            else start_tick1=ticks;
        end
    endtask

    task automatic check_image(input integer image_id);
        logic [P*32-1:0] expected_row;
        logic [PC1*DW-1:0] expected_p1;
        logic [PC2*DW-1:0] expected_p2;
        begin
            for (integer i=0; i<P1R; i++) begin
                expected_p1=(image_id==0)?pool10[i]:pool11[i];
                if ((image_id==0 ? dut.p1Buffer.myBram.memory[i] :
                                  dut.p1Buffer1.myBram.memory[i]) !== expected_p1) begin
                    if (errors<10) $error("image %0d pool1 row %0d got %h expected %h",
                                           image_id,i,(image_id==0 ? dut.p1Buffer.myBram.memory[i] :
                                                                dut.p1Buffer1.myBram.memory[i]),expected_p1);
                    errors++;
                end
            end
            for (integer i=0; i<P2R; i++) begin
                expected_p2=(image_id==0)?pool20[i]:pool21[i];
                if ((image_id==0 ? dut.p2Buffer.myBram.memory[i] :
                                  dut.p2Buffer1.myBram.memory[i]) !== expected_p2) begin
                    if (errors<10) $error("image %0d pool2 row %0d got %h expected %h",
                                           image_id,i,(image_id==0 ? dut.p2Buffer.myBram.memory[i] :
                                                                dut.p2Buffer1.myBram.memory[i]),expected_p2);
                    errors++;
                end
            end
            for (integer group=0; group<OG; group++) begin
                out_group_addr=OAW'(group);
                expected_row=(image_id==0)?logits0[group]:logits1[group];
                #1;
                for (integer lane=0; lane<P; lane++) begin
                    if (group*P+lane<`CNN_CLASSES) begin
                        $display("RESULT image=%0d class=%0d logit=%0d",
                                 image_id,group*P+lane,$signed(out_group_data[lane]));
                        if (!out_group_mask[lane] || out_group_data[lane] !== expected_row[lane*32+:32]) begin
                            $error("image %0d logit %0d got %0d expected %0d",
                                   image_id,group*P+lane,$signed(out_group_data[lane]),
                                   $signed(expected_row[lane*32+:32]));
                            errors++;
                        end
                    end
                end
            end
            $display("CYCLES image=%0d latency=%0d overlap=%0d writes_during_c2=%0d",
                     image_id,ticks-(image_id==0?start_tick0:start_tick1),
                     image_id==0?overlap0:overlap1,image_id==0?writes0:writes1);
            if ((image_id==0?overlap0:overlap1)==0 ||
                (image_id==0?writes0:writes1)==0)
                $fatal(1,"image %0d did not actually overlap C1 and C2",image_id);
        end
    endtask

    initial begin
        $readmemh("system_verilog/mem/lenet/tb_pipeline_image0_input.hex",image0);
        $readmemh("system_verilog/mem/lenet/tb_pipeline_image1_input.hex",image1);
        $readmemh("system_verilog/mem/lenet/tb_pipeline_image0_logits.hex",logits0);
        $readmemh("system_verilog/mem/lenet/tb_pipeline_image1_logits.hex",logits1);
        $readmemh("system_verilog/mem/lenet/tb_pipeline_image0_pool1.hex",pool10);
        $readmemh("system_verilog/mem/lenet/tb_pipeline_image1_pool1.hex",pool11);
        $readmemh("system_verilog/mem/lenet/tb_pipeline_image0_pool2.hex",pool20);
        $readmemh("system_verilog/mem/lenet/tb_pipeline_image1_pool2.hex",pool21);
        in_group_mask='1;
        in_group_addr='0;
        in_group_data='0;
        out_group_addr='0;
        repeat(3) @(negedge clk);
        reset=0;
        load_image(0);
        load_image(1);
        while (!done) begin
            @(negedge clk);
            if (ticks>1000000) $fatal(1,"first image timeout state=%0d",dut.state);
        end
        done_tick0=ticks;
        check_image(0);
        while (done) @(negedge clk);
        while (!done) begin
            @(negedge clk);
            if (ticks>2000000) $fatal(1,"second image timeout state=%0d",dut.state);
        end
        check_image(1);
        $display("CROSS cycles=%0d completion_spacing=%0d",cross_overlap,ticks-done_tick0);
        if (cross_overlap==0) $fatal(1,"images never occupied Conv1 and Conv2 simultaneously");
        if (errors) $fatal(1,"two-image pipeline regression: %0d mismatches",errors);
        $display("PASS pipeline two-image regression");
        $finish;
    end
endmodule
