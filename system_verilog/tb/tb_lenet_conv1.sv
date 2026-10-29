`timescale 1ns/1ps
`include "lenet_params.svh"

module tb_lenet_conv1;
    localparam int P = 16;
    localparam int DW = 8;
    localparam int IN_GROUPS = (`CNN_IN_DEPTH + P - 1) / P;
    localparam int IN_AW = (IN_GROUPS > 1) ? $clog2(IN_GROUPS) : 1;
    // Conv1 lanes and groups, as lenet derives them (lanes = ceil(C/ceil(C/P)))
    localparam int G1 = (`CNN_C1_OUT_C + P - 1) / P;
    localparam int PC1 = (`CNN_C1_OUT_C + G1 - 1) / G1;
    localparam int OUT_GROUPS = `CNN_C1_OUT_H * `CNN_C1_OUT_W * G1;

    logic clk = 0, reset = 1, start = 0;
    always #5 clk = ~clk;
    logic in_group_we;
    logic [IN_AW-1:0] in_group_addr;
    logic [P-1:0] in_group_mask;
    logic signed [P-1:0][DW-1:0] in_group_data;
    logic busy, done;
    logic [((P+`CNN_CLASSES-1)/P > 1 ? $clog2((P+`CNN_CLASSES-1)/P) : 1)-1:0] out_group_addr;
    logic signed [P-1:0][31:0] out_group_data;
    logic [P-1:0] out_group_mask, pred_group_lane;
    logic [((P+`CNN_CLASSES-1)/P > 1 ? $clog2((P+`CNN_CLASSES-1)/P) : 1)-1:0] pred_group_addr;

    logic [P*DW-1:0] input_hex [0:IN_GROUPS-1];
    logic [PC1*DW-1:0] expected_hex [0:OUT_GROUPS-1];
    logic [PC1*DW-1:0] conv1_out [0:OUT_GROUPS-1];
    integer captured;
    integer errors;
    integer cycles;

    lenet #(.P(P), .C1_W_FILE("system_verilog/mem/lenet/tb_conv1_weights.hex"),
            .C1_B_FILE("system_verilog/mem/lenet/tb_conv1_bias.hex")) dut (.input_ready(),.result_valid(),.result_ready(1'b1),.result_id(),.*);

    // lenet never stores the full Conv1 map: each post_proc -> ReLU group
    // streams straight into Pool1. Capture every group by its output address.
    always @(negedge clk) begin
        if (!reset && dut.pp_valid) begin
            conv1_out[dut.pp_addr] = dut.c1_relu_data;
            captured++;
        end
    end

    initial begin
        $readmemh("system_verilog/mem/lenet/tb_conv1_input.hex", input_hex);
        $readmemh("system_verilog/mem/lenet/tb_conv1_expected.hex", expected_hex);
        errors = 0; cycles = 0; captured = 0; in_group_we = 0; in_group_addr = '0;
        in_group_data = '0; in_group_mask = '1;
        repeat (3) @(negedge clk); reset = 0;
        for (int i = 0; i < IN_GROUPS; i++) begin
            @(negedge clk); in_group_we = 1; in_group_addr = i;
            in_group_data = input_hex[i];
        end
        @(negedge clk); in_group_we = 0; start = 1;
        @(negedge clk); start = 0;
        while (!done) begin
            @(negedge clk);
            cycles++;
            if (cycles > 2_000_000)
                $fatal(1, "timeout waiting for done: state=%0d c1_busy=%b c1_done=%b pp_busy=%b",
                       dut.state, dut.c1_busy, dut.c1_done, dut.pp_busy);
        end
        if (captured != OUT_GROUPS)
            $fatal(1, "Conv1 emitted %0d output groups, expected %0d", captured, OUT_GROUPS);
        for (int i = 0; i < OUT_GROUPS; i++) begin
            if (conv1_out[i] !== expected_hex[i]) begin
                $error("Conv1 group %0d mismatch: got %h expected %h",
                       i, conv1_out[i], expected_hex[i]);
                errors++;
            end
        end
        if (errors != 0) $fatal(1, "Conv1 post-proc/ReLU comparison failed: %0d errors", errors);
        $display("PASS: lenet Conv1 output matches Python golden (%0d groups, %0d cycles)",
                 OUT_GROUPS, cycles);
        $finish;
    end
endmodule
