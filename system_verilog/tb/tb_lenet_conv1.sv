`timescale 1ns/1ps
`include "lenet_params.svh"

module tb_lenet_conv1;
    localparam int P = 16;
    localparam int DW = 8;
    localparam int IN_GROUPS = (`CNN_IN_DEPTH + P - 1) / P;
    localparam int IN_AW = (IN_GROUPS > 1) ? $clog2(IN_GROUPS) : 1;
    localparam int OUT_GROUPS = (`CNN_C1_OUT_H * `CNN_C1_OUT_W * ((`CNN_C1_OUT_C+P-1)/P));
    localparam int OUT_AW = (OUT_GROUPS > 1) ? $clog2(OUT_GROUPS) : 1;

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
    logic [P*DW-1:0] expected_hex [0:OUT_GROUPS-1];
    logic [P*DW-1:0] conv1_snapshot [0:OUT_GROUPS-1];
    bit conv1_captured;
    integer errors;
    integer cycles;

    lenet #(.P(P), .C1_W_FILE("system_verilog/mem/tb_conv1_weights.hex"),
            .C1_B_FILE("system_verilog/mem/tb_conv1_bias.hex")) dut (.*);

    initial begin
        $readmemh("system_verilog/mem/tb_conv1_input.hex", input_hex);
        $readmemh("system_verilog/mem/tb_conv1_expected.hex", expected_hex);
        errors = 0; cycles = 0; conv1_captured = 0; in_group_we = 0; in_group_addr = '0;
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
            // S_POOL is entered only after Conv1 post-processing has drained;
            // capture ping before Pool1/Conv2 reuse it.
            if (!conv1_captured && dut.state == 4'd4) begin
                for (int row = 0; row < OUT_GROUPS; row++)
                    conv1_snapshot[row] = dut.pingBuffer.myBram.memory[row];
                conv1_captured = 1;
                $display("CAPTURE: Conv1/ReLU in pingBuffer; entering Pool1");
            end
            if (cycles > 2_000_000)
                $fatal(1, "timeout waiting for done: state=%0d c1_busy=%b c1_done=%b pp_busy=%b",
                       dut.state, dut.c1_busy, dut.c1_done, dut.pp_busy);
        end
        // Conv1 has six valid channels, packed into a P=16 word.  Compare
        // only lanes selected by the expected valid mask; lanes 6..15 are
        // padding and are intentionally not part of the result.
        for (int i = 0; i < OUT_GROUPS; i++) begin
            for (int lane = 0; lane < `CNN_C1_OUT_C; lane++) begin
                if (conv1_snapshot[i][lane*DW +: DW] !==
                    expected_hex[i][lane*DW +: DW]) begin
                    $error("ping row %0d lane %0d mismatch: got %h expected %h",
                           i, lane,
                           conv1_snapshot[i][lane*DW +: DW],
                           expected_hex[i][lane*DW +: DW]);
                    errors++;
                end
            end
        end
        if (errors != 0) $fatal(1, "Conv1 post-proc/ReLU comparison failed: %0d errors", errors);
        $display("PASS: lenet Conv1 output matches Python golden");
        $finish;
    end
endmodule
