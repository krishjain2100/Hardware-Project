`timescale 1ns / 1ps
module tb_mlp_net #(parameter int P = 16);
    localparam int IN_DIM = 784, OUT_DIM = 10;
    localparam int IG = (IN_DIM + P - 1) / P;
    localparam int OG = (OUT_DIM + P - 1) / P;
    localparam int IAW = (IG > 1) ? $clog2(IG) : 1;
    localparam int OAW = (OG > 1) ? $clog2(OG) : 1;

    logic clk = 0, reset = 1, start = 0, in_group_we = 0;
    logic [IAW-1:0] in_group_addr;
    logic [P-1:0] in_group_mask;
    logic signed [P-1:0][7:0] in_group_data;
    logic busy, done;
    logic [OAW-1:0] out_group_addr;
    logic signed [P-1:0][31:0] out_group_data;
    logic [P-1:0] out_group_mask;
    logic [3:0] pred_class;

    logic [P*8-1:0] image_mem [0:IG-1];
    integer cycles = 0;

    always #5 clk = ~clk;

    mlp_net #(.P(P)) dut (.*);

    initial begin
        $readmemh("system_verilog/mem/mlp/test_img.hex", image_mem);
        in_group_data = '0; in_group_mask = '1; in_group_addr = '0; out_group_addr = '0;
        repeat (3) @(negedge clk); reset = 0;

        for (int i = 0; i < IG; i++) begin
            @(negedge clk);
            in_group_we = 1; in_group_addr = i; in_group_data = image_mem[i];
            in_group_mask = '0;
            for (int l = 0; l < P; l++) if (i * P + l < IN_DIM) in_group_mask[l] = 1'b1;
        end
        @(negedge clk); in_group_we = 0; start = 1; @(negedge clk); start = 0;

        while (!done) begin
            @(negedge clk); cycles++;
            if (cycles > 1000000) $fatal(1, "timeout");
        end

        out_group_addr = 0; #1;
        $display("=== FashionMNIST MLP Results ===");
        for (int i = 0; i < 10; i++) begin
            $display("  Class %0d logit: %0d", i, $signed(out_group_data[i]));
        end
        $display("Predicted Class: %0d (Expected: 9 - Ankle boot)", pred_class);
        if (pred_class != 4'd9) $fatal(1, "FAIL FashionMNIST MLP: predicted class %0d, expected 9", pred_class);
        $display("PASS FashionMNIST MLP (cycles: %0d)", cycles);
        $finish;
    end
endmodule
