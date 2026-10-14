`timescale 1ns/1ps
`include "mlp_params.svh"

// End-to-end testbench. MLP_IMPL and MATMUL_IMPL are independent compile-time choices.
module tb_mlp;
    parameter int MLP_IMPL = 2;
    parameter int MATMUL_IMPL = 2;
    parameter int P = 16;
    parameter bit ZERO_SKIP = 1'b1;
    parameter int NUM_IMAGES = 1;
    parameter W_FILE = "../MLP/mem/weights_p16.hex";
    parameter B_FILE = "../MLP/mem/bias.hex";

    localparam int D0 = `MLP_D0;
    localparam int D3 = `MLP_D3;
    localparam int MAX_CYCLES = 1_000_000;

    logic clk = 1'b0;
    logic reset = 1'b1;
    logic in_we = 1'b0;
    logic [$clog2(D0)-1:0] in_addr = '0;
    logic signed [7:0] in_data = '0;
    logic start = 1'b0;
    logic [$clog2(D3)-1:0] out_addr = '0;
    logic busy, done;
    logic signed [31:0] out_data;
    logic [$clog2(D3)-1:0] pred_class;
    always #5 clk = ~clk;

    logic signed [7:0] images [0:NUM_IMAGES*D0-1];
    logic signed [31:0] expected_logits [0:NUM_IMAGES*D3-1];
    logic [7:0] expected_predictions [0:NUM_IMAGES-1];
    logic signed [31:0] hardware_logits [0:D3-1];

    if (MLP_IMPL == 1) begin : g_mlp_v1
        mlp_v1 #(.MATMUL_IMPL(MATMUL_IMPL), .P(P), .ZERO_SKIP(ZERO_SKIP),
                 .W_FILE(W_FILE), .B_FILE(B_FILE)) dut (.*);
    end else if (MLP_IMPL == 2) begin : g_mlp_v2
        mlp_v2 #(.MATMUL_IMPL(MATMUL_IMPL), .P(P), .ZERO_SKIP(ZERO_SKIP),
                 .W_FILE(W_FILE), .B_FILE(B_FILE)) dut (.*);
    end else begin : g_invalid_mlp
        initial $fatal(1, "MLP_IMPL must be 1 or 2");
    end

    int image_index, element, cycles, errors = 0;

    initial begin
        $readmemh("../MLP/mem/inputs.hex", images);
        $readmemh("../MLP/mem/exp_logits.hex", expected_logits);
        $readmemh("../MLP/mem/exp_pred.hex", expected_predictions);

        repeat (3) @(posedge clk);
        @(negedge clk) reset = 1'b0;

        for (image_index = 0; image_index < NUM_IMAGES; image_index++) begin
            for (element = 0; element < D0; element++) begin
                @(negedge clk);
                in_we = 1'b1;
                in_addr = element;
                in_data = images[image_index*D0 + element];
            end
            @(negedge clk);
            in_we = 1'b0;
            start = 1'b1;
            @(negedge clk) start = 1'b0;

            cycles = 0;
            while (!done) begin
                @(negedge clk);
                cycles++;
                if (cycles > MAX_CYCLES) $fatal(1, "MLP timeout on image %0d", image_index);
            end

            // The logits BRAM has one-cycle read latency.
            for (element = 0; element < D3; element++) begin
                out_addr = element;
                @(negedge clk);
                hardware_logits[element] = out_data;
            end

            for (element = 0; element < D3; element++) begin
                if (hardware_logits[element] !== expected_logits[image_index*D3 + element]) begin
                    $error("Image %0d logit %0d: got %0d expected %0d", image_index, element,
                           hardware_logits[element], expected_logits[image_index*D3 + element]);
                    errors++;
                end
            end
            if (pred_class !== expected_predictions[image_index]) begin
                $error("Image %0d prediction: got %0d expected %0d", image_index,
                       pred_class, expected_predictions[image_index]);
                errors++;
            end
            $display("image %0d: prediction=%0d cycles=%0d", image_index, pred_class, cycles);
        end

        if (errors == 0)
            $display("PASS mlp_v%0d with matmul_v%0d (%0d image(s))",
                     MLP_IMPL, MATMUL_IMPL, NUM_IMAGES);
        else
            $fatal(1, "FAIL: %0d MLP errors", errors);
        $finish;
    end
endmodule
