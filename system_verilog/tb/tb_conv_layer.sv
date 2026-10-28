`timescale 1ns/1ps

module tb_conv_layer;
    parameter int IN_H = 32;
    parameter int IN_W = 32;
    parameter int IN_C = 1;
    parameter int OUT_C = 6;
    parameter int KERNEL = 5;
    parameter int STRIDE = 1;
    parameter int PADDING = 0;
    parameter int P = 16;

    localparam int OUT_H = (IN_H + 2*PADDING - KERNEL)/STRIDE + 1;
    localparam int OUT_W = (IN_W + 2*PADDING - KERNEL)/STRIDE + 1;
    localparam int IN_DEPTH = IN_H*IN_W*IN_C;
    localparam int OUT_DEPTH = OUT_H*OUT_W*OUT_C;
    localparam int K_DIM = KERNEL*KERNEL*IN_C;
    localparam int GROUPS = (OUT_C+P-1)/P;
    localparam int WEIGHT_ROWS = GROUPS*K_DIM;
    localparam int IN_AW = (IN_DEPTH > 1) ? $clog2(IN_DEPTH) : 1;
    localparam int OUT_AW = (OUT_DEPTH > 1) ? $clog2(OUT_DEPTH) : 1;
    localparam int WEIGHT_AW = (WEIGHT_ROWS > 1) ? $clog2(WEIGHT_ROWS) : 1;
    localparam int BIAS_AW = (GROUPS > 1) ? $clog2(GROUPS) : 1;
    localparam int OUT_GROUP_AW = (OUT_H*OUT_W*GROUPS > 1) ?
                                  $clog2(OUT_H*OUT_W*GROUPS) : 1;

    logic clk = 1'b0;
    logic reset = 1'b1;
    logic start = 1'b0;
    always #5 clk = ~clk;

    logic [IN_AW-1:0] in_addr;
    logic signed [7:0] in_data;
    logic [WEIGHT_AW-1:0] weight_addr;
    logic [P-1:0][7:0] weight_data;
    logic [BIAS_AW-1:0] bias_addr;
    logic signed [P-1:0][31:0] bias_data;
    logic out_group_we;
    logic [OUT_GROUP_AW-1:0] out_group_addr;
    logic [P-1:0] out_group_mask;
    logic signed [P-1:0][31:0] out_group_data;
    logic done, busy;

    logic signed [7:0] image [0:IN_DEPTH-1];
    logic [P-1:0][7:0] weights [0:WEIGHT_ROWS-1];
    logic signed [31:0] biases [0:OUT_C-1];
    logic signed [P-1:0][31:0] packed_biases [0:GROUPS-1];
    logic signed [31:0] expected [0:OUT_DEPTH-1];
    logic signed [31:0] received [0:OUT_DEPTH-1];

    // Model one-cycle image, packed-weight, and bias RAM latency.
    always_ff @(posedge clk) begin
        in_data <= image[in_addr];
        weight_data <= weights[weight_addr];
        bias_data <= packed_biases[bias_addr];
    end

    convLayer #(
        .IN_H(IN_H), .IN_W(IN_W), .IN_C(IN_C),
        .OUT_C(OUT_C), .KERNEL(KERNEL), .STRIDE(STRIDE),
        .PADDING(PADDING), .P(P)
    ) dut (.stream_guard(1'b0),.committed_rows('0),
           .in_row_addr(),.in_row_data('0),.*);

    int errors = 0;
    int outputs = 0;
    int cycles = 0;
    integer signed sum;
    integer signed pixel;
    integer signed weight;

    always @(posedge clk) begin
        if (out_group_we) begin
            for (int lane = 0; lane < P; lane++) begin
                if (out_group_mask[lane]) begin
                    int flat_addr;
                    flat_addr = (out_group_addr/GROUPS)*OUT_C
                              + (out_group_addr%GROUPS)*P + lane;
                    if (flat_addr >= OUT_DEPTH) begin
                        $error("Output address out of range: %0d", flat_addr);
                        errors++;
                    end else begin
                        received[flat_addr] = out_group_data[lane];
                        outputs++;
                    end
                end
            end
        end
    end

    initial begin
        for (int i = 0; i < IN_DEPTH; i++)
            image[i] = (i % 11) - 5;

        for (int row = 0; row < WEIGHT_ROWS; row++)
            weights[row] = '0;

        // Packed B layout: group*K_DIM + kernel index, with one channel per lane.
        for (int group_idx = 0; group_idx < GROUPS; group_idx++)
            packed_biases[group_idx] = '0;
        for (int oc = 0; oc < OUT_C; oc++) begin
            biases[oc] = (oc % 9) - 4;
            packed_biases[oc/P][oc%P] = (oc % 9) - 4;
            for (int k = 0; k < K_DIM; k++)
                weights[(oc/P)*K_DIM+k][oc%P] = ((oc*3+k*5) % 7) - 3;
        end

        // Independent golden convolution using HWC input and output layouts.
        for (int oy = 0; oy < OUT_H; oy++) begin
            for (int ox = 0; ox < OUT_W; ox++) begin
                for (int oc = 0; oc < OUT_C; oc++) begin
                    sum = biases[oc];
                    for (int ky = 0; ky < KERNEL; ky++) begin
                        for (int kx = 0; kx < KERNEL; kx++) begin
                            for (int ic = 0; ic < IN_C; ic++) begin
                                if (oy*STRIDE+ky-PADDING < 0 ||
                                    oy*STRIDE+ky-PADDING >= IN_H ||
                                    ox*STRIDE+kx-PADDING < 0 ||
                                    ox*STRIDE+kx-PADDING >= IN_W)
                                    pixel = 0;
                                else
                                    pixel = $signed(image[
                                        (((oy*STRIDE+ky-PADDING)*IN_W +
                                           ox*STRIDE+kx-PADDING)*IN_C) + ic]);

                                weight = $signed(weights[
                                    (oc/P)*K_DIM +
                                    (ky*KERNEL+kx)*IN_C+ic][oc%P]);
                                sum += pixel*weight;
                            end
                        end
                    end
                    expected[(oy*OUT_W+ox)*OUT_C+oc] = sum;
                    received[(oy*OUT_W+ox)*OUT_C+oc] = 'x;
                end
            end
        end

        repeat (3) @(posedge clk);
        @(negedge clk) reset = 1'b0;
        @(negedge clk) start = 1'b1;
        @(negedge clk) start = 1'b0;

        while (!done) begin
            @(negedge clk);
            cycles++;
            if (cycles > 2_000_000)
                $fatal(1, "Convolution timeout");
        end
        repeat (3) @(posedge clk);

        for (int i = 0; i < OUT_DEPTH; i++) begin
            if (received[i] !== expected[i]) begin
                $error("Output %0d: got %0d, expected %0d",
                       i, received[i], expected[i]);
                errors++;
            end
        end
        if (outputs != OUT_DEPTH) begin
            $error("Got %0d outputs, expected %0d", outputs, OUT_DEPTH);
            errors++;
        end

        if (errors == 0)
            $display("PASS conv %0dx%0dx%0d -> %0dx%0dx%0d (%0d cycles)",
                     IN_H, IN_W, IN_C, OUT_H, OUT_W, OUT_C, cycles);
        else
            $fatal(1, "FAIL: %0d convolution errors", errors);
        $finish;
    end
endmodule
