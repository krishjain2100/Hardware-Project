`timescale 1ns/1ps

// Compare every issued image address against an independent im2col decoder.
module tb_conv_address_counter #(
    parameter int IN_H = 7, IN_W = 8, IN_C = 3,
    parameter int OUT_C = 5, KERNEL = 3, STRIDE = 2,
    parameter int PADDING = 1, P = 4
);
    localparam int OUT_H = (IN_H + 2*PADDING - KERNEL)/STRIDE + 1;
    localparam int OUT_W = (IN_W + 2*PADDING - KERNEL)/STRIDE + 1;
    localparam int K_DIM = KERNEL*KERNEL*IN_C;
    localparam int IN_AW = $clog2(IN_H*IN_W*IN_C);
    localparam int OUT_AW = $clog2(OUT_H*OUT_W*((OUT_C+P-1)/P));
    logic clk = 0, reset = 1, start = 0;
    always #5 clk = ~clk;
    logic [IN_AW-1:0] in_addr;
    logic signed [7:0] in_data;
    localparam int IN_ROWS = (P % IN_C == 0) ? (IN_H*IN_W*IN_C+P-1)/P : IN_H*IN_W*((IN_C+P-1)/P);
    logic [((IN_ROWS > 1) ? $clog2(IN_ROWS) : 1)-1:0] in_row_addr;
    logic [P-1:0][7:0] in_row_data = '0;
    always_ff @(posedge clk) in_data <= 8'(in_addr % 127);
    logic out_group_we, done, busy;
    logic [OUT_AW-1:0] out_group_addr;
    logic [P-1:0] out_group_mask;
    logic signed [P-1:0][31:0] out_group_data;
    int requests = 0;
    int logical_addr, patch, term, oy, ox, ky, kx, ic, iy, ix, expected;

    convLayer #(.IN_H(IN_H), .IN_W(IN_W), .IN_C(IN_C),
                .OUT_C(OUT_C), .KERNEL(KERNEL), .STRIDE(STRIDE),
                .PADDING(PADDING), .P(P)) dut (
                    .stream_guard(1'b0),.committed_rows('0),
                    .clk,.reset,.start,.in_addr,.in_data,.in_row_addr,.in_row_data,
                    .out_group_we,.out_group_addr,.out_group_mask,.out_group_data,
                    .done,.busy);

    always @(negedge clk) if (!reset && dut.mm_a_issue) begin
        logical_addr = dut.mm_a_addr;
        patch = logical_addr / K_DIM;
        term = logical_addr % K_DIM;
        oy = patch / OUT_W;
        ox = patch % OUT_W;
        ky = term / (KERNEL*IN_C);
        kx = (term / IN_C) % KERNEL;
        ic = term % IN_C;
        iy = oy*STRIDE + ky - PADDING;
        ix = ox*STRIDE + kx - PADDING;
        expected = (iy < 0 || iy >= IN_H || ix < 0 || ix >= IN_W) ?
                   0 : (iy*IN_W+ix)*IN_C+ic;
        if (in_addr !== IN_AW'(expected))
            $fatal(1, "A[%0d]: address %0d expected %0d", logical_addr,
                   in_addr, expected);
        if (dut.is_padding !==
            (iy < 0 || iy >= IN_H || ix < 0 || ix >= IN_W))
            $fatal(1, "A[%0d]: padding mismatch", logical_addr);
        requests++;
    end

    // Check the padding mask against the synchronous RAM response one cycle
    // after ISSUE. A boundary crossing must not mask the following pixel.
    always @(negedge clk) if (!reset && dut.u_matmul.g_v2.u_impl.s0_v) begin
        int row, k, py, px, ty, tx, tc, ry, rx, image_index;
        row = dut.u_matmul.g_v2.u_impl.s0_row;
        k = dut.u_matmul.g_v2.u_impl.s0_k;
        py = row / OUT_W;
        px = row % OUT_W;
        ty = k / (KERNEL*IN_C);
        tx = (k / IN_C) % KERNEL;
        tc = k % IN_C;
        ry = py*STRIDE + ty - PADDING;
        rx = px*STRIDE + tx - PADDING;
        image_index = (ry*IN_W+rx)*IN_C+tc;
        if (dut.mm_a_data !==
            ((ry < 0 || ry >= IN_H || rx < 0 || rx >= IN_W) ?
             8'sd0 : 8'(image_index % 127)))
            $fatal(1, "A row %0d term %0d: data %0d", row, k, dut.mm_a_data);
    end

    initial begin
        repeat (3) @(negedge clk);
        reset = 0;
        @(negedge clk) start = 1;
        @(negedge clk) start = 0;
        wait (done);
        if (requests != OUT_H*OUT_W*((OUT_C+P-1)/P)*K_DIM)
            $fatal(1, "Checked %0d requests, expected %0d", requests,
                   OUT_H*OUT_W*((OUT_C+P-1)/P)*K_DIM);
        $display("PASS conv address counters: P=%0d, %0d requests", P, requests);
        $finish;
    end
    initial begin
        #1000000;
        $fatal(1, "Address test timed out");
    end
endmodule
