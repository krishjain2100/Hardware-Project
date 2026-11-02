`timescale 1ns/1ps
module tb_padding_stride;
    logic clk = 0, reset = 1, start = 0;
    always #5 clk = ~clk;
    wire [3:0] row_addr;
    logic [7:0] row_data;
    wire ready;
    logic issue = 0;
    wire [7:0] a_data;
    logic [7:0] image [0:8];
    logic [7:0] expected [0:8][0:8];

    conv_line_buffer #(.IN_H(3), .IN_W(3), .IN_C(1), .KERNEL(3),
        .PADDING(1), .P(1), .K_PAR(1), .ROW_AW(4)) dut (
        .clk, .reset, .start, .stream_guard(1'b0), .committed_rows('0),
        .row_addr, .row_data, .ready, .issue, .a_data);
    always @(posedge clk) row_data <= image[row_addr];

    logic pool_valid = 0;
    logic signed [7:0] pool_data = 0;
    wire pool_we;
    wire [1:0] pool_addr;
    wire signed [7:0] pool_out;
    wire pool_busy;
    integer pool_count = 0;
    pool_stream #(.P(1), .IN_H(3), .IN_W(3), .STRIDE(1)) pool (
        .clk, .reset, .start, .in_valid(pool_valid), .in_data(pool_data),
        .out_we(pool_we), .out_addr(pool_addr), .out_data(pool_out), .busy(pool_busy));
    wire pool3_we;
    wire signed [7:0] pool3_out;
    integer pool3_count = 0;
    pool_stream #(.P(1), .IN_H(3), .IN_W(3), .STRIDE(3)) pool3 (
        .clk, .reset, .start, .in_valid(pool_valid), .in_data(pool_data),
        .out_we(pool3_we), .out_addr(), .out_data(pool3_out), .busy());

    initial begin
        for (int i = 0; i < 9; i++) image[i] = 8'(i+1);
        for (int y = 0; y < 3; y++)
            for (int x = 0; x < 3; x++)
                for (int ky = 0; ky < 3; ky++)
                    for (int kx = 0; kx < 3; kx++)
                        expected[y*3+x][ky*3+kx] =
                            ((y+ky == 0) || (y+ky == 4) ||
                             (x+kx == 0) || (x+kx == 4)) ? 0 : image[(y+ky-1)*3+x+kx-1];
        repeat (2) @(negedge clk);
        reset = 0;
        start = 1;
        @(negedge clk);
        start = 0;
        fork
            begin
                for (int pos = 0; pos < 9; pos++) begin
                    for (int term = 0; term < 9; term++) begin
                        while (!ready) @(negedge clk);
                        issue = 1;
                        @(posedge clk);
                        #1;
                        if (a_data !== expected[pos][term])
                            $fatal(1, "padding pos=%0d term=%0d got=%0d expected=%0d", pos, term, a_data, expected[pos][term]);
                        @(negedge clk);
                        issue = 0;
                    end
                end
                $display("PASS padded line buffer: 9 windows");
            end
            begin
                for (int i = 1; i <= 9; i++) begin
                    @(negedge clk);
                    pool_valid = 1;
                    pool_data = 8'(i);
                end
                @(negedge clk);
                pool_valid = 0;
            end
        join
        repeat (2) @(negedge clk);
        if (pool_count != 4) $fatal(1, "pool count=%0d", pool_count);
        if (pool3_count != 1) $fatal(1, "stride-three pool count=%0d", pool3_count);
        $display("PASS stride-one and stride-three pool");
        $finish;
    end
    always @(negedge clk) begin
        if (pool3_we) begin
            if (pool3_count != 0 || pool3_out !== 5)
                $fatal(1, "stride-three output=%0d count=%0d", pool3_out, pool3_count);
            pool3_count = pool3_count + 1;
        end
        if (pool_we) begin
            case (pool_count)
                0: if (pool_out !== 5) $fatal(1, "pool 0=%0d", pool_out);
                1: if (pool_out !== 6) $fatal(1, "pool 1=%0d", pool_out);
                2: if (pool_out !== 8) $fatal(1, "pool 2=%0d", pool_out);
                3: if (pool_out !== 9) $fatal(1, "pool 3=%0d", pool_out);
                default: $fatal(1, "extra pool output");
            endcase
            pool_count = pool_count + 1;
        end
    end
    initial begin
        #100000;
        $fatal(1, "timeout");
    end
endmodule
