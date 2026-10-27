// ============================================================================
// tb_softmax.sv
//
// Self-checking testbench for softmax.sv.
// Verifies:
//   1. Step 1: Max-subtraction for numerical stability (all exp inputs <= 0).
//   2. Step 2: Exponential ROM lookup table mapping negative indices to 1.0=127.
//   3. Step 3: INT32 summation of exponents and fixed-point scaled division.
//   4. post_proc round-half-up and INT8 requantization.
//   5. Masked attention (padded tokens receive 0 probability).
// ============================================================================
`timescale 1ns / 1ps

module tb_softmax;
    localparam int P              = 16;
    localparam int SCORE_WIDTH    = 8;
    localparam int EXP_ROM_DEPTH  = 256;
    localparam real EXP_STEP_SIZE = 0.125;
    localparam int DIV_SCALE_BITS = 15;
    localparam logic signed [16:0] MULT  = 17'sd127;
    localparam logic        [5:0]  SHIFT = 6'd15;

    logic clk = 0;
    always #5 clk = ~clk;

    logic reset;
    logic start;
    logic signed [P-1:0][SCORE_WIDTH-1:0] in_data;
    logic [P-1:0]                         in_mask;

    logic                                 out_valid;
    logic [P-1:0]                         out_mask;
    logic signed [P-1:0][7:0]             out_data;
    logic signed [P-1:0][31:0]            out_raw;
    logic                                 busy;
    logic                                 done;

    softmax #(
        .P(P),
        .SCORE_WIDTH(SCORE_WIDTH),
        .EXP_ROM_DEPTH(EXP_ROM_DEPTH),
        .EXP_STEP_SIZE(EXP_STEP_SIZE),
        .DIV_SCALE_BITS(DIV_SCALE_BITS),
        .MULT(MULT),
        .SHIFT(SHIFT)
    ) dut (
        .clk(clk),
        .reset(reset),
        .start(start),
        .in_data(in_data),
        .in_mask(in_mask),
        .out_valid(out_valid),
        .out_mask(out_mask),
        .out_data(out_data),
        .out_raw(out_raw),
        .busy(busy),
        .done(done)
    );

    int total_tests = 0;
    int error_count = 0;

    // Golden model task matching exact RTL fixed-point operations
    task automatic run_test(
        input string test_name,
        input logic signed [P-1:0][SCORE_WIDTH-1:0] vec_in,
        input logic [P-1:0]                         mask_in
    );
        int max_s;
        int exp_lut[P];
        int exp_sum_val;
        int expected_out[P];
        int cyc_cnt;
        logic first_val;

        // Step 1: Find max over active mask
        first_val = 1'b1;
        max_s = -128;
        for (int j = 0; j < P; j++) begin
            if (mask_in[j]) begin
                if (first_val || ($signed(vec_in[j]) > max_s)) begin
                    max_s = int'($signed(vec_in[j]));
                    first_val = 1'b0;
                end
            end
        end

        // Step 2: Exponential LUT (scale 1.0 = 127)
        for (int j = 0; j < P; j++) begin
            if (mask_in[j]) begin
                int diff;
                real val;
                diff = max_s - int'($signed(vec_in[j]));
                if (diff >= EXP_ROM_DEPTH) diff = EXP_ROM_DEPTH - 1;
                val = 127.0 * $exp(-1.0 * real'(diff) * EXP_STEP_SIZE);
                exp_lut[j] = $rtoi(val + 0.5);
            end else begin
                exp_lut[j] = 0;
            end
        end

        // Step 3: Summation
        exp_sum_val = 0;
        for (int j = 0; j < P; j++) begin
            if (mask_in[j]) exp_sum_val += exp_lut[j];
        end

        // Step 3 & post_proc: Division and requantization
        for (int j = 0; j < P; j++) begin
            if (mask_in[j] && (exp_sum_val > 0)) begin
                longint scaled_num;
                int quotient;
                longint prod, round_offset, shifted, sat;

                scaled_num = (longint'(exp_lut[j])) << DIV_SCALE_BITS;
                quotient = int'(scaled_num / exp_sum_val);

                prod = longint'(quotient) * longint'($signed(MULT));
                round_offset = (SHIFT == 0) ? 0 : (longint'(1) << (SHIFT - 1));
                shifted = (prod + round_offset) >>> SHIFT;

                if (shifted < -128) sat = -128;
                else if (shifted > 127) sat = 127;
                else sat = shifted;

                expected_out[j] = int'(sat);
            end else begin
                expected_out[j] = 0;
            end
        end

        // Apply inputs to DUT
        @(negedge clk);
        in_data <= vec_in;
        in_mask <= mask_in;
        start   <= 1'b1;

        @(negedge clk);
        start <= 1'b0;

        // Wait for done
        cyc_cnt = 0;
        while (!done && cyc_cnt < 100) begin
            @(posedge clk);
            cyc_cnt++;
        end

        if (!done) begin
            $display("[FAIL] %s: Timeout waiting for done!", test_name);
            error_count++;
            disable run_test;
        end

        // Check output values
        for (int j = 0; j < P; j++) begin
            total_tests++;
            if ($signed(out_data[j]) !== 8'(expected_out[j])) begin
                $display("[MISMATCH] %s lane %0d: RTL=%0d, Expected=%0d (input=%0d, max=%0d, exp=%0d, sum=%0d)",
                    test_name, j, $signed(out_data[j]), expected_out[j],
                    $signed(vec_in[j]), max_s, exp_lut[j], exp_sum_val);
                error_count++;
            end
        end

        $display("[PASS] %s in %0d cycles (Max=%0d, ExpSum=%0d)",
            test_name, cyc_cnt, max_s, exp_sum_val);
    endtask

    initial begin
        logic signed [P-1:0][SCORE_WIDTH-1:0] scores;
        logic [P-1:0] mask;

        reset = 1'b1;
        start = 1'b0;
        in_mask = '1;
        in_data = '0;

        repeat (4) @(posedge clk);
        reset = 1'b0;
        repeat (2) @(posedge clk);

        $display("=================================================");
        $display("   TESTBENCH: softmax.sv Verification");
        $display("=================================================");

        // Test 1: Equal attention scores
        for (int i = 0; i < P; i++) scores[i] = 8'sd10;
        run_test("Test 1: Uniform Identical Scores", scores, '1);

        // Test 2: One dominant attention score
        for (int i = 0; i < P; i++) scores[i] = -8'sd10;
        scores[0] = 8'sd20; // Token 0 dominates
        run_test("Test 2: Dominant Attention Score at index 0", scores, '1);

        // Test 3: Gradient / Ramp scores
        for (int i = 0; i < P; i++) scores[i] = 8'(-8 + i);
        run_test("Test 3: Gradient Scores (-8 to +7)", scores, '1);

        // Test 4: All negative scores
        for (int i = 0; i < P; i++) scores[i] = 8'(-50 + (i * 2));
        run_test("Test 4: Negative Attention Logits", scores, '1);

        // Test 5: Masked attention (first 8 tokens active, last 8 masked out)
        for (int i = 0; i < P; i++) scores[i] = 8'(i);
        mask = 16'h00FF; // lower 8 active
        run_test("Test 5: Masked Attention (Causal / Padding Mask)", scores, mask);

        $display("=================================================");
        if (error_count == 0) begin
            $display(">>> ALL %0d CHECKS PASSED FOR softmax.sv! <<<", total_tests);
        end else begin
            $fatal(1, ">>> FAIL: %0d / %0d errors in softmax.sv! <<<", error_count, total_tests);
        end
        $display("=================================================");
        $finish;
    end

endmodule
