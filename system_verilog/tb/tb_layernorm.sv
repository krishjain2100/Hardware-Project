// ============================================================================
// tb_layernorm.sv
//
// Self-checking testbench for layernorm.sv.
// Verifies:
//   1. Row-wise mean and variance calculation (INT32).
//   2. Q8.8 Reciprocal square root ROM lookup.
//   3. Learnable gamma scaling and beta bias.
//   4. post_proc round-half-up, arithmetic right-shift, and INT8 saturation.
//   5. Handles multiple test vectors including zero variance, uniform spread,
//      and dynamic gamma/beta overrides.
// ============================================================================
`timescale 1ns / 1ps

module tb_layernorm;
    localparam int D          = 16;
    localparam int P          = 16;
    localparam int EPSILON    = 1;
    localparam int ROM_DEPTH  = 1024;
    localparam logic signed [16:0] MULT  = 17'sd1;
    localparam logic        [5:0]  SHIFT = 6'd8;

    logic clk = 0;
    always #5 clk = ~clk;

    logic reset;
    logic start;
    logic signed [P-1:0][7:0] in_data;
    logic [P-1:0]             in_mask;
    logic                     weights_override;
    logic signed [P-1:0][7:0] gamma_in;
    logic signed [P-1:0][31:0] beta_in;

    logic                     out_valid;
    logic [P-1:0]             out_mask;
    logic signed [P-1:0][7:0] out_data;
    logic signed [P-1:0][31:0] out_raw;
    logic                     busy;
    logic                     done;

    layernorm #(
        .D(D),
        .P(P),
        .NUM_LAYERS(1),
        .EPSILON(EPSILON),
        .ROM_DEPTH(ROM_DEPTH),
        .MULT(MULT),
        .SHIFT(SHIFT)
    ) dut (
        .clk(clk),
        .reset(reset),
        .start(start),
        .in_data(in_data),
        .in_mask(in_mask),
        .weights_override(weights_override),
        .gamma_in(gamma_in),
        .beta_in(beta_in),
        .out_valid(out_valid),
        .out_mask(out_mask),
        .out_data(out_data),
        .out_raw(out_raw),
        .busy(busy),
        .done(done)
    );

    int total_tests = 0;
    int error_count = 0;

    // Helper task to execute one vector and check against golden function
    task automatic run_test(
        input string test_name,
        input logic signed [P-1:0][7:0]  vec_in,
        input logic                      use_override,
        input logic signed [P-1:0][7:0]  g_in,
        input logic signed [P-1:0][31:0] b_in
    );
        int sum_x;
        int mean_x;
        int var_sum;
        int var_x;
        int rsqrt_idx;
        int rsqrt_shift;
        int rsqrt_q88;
        real rsqrt_real;
        int expected_out[P];
        int cyc_cnt;

        // Software golden model of the exact RTL arithmetic
        sum_x = 0;
        for (int i = 0; i < D; i++) sum_x += int'($signed(vec_in[i]));
        mean_x = sum_x / D;

        var_sum = 0;
        for (int i = 0; i < D; i++) begin
            int diff;
            diff = int'($signed(vec_in[i])) - mean_x;
            var_sum += (diff * diff);
        end
        var_x = var_sum / D;

        if (var_x < ROM_DEPTH) begin
            rsqrt_idx   = var_x;
            rsqrt_shift = 0;
        end else if ((var_x >>> 2) < ROM_DEPTH) begin
            rsqrt_idx   = var_x >>> 2;
            rsqrt_shift = 1;
        end else if ((var_x >>> 4) < ROM_DEPTH) begin
            rsqrt_idx   = var_x >>> 4;
            rsqrt_shift = 2;
        end else begin
            rsqrt_idx   = ROM_DEPTH - 1;
            rsqrt_shift = 2;
        end
        rsqrt_real = 256.0 / $sqrt(real'(rsqrt_idx + EPSILON));
        rsqrt_q88 = $rtoi(rsqrt_real + 0.5);

        for (int i = 0; i < P; i++) begin
            int diff, norm_val, scaled_val;
            int prod, round_offset, shifted, sat;
            int g, b;

            g = use_override ? int'($signed(g_in[i])) : 16;
            b = use_override ? int'($signed(b_in[i])) : 0;

            diff = int'($signed(vec_in[i])) - mean_x;
            norm_val = (diff * rsqrt_q88) >>> rsqrt_shift;
            scaled_val = (norm_val * g) + b;

            // post_proc round-half-up and saturation
            prod = scaled_val * int'($signed(MULT));
            round_offset = (SHIFT == 0) ? 0 : (1 << (SHIFT - 1));
            shifted = (prod + round_offset) >>> SHIFT;
            if (shifted < -128) sat = -128;
            else if (shifted > 127) sat = 127;
            else sat = shifted;

            expected_out[i] = sat;
        end

        // Apply inputs to DUT
        @(negedge clk);
        in_data          <= vec_in;
        in_mask          <= '1;
        weights_override <= use_override;
        gamma_in         <= g_in;
        beta_in          <= b_in;
        start            <= 1'b1;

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
        for (int i = 0; i < P; i++) begin
            total_tests++;
            if ($signed(out_data[i]) !== 8'(expected_out[i])) begin
                $display("[MISMATCH] %s lane %0d: RTL=%0d, Expected=%0d (diff=%0d, mean=%0d, var=%0d, rsqrt=%0d)",
                    test_name, i, $signed(out_data[i]), expected_out[i],
                    int'($signed(vec_in[i])) - mean_x, mean_x, var_x, rsqrt_q88);
                error_count++;
            end
        end

        $display("[PASS] %s in %0d cycles (Mean=%0d, Var=%0d, Rsqrt_Q8.8=%0d)",
            test_name, cyc_cnt, mean_x, var_x, rsqrt_q88);
    endtask

    initial begin
        logic signed [P-1:0][7:0]  vec;
        logic signed [P-1:0][7:0]  g_vec;
        logic signed [P-1:0][31:0] b_vec;

        reset = 1'b1;
        start = 1'b0;
        weights_override = 1'b0;
        in_mask = '1;
        in_data = '0;
        gamma_in = '0;
        beta_in = '0;

        repeat (4) @(posedge clk);
        reset = 1'b0;
        repeat (2) @(posedge clk);

        $display("=================================================");
        $display("   TESTBENCH: layernorm.sv Verification");
        $display("=================================================");

        // Test 1: Uniform vector (zero variance)
        for (int i = 0; i < P; i++) vec[i] = 8'sd42;
        run_test("Test 1: Uniform Constant Vector (Zero Variance)", vec, 1'b0, '0, '0);

        // Test 2: Symmetric bipolar vector (-10 to +10)
        for (int i = 0; i < P; i++) vec[i] = 8'((i < 8) ? -10 : 10);
        run_test("Test 2: Bipolar Vector", vec, 1'b0, '0, '0);

        // Test 3: Ramp / Gradient vector (-15 to +15)
        for (int i = 0; i < P; i++) vec[i] = 8'(-15 + (i * 2));
        run_test("Test 3: Ramp Vector", vec, 1'b0, '0, '0);

        // Test 4: Dynamic gamma and beta override (gamma=2, beta=5)
        for (int i = 0; i < P; i++) begin
            vec[i]   = 8'(-8 + i);
            g_vec[i] = 8'sd2;
            b_vec[i] = 32'sd5;
        end
        run_test("Test 4: Scaled Gamma=2 and Bias Beta=5", vec, 1'b1, g_vec, b_vec);

        // Test 5: High variance vector (-100 to +100)
        for (int i = 0; i < P; i++) vec[i] = 8'((i % 2 == 0) ? -100 : 100);
        run_test("Test 5: Large Variance Vector (-100, 100)", vec, 1'b0, '0, '0);

        $display("=================================================");
        if (error_count == 0) begin
            $display(">>> ALL %0d CHECKS PASSED FOR layernorm.sv! <<<", total_tests);
        end else begin
            $fatal(1, ">>> FAIL: %0d / %0d errors in layernorm.sv! <<<", error_count, total_tests);
        end
        $display("=================================================");
        $finish;
    end

endmodule
