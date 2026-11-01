`timescale 1ns / 1ps
// post_proc optimisation demo (T2, T2ff): MULT_IS_ONE = 0 and 1 side by side with
// mult = 1. the flagged instance builds no multiplier and carries only the 8-bit q
// down its pipeline, yet valid, latency and output must match on every cycle.
module tb_opt_post_proc;
    parameter int BURSTS = 60;
    localparam int P = 16, NW = 16;

    logic clk = 0, reset = 1, in_valid = 0;
    always #5 clk = ~clk;
    logic [NW-1:0] in_base = 0;
    logic [P-1:0] in_mask = '1;
    logic signed [P-1:0][31:0] in_data = '0;
    logic [5:0] shift = 0;

    logic valid_full, valid_one;
    logic [NW-1:0] base_full, base_one;
    logic signed [P-1:0][7:0] q_full, q_one;

    post_proc #(.P(P), .NW(NW), .MULT_IS_ONE(1'b0)) u_full (.clk, .reset,
        .in_group_valid(in_valid), .in_group_base(in_base), .in_group_mask(in_mask), .in_group_data(in_data),
        .mult(17'sd1), .shift, .out_group_valid(valid_full), .out_group_base(base_full),
        .out_group_mask(), .out_group_raw(), .out_group_q(q_full), .busy());
    post_proc #(.P(P), .NW(NW), .MULT_IS_ONE(1'b1)) u_one (.clk, .reset,
        .in_group_valid(in_valid), .in_group_base(in_base), .in_group_mask(in_mask), .in_group_data(in_data),
        .mult(17'sd1), .shift, .out_group_valid(valid_one), .out_group_base(base_one),
        .out_group_mask(), .out_group_raw(), .out_group_q(q_one), .busy());

    // readable copies for the waveform
    wire signed [31:0] in0 = in_data[0];
    wire signed [7:0] q0_full = q_full[0], q0_one = q_one[0];
    logic same = 1;
    int groups = 0, bad = 0;

    always @(negedge clk) if (!reset) begin
        same = (valid_full === valid_one) && (!valid_full || (q_full === q_one && base_full === base_one));
        if (!same) bad++;
        if (valid_full) groups++;
    end

    reg [1023:0] wave_file;
    initial begin
        if ($value$plusargs("wave=%s", wave_file)) begin
            $dumpfile(wave_file);
            $dumpvars(0, clk, in_valid, in_base, in0, shift, valid_full, valid_one, q0_full, q0_one, same);
        end
        repeat (3) @(negedge clk);
        reset = 0;
        repeat (2) @(negedge clk);

        // shift is a static setting for a whole burst, as in the callers
        for (int b = 0; b < BURSTS; b++) begin
            shift = 6'(b % 16);
            repeat (8) begin
                in_valid = 1;
                in_base = in_base + 1;
                for (int l = 0; l < P; l++)
                    case ($urandom_range(3))
                        0: in_data[l] = $signed($urandom_range(400)) - 200;     // around the int8 limits
                        1: in_data[l] = 32'($urandom);                          // full range
                        2: in_data[l] = (l % 2) ? 32'h7fffffff : 32'h80000000;  // extremes
                        default: in_data[l] = $signed($urandom_range(2000000)) - 1000000;
                    endcase
                @(negedge clk);
            end
            in_valid = 0;
            repeat (5) @(negedge clk);   // drain before the shift changes
        end

        $display("groups compared (mismatching cycles): %0d (%0d)", groups, bad);
        if (bad == 0 && groups == BURSTS * 8) $display("PASS post_proc MULT_IS_ONE");
        else $fatal(1, "FAIL post_proc");
        $finish;
    end
endmodule
