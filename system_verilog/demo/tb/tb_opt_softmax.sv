`timescale 1ns / 1ps
// softmax optimisation demo: the same score rows through DIV_CYCLES = 1, 4 and 8
// side by side (T12, T12b, T18). one division step block per cycle is reused, so
// more cycles means a shorter clock path. outputs must stay identical, and every
// quotient must equal exact floor division.
module tb_opt_softmax;
    parameter int ROWS = 200;
    localparam int P = 32, W = 13;

    logic clk = 0, reset = 1, start = 0;
    always #5 clk = ~clk;
    logic signed [P-1:0][W-1:0] scores = '0;
    logic [P-1:0] mask = '0;

    logic signed [P-1:0][7:0] out1, out4, out8;
    logic [P-1:0] omask1, omask4, omask8;
    logic done1, done4, done8, busy1, busy4, busy8;

    softmax #(.P(P), .SCORE_WIDTH(W), .DIV_CYCLES(1)) u_div1 (.clk, .reset, .start,
        .in_data(scores), .in_mask(mask), .out_valid(), .out_mask(omask1), .out_data(out1), .busy(busy1), .done(done1));
    softmax #(.P(P), .SCORE_WIDTH(W), .DIV_CYCLES(4)) u_div4 (.clk, .reset, .start,
        .in_data(scores), .in_mask(mask), .out_valid(), .out_mask(omask4), .out_data(out4), .busy(busy4), .done(done4));
    softmax #(.P(P), .SCORE_WIDTH(W), .DIV_CYCLES(8)) u_div8 (.clk, .reset, .start,
        .in_data(scores), .in_mask(mask), .out_valid(), .out_mask(omask8), .out_data(out8), .busy(busy8), .done(done8));

    // readable copies for the waveform
    wire [2:0] state1 = u_div1.state, state4 = u_div4.state, state8 = u_div8.state;
    wire signed [7:0] prob1_0 = out1[0], prob4_0 = out4[0], prob8_0 = out8[0];
    logic outputs_equal = 1;
    int row = 0, lat1 = 0, lat4 = 0, lat8 = 0, t0 = 0, cycles = 0;
    int bad_out = 0, bad_quot = 0, n_quot = 0;

    always @(posedge clk) cycles <= cycles + 1;

    // exact floor division check, at the cycle the quotients leave the divider
    always @(negedge clk) if (!reset && u_div8.pp_in_valid) begin
        for (int j = 0; j < P; j++) begin
            int e, want;
            e = int'(u_div8.exp_masked[j]);
            want = (mask[j] && u_div8.exp_sum > 0) ? (e << 15) / int'(u_div8.exp_sum) : 0;
            n_quot++;
            if (int'(u_div8.pp_in_data[j]) != want) bad_quot++;
        end
    end

    reg [1023:0] wave_file;
    initial begin
        if ($value$plusargs("wave=%s", wave_file)) begin
            $dumpfile(wave_file);
            $dumpvars(0, clk, start, row, state1, state4, state8, done1, done4, done8,
                      prob1_0, prob4_0, prob8_0, outputs_equal, u_div8.div_cnt, u_div8.exp_sum);
        end
        repeat (3) @(negedge clk);
        reset = 0;
        repeat (2) @(negedge clk);

        for (row = 0; row < ROWS; row++) begin
            int active;
            bit got1, got4, got8;
            // a causal row: only the first lanes are active; row 0 uses all of them
            active = (row == 0) ? P : 1 + $urandom_range(P - 1);
            for (int j = 0; j < P; j++) begin
                scores[j] = W'($signed($urandom_range(240)) - 120);
                mask[j] = (j < active);
            end
            start = 1;
            t0 = cycles;
            @(negedge clk) start = 0;
            got1 = 0; got4 = 0; got8 = 0;
            while (!(got1 && got4 && got8)) begin
                @(negedge clk);
                if (done1 && !got1) begin got1 = 1; lat1 = cycles - t0; end
                if (done4 && !got4) begin got4 = 1; lat4 = cycles - t0; end
                if (done8 && !got8) begin got8 = 1; lat8 = cycles - t0; end
            end
            outputs_equal = (out1 === out8) && (out4 === out8) && (omask1 === omask8) && (omask4 === omask8);
            if (!outputs_equal) begin
                bad_out++;
                $display("ERROR row %0d: DIV_CYCLES variants disagree", row);
            end
            repeat (2) @(negedge clk);
        end

        $display("softmax latency per row: DIV_CYCLES=1: %0d, 4: %0d, 8: %0d cycles", lat1, lat4, lat8);
        $display("values checked (mismatches): rows %0d (%0d), quotients vs floor division %0d (%0d)",
                 ROWS, bad_out, n_quot, bad_quot);
        if (bad_out == 0 && bad_quot == 0 && n_quot > 0) $display("PASS softmax DIV_CYCLES 1/4/8");
        else $fatal(1, "FAIL softmax");
        $finish;
    end
endmodule
