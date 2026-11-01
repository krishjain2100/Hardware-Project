`timescale 1ns / 1ps
// layernorm optimisation demo (T3, T10): the narrow datapath against a wide
// 32-bit reference written here. the 9-bit differences must never overflow,
// and every output must match the wide calculation, including extreme rows.
module tb_opt_layernorm;
    parameter int RANDOM_ROWS = 100;
    localparam int D = 64, ROM_DEPTH = 1024, SHIFT = 8;

    logic clk = 0, reset = 1, start = 0;
    always #5 clk = ~clk;
    logic signed [D-1:0][7:0] x = '0, gamma = '0, out;
    logic signed [D-1:0][31:0] beta = '0;
    logic out_valid, busy, done;

    layernorm #(.D(D)) dut (.clk, .reset, .start, .in_data(x), .in_gamma(gamma), .in_beta(beta),
                            .out_valid, .out_data(out), .busy, .done);

    // wide reference
    int ref_d [0:D-1];
    int ref_mean = 0, ref_var = 0, ref_addr = 0, ref_shift = 0;
    longint ref_vsum = 0;

    // readable copies for the waveform: lane 0, narrow next to wide
    wire [2:0] state = dut.state;
    wire signed [8:0] d_narrow = dut.diff_reg[0];
    wire signed [31:0] d_wide = ref_d[0];
    wire [21:0] vsum_narrow = dut.vsum_reg;
    wire signed [7:0] out0 = out[0];
    logic signed [7:0] ref_out0 = 0;
    logic row_ok = 1;

    int rows = 0, bad = 0, max_abs_d = 0, t0 = 0, cycles = 0, latency = 0;
    longint max_vsum = 0;
    always @(posedge clk) cycles <= cycles + 1;

    function automatic int requant(input int v);
        longint r;
        r = (longint'(v) + (64'sd1 << (SHIFT - 1))) >>> SHIFT;
        if (r < -128) return -128;
        if (r > 127) return 127;
        return int'(r);
    endfunction

    task automatic run_row();
        int sum, rsq;
        bit ok;
        sum = 0;
        for (int i = 0; i < D; i++) sum += int'($signed(x[i]));
        ref_mean = sum / D;
        ref_vsum = 0;
        for (int i = 0; i < D; i++) begin
            ref_d[i] = int'($signed(x[i])) - ref_mean;
            ref_vsum += longint'(ref_d[i]) * ref_d[i];
            if (ref_d[i] > max_abs_d) max_abs_d = ref_d[i];
            if (-ref_d[i] > max_abs_d) max_abs_d = -ref_d[i];
        end
        if (ref_vsum > max_vsum) max_vsum = ref_vsum;
        ref_var = int'(ref_vsum / D);
        if (ref_var < ROM_DEPTH) begin ref_addr = ref_var; ref_shift = 0; end
        else if ((ref_var >> 2) < ROM_DEPTH) begin ref_addr = ref_var >> 2; ref_shift = 1; end
        else if ((ref_var >> 4) < ROM_DEPTH) begin ref_addr = ref_var >> 4; ref_shift = 2; end
        else begin ref_addr = ROM_DEPTH - 1; ref_shift = 2; end

        start = 1;
        t0 = cycles;
        @(negedge clk) start = 0;
        // state 5 = SCALE_NORM: the ROM value is ready and the address must match
        while (dut.state != 5) @(negedge clk);
        ok = (int'(dut.rsqrt_addr) == ref_addr) && (int'(dut.rsqrt_shift) == ref_shift);
        rsq = int'(dut.rsqrt_val);
        while (!done) @(negedge clk);
        latency = cycles - t0;
        for (int i = 0; i < D; i++) begin
            int norm, scaled, want;
            norm = (ref_d[i] * rsq) >>> ref_shift;
            scaled = norm * int'($signed(gamma[i])) + int'($signed(beta[i]));
            want = requant(scaled);
            if (i == 0) ref_out0 = want[7:0];
            if (int'($signed(out[i])) != want) ok = 0;
        end
        row_ok = ok;
        rows++;
        if (!ok) begin
            bad++;
            $display("ERROR row %0d differs from the wide reference", rows - 1);
        end
        repeat (2) @(negedge clk);
    endtask

    reg [1023:0] wave_file;
    initial begin
        if ($value$plusargs("wave=%s", wave_file)) begin
            $dumpfile(wave_file);
            $dumpvars(0, clk, start, done, state, d_narrow, d_wide, vsum_narrow, ref_vsum,
                      ref_mean, out0, ref_out0, row_ok);
        end
        for (int i = 0; i < D; i++) begin
            gamma[i] = 8'sd16;   // Q3.4 scale of 1.0
            beta[i] = 32'sd0;
        end
        repeat (3) @(negedge clk);
        reset = 0;
        repeat (2) @(negedge clk);

        // extremes first: these set the widths
        for (int i = 0; i < D; i++) x[i] = (i == 0) ? 8'sd127 : -8'sd128;   // largest |x - mean|
        run_row();
        for (int i = 0; i < D; i++) x[i] = (i == 0) ? -8'sd128 : 8'sd127;
        run_row();
        for (int i = 0; i < D; i++) x[i] = i[0] ? 8'sd127 : -8'sd128;       // largest variance
        run_row();
        for (int i = 0; i < D; i++) x[i] = 8'sd5;                           // zero variance
        run_row();
        // random rows with random gamma and beta
        for (int n = 0; n < RANDOM_ROWS; n++) begin
            for (int i = 0; i < D; i++) begin
                x[i] = 8'($urandom);
                gamma[i] = 8'($urandom_range(64));
                beta[i] = $signed($urandom_range(8192)) - 4096;
            end
            run_row();
        end

        $display("layernorm latency: %0d cycles per row", latency);
        $display("largest |x - mean| seen: %0d (signed 9 bits hold up to 255)", max_abs_d);
        $display("largest sum of squares seen: %0d (22 bits hold up to 4194303)", max_vsum);
        $display("rows checked against the wide reference (mismatches): %0d (%0d)", rows, bad);
        if (bad == 0 && rows > 0 && max_abs_d <= 255 && max_vsum < 4194304) $display("PASS layernorm narrow datapath");
        else $fatal(1, "FAIL layernorm");
        $finish;
    end
endmodule
