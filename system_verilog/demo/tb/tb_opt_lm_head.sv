`timescale 1ns / 1ps
// lm_head optimisation demo (T8): the group-indexed bias and registered argmax
// tree against a serial "replace if greater" scan of all logits, written here.
// token and best logit must match, on the trained GPT tables.
module tb_opt_lm_head;
    parameter MEM_DIR = "mem/gpt";
    parameter int VECTORS = 20;
    localparam int D = 64, V = 512, P = 16, GROUPS = V / P;

    logic clk = 0, reset = 1, start = 0, x_we = 0;
    always #5 clk = ~clk;
    logic [15:0] x_base = 0;
    logic signed [P-1:0][7:0] x_wdata = '0;
    logic [15:0] next_token;
    logic signed [31:0] best_logit;
    logic busy, done;

    lm_head #(.D_MODEL(D), .VOCAB_SIZE(V), .P(P),
              .W_LM_FILE({MEM_DIR, "/w_lm.mem"}), .B_LM_FILE({MEM_DIR, "/b_lm.mem"})
    ) dut (.clk, .reset, .start, .x_we, .x_base, .x_wdata,
           .next_token_id(next_token), .best_logit, .out_valid(), .busy, .done);

    // tables and serial reference
    logic [P*8-1:0] w_rows [0:GROUPS*D-1];
    logic signed [31:0] b [0:V-1];
    logic signed [7:0] x [0:D-1];
    int ref_token = 0, ref_logit = 0;

    // readable copies for the waveform
    wire [1:0] state = dut.state;
    wire mm_valid = dut.mm_c_valid, s1_valid = dut.s1_valid, s2_valid = dut.s2_valid;
    wire [15:0] group_base = dut.s2_best_idx;
    wire signed [31:0] group_best = dut.s2_best_logit;
    logic token_ok = 0;

    int cycles = 0, t0 = 0, latency = 0, bad = 0;
    always @(posedge clk) cycles <= cycles + 1;

    reg [1023:0] wave_file;
    initial begin
        if ($value$plusargs("wave=%s", wave_file)) begin
            $dumpfile(wave_file);
            $dumpvars(0, clk, start, done, state, mm_valid, s1_valid, s2_valid, group_base, group_best,
                      best_logit, next_token, ref_token, ref_logit, token_ok);
        end
        $readmemh({MEM_DIR, "/w_lm.mem"}, w_rows);
        $readmemh({MEM_DIR, "/b_lm.mem"}, b);
        repeat (3) @(negedge clk);
        reset = 0;
        repeat (2) @(negedge clk);

        for (int n = 0; n < VECTORS; n++) begin
            for (int i = 0; i < D; i++) x[i] = 8'($signed($urandom_range(96)) - 48);
            for (int g = 0; g < D / P; g++) begin
                x_we = 1;
                x_base = 16'(g * P);
                for (int l = 0; l < P; l++) x_wdata[l] = x[g * P + l];
                @(negedge clk);
            end
            x_we = 0;

            // serial scan: the lowest index wins a tie
            for (int v = 0; v < V; v++) begin
                int logit;
                logit = int'(b[v]);
                for (int k = 0; k < D; k++) begin
                    logic signed [7:0] w;
                    w = w_rows[(v / P) * D + k][(v % P) * 8 +: 8];
                    logit += int'(x[k]) * int'(w);
                end
                if (v == 0 || logit > ref_logit) begin
                    ref_logit = logit;
                    ref_token = v;
                end
            end

            start = 1;
            t0 = cycles;
            @(negedge clk) start = 0;
            while (!done) @(negedge clk);
            latency = cycles - t0;
            token_ok = (int'(next_token) == ref_token) && (int'(best_logit) == ref_logit);
            if (!token_ok) begin
                bad++;
                $display("ERROR vector %0d: token %0d (logit %0d), serial scan %0d (logit %0d)",
                         n, next_token, best_logit, ref_token, ref_logit);
            end
            repeat (2) @(negedge clk);
        end

        $display("lm_head latency: %0d cycles", latency);
        $display("vectors checked against the serial scan (mismatches): %0d (%0d)", VECTORS, bad);
        if (bad == 0) $display("PASS lm_head argmax tree");
        else $fatal(1, "FAIL lm_head");
        $finish;
    end
endmodule
