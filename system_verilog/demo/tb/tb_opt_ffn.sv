`timescale 1ns / 1ps
// ffn_core optimisation demo (T13): K_PAR = 1 and K_PAR = 2 side by side on the
// trained GPT tables. ffn_core_k1 is a copy of ffn_core with K_PAR = 1, made by
// demo/run_transformer_opt_sweep.sh. outputs must match and K_PAR = 2 must be faster.
module tb_opt_ffn;
    parameter MEM_DIR = "mem/gpt";
    parameter int NUM_ROWS = 2;
    localparam int T = 32, D = 64, DFF = 256, P = 16, GROUPS = D / P;

    logic clk = 0, reset = 1, start = 0, layer = 0, in_we = 0;
    always #5 clk = ~clk;
    logic [15:0] in_addr = 0;
    logic [P-1:0][7:0] in_data = '0;

    logic valid1, valid2, busy1, busy2, done1, done2;
    logic [15:0] addr1, addr2;
    logic signed [P-1:0][7:0] data1, data2;

    ffn_core_k1 #(.SEQ_LEN(T), .D_MODEL(D), .D_FF(DFF), .P(P), .NUM_LAYERS(2),
        .FC1_SHIFT(6'd5), .FC2_SHIFT(6'd5),
        .W1_FILE({MEM_DIR, "/top_w1.mem"}), .B1_FILE({MEM_DIR, "/top_b1.mem"}),
        .W2_FILE({MEM_DIR, "/top_w2.mem"}), .B2_FILE({MEM_DIR, "/top_b2.mem"})
    ) u_k1 (.clk, .reset, .start, .layer_id(layer), .num_rows(16'(NUM_ROWS)),
        .in_row_we(in_we), .in_row_addr(in_addr), .in_row_data(in_data),
        .out_valid(valid1), .out_addr(addr1), .out_mask(), .out_data_q(data1), .out_x_rdata(),
        .busy(busy1), .done(done1));

    ffn_core #(.SEQ_LEN(T), .D_MODEL(D), .D_FF(DFF), .P(P), .NUM_LAYERS(2),
        .FC1_SHIFT(6'd5), .FC2_SHIFT(6'd5),
        .W1_FILE({MEM_DIR, "/top_w1.mem"}), .B1_FILE({MEM_DIR, "/top_b1.mem"}),
        .W2_FILE({MEM_DIR, "/top_w2.mem"}), .B2_FILE({MEM_DIR, "/top_b2.mem"})
    ) u_k2 (.clk, .reset, .start, .layer_id(layer), .num_rows(16'(NUM_ROWS)),
        .in_row_we(in_we), .in_row_addr(in_addr), .in_row_data(in_data),
        .out_valid(valid2), .out_addr(addr2), .out_mask(), .out_data_q(data2), .out_x_rdata(),
        .busy(busy2), .done(done2));

    // readable copies for the waveform
    wire [1:0] state_k1 = u_k1.state, state_k2 = u_k2.state;
    wire signed [7:0] y0_k1 = data1[0], y0_k2 = data2[0];

    // outputs arrive at different times, so each is kept by address and compared after
    logic [P*8-1:0] got1 [0:T*GROUPS-1];
    logic [P*8-1:0] got2 [0:T*GROUPS-1];
    int n1 = 0, n2 = 0, cycles = 0, t0 = 0, cyc1 = 0, cyc2 = 0, bad = 0;
    always @(posedge clk) begin
        cycles <= cycles + 1;
        if (valid1) begin got1[addr1] <= data1; n1 <= n1 + 1; end
        if (valid2) begin got2[addr2] <= data2; n2 <= n2 + 1; end
    end

    reg [1023:0] wave_file;
    initial begin
        if ($value$plusargs("wave=%s", wave_file)) begin
            $dumpfile(wave_file);
            $dumpvars(0, clk, start, layer, state_k1, state_k2, valid1, valid2, y0_k1, y0_k2, done1, done2);
        end
        repeat (3) @(negedge clk);
        reset = 0;
        repeat (2) @(negedge clk);

        for (int l = 0; l < 2; l++) begin
            bit got_k1, got_k2;
            layer = l[0];
            for (int a = 0; a < NUM_ROWS * GROUPS; a++) begin
                in_we = 1;
                in_addr = 16'(a);
                for (int i = 0; i < P; i++) in_data[i] = 8'($signed($urandom_range(96)) - 48);
                @(negedge clk);
            end
            in_we = 0;
            start = 1;
            t0 = cycles;
            @(negedge clk) start = 0;
            got_k1 = 0; got_k2 = 0;
            while (!(got_k1 && got_k2)) begin
                @(negedge clk);
                if (done1 && !got_k1) begin got_k1 = 1; cyc1 = cycles - t0; end
                if (done2 && !got_k2) begin got_k2 = 1; cyc2 = cycles - t0; end
            end
            repeat (2) @(negedge clk);
            for (int a = 0; a < NUM_ROWS * GROUPS; a++)
                if (got1[a] !== got2[a]) begin
                    bad++;
                    $display("ERROR layer %0d group %0d: K_PAR=1 %h, K_PAR=2 %h", l, a, got1[a], got2[a]);
                end
            $display("layer %0d, %0d rows: K_PAR=1 %0d cycles, K_PAR=2 %0d cycles", l, NUM_ROWS, cyc1, cyc2);
        end

        $display("output groups K_PAR=1 %0d, K_PAR=2 %0d (mismatches %0d)", n1, n2, bad);
        if (bad == 0 && n1 == 2 * NUM_ROWS * GROUPS && n2 == n1 && cyc2 < cyc1) $display("PASS ffn_core K_PAR 1/2");
        else $fatal(1, "FAIL ffn_core");
        $finish;
    end
endmodule
