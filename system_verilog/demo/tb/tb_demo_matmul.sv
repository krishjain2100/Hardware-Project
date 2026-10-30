`timescale 1ns/1ps

// demo: matmul on trained weights.
// C = H2 x W3^T, where H2 are the real FC2 outputs of M test images (M x 128)
// and W3 is the trained int8 FC3 weight matrix (128 x 10). C + b3 gives the
// logits, so the tb also shows the predicted class of every row.
module tb_demo_matmul;
    parameter int P = 4;
    parameter bit ZERO_SKIP = 1'b1;
    parameter int M = 4;
    parameter int K = 128;
    parameter int N = 10;

    localparam int GROUPS = (N + P - 1) / P;
    localparam int AW = $clog2(M*K);
    localparam int BW = $clog2(GROUPS*K);
    localparam int KW = $clog2(K);

    logic clk = 0, reset = 1, start = 0;
    always #5 clk = ~clk;

    // trained data from python/weight_gen/gen_demo_vectors.py
    logic signed [7:0] mat_a [0:M*K-1];
    logic signed [7:0] mat_b [0:K*N-1];
    logic signed [31:0] exp_c [0:M*N-1];
    logic signed [31:0] bias [0:N-1];
    logic [7:0] label [0:M-1];

    // memories seen by the dut (1 cycle read latency, like block ram)
    logic [KW+7:0] a_mem [0:M*K-1];
    logic [P*8-1:0] b_mem [0:GROUPS*K-1];
    logic [15:0] nnz [0:M-1];
    logic [KW+7:0] a_q;
    logic [P*8-1:0] b_q;

    logic [AW-1:0] a_addr;
    logic [BW-1:0] b_addr;
    logic [15:0] a_row;
    logic a_issue, a_advance_row;
    logic c_group_valid, busy, done;
    logic [15:0] c_group_row, c_group_base_col;
    logic [P-1:0] c_group_mask;
    logic signed [P-1:0][31:0] c_group_data;

    always @(posedge clk) begin
        a_q <= a_mem[a_addr];
        b_q <= b_mem[b_addr];
    end

    matmul #(.MATMUL_IMPL(2), .P(P), .ZERO_SKIP(ZERO_SKIP), .AW(AW), .BW(BW), .KW(KW)) dut (
        .clk, .reset, .start,
        .m_dim(16'(M)), .k_dim(16'(K)), .n_dim(16'(N)), .b_base(BW'(0)),
        .a_addr, .a_data(a_q[7:0]), .a_idx(a_q[KW+7:8]),
        .a_row, .a_issue, .a_advance_row, .a_ready(1'b1), .a_nnz(nnz[a_row]),
        .b_addr, .b_data(b_q),
        .c_group_valid, .c_group_row, .c_group_base_col, .c_group_mask, .c_group_data,
        .busy, .done
    );

    // readable copies of internal signals for the waveform
    wire [1:0] fsm_state = dut.g_v2.matmulModule.state;  // 0 idle, 1 row, 2 issue, 3 flush
    wire [15:0] k_step = dut.g_v2.matmulModule.j;
    wire [15:0] col_group = dut.g_v2.matmulModule.cb;
    wire [15:0] row_nnz = nnz[a_row];
    wire signed [7:0] a_value = a_q[7:0];
    wire [KW-1:0] a_index = a_q[KW+7:8];
    wire mac_en = dut.g_v2.matmulModule.s1_v;
    wire mac_first = dut.g_v2.matmulModule.s1_first;
    wire signed [7:0] mac_x = dut.g_v2.matmulModule.s1_x;
    for (genvar l = 0; l < P; l++) begin : lane
        wire signed [7:0] w = b_q[l*8 +: 8];
        wire signed [31:0] acc = dut.g_v2.matmulModule.acc_flat[l*32 +: 32];
        wire signed [31:0] c = c_group_data[l];
    end

    // checker
    logic signed [31:0] got_c [0:M*N-1];
    int errors = 0, outputs = 0, cycles = 0;
    logic [3:0] row_pred = 0, row_label = 0;
    logic row_valid = 0, row_ok = 0;
    int correct = 0;

    always @(posedge clk) begin
        row_valid <= 0;
        if (c_group_valid) begin
            for (int l = 0; l < P; l++) if (c_group_mask[l]) begin
                got_c[c_group_row*N + c_group_base_col + l] = c_group_data[l];
                if (c_group_data[l] !== exp_c[c_group_row*N + c_group_base_col + l]) begin
                    $display("  ERROR C[%0d][%0d] = %0d, expected %0d", c_group_row,
                             c_group_base_col + l, c_group_data[l],
                             exp_c[c_group_row*N + c_group_base_col + l]);
                    errors++;
                end
                outputs++;
            end
            // last group of a row: add bias and take the argmax
            if (c_group_base_col + P >= N) begin
                int best;
                best = 0;
                for (int n = 1; n < N; n++)
                    if (got_c[c_group_row*N + n] + bias[n] > got_c[c_group_row*N + best] + bias[best])
                        best = n;
                row_pred <= best;
                row_label <= label[c_group_row];
                row_ok <= (best == label[c_group_row]);
                row_valid <= 1;
                if (best == label[c_group_row]) correct++;
                $display("  row %0d done at cycle %0d (t=%0t): class %0d, label %0d", c_group_row,
                         cycles, $time, best, label[c_group_row]);
            end
        end
    end

    string vcd;
    initial begin
        if (!$value$plusargs("vcd=%s", vcd)) vcd = "demo/waves/matmul.vcd";
        if (!$test$plusargs("nodump")) begin
            $dumpfile(vcd);
            $dumpvars(0, tb_demo_matmul);
        end
        $timeformat(-9, 0, " ns", 0);

        $readmemh("mem/demo/mm_a.hex", mat_a);
        $readmemh("mem/demo/mm_b.hex", mat_b);
        $readmemh("mem/demo/mm_c.hex", exp_c);
        $readmemh("mem/demo/mm_bias.hex", bias);
        $readmemh("mem/demo/net_label.hex", label);

        // B packed P columns per word: address = group*K + k
        for (int g = 0; g < GROUPS; g++)
            for (int k = 0; k < K; k++) begin
                b_mem[g*K + k] = '0;
                for (int l = 0; l < P; l++)
                    if (g*P + l < N) b_mem[g*K + k][l*8 +: 8] = mat_b[k*N + g*P + l];
            end

        // A: dense rows, or (index, value) lists of the nonzeros for zero skip
        for (int r = 0; r < M; r++) begin
            nnz[r] = 0;
            for (int k = 0; k < K; k++) begin
                a_mem[r*K + k] = '0;
                if (!ZERO_SKIP) a_mem[r*K + k] = {KW'(0), mat_a[r*K + k]};
                else if (mat_a[r*K + k] != 0) begin
                    a_mem[r*K + nnz[r]] = {KW'(k), mat_a[r*K + k]};
                    nnz[r]++;
                end
            end
            if (!ZERO_SKIP) nnz[r] = K;
        end

        $display("matmul demo: C(%0dx%0d) = A(%0dx%0d) x B(%0dx%0d), P=%0d ZERO_SKIP=%0d",
                 M, N, M, K, K, N, P, ZERO_SKIP);
        $display("A = FC2 outputs of %0d test images, B = trained FC3 weights", M);
        for (int r = 0; r < M; r++)
            $display("  row %0d: %0d of %0d values nonzero", r, nnz[r], K);

        repeat (3) @(negedge clk);
        reset = 0;
        @(negedge clk) start = 1;
        @(negedge clk) start = 0;
        while (!done) begin
            @(negedge clk);
            cycles++;
            if (cycles > 100000) $fatal(1, "timeout");
        end
        repeat (3) @(negedge clk);

        if (outputs != M*N) begin
            $display("  ERROR got %0d outputs, expected %0d", outputs, M*N);
            errors++;
        end
        $display("C row 0: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d", got_c[0], got_c[1],
                 got_c[2], got_c[3], got_c[4], got_c[5], got_c[6], got_c[7], got_c[8], got_c[9]);
        $display("%0d/%0d outputs match python, %0d/%0d rows classified correctly",
                 M*N - errors, M*N, correct, M);
        if (errors == 0) $display("PASS matmul P=%0d ZERO_SKIP=%0d, %0d cycles", P, ZERO_SKIP, cycles);
        else $display("FAIL matmul: %0d errors", errors);
        $finish;
    end
endmodule
