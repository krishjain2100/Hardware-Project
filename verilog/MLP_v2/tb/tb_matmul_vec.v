`timescale 1ns / 1ps

// Standalone test of matmul_vec. Golden result computed in the testbench.
//   USE_FILES = 1 : 8x8x8 from ../matrix_{a,b}.txt, also checked against ../matrix_c.txt
//                   (output of the original Hardware-Project matmul)
//   USE_FILES = 0 : random A (~2/3 zeros, row 1 all zero) and random B
module tb_matmul_vec;
    parameter P = 4;
    parameter ZERO_SKIP = 1;
    parameter M = 8;
    parameter K = 8;
    parameter N = 8;
    parameter USE_FILES = 1;
    parameter SEED = 1;
    parameter B_OFF = 3;                        // B stored at a nonzero base address

    localparam G = (N + P - 1) / P;
    localparam AW = (M * K > 1) ? $clog2(M * K) : 1;
    localparam BW = (B_OFF + G * K > 1) ? $clog2(B_OFF + G * K) : 1;
    localparam KW = (K > 1) ? $clog2(K) : 1;

    reg clk = 0;
    reg reset = 1;
    reg start = 0;
    always #5 clk = ~clk;

    reg signed [7:0] A [0:M*K-1];
    reg signed [7:0] B [0:K*N-1];
    reg signed [31:0] Cexp [0:M*N-1];
    reg signed [31:0] Cgot [0:M*N-1];
    reg signed [31:0] Cfile [0:63];
    reg [KW+7:0] amem [0:M*K-1];
    reg [P*8-1:0] bmem [0:B_OFF+G*K-1];
    reg [15:0] nnz [0:M-1];

    wire [AW-1:0] a_addr;
    wire [BW-1:0] b_addr;
    wire [15:0] a_row;
    reg [KW+7:0] a_q;
    reg [P*8-1:0] b_q;
    wire c_valid, busy, done;
    wire [15:0] c_row, c_col;
    wire signed [31:0] c_data;

    always @(posedge clk) begin
        a_q <= amem[a_addr];
        b_q <= bmem[b_addr];
    end

    matmul_vec #(.P(P), .ZERO_SKIP(ZERO_SKIP), .AW(AW), .BW(BW), .KW(KW)) dut (
        .clk(clk), .reset(reset), .start(start),
        .m_dim(M[15:0]), .k_dim(K[15:0]), .n_dim(N[15:0]), .b_base(B_OFF[BW-1:0]),
        .a_addr(a_addr), .a_data(a_q[7:0]), .a_idx(a_q[KW+7:8]), .a_row(a_row), .a_nnz(nnz[a_row]),
        .b_addr(b_addr), .b_data(b_q),
        .c_valid(c_valid), .c_row(c_row), .c_col(c_col), .c_data(c_data),
        .busy(busy), .done(done));

    integer i, k, n, g, p, s, seed, errors, outputs, cyc, zeros;
    reg [P*8-1:0] word;

    // collect output stream
    always @(posedge clk) begin
        if (c_valid) begin
            if (c_row >= M || c_col >= N) begin
                $display("ERROR: output index out of range row=%0d col=%0d", c_row, c_col);
                errors = errors + 1;
            end else begin
                Cgot[c_row*N + c_col] = c_data;
            end
            outputs = outputs + 1;
        end
    end

    initial begin
        errors = 0;
        outputs = 0;
        zeros = 0;
        seed = SEED;
        if (USE_FILES) begin
            $readmemh("../matrix_a.txt", A);
            $readmemh("../matrix_b.txt", B);
            $readmemh("../matrix_c.txt", Cfile);
        end else begin
            for (i = 0; i < M * K; i = i + 1) begin
                s = $random(seed);
                A[i] = (s % 3 == 0 && !(M > 1 && i / K == 1)) ? $random(seed) : 0;
            end
            for (i = 0; i < K * N; i = i + 1) B[i] = $random(seed);
        end

        // golden
        for (i = 0; i < M; i = i + 1)
            for (n = 0; n < N; n = n + 1) begin
                s = 0;
                for (k = 0; k < K; k = k + 1) s = s + A[i*K + k] * B[k*N + n];
                Cexp[i*N + n] = s;
                Cgot[i*N + n] = 32'hxxxxxxxx;
            end

        // pack B: word (g, k) holds B[k][g*P + p] in lane p
        for (i = 0; i < B_OFF; i = i + 1) bmem[i] = {P*8{1'b1}};    // junk before base
        for (g = 0; g < G; g = g + 1)
            for (k = 0; k < K; k = k + 1) begin
                word = 0;
                for (p = 0; p < P; p = p + 1)
                    if (g * P + p < N) word[p*8 +: 8] = B[k*N + g*P + p];
                bmem[B_OFF + g*K + k] = word;
            end

        // A: dense, or per-row nonzero lists
        for (i = 0; i < M; i = i + 1) begin
            nnz[i] = 0;
            for (k = 0; k < K; k = k + 1) begin
                if (ZERO_SKIP) begin
                    amem[i*K + k] = {(KW+8){1'b1}};               // junk past list end
                    if (A[i*K + k] != 0) begin
                        amem[i*K + nnz[i]] = {k[KW-1:0], A[i*K + k]};
                        nnz[i] = nnz[i] + 1;
                    end
                end else begin
                    amem[i*K + k] = {{KW{1'b0}}, A[i*K + k]};
                end
                if (A[i*K + k] == 0) zeros = zeros + 1;
            end
        end

        repeat (3) @(posedge clk);
        @(negedge clk) reset = 0;
        @(negedge clk) start = 1;
        @(negedge clk) start = 0;
        cyc = 1;
        while (!done) begin
            @(negedge clk);
            cyc = cyc + 1;
            if (cyc > 10000000) begin
                $display("ERROR: timeout");
                $finish;
            end
        end
        repeat (2) @(negedge clk);

        for (i = 0; i < M * N; i = i + 1) begin
            if (Cgot[i] !== Cexp[i]) begin
                if (errors < 10) $display("mismatch C[%0d][%0d]: got %0d expected %0d", i / N, i % N, Cgot[i], Cexp[i]);
                errors = errors + 1;
            end
            if (USE_FILES && Cfile[i] !== Cexp[i]) begin
                $display("matrix_c.txt differs from golden at %0d", i);
                errors = errors + 1;
            end
        end
        if (outputs != M * N) begin
            $display("ERROR: %0d outputs streamed, expected %0d", outputs, M * N);
            errors = errors + 1;
        end
        $display("matmul_vec P=%0d ZERO_SKIP=%0d M=%0d K=%0d N=%0d (A zeros %0d/%0d): cycles %0d  %s",
                 P, ZERO_SKIP, M, K, N, zeros, M * K, cyc, (errors == 0) ? "PASS" : "FAIL");
        $finish;
    end
endmodule
