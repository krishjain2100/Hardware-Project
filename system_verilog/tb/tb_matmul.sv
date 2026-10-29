`timescale 1ns/1ps

// Self-checking testbench for matmul (the matmul_v2 implementation).
module tb_matmul;
    parameter int MATMUL_IMPL = 2;
    parameter int P = 4;
    parameter bit ZERO_SKIP = 1'b1;
    parameter int M = 3;
    parameter int K = 11;
    parameter int N = 7;
    parameter int SEED = 7;
    parameter int B_OFFSET = 3;

    localparam int GROUPS = (N + P - 1) / P;
    localparam int AW = (M*K > 1) ? $clog2(M*K) : 1;
    localparam int BW = (B_OFFSET + GROUPS*K > 1) ? $clog2(B_OFFSET + GROUPS*K) : 1;
    localparam int KW = (K > 1) ? $clog2(K) : 1;

    logic clk = 1'b0;
    logic reset = 1'b1;
    logic start = 1'b0;
    always #5 clk = ~clk;

    logic signed [7:0] matrix_a [0:M*K-1];
    logic signed [7:0] matrix_b [0:K*N-1];
    logic signed [31:0] expected [0:M*N-1];
    logic signed [31:0] received [0:M*N-1];
    logic [KW+7:0] a_memory [0:M*K-1];
    logic [P*8-1:0] b_memory [0:B_OFFSET+GROUPS*K-1];
    logic [15:0] nonzeros [0:M-1];

    logic [AW-1:0] a_addr;
    logic [BW-1:0] b_addr;
    logic [15:0] a_row;
    logic [KW+7:0] a_q;
    logic [P*8-1:0] b_q;
    logic c_group_valid, busy, done;
    logic [15:0] c_group_row, c_group_base_col;
    logic [P-1:0] c_group_mask;
    logic signed [P-1:0][31:0] c_group_data;

    // These registers model the one-cycle read latency of block RAM.
    always @(posedge clk) begin
        a_q <= a_memory[a_addr];
        b_q <= b_memory[b_addr];
    end

    matmul #(
        .MATMUL_IMPL(MATMUL_IMPL), .P(P), .ZERO_SKIP(ZERO_SKIP),
        .AW(AW), .BW(BW), .KW(KW)
    ) dut (
        .clk, .reset, .start,
        .m_dim(M[15:0]), .k_dim(K[15:0]), .n_dim(N[15:0]),
        .b_base(B_OFFSET[BW-1:0]),
        .a_addr, .a_data(a_q[7:0]), .a_idx(a_q[KW+7:8]),
        .a_row, .a_nnz(nonzeros[a_row]), .a_ready(1'b1),
        .b_addr, .b_data(b_q),
        .c_group_valid, .c_group_row, .c_group_base_col,
        .c_group_mask, .c_group_data, .busy, .done
    );

    int i, row, k, col, group_index, lane, random_seed;
    integer signed golden_sum;
    int errors = 0;
    int output_count = 0;
    int cycles = 0;
    logic [P*8-1:0] packed_weights;

    always @(posedge clk) begin
        if (c_group_valid) begin
            for (int output_lane = 0; output_lane < P; output_lane++) begin
                if (c_group_mask[output_lane]) begin
                    if (c_group_row >= M || c_group_base_col+output_lane >= N) begin
                        $error("Output index out of range: row=%0d col=%0d",
                               c_group_row, c_group_base_col+output_lane);
                        errors++;
                    end else begin
                        received[c_group_row*N+c_group_base_col+output_lane]
                            = c_group_data[output_lane];
                    end
                    output_count++;
                end
            end
        end
    end

    initial begin
        random_seed = SEED;

        // Generate a repeatable input with many zeros; row 1 is entirely zero.
        for (i = 0; i < M*K; i++) begin
            matrix_a[i] = ((i % K) % 3 == 0 && !(M > 1 && i/K == 1))
                        ? $random(random_seed) : 0;
        end
        for (i = 0; i < K*N; i++) matrix_b[i] = $random(random_seed);

        // Software-style golden matrix multiplication.
        for (row = 0; row < M; row++) begin
            for (col = 0; col < N; col++) begin
                golden_sum = 0;
                received[row*N + col] = 'x;
                for (k = 0; k < K; k++)
                    golden_sum += $signed(matrix_a[row*K + k]) *
                                  $signed(matrix_b[k*N + col]);
                expected[row*N + col] = golden_sum;
            end
        end

        // Pack B in the layout consumed by both implementations:
        // address = B_OFFSET + group*K + k, byte lane = column within group.
        for (i = 0; i < B_OFFSET; i++) b_memory[i] = '1;
        for (group_index = 0; group_index < GROUPS; group_index++) begin
            for (k = 0; k < K; k++) begin
                packed_weights = '0;
                for (lane = 0; lane < P; lane++) begin
                    if (group_index*P + lane < N)
                        packed_weights[lane*8 +: 8] = matrix_b[k*N + group_index*P + lane];
                end
                b_memory[B_OFFSET + group_index*K + k] = packed_weights;
            end
        end

        // Dense mode stores values directly. Sparse mode stores (index,value) lists.
        for (row = 0; row < M; row++) begin
            nonzeros[row] = 0;
            for (k = 0; k < K; k++) begin
                a_memory[row*K + k] = '1;
                if (ZERO_SKIP) begin
                    if (matrix_a[row*K + k] != 0) begin
                        a_memory[row*K + nonzeros[row]] = {k[KW-1:0], matrix_a[row*K + k]};
                        nonzeros[row]++;
                    end
                end else begin
                    a_memory[row*K + k] = {{KW{1'b0}}, matrix_a[row*K + k]};
                end
            end
        end

        repeat (3) @(posedge clk);
        @(negedge clk) reset = 1'b0;
        @(negedge clk) start = 1'b1;
        @(negedge clk) start = 1'b0;

        while (!done) begin
            @(negedge clk);
            cycles++;
            if (cycles > 1_000_000) $fatal(1, "Matmul timeout");
        end
        repeat (2) @(negedge clk);

        for (i = 0; i < M*N; i++) begin
            if (received[i] !== expected[i]) begin
                $error("C[%0d][%0d]: got %0d expected %0d",
                       i/N, i%N, received[i], expected[i]);
                errors++;
            end
        end
        if (output_count != M*N) begin
            $error("Got %0d outputs; expected %0d", output_count, M*N);
            errors++;
        end

        if (errors == 0)
            $display("PASS matmul_v%0d P=%0d ZERO_SKIP=%0d (%0d cycles)",
                     MATMUL_IMPL, P, ZERO_SKIP, cycles);
        else
            $fatal(1, "FAIL: %0d matmul errors", errors);
        $finish;
    end
endmodule
