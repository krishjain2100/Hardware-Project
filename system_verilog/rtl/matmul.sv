// Compile-time selector. MATMUL_IMPL=1 selects scalar v1; 2 selects vector v2.
module matmul #(
    parameter int MATMUL_IMPL = 2,
    parameter int P = 16,
    parameter bit ZERO_SKIP = 1'b1,
    parameter int AW = 10,
    parameter int BW = 14,
    parameter int KW = 10
) (
    input logic clk, reset, start,
    input logic [15:0] m_dim, k_dim, n_dim,
    input logic [BW-1:0] b_base,
    output logic [AW-1:0] a_addr,
    input logic signed [7:0] a_data,
    input logic [KW-1:0] a_idx,
    output logic [15:0] a_row,
    input logic [15:0] a_nnz,
    output logic [BW-1:0] b_addr,
    input logic [P-1:0][7:0] b_data,
    output logic c_valid,
    output logic [15:0] c_row, c_col,
    output logic signed [31:0] c_data,
    output logic busy, done
);
    if (MATMUL_IMPL == 1) begin : g_v1
        matmul_v1 #(.P(P), .ZERO_SKIP(ZERO_SKIP), .AW(AW), .BW(BW), .KW(KW)) u_impl (.*);
    end else if (MATMUL_IMPL == 2) begin : g_v2
        matmul_v2 #(.P(P), .ZERO_SKIP(ZERO_SKIP), .AW(AW), .BW(BW), .KW(KW)) u_impl (.*);
    end else begin : g_bad_impl
        initial $fatal(1, "MATMUL_IMPL must be 1 or 2 (got %0d)", MATMUL_IMPL);
    end
endmodule
