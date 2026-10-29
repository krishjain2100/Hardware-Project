// Compile-time selector. Only MATMUL_IMPL=2 (vector matmul_v2) is implemented;
// any other value stops elaboration.
module matmul #(
    parameter int MATMUL_IMPL = 2,
    parameter int P = 16,
    parameter bit ZERO_SKIP = 1'b1,
    parameter int AW = 10,
    parameter int BW = 14,
    parameter int KW = 10,
    parameter int K_PAR = 1,
    parameter bit STREAM_ROWS = 1'b0
) (
    input logic clk, reset, start,
    input logic [15:0] m_dim, k_dim, n_dim,
    input logic [BW-1:0] b_base,
    output logic [AW-1:0] a_addr,
    input logic [K_PAR-1:0][7:0] a_data,
    input logic [KW-1:0] a_idx,
    output logic [15:0] a_row,
    output logic a_issue, a_advance_row,
    input logic a_ready,
    input logic [15:0] a_nnz,
    output logic [BW-1:0] b_addr,
    input logic [K_PAR*P-1:0][7:0] b_data,
    output logic c_group_valid,
    output logic [15:0] c_group_row,
    output logic [15:0] c_group_base_col,
    output logic [P-1:0] c_group_mask,
    output logic signed [P-1:0][31:0] c_group_data,
    output logic busy, done
);
    if (MATMUL_IMPL == 2) begin : g_v2
        matmul_v2 #(.P(P), .ZERO_SKIP(ZERO_SKIP), .AW(AW), .BW(BW), .KW(KW), .K_PAR(K_PAR),
                   .STREAM_ROWS(STREAM_ROWS)) u_impl (.*);
    end else begin : g_bad_impl
        initial $fatal(1, "The packed interface requires MATMUL_IMPL=2 (got %0d)", MATMUL_IMPL);
    end
endmodule
