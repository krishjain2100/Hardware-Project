// Scalar reference architecture. It consumes the same packed B ROM as matmul_v2,
// but computes one output column at a time, making it drop-in compatible.
module matmul_v1 #(
    parameter int P = 16,
    parameter bit ZERO_SKIP = 1'b1,
    parameter int AW = 10,
    parameter int BW = 14,
    parameter int KW = 10
) (
    //contols
    input logic clk,
    input logic reset,
    input logic start,

    //A = Mxk, b=kxn and c=mxn
    input logic [15:0] m_dim,
    input logic [15:0] k_dim,
    input logic [15:0] n_dim,

    //it wants to read from A
    output logic [AW-1:0] a_addr,
    input logic signed [7:0] a_data,
    //when zero skip enbaled -- original index of the elements
    input logic [KW-1:0] a_idx,
    //which a row currently being processed
    output logic [15:0] a_row,
    //how many non-zero elements in the current row (when zero skip enabled)
    input logic [15:0] a_nnz,

    //starting address of B 
    input logic [BW-1:0] b_base,
    //which addr to read
    output logic [BW-1:0] b_addr,
    //packed word from rom
    input logic [P-1:0][7:0] b_data,

    output logic c_valid,
    output logic [15:0] c_row,
    output logic [15:0] c_col,
    output logic signed [31:0] c_data,

    output logic busy,
    output logic done
);

    //fsm states
    typedef enum logic [2:0] {IDLE, ROW, ISSUE, WAIT_MAC, FINISH} state_t;
    state_t state;
    
    //stroe current matmul dims
    logic [15:0] m_r, k_r, n_r, row_len, j, col;
    //base addrs
    logic [AW-1:0] a_rbase;
    logic [BW-1:0] base_r;
    logic s0_v, s0_first, s0_last, s0_zero;
    logic [BW-1:0] s0_gbase;
    logic [15:0] s0_k;
    logic s1_v, s1_first, s1_last;
    logic signed [7:0] s1_x, weight;
    logic signed [15:0] product;
    logic signed [31:0] acc;
    localparam int LANE_W = (P > 1) ? $clog2(P) : 1;
    logic [LANE_W-1:0] lane;
    logic [15:0] len_m1;

    assign busy = (state != IDLE);
    assign a_addr = a_rbase + j;
    assign len_m1 = (row_len == 0) ? 16'd0 : row_len - 16'd1;
    assign lane = col % P;
    assign weight = b_data[lane];
    assign product = s1_x * weight;
    if (ZERO_SKIP) begin : g_sparse_addr
        assign b_addr = s0_gbase + (s0_zero ? '0 : a_idx);
    end else begin : g_dense_addr
        assign b_addr = s0_gbase + s0_k;
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            a_row <= '0;
            a_rbase <= '0;
            col <= '0;
            j <= '0;
            s0_v <= 1'b0;
            s1_v <= 1'b0;
            c_valid <= 1'b0;
            done <= 1'b0;
            acc <= '0;
        end 
        else begin
            s0_v <= 1'b0;
            c_valid <= 1'b0;
            done <= 1'b0;

            unique case (state)
                IDLE: if (start) begin
                    m_r <= m_dim;
                    k_r <= k_dim;
                    n_r <= n_dim;
                    base_r <= b_base;
                    a_row <= '0;
                    a_rbase <= '0;
                    state <= ROW;
                end
                ROW: begin
                    row_len <= ZERO_SKIP ? a_nnz : k_r;
                    col <= '0;
                    j <= '0;
                    state <= ISSUE;
                end
                ISSUE: begin
                    s0_v <= 1'b1;
                    s0_first <= (j == 0);
                    s0_last <= (j == len_m1);
                    s0_zero <= (row_len == 0);
                    s0_k <= j;
                    s0_gbase <= base_r + (col / P) * k_r;
                    if (j == len_m1) begin
                        j <= '0;
                        state <= WAIT_MAC;
                    end else j <= j + 1'b1;
                end
                WAIT_MAC: if (s1_v && s1_last) begin
                    c_valid <= 1'b1;
                    c_row <= a_row;
                    c_col <= col;
                    c_data <= s1_first ? product : acc + product;
                    if (col == n_r - 1'b1) begin
                        if (a_row == m_r - 1'b1) state <= FINISH;
                        else begin
                            a_row <= a_row + 1'b1;
                            a_rbase <= a_rbase + k_r;
                            state <= ROW;
                        end
                    end else begin
                        col <= col + 1'b1;
                        state <= ISSUE;
                    end
                end
                FINISH: begin
                    done <= 1'b1;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase

            s1_v <= s0_v;
            s1_first <= s0_first;
            s1_last <= s0_last;
            s1_x <= s0_zero ? 8'sd0 : a_data;
            if (s1_v) acc <= s1_first ? product : acc + product;
        end
    end
endmodule
