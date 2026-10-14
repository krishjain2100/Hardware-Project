// P-lane output-stationary matrix multiplier. B is stored as packed P-byte words.
module matmul_v2 #(
    parameter int P = 16,
    parameter bit ZERO_SKIP = 1'b1,
    parameter int AW = 10,
    parameter int BW = 14,
    parameter int KW = 10
) (
    //contorl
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
    typedef enum logic [1:0] {IDLE, ROW, ISSUE, FLUSH} state_t;
    state_t state;
    //stroe current matmul dims
    logic [15:0] m_r, k_r, n_r;
    //number of A vals prcessed in the row,
    //inner loop var
    //cycles spent on current col grp
    //base output column of curr grp
    logic [15:0] row_len, j, grp_cyc, cb;
    //base addrs -- b ka base and col grp ka base
    logic [BW-1:0] base_r, gbase;
    //base addr of current row of A, used to compute a_addr
    logic [AW-1:0] a_rbase;

    logic s0_v, s0_first, s0_last, s0_zero;
    logic [15:0] s0_k, s0_cb, s0_row;
    logic [BW-1:0] s0_gbase;
    logic s1_v, s1_first, s1_last;
    logic [15:0] s1_cb, s1_row;
    logic signed [7:0] s1_x;
    logic s2_last;
    logic [15:0] s2_cb, s2_row;
    logic [P*32-1:0] hold, acc_flat;
    logic dr_active;
    logic [15:0] dr_cnt, dr_col, dr_row;
    logic [15:0] len_m1;
    logic is_last;

    assign busy = (state != IDLE);
    assign a_addr = a_rbase + j;
    assign len_m1 = (row_len == 0) ? 16'd0 : row_len - 16'd1;
    assign is_last = (j == len_m1);

    if (ZERO_SKIP) begin : g_sparse_addr
        assign b_addr = s0_gbase + (s0_zero ? '0 : a_idx);
    end else begin : g_dense_addr
        assign b_addr = s0_gbase + s0_k;
    end

    mac_array #(.P(P), .WIDTH_IN(8), .WIDTH_ACC(32)) u_mac (
        .clk, .en(s1_v), .first(s1_first), .x(s1_x), .w(b_data), .acc_flat
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            a_row <= '0;
            a_rbase <= '0;
            j <= '0;
            grp_cyc <= '0;
            cb <= '0;
            s0_v <= 1'b0;
            s1_v <= 1'b0;
            s2_last <= 1'b0;
            dr_active <= 1'b0;
            dr_cnt <= '0;
            c_valid <= 1'b0;
            done <= 1'b0;
        end else begin
            s0_v <= 1'b0;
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
                    j <= '0;
                    grp_cyc <= '0;
                    cb <= '0;
                    gbase <= base_r;
                    state <= ISSUE;
                end
                ISSUE: begin
                    if (is_last && grp_cyc < P - 1) begin
                        grp_cyc <= grp_cyc + 1'b1;
                    end else begin
                        s0_v <= 1'b1;
                        s0_first <= (j == 0);
                        s0_last <= is_last;
                        s0_zero <= (row_len == 0);
                        s0_k <= j;
                        s0_gbase <= gbase;
                        s0_cb <= cb;
                        s0_row <= a_row;
                        if (is_last) begin
                            j <= '0;
                            grp_cyc <= '0;
                            if (cb + P >= n_r) begin
                                if (a_row == m_r - 1'b1) state <= FLUSH;
                                else begin
                                    a_row <= a_row + 1'b1;
                                    a_rbase <= a_rbase + k_r;
                                    state <= ROW;
                                end
                            end else begin
                                cb <= cb + P;
                                gbase <= gbase + k_r;
                            end
                        end else begin
                            j <= j + 1'b1;
                            grp_cyc <= grp_cyc + 1'b1;
                        end
                    end
                end
                FLUSH: if (!s0_v && !s1_v && !s2_last && !dr_active && !c_valid) begin
                    done <= 1'b1;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase

            s1_v <= s0_v;
            s1_first <= s0_first;
            s1_last <= s0_last;
            s1_cb <= s0_cb;
            s1_row <= s0_row;
            s1_x <= s0_zero ? 8'sd0 : a_data;
            s2_last <= s1_v & s1_last;
            s2_cb <= s1_cb;
            s2_row <= s1_row;

            c_valid <= dr_active && (dr_col < n_r);
            if (dr_active) begin
                c_data <= hold[31:0];
                c_col <= dr_col;
                c_row <= dr_row;
            end
            if (s2_last) begin
                hold <= acc_flat;
                dr_active <= 1'b1;
                dr_cnt <= '0;
                dr_col <= s2_cb;
                dr_row <= s2_row;
            end else if (dr_active) begin
                hold <= hold >> 32;
                dr_cnt <= dr_cnt + 1'b1;
                dr_col <= dr_col + 1'b1;
                if (dr_cnt == P - 1) dr_active <= 1'b0;
            end
        end
    end
endmodule
