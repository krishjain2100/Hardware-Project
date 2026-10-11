// P-lane vector matrix multiply  C[M x N] = A[M x K] * B[K x N]  (int8 in, int32 out).
//
// Dataflow (output stationary): for each row i of A and each group of P columns
// (cols cb..cb+P-1), stream the row's elements a[i][k] and broadcast each to P MAC lanes;
// lane p multiplies it with B[k][cb+p]. When a group finishes, its P sums are snapshotted
// and streamed out on c_* (one element per cycle) while the next group already computes.
//
// Memory interfaces (all reads have 1-cycle latency, like bram.v):
//   A : word at a_addr = {a_idx, a_data}.
//         ZERO_SKIP = 0 : dense row-major, a[i][k] at i*K + k (a_idx unused).
//         ZERO_SKIP = 1 : per row i, a list of its nonzero elements stored at i*K + j,
//                         j = 0..a_nnz-1, each entry = (column index k, value a[i][k]).
//                         a_nnz must give the list length of row a_row (combinationally).
//                         Zeros are never fetched, so a row costs nnz cycles instead of K.
//   B : word at b_base + g*K + k holds B[k][g*P + p] in byte lane p (lane 0 = LSB),
//       zero for columns >= N.
//   C : stream c_valid / c_row / c_col / c_data, row-major order; done pulses after the
//       last element has been output.
// Every group takes at least P cycles (the issue stalls if a sparse row is shorter) so the
// output drain of one group never overlaps the next snapshot.
module matmul_vec #(
    parameter P = 16,
    parameter ZERO_SKIP = 1,
    parameter AW = 10,                      // A address width
    parameter BW = 14,                      // B address width
    parameter KW = 10                       // width of a_idx
) (
    input wire clk,
    input wire reset,
    input wire start,
    input wire [15:0] m_dim,                // runtime sizes, sampled at start
    input wire [15:0] k_dim,
    input wire [15:0] n_dim,
    input wire [BW-1:0] b_base,
    // A
    output wire [AW-1:0] a_addr,
    input wire signed [7:0] a_data,
    input wire [KW-1:0] a_idx,
    output reg [15:0] a_row,
    input wire [15:0] a_nnz,
    // B
    output wire [BW-1:0] b_addr,
    input wire [P*8-1:0] b_data,
    // C
    output reg c_valid,
    output reg [15:0] c_row,
    output reg [15:0] c_col,
    output reg signed [31:0] c_data,
    output wire busy,
    output reg done
);

    localparam ST_IDLE = 2'd0;
    localparam ST_ROW = 2'd1;
    localparam ST_ISSUE = 2'd2;
    localparam ST_FLUSH = 2'd3;

    reg [1:0] state;
    reg [15:0] m_r, k_r, n_r;
    reg [BW-1:0] base_r;
    reg [AW-1:0] a_rbase;                   // i*K
    reg [15:0] row_len;                     // elements to stream per group (0 = empty row)
    reg [15:0] j;                           // position within the row
    reg [15:0] grp_cyc;                     // cycles spent in the current group
    reg [15:0] cb;                          // first column of the current group
    reg [BW-1:0] gbase;                     // b_base + g*K

    assign busy = (state != ST_IDLE);
    assign a_addr = a_rbase + j;

    // issue -> stage 0 (A data arrives) -> stage 1 (B data arrives, MAC) -> stage 2 (snapshot)
    reg s0_v, s0_first, s0_last, s0_zero;
    reg [15:0] s0_k, s0_cb, s0_row;
    reg [BW-1:0] s0_gbase;
    reg s1_v, s1_first, s1_last;
    reg [15:0] s1_cb, s1_row;
    reg signed [7:0] s1_x;
    reg s2_last;
    reg [15:0] s2_cb, s2_row;

    reg [P*32-1:0] hold;
    reg dr_active;
    reg [15:0] dr_cnt, dr_col, dr_row;

    wire [P*32-1:0] acc_flat;

    generate
        if (ZERO_SKIP) begin : g_bsparse
            // empty row: list entry is stale, use offset 0 (x is forced to 0 anyway)
            assign b_addr = s0_gbase + (s0_zero ? {KW{1'b0}} : a_idx);
        end else begin : g_bdense
            assign b_addr = s0_gbase + s0_k;
        end
    endgenerate

    mac_array #(.P(P), .WIDTH_IN(8), .WIDTH_ACC(32)) u_mac (
        .clk(clk), .en(s1_v), .first(s1_first), .x(s1_x), .w(b_data), .acc_flat(acc_flat));

    wire [15:0] len_m1 = (row_len == 0) ? 16'd0 : row_len - 16'd1;
    wire is_last = (j == len_m1);

    always @(posedge clk) begin
        if (reset) begin
            state <= ST_IDLE;
            a_row <= 0;
            a_rbase <= 0;
            j <= 0;
            grp_cyc <= 0;
            cb <= 0;
            s0_v <= 0;
            s1_v <= 0;
            s2_last <= 0;
            dr_active <= 0;
            dr_cnt <= 0;
            c_valid <= 0;
            done <= 0;
        end else begin
            s0_v <= 0;
            done <= 0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        m_r <= m_dim;
                        k_r <= k_dim;
                        n_r <= n_dim;
                        base_r <= b_base;
                        a_row <= 0;
                        a_rbase <= 0;
                        state <= ST_ROW;
                    end
                end

                ST_ROW: begin
                    row_len <= ZERO_SKIP ? a_nnz : k_r;
                    j <= 0;
                    grp_cyc <= 0;
                    cb <= 0;
                    gbase <= base_r;
                    state <= ST_ISSUE;
                end

                ST_ISSUE: begin
                    if (is_last && grp_cyc < P - 1) begin
                        grp_cyc <= grp_cyc + 1;     // stall: group must last >= P cycles
                    end else begin
                        s0_v <= 1;
                        s0_first <= (j == 0);
                        s0_last <= is_last;
                        s0_zero <= (row_len == 0);  // empty row: one MAC with x = 0
                        s0_k <= j;
                        s0_gbase <= gbase;
                        s0_cb <= cb;
                        s0_row <= a_row;
                        if (is_last) begin
                            j <= 0;
                            grp_cyc <= 0;
                            if (cb + P >= n_r) begin
                                if (a_row == m_r - 1) begin
                                    state <= ST_FLUSH;
                                end else begin
                                    a_row <= a_row + 1;
                                    a_rbase <= a_rbase + k_r;
                                    state <= ST_ROW;
                                end
                            end else begin
                                cb <= cb + P;
                                gbase <= gbase + k_r;
                            end
                        end else begin
                            j <= j + 1;
                            grp_cyc <= grp_cyc + 1;
                        end
                    end
                end

                ST_FLUSH: begin
                    if (!s0_v && !s1_v && !s2_last && !dr_active && !c_valid) begin
                        done <= 1;
                        state <= ST_IDLE;
                    end
                end
            endcase

            // stage 0: A data valid, B address issued (b_addr)
            s1_v <= s0_v;
            s1_first <= s0_first;
            s1_last <= s0_last;
            s1_cb <= s0_cb;
            s1_row <= s0_row;
            s1_x <= s0_zero ? 8'sd0 : a_data;

            // stage 1: MAC (inside mac_array); stage 2 flag
            s2_last <= s1_v & s1_last;
            s2_cb <= s1_cb;
            s2_row <= s1_row;

            // output drain: one element per cycle, columns >= N suppressed
            c_valid <= dr_active && (dr_col < n_r);
            if (dr_active) begin
                c_data <= hold[31:0];
                c_col <= dr_col;
                c_row <= dr_row;
            end
            if (s2_last) begin
                hold <= acc_flat;
                dr_active <= 1;
                dr_cnt <= 0;
                dr_col <= s2_cb;
                dr_row <= s2_row;
            end else if (dr_active) begin
                hold <= hold >> 32;
                dr_cnt <= dr_cnt + 1;
                dr_col <= dr_col + 1;
                if (dr_cnt == P - 1) dr_active <= 0;
            end
        end
    end

endmodule
