`include "mlp_params.vh"

// 3-layer MLP inference engine (D0 -> D1 -> D2 -> D3, ReLU on hidden layers).
// One shared layer engine processes the layers one after another:
//   * P output neurons are computed in parallel (one group). For each input k the activation
//     x[k] is broadcast to P MAC lanes, each lane reading its own weight from one wide
//     (P*8-bit) weight ROM word at address (layer base + g*K + k).
//   * When a group finishes, its accumulators are snapshotted into a shift register and
//     drained one neuron per cycle through post_proc (bias, requant, ReLU) while the next
//     group is already accumulating. A group always lasts >= P cycles (issue stalls if
//     needed) so a drain never overlaps the next snapshot.
//   * Activations ping-pong between buffer A and B:
//       layer 0: A (input image) -> B,  layer 1: B -> A,  layer 2: A -> logits RAM (int32)
//
// ZERO_SKIP = 0 : dense buffers (value at address = neuron index). The weight ROM is read
//                 in issue order, so its address is a running counter (w_ptr).
// ZERO_SKIP = 1 : buffers hold only the nonzero activations as (index, value) lists,
//                 appended by the producer (input loader / post_proc), lengths in nnz_a/nnz_b.
//                 Only nonzero inputs are issued: a group costs max(nnz, P) cycles instead
//                 of K. The weight address is computed from the list index (one extra
//                 pipeline stage).
// Interface: write each pixel exactly once through in_* while idle, pulse start, wait for
// done, then read logits through out_addr/out_data (1-cycle latency). pred_class = argmax.
module mlp_top #(
    parameter P = 16,
    parameter ZERO_SKIP = 1,
    parameter W_FILE = "mem/weights_p16.hex",
    parameter B_FILE = "mem/bias.hex"
) (
    input wire clk,
    input wire reset,
    input wire in_we,
    input wire [$clog2(`MLP_D0)-1:0] in_addr,
    input wire signed [7:0] in_data,
    input wire start,
    output wire busy,
    output reg done,
    input wire [$clog2(`MLP_D3)-1:0] out_addr,
    output wire signed [31:0] out_data,
    output reg [$clog2(`MLP_D3)-1:0] pred_class
);

    localparam D0 = `MLP_D0;
    localparam D1 = `MLP_D1;
    localparam D2 = `MLP_D2;
    localparam D3 = `MLP_D3;
    localparam G0 = (D1 + P - 1) / P;               // neuron groups per layer
    localparam G1 = (D2 + P - 1) / P;
    localparam G2 = (D3 + P - 1) / P;
    localparam W_DEPTH = G0 * D0 + G1 * D1 + G2 * D2;
    localparam B_DEPTH = D1 + D2 + D3;
    localparam A_DEPTH = (D0 > D2) ? D0 : D2;
    localparam K_MAX = (D0 > D1) ? ((D0 > D2) ? D0 : D2) : ((D1 > D2) ? D1 : D2);
    localparam AW_A = (A_DEPTH > 1) ? $clog2(A_DEPTH) : 1;
    localparam AW_B = (D1 > 1) ? $clog2(D1) : 1;
    localparam AW_O = (D3 > 1) ? $clog2(D3) : 1;
    localparam AW_W = (W_DEPTH > 1) ? $clog2(W_DEPTH) : 1;
    localparam AW_BI = (B_DEPTH > 1) ? $clog2(B_DEPTH) : 1;
    localparam IW = (K_MAX > 1) ? $clog2(K_MAX) : 1;    // list index width
    localparam EW = ZERO_SKIP ? IW + 8 : 8;             // buffer entry width
    localparam CW = 16;                                 // counter width

    localparam ST_IDLE = 2'd0;
    localparam ST_ISSUE = 2'd1;
    localparam ST_WAIT = 2'd2;

    reg [1:0] state;
    reg [1:0] layer;
    reg [CW-1:0] k_cnt;                             // input (dense) / list position (sparse)
    reg [CW-1:0] g_cnt;                             // group index within layer
    reg [CW-1:0] grp_cyc;                           // cycles spent in the current group
    reg [CW-1:0] out_n;                             // next neuron to drain
    reg [AW_W-1:0] w_ptr;                           // weight ROM address (dense)
    reg [AW_W-1:0] gbase;                           // weight ROM address of group start (sparse)
    reg [AW_BI-1:0] b_ptr;                          // bias ROM address
    reg [CW-1:0] in_pos, wr_pos;                    // list append positions (sparse)
    reg [CW-1:0] nnz_a, nnz_b;                      // list lengths (sparse)

    assign busy = (state != ST_IDLE);

    // ---------------- per-layer configuration ----------------
    reg [CW-1:0] cur_K, cur_N, cur_G;
    reg signed [16:0] cur_M;
    reg [5:0] cur_S;
    reg cur_relu;

    always @(*) begin
        case (layer)
            2'd0: begin
                cur_K = D0; cur_N = D1; cur_G = G0;
                cur_M = `MLP_M0; cur_S = `MLP_S0; cur_relu = 1'b1;
            end
            2'd1: begin
                cur_K = D1; cur_N = D2; cur_G = G1;
                cur_M = `MLP_M1; cur_S = `MLP_S1; cur_relu = 1'b1;
            end
            default: begin
                cur_K = D2; cur_N = D3; cur_G = G2;
                cur_M = 17'sd0; cur_S = 6'd1; cur_relu = 1'b0;   // raw int32 logits
            end
        endcase
    end

    // inputs streamed per group: all K (dense) or the nonzero list (sparse, 0 = empty)
    wire [CW-1:0] row_len = ZERO_SKIP ? ((layer == 2'd1) ? nnz_b : nnz_a) : cur_K;
    wire [CW-1:0] len_m1 = (row_len == 0) ? {CW{1'b0}} : row_len - 1'b1;
    wire is_last = (k_cnt == len_m1);

    // ---------------- pipeline registers ----------------
    reg i_v, i_first, i_last, i_zero;               // issued last cycle: buffer data valid
    reg [AW_W-1:0] i_gbase;
    reg s1_v, s1_first, s1_last;                    // sparse only: weight data valid
    reg signed [7:0] s1_x;
    wire mac_v, mac_first, mac_last;                // MAC stage
    wire signed [7:0] mac_x;
    reg s2_last;                                    // accumulators of a group are final
    reg [P*32-1:0] hold;                            // snapshot, shifted out lane 0 first
    reg drain_active;
    reg [CW-1:0] drain_cnt;
    reg d1_v;                                       // post_proc input (bias data valid)
    reg [CW-1:0] d1_n;
    reg signed [31:0] d1_acc;
    reg signed [31:0] best;                         // running max for argmax

    // ---------------- memories ----------------
    wire [EW-1:0] a_dout, b_dout;
    wire [EW-1:0] src_dout = (layer == 2'd1) ? b_dout : a_dout;
    wire signed [7:0] src_val = src_dout[7:0];
    wire [CW-1:0] src_idx = src_dout >> 8;          // list index (sparse)
    wire signed [P*8-1:0] w_dout;
    wire signed [31:0] bias_dout;
    wire [P*32-1:0] acc_flat;

    wire pp_valid, pp_busy;
    wire [CW-1:0] pp_n;
    wire signed [31:0] pp_raw;
    wire signed [7:0] pp_q;

    // write side: dense -> address = neuron index; sparse -> append nonzero (index, value)
    wire in_wr = ZERO_SKIP ? (in_we && in_data != 0) : in_we;
    wire [AW_A-1:0] in_wr_addr = ZERO_SKIP ? in_pos : in_addr;
    wire [EW-1:0] in_entry = {in_addr, in_data};    // truncated to the value when dense
    wire out_wr = ZERO_SKIP ? (pp_valid && pp_q != 0) : pp_valid;
    wire [CW-1:0] out_wr_addr = ZERO_SKIP ? wr_pos : pp_n;
    wire [EW-1:0] out_entry = {pp_n[IW-1:0], pp_q};

    reg [AW_A-1:0] a_addr;
    reg a_we;
    reg [EW-1:0] a_din;
    reg [AW_B-1:0] b_addr;
    reg b_we;

    always @(*) begin
        // buffer A: image load (idle) / read in layer 0 and 2 / write in layer 1
        a_addr = k_cnt[AW_A-1:0];
        a_we = 1'b0;
        a_din = out_entry;
        if (!busy) begin
            a_addr = in_wr_addr;
            a_we = in_wr;
            a_din = in_entry;
        end else if (layer == 2'd1) begin
            a_addr = out_wr_addr[AW_A-1:0];
            a_we = out_wr;
        end
        // buffer B: write in layer 0 / read in layer 1
        b_addr = k_cnt[AW_B-1:0];
        b_we = 1'b0;
        if (busy && layer == 2'd0) begin
            b_addr = out_wr_addr[AW_B-1:0];
            b_we = out_wr;
        end
    end

    wire o_we = busy && (layer == 2'd2) && pp_valid;
    wire [AW_O-1:0] o_addr = busy ? pp_n[AW_O-1:0] : out_addr;
    // empty list: entry is stale, use offset 0 (x is forced to 0)
    wire [AW_W-1:0] w_addr = ZERO_SKIP ? (i_gbase + (i_zero ? {CW{1'b0}} : src_idx)) : w_ptr;

    bram #(.DATA_WIDTH(EW), .MEM_DEPTH(A_DEPTH), .INIT_FILE("")) u_buf_a (
        .clk(clk), .we(a_we), .addr(a_addr), .data_in(a_din), .data_out(a_dout));

    bram #(.DATA_WIDTH(EW), .MEM_DEPTH(D1), .INIT_FILE("")) u_buf_b (
        .clk(clk), .we(b_we), .addr(b_addr), .data_in(out_entry), .data_out(b_dout));

    bram #(.DATA_WIDTH(32), .MEM_DEPTH(D3), .INIT_FILE("")) u_logits (
        .clk(clk), .we(o_we), .addr(o_addr), .data_in(pp_raw), .data_out(out_data));

    bram #(.DATA_WIDTH(P*8), .MEM_DEPTH(W_DEPTH), .INIT_FILE(W_FILE)) u_wrom (
        .clk(clk), .we(1'b0), .addr(w_addr), .data_in({P*8{1'b0}}), .data_out(w_dout));

    bram #(.DATA_WIDTH(32), .MEM_DEPTH(B_DEPTH), .INIT_FILE(B_FILE)) u_brom (
        .clk(clk), .we(1'b0), .addr(b_ptr), .data_in(32'd0), .data_out(bias_dout));

    // ---------------- datapath ----------------
    // dense : weight word is read in the issue cycle -> MAC right after issue
    // sparse: weight address needs the list index -> one extra stage (s1)
    generate
        if (ZERO_SKIP) begin : g_sparse
            always @(posedge clk) begin
                if (reset) s1_v <= 0;
                else s1_v <= i_v;
                s1_first <= i_first;
                s1_last <= i_last;
                s1_x <= i_zero ? 8'sd0 : src_val;
            end
            assign mac_v = s1_v;
            assign mac_first = s1_first;
            assign mac_last = s1_last;
            assign mac_x = s1_x;
        end else begin : g_dense
            assign mac_v = i_v;
            assign mac_first = i_first;
            assign mac_last = i_last;
            assign mac_x = src_val;
        end
    endgenerate

    mac_array #(.P(P), .WIDTH_IN(8), .WIDTH_ACC(32)) u_mac (
        .clk(clk), .en(mac_v), .first(mac_first), .x(mac_x), .w(w_dout), .acc_flat(acc_flat));

    post_proc #(.NW(CW)) u_post (
        .clk(clk), .reset(reset),
        .in_valid(d1_v), .in_n(d1_n), .in_acc(d1_acc), .in_bias(bias_dout),
        .mult(cur_M), .shift(cur_S), .relu(cur_relu),
        .out_valid(pp_valid), .out_n(pp_n), .out_raw(pp_raw), .out_q(pp_q), .busy(pp_busy));

    // ---------------- control ----------------
    always @(posedge clk) begin
        if (reset) begin
            state <= ST_IDLE;
            layer <= 0;
            k_cnt <= 0;
            g_cnt <= 0;
            grp_cyc <= 0;
            out_n <= 0;
            w_ptr <= 0;
            gbase <= 0;
            b_ptr <= 0;
            in_pos <= 0;
            wr_pos <= 0;
            nnz_a <= 0;
            nnz_b <= 0;
            i_v <= 0;
            i_first <= 0;
            i_last <= 0;
            i_zero <= 0;
            s2_last <= 0;
            drain_active <= 0;
            drain_cnt <= 0;
            d1_v <= 0;
            done <= 0;
            pred_class <= 0;
            best <= 0;
        end else begin
            i_v <= 0;
            i_first <= 0;
            i_last <= 0;
            s2_last <= mac_v & mac_last;

            // list append counters
            if (!busy && in_wr) in_pos <= in_pos + 1;
            if (busy && out_wr && layer != 2'd2) wr_pos <= wr_pos + 1;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        state <= ST_ISSUE;
                        layer <= 0;
                        k_cnt <= 0;
                        g_cnt <= 0;
                        grp_cyc <= 0;
                        out_n <= 0;
                        w_ptr <= 0;
                        gbase <= 0;
                        b_ptr <= 0;
                        nnz_a <= in_pos;
                        in_pos <= 0;
                        wr_pos <= 0;
                        done <= 0;
                    end
                end

                // issue one activation (+ weight word) read per cycle
                ST_ISSUE: begin
                    if (is_last && grp_cyc < P - 1) begin
                        grp_cyc <= grp_cyc + 1;     // stall: group must last >= P cycles
                    end else begin
                        i_v <= 1;
                        i_first <= (k_cnt == 0);
                        i_last <= is_last;
                        i_zero <= (row_len == 0);   // empty list: one MAC with x = 0
                        i_gbase <= gbase;
                        w_ptr <= w_ptr + 1;
                        if (is_last) begin
                            k_cnt <= 0;
                            grp_cyc <= 0;
                            gbase <= gbase + cur_K;
                            if (g_cnt == cur_G - 1) begin
                                g_cnt <= 0;
                                state <= ST_WAIT;
                            end else begin
                                g_cnt <= g_cnt + 1;
                            end
                        end else begin
                            k_cnt <= k_cnt + 1;
                            grp_cyc <= grp_cyc + 1;
                        end
                    end
                end

                // wait until every output of the layer has been written
                ST_WAIT: begin
                    if (!i_v && !mac_v && !s2_last && !drain_active && !d1_v && !pp_busy) begin
                        out_n <= 0;
                        wr_pos <= 0;
                        if (layer == 2'd0) nnz_b <= wr_pos;
                        if (layer == 2'd1) nnz_a <= wr_pos;
                        if (layer == 2'd2) begin
                            state <= ST_IDLE;
                            done <= 1;
                        end else begin
                            layer <= layer + 1;
                            state <= ST_ISSUE;
                        end
                    end
                end

                default: state <= ST_IDLE;
            endcase

            // snapshot finished accumulators, then shift them out one per cycle
            if (s2_last) begin
                hold <= acc_flat;
                drain_active <= 1;
                drain_cnt <= 0;
            end else if (drain_active) begin
                hold <= hold >> 32;
                drain_cnt <= drain_cnt + 1;
                if (drain_cnt == P - 1) drain_active <= 0;
            end

            // drain stage: bias ROM read issued (b_ptr), data arrives with d1_*
            d1_v <= drain_active && (out_n < cur_N);
            if (drain_active) begin
                d1_acc <= hold[31:0];
                d1_n <= out_n;
                out_n <= out_n + 1;
                if (out_n < cur_N) b_ptr <= b_ptr + 1;
            end

            // argmax over the logits as they are written (first maximum wins)
            if (o_we && (pp_n == 0 || pp_raw > best)) begin
                best <= pp_raw;
                pred_class <= pp_n[AW_O-1:0];
            end
        end
    end

endmodule
