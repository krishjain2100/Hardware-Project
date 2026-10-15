`include "mlp_params.vh"

// 3-layer MLP (D0 -> D1 -> D2 -> D3, ReLU on hidden layers) built from one shared
// matmul_vec (P lanes, batch M = 1) and one shared post_proc, reused for every layer.
//
//   layer 0: buffer A (image)  -> buffer B
//   layer 1: buffer B          -> buffer A
//   layer 2: buffer A          -> logits RAM (int32), argmax -> pred_class
//
// ZERO_SKIP = 0 : activation buffers are dense (value at address = neuron index).
// ZERO_SKIP = 1 : activation buffers hold only the nonzero activations as (index, value)
//                 lists, appended by whoever produces them (input loader, post_proc), with
//                 the list length kept in nnz_a / nnz_b. matmul_vec then streams only the
//                 nonzero inputs, so each group of P neurons costs max(nnz, P) cycles
//                 instead of K.
// Interface: write each pixel exactly once through in_* while idle, pulse start, wait for
// done, then read logits through out_addr/out_data (1-cycle latency).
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
    localparam G0 = (D1 + P - 1) / P;
    localparam G1 = (D2 + P - 1) / P;
    localparam G2 = (D3 + P - 1) / P;
    localparam WB1 = G0 * D0;                       // weight ROM base of layer 1
    localparam WB2 = WB1 + G1 * D1;                 // weight ROM base of layer 2
    localparam W_DEPTH = WB2 + G2 * D2;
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

    localparam ST_IDLE = 2'd0;
    localparam ST_START = 2'd1;
    localparam ST_RUN = 2'd2;

    reg [1:0] state;
    reg [1:0] layer;
    reg mm_start, mm_fin;
    reg [15:0] in_pos;                              // input list length (ZERO_SKIP)
    reg [15:0] wr_pos;                              // output list length (ZERO_SKIP)
    reg [15:0] nnz_a, nnz_b;
    reg signed [31:0] best;

    assign busy = (state != ST_IDLE);

    // ---------------- per-layer configuration ----------------
    reg [15:0] cur_K, cur_N;
    reg [AW_W-1:0] cur_wbase;
    reg [AW_BI-1:0] cur_bbase;
    reg signed [16:0] cur_M;
    reg [5:0] cur_S;
    reg cur_relu;

    always @(*) begin
        case (layer)
            2'd0: begin
                cur_K = D0; cur_N = D1; cur_wbase = 0; cur_bbase = 0;
                cur_M = `MLP_M0; cur_S = `MLP_S0; cur_relu = 1'b1;
            end
            2'd1: begin
                cur_K = D1; cur_N = D2; cur_wbase = WB1; cur_bbase = D1;
                cur_M = `MLP_M1; cur_S = `MLP_S1; cur_relu = 1'b1;
            end
            default: begin
                cur_K = D2; cur_N = D3; cur_wbase = WB2; cur_bbase = D1 + D2;
                cur_M = 17'sd0; cur_S = 6'd1; cur_relu = 1'b0;   // raw int32 logits
            end
        endcase
    end

    // ---------------- shared matmul engine ----------------
    wire [AW_A-1:0] mm_a_addr;
    wire [AW_W-1:0] mm_b_addr;
    wire [15:0] mm_a_row;
    wire mm_c_valid, mm_busy, mm_done;
    wire [15:0] mm_c_row, mm_c_col;
    wire signed [31:0] mm_c_data;
    wire [EW-1:0] a_dout, b_dout;
    wire [EW-1:0] src_dout = (layer == 2'd1) ? b_dout : a_dout;
    wire [15:0] src_idx = src_dout >> 8;            // list index (sparse)
    wire [P*8-1:0] w_dout;

    matmul_vec #(.P(P), .ZERO_SKIP(ZERO_SKIP), .AW(AW_A), .BW(AW_W), .KW(IW)) u_mm (
        .clk(clk), .reset(reset), .start(mm_start),
        .m_dim(16'd1), .k_dim(cur_K), .n_dim(cur_N), .b_base(cur_wbase),
        .a_addr(mm_a_addr), .a_data(src_dout[7:0]), .a_idx(src_idx[IW-1:0]),
        .a_row(mm_a_row), .a_nnz((layer == 2'd1) ? nnz_b : nnz_a),
        .b_addr(mm_b_addr), .b_data(w_dout),
        .c_valid(mm_c_valid), .c_row(mm_c_row), .c_col(mm_c_col), .c_data(mm_c_data),
        .busy(mm_busy), .done(mm_done));

    // ---------------- bias + requant + ReLU (shared) ----------------
    reg d1_v;                                       // aligned with bias ROM output
    reg [15:0] d1_n;
    reg signed [31:0] d1_acc;
    wire signed [31:0] bias_dout;
    wire [AW_BI-1:0] bias_addr = cur_bbase + mm_c_col;

    wire pp_valid, pp_busy;
    wire [15:0] pp_n;
    wire signed [31:0] pp_raw;
    wire signed [7:0] pp_q;

    post_proc #(.NW(16)) u_post (
        .clk(clk), .reset(reset),
        .in_valid(d1_v), .in_n(d1_n), .in_acc(d1_acc), .in_bias(bias_dout),
        .mult(cur_M), .shift(cur_S), .relu(cur_relu),
        .out_valid(pp_valid), .out_n(pp_n), .out_raw(pp_raw), .out_q(pp_q), .busy(pp_busy));

    // ---------------- activation buffers ----------------
    // write side: dense -> address = neuron index; sparse -> append nonzero (index, value)
    wire in_wr = ZERO_SKIP ? (in_we && in_data != 0) : in_we;
    wire [AW_A-1:0] in_wr_addr = ZERO_SKIP ? in_pos : in_addr;
    wire out_wr = ZERO_SKIP ? (pp_valid && pp_q != 0) : pp_valid;
    wire [15:0] out_wr_addr = ZERO_SKIP ? wr_pos : pp_n;
    wire [EW-1:0] in_entry = {in_addr, in_data};    // truncated to the value when dense
    wire [EW-1:0] out_entry = {pp_n[IW-1:0], pp_q};

    reg [AW_A-1:0] a_addr;
    reg a_we;
    reg [EW-1:0] a_din;
    reg [AW_B-1:0] b_addr;
    reg b_we;

    always @(*) begin
        a_addr = mm_a_addr;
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
        b_addr = mm_a_addr[AW_B-1:0];
        b_we = 1'b0;
        if (busy && layer == 2'd0) begin
            b_addr = out_wr_addr[AW_B-1:0];
            b_we = out_wr;
        end
    end

    wire o_we = busy && (layer == 2'd2) && pp_valid;
    wire [AW_O-1:0] o_addr = busy ? pp_n[AW_O-1:0] : out_addr;

    bram #(.DATA_WIDTH(EW), .MEM_DEPTH(A_DEPTH), .INIT_FILE("")) u_buf_a (
        .clk(clk), .we(a_we), .addr(a_addr), .data_in(a_din), .data_out(a_dout));

    bram #(.DATA_WIDTH(EW), .MEM_DEPTH(D1), .INIT_FILE("")) u_buf_b (
        .clk(clk), .we(b_we), .addr(b_addr), .data_in(out_entry), .data_out(b_dout));

    bram #(.DATA_WIDTH(32), .MEM_DEPTH(D3), .INIT_FILE("")) u_logits (
        .clk(clk), .we(o_we), .addr(o_addr), .data_in(pp_raw), .data_out(out_data));

    bram #(.DATA_WIDTH(P*8), .MEM_DEPTH(W_DEPTH), .INIT_FILE(W_FILE)) u_wrom (
        .clk(clk), .we(1'b0), .addr(mm_b_addr), .data_in({P*8{1'b0}}), .data_out(w_dout));

    bram #(.DATA_WIDTH(32), .MEM_DEPTH(B_DEPTH), .INIT_FILE(B_FILE)) u_brom (
        .clk(clk), .we(1'b0), .addr(bias_addr), .data_in(32'd0), .data_out(bias_dout));

    // ---------------- control ----------------
    always @(posedge clk) begin
        if (reset) begin
            state <= ST_IDLE;
            layer <= 0;
            mm_start <= 0;
            mm_fin <= 0;
            in_pos <= 0;
            wr_pos <= 0;
            nnz_a <= 0;
            nnz_b <= 0;
            d1_v <= 0;
            done <= 0;
            pred_class <= 0;
            best <= 0;
        end else begin
            mm_start <= 0;

            // matmul output -> (bias read) -> post_proc
            d1_v <= mm_c_valid;
            d1_n <= mm_c_col;
            d1_acc <= mm_c_data;

            // list append counters
            if (!busy && in_wr) in_pos <= in_pos + 1;
            if (busy && out_wr && layer != 2'd2) wr_pos <= wr_pos + 1;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        layer <= 0;
                        nnz_a <= in_pos;
                        in_pos <= 0;
                        wr_pos <= 0;
                        done <= 0;
                        state <= ST_START;
                    end
                end

                ST_START: begin
                    mm_start <= 1;
                    mm_fin <= 0;
                    state <= ST_RUN;
                end

                // layer finished when matmul is done and post_proc has written everything
                ST_RUN: begin
                    if (mm_done) mm_fin <= 1;
                    if ((mm_fin || mm_done) && !d1_v && !pp_busy) begin
                        wr_pos <= 0;
                        if (layer == 2'd0) nnz_b <= wr_pos;
                        if (layer == 2'd1) nnz_a <= wr_pos;
                        if (layer == 2'd2) begin
                            done <= 1;
                            state <= ST_IDLE;
                        end else begin
                            layer <= layer + 1;
                            state <= ST_START;
                        end
                    end
                end

                default: state <= ST_IDLE;
            endcase

            // argmax over the logits as they are written (first maximum wins)
            if (o_we && (pp_n == 0 || pp_raw > best)) begin
                best <= pp_raw;
                pred_class <= pp_n[AW_O-1:0];
            end
        end
    end

endmodule
