`include "mlp_params.svh"

// Shared three-layer controller. MATMUL_IMPL is the only switch needed to swap engines.
module mlp_core #(
    parameter int MATMUL_IMPL = 2,
    parameter int P = 16,
    parameter bit ZERO_SKIP = 1'b1,
    parameter W_FILE = "../MLP/mem/weights_p16.hex",
    parameter B_FILE = "../MLP/mem/bias.hex"
) (
    input logic clk,
    input logic reset,
    input logic in_we,
    input logic [$clog2(`MLP_D0)-1:0] in_addr,
    input logic signed [7:0] in_data,
    input logic start,
    output logic busy,
    output logic done,
    input logic [$clog2(`MLP_D3)-1:0] out_addr,
    output logic signed [31:0] out_data,
    output logic [$clog2(`MLP_D3)-1:0] pred_class
);
    localparam int D0 = `MLP_D0;
    localparam int D1 = `MLP_D1;
    localparam int D2 = `MLP_D2;
    localparam int D3 = `MLP_D3;
    localparam int G0 = (D1 + P - 1) / P;
    localparam int G1 = (D2 + P - 1) / P;
    localparam int G2 = (D3 + P - 1) / P;
    localparam int WB1 = G0 * D0;
    localparam int WB2 = WB1 + G1 * D1;
    localparam int W_DEPTH = WB2 + G2 * D2;
    localparam int B_DEPTH = D1 + D2 + D3;
    localparam int A_DEPTH = (D0 > D2) ? D0 : D2;
    localparam int K_MAX = (D0 > D1) ? ((D0 > D2) ? D0 : D2) : ((D1 > D2) ? D1 : D2);
    localparam int AW_A = (A_DEPTH > 1) ? $clog2(A_DEPTH) : 1;
    localparam int AW_B = (D1 > 1) ? $clog2(D1) : 1;
    localparam int AW_O = (D3 > 1) ? $clog2(D3) : 1;
    localparam int AW_W = (W_DEPTH > 1) ? $clog2(W_DEPTH) : 1;
    localparam int AW_BI = (B_DEPTH > 1) ? $clog2(B_DEPTH) : 1;
    localparam int IW = (K_MAX > 1) ? $clog2(K_MAX) : 1;
    localparam int EW = ZERO_SKIP ? IW + 8 : 8;

    typedef enum logic [1:0] {IDLE, START_MM, RUN} state_t;
    state_t state;
    logic [1:0] layer;
    logic mm_start, mm_fin;
    logic [15:0] in_pos, wr_pos;
    logic [15:0] nnz_a, nnz_b;
    logic signed [31:0] best;

    logic [15:0] cur_K, cur_N;
    logic [AW_W-1:0] cur_wbase;
    logic [AW_BI-1:0] cur_bbase;
    logic signed [16:0] cur_M;
    logic [5:0] cur_S;
    logic cur_relu;

    assign busy = (state != IDLE);

    always_comb begin
        unique case (layer)
            2'd0: begin
                cur_K = D0; cur_N = D1; cur_wbase = '0; cur_bbase = '0;
                cur_M = `MLP_M0; cur_S = `MLP_S0; cur_relu = 1'b1;
            end
            2'd1: begin
                cur_K = D1; cur_N = D2; cur_wbase = WB1; cur_bbase = D1;
                cur_M = `MLP_M1; cur_S = `MLP_S1; cur_relu = 1'b1;
            end
            default: begin
                cur_K = D2; cur_N = D3; cur_wbase = WB2; cur_bbase = D1 + D2;
                cur_M = 17'sd0; cur_S = 6'd1; cur_relu = 1'b0;
            end
        endcase
    end

    logic [AW_A-1:0] mm_a_addr;
    logic [AW_W-1:0] mm_b_addr;
    logic [15:0] mm_a_row;
    logic mm_c_valid, mm_busy, mm_done;
    logic [15:0] mm_c_row, mm_c_col;
    logic signed [31:0] mm_c_data;
    logic [EW-1:0] a_dout, b_dout, src_dout;
    logic [15:0] src_idx;
    logic [P-1:0][7:0] w_dout;

    assign src_dout = (layer == 2'd1) ? b_dout : a_dout;
    assign src_idx = src_dout >> 8;

    matmul #(
        .MATMUL_IMPL(MATMUL_IMPL), .P(P), .ZERO_SKIP(ZERO_SKIP),
        .AW(AW_A), .BW(AW_W), .KW(IW)
    ) u_matmul (
        .clk, .reset, .start(mm_start),
        .m_dim(16'd1), .k_dim(cur_K), .n_dim(cur_N), .b_base(cur_wbase),
        .a_addr(mm_a_addr), .a_data(src_dout[7:0]), .a_idx(src_idx[IW-1:0]),
        .a_row(mm_a_row), .a_nnz((layer == 2'd1) ? nnz_b : nnz_a),
        .b_addr(mm_b_addr), .b_data(w_dout),
        .c_valid(mm_c_valid), .c_row(mm_c_row), .c_col(mm_c_col), .c_data(mm_c_data),
        .busy(mm_busy), .done(mm_done)
    );

    logic d1_v;
    logic [15:0] d1_n;
    logic signed [31:0] d1_acc, bias_dout;
    logic [AW_BI-1:0] bias_addr;
    logic pp_valid, pp_busy;
    logic [15:0] pp_n;
    logic signed [31:0] pp_raw;
    logic signed [7:0] pp_q;

    assign bias_addr = cur_bbase + mm_c_col;
    post_proc #(.NW(16)) u_post (
        .clk, .reset, .in_valid(d1_v), .in_n(d1_n), .in_acc(d1_acc), .in_bias(bias_dout),
        .mult(cur_M), .shift(cur_S), .relu(cur_relu),
        .out_valid(pp_valid), .out_n(pp_n), .out_raw(pp_raw), .out_q(pp_q), .busy(pp_busy)
    );

    logic in_wr, out_wr;
    logic [AW_A-1:0] in_wr_addr;
    logic [15:0] out_wr_addr;
    logic [EW-1:0] in_entry, out_entry;
    logic [AW_A-1:0] a_addr;
    logic a_we;
    logic [EW-1:0] a_din;
    logic [AW_B-1:0] b_addr;
    logic b_we;
    logic o_we;
    logic [AW_O-1:0] o_addr;

    assign in_wr = ZERO_SKIP ? (in_we && in_data != 0) : in_we;
    assign in_wr_addr = ZERO_SKIP ? in_pos[AW_A-1:0] : in_addr;
    assign out_wr = ZERO_SKIP ? (pp_valid && pp_q != 0) : pp_valid;
    assign out_wr_addr = ZERO_SKIP ? wr_pos : pp_n;
    assign in_entry = {in_addr, in_data};
    assign out_entry = {pp_n[IW-1:0], pp_q};

    always_comb begin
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

    assign o_we = busy && (layer == 2'd2) && pp_valid;
    assign o_addr = busy ? pp_n[AW_O-1:0] : out_addr;

    bram #(.DATA_WIDTH(EW), .MEM_DEPTH(A_DEPTH)) u_buf_a (
        .clk, .we(a_we), .addr(a_addr), .data_in(a_din), .data_out(a_dout));
    bram #(.DATA_WIDTH(EW), .MEM_DEPTH(D1)) u_buf_b (
        .clk, .we(b_we), .addr(b_addr), .data_in(out_entry), .data_out(b_dout));
    bram #(.DATA_WIDTH(32), .MEM_DEPTH(D3)) u_logits (
        .clk, .we(o_we), .addr(o_addr), .data_in(pp_raw), .data_out(out_data));
    // Each address contains one row of P weights. The wrapper presents those
    // weights as an array, while its underlying BRAM performs one wide read.
    packed_row_rom #(
        .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
        .NUM_ROWS(W_DEPTH), .ADDR_WIDTH(AW_W), .INIT_FILE(W_FILE)
    ) u_wrom (
        .clk, .row_addr(mm_b_addr), .row_data(w_dout));
    bram #(.DATA_WIDTH(32), .MEM_DEPTH(B_DEPTH), .INIT_FILE(B_FILE)) u_brom (
        .clk, .we(1'b0), .addr(bias_addr), .data_in(32'sd0), .data_out(bias_dout));

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            layer <= '0;
            mm_start <= 1'b0;
            mm_fin <= 1'b0;
            in_pos <= '0;
            wr_pos <= '0;
            nnz_a <= '0;
            nnz_b <= '0;
            d1_v <= 1'b0;
            done <= 1'b0;
            pred_class <= '0;
            best <= '0;
        end else begin
            mm_start <= 1'b0;
            d1_v <= mm_c_valid;
            d1_n <= mm_c_col;
            d1_acc <= mm_c_data;

            if (!busy && in_wr) in_pos <= in_pos + 1'b1;
            if (busy && out_wr && layer != 2'd2) wr_pos <= wr_pos + 1'b1;

            unique case (state)
                IDLE: if (start) begin
                    layer <= '0;
                    nnz_a <= in_pos;
                    in_pos <= '0;
                    wr_pos <= '0;
                    done <= 1'b0;
                    state <= START_MM;
                end
                START_MM: begin
                    mm_start <= 1'b1;
                    mm_fin <= 1'b0;
                    state <= RUN;
                end
                RUN: begin
                    if (mm_done) mm_fin <= 1'b1;
                    if ((mm_fin || mm_done) && !d1_v && !pp_busy) begin
                        wr_pos <= '0;
                        if (layer == 2'd0) nnz_b <= wr_pos;
                        if (layer == 2'd1) nnz_a <= wr_pos;
                        if (layer == 2'd2) begin
                            done <= 1'b1;
                            state <= IDLE;
                        end else begin
                            layer <= layer + 1'b1;
                            state <= START_MM;
                        end
                    end
                end
                default: state <= IDLE;
            endcase

            if (o_we && (pp_n == 0 || pp_raw > best)) begin
                best <= pp_raw;
                pred_class <= pp_n[AW_O-1:0];
            end
        end
    end
endmodule
