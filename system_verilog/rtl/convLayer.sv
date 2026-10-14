module convLayer #(
    parameter int DATA_WIDTH= 8,
    parameter int IN_H=32,
    parameter int IN_W=32,
    parameter int IN_C=1,
    parameter int OUT_C=6,
    parameter int KERNEL=5,
    parameter int STRIDE=1,
    parameter int PADDING=0,
    parameter int P=16,
    parameter W_FILE="",
    parameter B_FILE="",
    parameter int IN_DEPTH =IN_H*IN_W*IN_C,
    parameter int OUT_H=(IN_H + 2*PADDING - KERNEL) / STRIDE + 1,
    parameter int OUT_W=(IN_W + 2*PADDING - KERNEL) / STRIDE + 1,
    parameter int OUT_DEPTH=OUT_H*OUT_W*OUT_C,

    parameter int IN_AW=(IN_DEPTH > 1) ? $clog2(IN_DEPTH) : 1,
    parameter int OUT_AW=(OUT_DEPTH > 1) ? $clog2(OUT_DEPTH) : 1,
    parameter int WEIGHT_ROWS=((OUT_C+P-1)/P)*KERNEL*KERNEL*IN_C,
    parameter int WEIGHT_AW=(WEIGHT_ROWS > 1) ? $clog2(WEIGHT_ROWS) : 1,
    parameter int BIAS_AW=(OUT_C > 1) ? $clog2(OUT_C) : 1
)(
    input logic clk,
    input logic reset,
    input logic start,

    //input img
    output logic [IN_AW-1:0] in_addr,
    input logic signed [DATA_WIDTH-1:0] in_data,

    // Weight ROM: one address contains P weights, one per output channel.
    output logic [WEIGHT_AW-1:0] weight_addr,
    input logic [P-1:0][DATA_WIDTH-1:0] weight_data,

    output logic [BIAS_AW-1:0] bias_addr,
    input logic signed [31:0] bias_data,

    output logic out_we,
    output logic [OUT_AW-1:0] out_addr,
    output logic signed [31:0] out_data,

    output logic done,
    output logic busy
);

    localparam int M_DIM = OUT_H * OUT_W;
    localparam int K_DIM = KERNEL * KERNEL * IN_C;
    localparam int GROUPS = (OUT_C + P - 1) / P;
    localparam int MM_A_DEPTH = M_DIM * K_DIM;
    localparam int MM_AW = (MM_A_DEPTH > 1) ? $clog2(MM_A_DEPTH) : 1;
    localparam int MM_KW = (K_DIM > 1) ? $clog2(K_DIM) : 1;
    localparam logic [15:0] M_DIM_16 = M_DIM;
    localparam logic [15:0] K_DIM_16 = K_DIM;
    localparam logic [15:0] OUT_C_16 = OUT_C;

    //matmul vars
    logic mm_start;
    logic [MM_AW-1:0] mm_a_addr;
    logic [15:0] mm_a_row;
    logic [WEIGHT_AW-1:0] mm_b_addr;
    logic mm_c_valid;
    logic [15:0] mm_c_row;
    logic [15:0] mm_c_col;
    logic signed [31:0] mm_c_data;
    logic mm_busy;
    logic mm_done;

    // Coordinates decoded from the logical A-matrix address.
    integer patch_index;
    integer kernel_index;
    integer out_y;
    integer out_x;
    integer kernel_y;
    integer kernel_x;
    integer in_channel;
    integer image_y;
    integer image_x;
    logic is_padding;
    logic signed [7:0] mm_a_data;

    // A has shape (OUT_H*OUT_W) x (KERNEL*KERNEL*IN_C).
    // No im2col RAM is created: every A address is translated to an image
    // address as matmul requests it.
    always_comb begin
        patch_index = mm_a_addr / K_DIM;
        kernel_index = mm_a_addr % K_DIM;

        out_y = patch_index / OUT_W;
        out_x = patch_index % OUT_W;

        in_channel = kernel_index % IN_C;
        kernel_y = (kernel_index / IN_C) / KERNEL;
        kernel_x = (kernel_index / IN_C) % KERNEL;

        image_y = out_y*STRIDE + kernel_y - PADDING;
        image_x = out_x*STRIDE + kernel_x - PADDING;
        is_padding = image_y < 0 || image_y >= IN_H ||
                     image_x < 0 || image_x >= IN_W;

        if (is_padding) begin
            in_addr = '0;
            mm_a_data = '0;
        end 
        else begin
            // Input image is stored in HWC order.
            in_addr = ((image_y*IN_W + image_x)*IN_C) + in_channel;
            mm_a_data = in_data;
        end
    end

    // B has shape K_DIM x OUT_C. Each ROM row stores P adjacent output
    // channels, matching the packed input expected by matmul_v2.
    assign weight_addr = mm_b_addr;

    matmul #(
        .MATMUL_IMPL(2),
        .P(P),
        .ZERO_SKIP(1'b0),
        .AW(MM_AW),
        .BW(WEIGHT_AW),
        .KW(MM_KW)
    ) u_matmul (
        .clk(clk),
        .reset(reset),
        .start(mm_start),
        .m_dim(M_DIM_16),
        .k_dim(K_DIM_16),
        .n_dim(OUT_C_16),
        .b_base('0),
        .a_addr(mm_a_addr),
        .a_data(mm_a_data),
        .a_idx('0),
        .a_row(mm_a_row),
        .a_nnz(K_DIM_16),
        .b_addr(mm_b_addr),
        .b_data(weight_data),
        .c_valid(mm_c_valid),
        .c_row(mm_c_row),
        .c_col(mm_c_col),
        .c_data(mm_c_data),
        .busy(mm_busy),
        .done(mm_done)
    );

    // Matmul emits one C element at a time. Bias ROM is synchronous, so the
    // result and its indices are delayed by one cycle to align with bias_data.
    logic result_valid;
    logic [15:0] result_row;
    logic [15:0] result_col;
    logic signed [31:0] result_data;

    assign bias_addr = mm_c_col[BIAS_AW-1:0];
    assign busy = mm_busy;
    assign done = mm_done;
    assign mm_start = start;

    always_ff @(posedge clk) begin
        if (reset) begin
            result_valid <= 1'b0;
            result_row <= '0;
            result_col <= '0;
            result_data <= '0;
            out_we <= 1'b0;
            out_addr <= '0;
            out_data <= '0;
        end 
        else begin
            result_valid <= mm_c_valid;
            result_row <= mm_c_row;
            result_col <= mm_c_col;
            result_data <= mm_c_data;

            out_we <= result_valid;
            if (result_valid) begin
                // C rows are output pixels and C columns are output channels,
                // so this naturally writes the output in HWC order.
                out_addr <= result_row*OUT_C + result_col;
                out_data <= result_data + bias_data;
            end
        end
    end

endmodule
