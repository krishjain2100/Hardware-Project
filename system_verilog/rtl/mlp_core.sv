//single Fully connected mlp layer
module mlp_core #(
    parameter int IN_DIM = 120,
    parameter int OUT_DIM = 84,
    parameter int P = 16,
    // lanes per input group (the producer's width)
    parameter int IN_P = P,
    parameter bit RELU = 1'b1,
    parameter logic signed [16:0] MULT = 17'sd1,
    parameter logic [5:0] SHIFT = 6'd0,
    parameter W_MEMORY_STYLE = "block",
    parameter B_MEMORY_STYLE = "block",
    parameter IN_MEMORY_STYLE = "block",
    parameter W_FILE = "",
    parameter B_FILE = "",
    parameter int IN_GROUPS = (IN_DIM+IN_P-1)/IN_P,
    parameter int OUT_GROUPS = (OUT_DIM+P-1)/P,
    parameter int IN_GAW = (IN_GROUPS > 1) ? $clog2(IN_GROUPS) : 1,
    parameter int OUT_GAW = (OUT_GROUPS > 1) ? $clog2(OUT_GROUPS) : 1
)(
    input logic clk,
    input logic reset,
    input logic start,
    input logic in_group_we,
    input logic [IN_GAW-1:0] in_group_addr,
    input logic [IN_P-1:0] in_group_mask,
    input logic signed [IN_P-1:0][7:0] in_group_data,
    output logic busy,
    output logic done,
    output logic out_group_we,
    output logic [OUT_GAW-1:0] out_group_addr,
    output logic [P-1:0] out_group_mask,
    output logic signed [P-1:0][31:0] out_group_raw,
    output logic signed [P-1:0][7:0] out_group_data
);
    localparam int AW = (IN_DIM > 1) ? $clog2(IN_DIM) : 1;
    localparam bit IN_P_IS_POW2 = (IN_P & (IN_P-1)) == 0;
    localparam int IN_P_SHIFT = $clog2(IN_P);
    localparam int KW = AW;
    localparam int W_DEPTH = OUT_GROUPS*IN_DIM;
    localparam int BW = (W_DEPTH > 1) ? $clog2(W_DEPTH) : 1;

    logic [AW-1:0] mm_a_addr;
    logic [15:0] mm_a_row;
    logic [BW-1:0] mm_b_addr;
    logic signed [7:0] mm_a_data;
    logic [P-1:0][7:0] weight_data;
    logic mm_group_valid, mm_busy, mm_done;
    logic [15:0] mm_group_row, mm_group_base;
    logic [P-1:0] mm_group_mask;
    logic signed [P-1:0][31:0] mm_group_data;

    logic [IN_GAW-1:0] input_row_addr;
    logic signed [IN_P-1:0][7:0] input_row_data;
    logic [(IN_P > 1 ? $clog2(IN_P) : 1)-1:0] input_lane;
    assign input_row_addr = busy ?
        (IN_P_IS_POW2 ? (mm_a_addr >> IN_P_SHIFT) : (mm_a_addr / IN_P)) : in_group_addr;
    always_ff @(posedge clk)
        input_lane <= IN_P_IS_POW2 ? (mm_a_addr & (IN_P-1)) : (mm_a_addr % IN_P);
    assign mm_a_data = input_row_data[input_lane];

    //spawn memories
    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(IN_P), .NUM_ROWS(IN_GROUPS), .ADDR_WIDTH(IN_GAW), .MEMORY_STYLE(IN_MEMORY_STYLE)
    ) u_input (
        .clk, .we(in_group_we && !busy), .row_addr(input_row_addr),
        .row_in(in_group_data), .row_out(input_row_data)
    );

    packed_row_rom #(
        .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
        .NUM_ROWS(W_DEPTH), .ADDR_WIDTH(BW), .INIT_FILE(W_FILE), .MEMORY_STYLE(W_MEMORY_STYLE)
    ) u_weights (
        .clk, .row_addr(mm_b_addr), .row_data(weight_data)
    );

    //spawn matmul
    matmul_v2 #(.P(P), .ZERO_SKIP(1'b0), .AW(AW), .BW(BW), .KW(KW)) u_matmul (
        .clk, .reset, .start,
        .m_dim(16'd1), .k_dim(IN_DIM[15:0]), .n_dim(OUT_DIM[15:0]),
        .a_addr(mm_a_addr), .a_data(mm_a_data), .a_idx('0),
        .a_row(mm_a_row), .a_nnz(IN_DIM[15:0]), .a_ready(1'b1),
        .b_base('0), .b_addr(mm_b_addr), .b_data(weight_data),
        .c_group_valid(mm_group_valid), .c_group_row(mm_group_row),
        .c_group_base_col(mm_group_base), .c_group_mask(mm_group_mask),
        .c_group_data(mm_group_data), .busy(mm_busy), .done(mm_done)
    );

    logic bias_we;
    logic [OUT_GAW-1:0] bias_addr;
    logic signed [P-1:0][31:0] bias_data;
    logic d_valid;
    logic [OUT_GAW-1:0] d_base;
    logic [P-1:0] d_mask;
    logic signed [P-1:0][31:0] d_data;
    assign bias_we = 1'b0;
    // groups complete in order, so count them instead of dividing by P
    always_ff @(posedge clk) begin
        if (reset || start) bias_addr <= '0;
        else if (mm_group_valid)
            bias_addr <= (bias_addr == OUT_GAW'(OUT_GROUPS-1)) ? '0 : bias_addr + 1'b1;
    end

    packed_row_ram #(
        .ELEMENT_WIDTH(32), .P(P), .NUM_ROWS(OUT_GROUPS),
        .ADDR_WIDTH(OUT_GAW), .INIT_FILE(B_FILE), .MEMORY_STYLE(B_MEMORY_STYLE)
    ) u_bias (
        .clk, .we(bias_we), .row_addr(bias_addr), .row_in('0), .row_out(bias_data)
    );

    always_ff @(posedge clk) begin
        if (reset) d_valid <= 1'b0;
        else d_valid <= mm_group_valid;
        d_base <= bias_addr;
        d_mask <= mm_group_mask;
        d_data <= mm_group_data;
    end

    logic bias_valid;
    logic [OUT_GAW-1:0] bias_group_addr;
    logic [P-1:0] bias_group_mask;
    logic signed [P-1:0][31:0] biased_data;
    logic signed [P-1:0][7:0] quantized_data, relu_data;
    logic pp_busy, mm_finished;

    //add bias to the matmuled matrix
    addBias #(.P(P), .AW(OUT_GAW)) u_bias_add (
        .clk, .reset, .in_group_valid(d_valid),
        .in_group_addr(d_base), .in_group_mask(d_mask),
        .in_group_acc(d_data), .in_group_bias(bias_data),
        .out_group_valid(bias_valid), .out_group_addr(bias_group_addr),
        .out_group_mask(bias_group_mask), .out_group_data(biased_data)
    );

    //quanitze and stuff
    post_proc #(.P(P), .NW(OUT_GAW), .MULT_IS_ONE(MULT == 17'sd1)) u_post (
        .clk, .reset, .in_group_valid(bias_valid), .in_group_base(bias_group_addr),
        .in_group_mask(bias_group_mask), .in_group_data(biased_data),
        .mult(MULT), .shift(SHIFT),
        .out_group_valid(out_group_we), .out_group_base(out_group_addr),
        .out_group_mask, .out_group_raw, .out_group_q(quantized_data), .busy(pp_busy)
    );
    
    //relu
    packedRelu #(.ELEMENT_WIDTH(8), .P(P)) u_relu (
        .in_data(quantized_data), .out_data(relu_data)
    );
    assign out_group_data = RELU ? relu_data : quantized_data;

    assign busy = mm_busy | pp_busy | mm_finished;
    always_ff @(posedge clk) begin
        if (reset) begin
            mm_finished <= 1'b0;
            done <= 1'b0;
        end else begin
            done <= 1'b0;
            if (start) mm_finished <= 1'b0;
            if (mm_done) mm_finished <= 1'b1;
            if (mm_finished && !d_valid && !bias_valid && !pp_busy) begin
                done <= 1'b1;
                mm_finished <= 1'b0;
            end
        end
    end
endmodule
