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
    // reduction terms per cycle. K_PAR > 1 reads K_PAR contiguous HWC values
    // of one kernel row per request and needs PADDING == 0.
    parameter int K_PAR=1,
    // 1: read the input once through line buffers and a KERNEL x KERNEL
    // window (conv_line_buffer) instead of random im2col reads. Needs
    // STRIDE = 1 and PADDING = 0; K_PAR is then not limited by RAM ports.
    parameter bit LINE_BUF=1'b0,
    // LINE_BUF only: lanes per packed input row (the producer's width)
    parameter int IN_P=P,
    parameter W_MEMORY_STYLE="block",
    parameter B_MEMORY_STYLE="block",
    parameter W_FILE="",
    parameter B_FILE="",
    parameter int IN_DEPTH =IN_H*IN_W*IN_C,
    parameter int OUT_H=(IN_H + 2*PADDING - KERNEL) / STRIDE + 1,
    parameter int OUT_W=(IN_W + 2*PADDING - KERNEL) / STRIDE + 1,
    parameter int OUT_DEPTH=OUT_H*OUT_W*OUT_C,

    parameter int IN_AW=(IN_DEPTH > 1) ? $clog2(IN_DEPTH) : 1,
    parameter int OUT_AW=(OUT_DEPTH > 1) ? $clog2(OUT_DEPTH) : 1,
    parameter int ROW_CHUNKS=(KERNEL*IN_C+K_PAR-1)/K_PAR,
    parameter int WEIGHT_ROWS=((OUT_C+P-1)/P)*KERNEL*ROW_CHUNKS,
    parameter int WEIGHT_AW=(WEIGHT_ROWS > 1) ? $clog2(WEIGHT_ROWS) : 1,
    parameter int BIAS_GROUPS=(OUT_C+P-1)/P,
    parameter int BIAS_AW=(BIAS_GROUPS > 1) ? $clog2(BIAS_GROUPS) : 1,
    parameter int OUT_GROUP_DEPTH=OUT_H*OUT_W*BIAS_GROUPS,
    parameter int OUT_GROUP_AW=(OUT_GROUP_DEPTH > 1) ? $clog2(OUT_GROUP_DEPTH) : 1,
    // packed input rows read by the line buffer (see conv_line_buffer)
    parameter int IN_ROWS=(IN_P % IN_C == 0) ? (IN_H*IN_W*IN_C+IN_P-1)/IN_P : IN_H*IN_W*((IN_C+IN_P-1)/IN_P),
    parameter int IN_ROW_AW=(IN_ROWS > 1) ? $clog2(IN_ROWS) : 1
)(
    input logic clk,
    input logic reset,
    input logic start,
    // Optional producer watermark for streaming a partially written input.
    input logic stream_guard,
    input logic [IN_ROW_AW:0] committed_rows,

    //input img
    output logic [IN_AW-1:0] in_addr,
    // in_data[i] holds the value at in_addr + i, one cycle after the request
    input logic [K_PAR-1:0][DATA_WIDTH-1:0] in_data,
    // LINE_BUF only: sequential packed-row reads, data one cycle later
    output logic [IN_ROW_AW-1:0] in_row_addr,
    input logic [IN_P-1:0][DATA_WIDTH-1:0] in_row_data,

    output logic out_group_we,
    output logic [OUT_GROUP_AW-1:0] out_group_addr,
    output logic [P-1:0] out_group_mask,
    output logic signed [P-1:0][31:0] out_group_data,

    output logic done,
    output logic busy
);

    localparam int M_DIM = OUT_H * OUT_W;
    localparam int ROW_TERMS = KERNEL * IN_C;
    localparam int LAST_CHUNK_TERMS = ROW_TERMS - (ROW_CHUNKS-1)*K_PAR;
    // with K_PAR > 1 the engine reduction index walks chunks, not single terms
    localparam int K_DIM = (K_PAR == 1) ? KERNEL * KERNEL * IN_C : KERNEL * ROW_CHUNKS;
    localparam int GROUPS = (OUT_C + P - 1) / P;
    localparam int MM_A_DEPTH = M_DIM * K_DIM;
    localparam int MM_AW = (MM_A_DEPTH > 1) ? $clog2(MM_A_DEPTH) : 1;
    localparam int MM_KW = (K_DIM > 1) ? $clog2(K_DIM) : 1;
    localparam int XW = (OUT_W > 1) ? $clog2(OUT_W) : 1;
    localparam int YW = (OUT_H > 1) ? $clog2(OUT_H) : 1;
    localparam int KW = (KERNEL > 1) ? $clog2(KERNEL) : 1;
    localparam int CW = (IN_C > 1) ? $clog2(IN_C) : 1;
    localparam int CHW = (ROW_CHUNKS > 1) ? $clog2(ROW_CHUNKS) : 1;
    localparam int IXW = (IN_W + 2*PADDING > 1) ? $clog2(IN_W + 2*PADDING) : 1;
    localparam int IYW = (IN_H + 2*PADDING > 1) ? $clog2(IN_H + 2*PADDING) : 1;
    localparam int BASE_W = (IN_DEPTH + 2*PADDING*(IN_W+1)*IN_C > 1) ?
                            $clog2(IN_DEPTH + 2*PADDING*(IN_W+1)*IN_C) : 1;
    localparam logic [15:0] M_DIM_16 = M_DIM;
    localparam logic [15:0] K_DIM_16 = K_DIM;
    localparam logic [15:0] OUT_C_16 = OUT_C;

    //matmul vars
    logic mm_start;
    logic [MM_AW-1:0] mm_a_addr;
    logic [15:0] mm_a_row;
    logic [WEIGHT_AW-1:0] mm_b_addr;
    logic mm_c_group_valid;
    logic [15:0] mm_c_group_row, mm_c_group_base_col;
    logic [P-1:0] mm_c_group_mask;
    logic signed [P-1:0][31:0] mm_c_group_data;
    logic [K_PAR*P-1:0][DATA_WIDTH-1:0] weight_data;
    logic signed [P-1:0][31:0] bias_data;
    logic [BIAS_AW-1:0] bias_rom_addr;
    logic mm_busy;
    logic mm_done;
    logic mm_a_issue, mm_a_advance_row;

    // The matrix engine visits K_DIM terms in HWC order for each output
    // group. These counters follow its ISSUE cycles, including group rewinds.
    logic [XW-1:0] out_x;
    logic [YW-1:0] out_y;
    logic [KW-1:0] kernel_x, kernel_y;
    logic [CW-1:0] in_channel;
    logic [IXW-1:0] origin_x;
    logic [IYW-1:0] origin_y;
    logic [BASE_W-1:0] row_base, window_base, kernel_offset;
    logic [IXW:0] image_x;
    logic [IYW:0] image_y;
    logic is_padding;
    logic padding_q;
    logic [K_PAR-1:0][7:0] mm_a_data, ram_a_data, lb_a_data;
    logic mm_a_ready;
    logic [CHW-1:0] chunk;
    logic [K_PAR-1:0] chunk_mask, chunk_mask_q;

    initial if (K_PAR > 1 && PADDING != 0)
        $fatal(1, "convLayer: K_PAR > 1 needs PADDING = 0");

    // A has shape (OUT_H*OUT_W) x (KERNEL*KERNEL*IN_C).
    // Counters form the image address without dividing the logical matrix
    // address. No im2col RAM is needed.
    always_comb begin
        image_y = {1'b0, origin_y} + kernel_y;
        image_x = {1'b0, origin_x} + kernel_x;
        is_padding = image_y < PADDING || image_y >= IN_H + PADDING ||
                     image_x < PADDING || image_x >= IN_W + PADDING;

        if (is_padding) begin
            in_addr = '0;
        end 
        else begin
            // Input image is stored in HWC order.
            in_addr = IN_AW'(window_base + kernel_offset -
                             PADDING*(IN_W+1)*IN_C);
        end
    end
    // The image RAM is synchronous: its data and this padding bit both refer
    // to the request issued on the previous edge.
    always_ff @(posedge clk) begin
        if (reset) padding_q <= 1'b0;
        else padding_q <= is_padding;
    end

    // the last chunk of a kernel row may be partly empty
    always_comb begin
        for (int i = 0; i < K_PAR; i++)
            chunk_mask[i] = (chunk != ROW_CHUNKS-1) || (i < LAST_CHUNK_TERMS);
    end
    always_ff @(posedge clk) begin
        if (reset) chunk_mask_q <= '0;
        else chunk_mask_q <= chunk_mask;
    end

    always_comb begin
        for (int i = 0; i < K_PAR; i++)
            ram_a_data[i] = (padding_q || !chunk_mask_q[i]) ? 8'd0 : in_data[i];
    end

    if (LINE_BUF) begin : g_line_buf
        initial if (STRIDE != 1 || PADDING != 0)
            $fatal(1, "convLayer: LINE_BUF needs STRIDE = 1 and PADDING = 0");
        conv_line_buffer #(
            .DATA_WIDTH(DATA_WIDTH), .IN_H(IN_H), .IN_W(IN_W), .IN_C(IN_C),
            .KERNEL(KERNEL), .P(IN_P), .K_PAR(K_PAR), .GROUPS(GROUPS),
            .ROW_CHUNKS(ROW_CHUNKS), .IN_ROWS(IN_ROWS), .ROW_AW(IN_ROW_AW)
        ) u_line_buf (
            .clk, .reset, .start, .stream_guard, .committed_rows,
            .row_addr(in_row_addr), .row_data(in_row_data),
            .ready(mm_a_ready), .issue(mm_a_issue), .a_data(lb_a_data)
        );
        assign mm_a_data = lb_a_data;

        // the line buffer tracks window moves itself; check it against the engine
        // synthesis translate_off
        always @(posedge clk)
            if (!reset && mm_a_advance_row !== (mm_a_issue && u_line_buf.advance))
                $error("convLayer: line-buffer window out of step with matmul");
        // synthesis translate_on
    end else begin : g_ram_read
        assign in_row_addr = '0;
        assign lb_a_data = '0;
        assign mm_a_ready = 1'b1;
        assign mm_a_data = ram_a_data;
    end

    always_ff @(posedge clk) begin
        if (reset || start) begin
            out_x <= '0;
            out_y <= '0;
            kernel_x <= '0;
            kernel_y <= '0;
            in_channel <= '0;
            chunk <= '0;
            origin_x <= '0;
            origin_y <= '0;
            row_base <= '0;
            window_base <= '0;
            kernel_offset <= '0;
        end else if (mm_a_issue) begin
            if (K_PAR > 1) begin
                // one chunk of K_PAR contiguous terms per request
                if (chunk == ROW_CHUNKS-1) begin
                    chunk <= '0;
                    if (kernel_y == KERNEL-1) begin
                        kernel_y <= '0;
                        kernel_offset <= '0;
                    end else begin
                        kernel_y <= kernel_y + 1'b1;
                        kernel_offset <= kernel_offset + IN_W*IN_C -
                                         (ROW_CHUNKS-1)*K_PAR;
                    end
                end else begin
                    chunk <= chunk + 1'b1;
                    kernel_offset <= kernel_offset + K_PAR;
                end
            end else if (in_channel == IN_C-1) begin
                in_channel <= '0;
                if (kernel_x == KERNEL-1) begin
                    kernel_x <= '0;
                    if (kernel_y == KERNEL-1) begin
                        kernel_y <= '0;
                        kernel_offset <= '0;
                    end else begin
                        kernel_y <= kernel_y + 1'b1;
                        kernel_offset <= kernel_offset +
                                         (IN_W-KERNEL)*IN_C + 1;
                    end
                end else begin
                    kernel_x <= kernel_x + 1'b1;
                    kernel_offset <= kernel_offset + 1'b1;
                end
            end else begin
                in_channel <= in_channel + 1'b1;
                kernel_offset <= kernel_offset + 1'b1;
            end
            if (mm_a_advance_row) begin
                if (out_x == OUT_W-1) begin
                    out_x <= '0;
                    out_y <= out_y + 1'b1;
                    origin_x <= '0;
                    origin_y <= origin_y + STRIDE;
                    row_base <= row_base + STRIDE*IN_W*IN_C;
                    window_base <= row_base + STRIDE*IN_W*IN_C;
                end else begin
                    out_x <= out_x + 1'b1;
                    origin_x <= origin_x + STRIDE;
                    window_base <= window_base + STRIDE*IN_C;
                end
            end
        end
    end

    // B has shape K_DIM x OUT_C. Each ROM row stores P adjacent output
    // channels, matching the packed input expected by matmul_v2. With K_PAR > 1
    // a row holds K_PAR such groups, term i of the chunk in lanes i*P..i*P+P-1.
    packed_row_rom #(
        .ELEMENT_WIDTH(DATA_WIDTH), .ELEMENTS_PER_ROW(K_PAR*P),
        .NUM_ROWS(WEIGHT_ROWS), .ADDR_WIDTH(WEIGHT_AW), .INIT_FILE(W_FILE), .MEMORY_STYLE(W_MEMORY_STYLE)
    ) u_weights (
        .clk(clk), .row_addr(mm_b_addr), .row_data(weight_data)
    );

    packed_row_rom #(
        .ELEMENT_WIDTH(32), .ELEMENTS_PER_ROW(P),
        .NUM_ROWS(BIAS_GROUPS), .ADDR_WIDTH(BIAS_AW), .INIT_FILE(B_FILE), .MEMORY_STYLE(B_MEMORY_STYLE)
    ) u_biases (
        .clk(clk), .row_addr(bias_rom_addr), .row_data(bias_data)
    );
    // Completed groups leave the engine in (position, group) order, so the
    // group index and output address are counters; P need not be a power of 2.
    logic [BIAS_AW-1:0] c_grp;
    logic [OUT_GROUP_AW-1:0] c_addr;
    always_ff @(posedge clk) begin
        if (reset || start) begin
            c_grp <= '0;
            c_addr <= '0;
        end else if (mm_c_group_valid) begin
            c_grp <= (c_grp == BIAS_AW'(GROUPS-1)) ? '0 : c_grp + 1'b1;
            c_addr <= c_addr + 1'b1;
        end
    end
    assign bias_rom_addr = c_grp;

    matmul #(
        .MATMUL_IMPL(2),
        .P(P),
        .ZERO_SKIP(1'b0),
        .AW(MM_AW),
        .BW(WEIGHT_AW),
        .KW(MM_KW),
        .K_PAR(K_PAR),
        .STREAM_ROWS(LINE_BUF)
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
        .a_issue(mm_a_issue),
        .a_advance_row(mm_a_advance_row),
        .a_ready(mm_a_ready),
        .a_nnz(K_DIM_16),
        .b_addr(mm_b_addr),
        .b_data(weight_data),
        .c_group_valid(mm_c_group_valid),
        .c_group_row(mm_c_group_row),
        .c_group_base_col(mm_c_group_base_col),
        .c_group_mask(mm_c_group_mask),
        .c_group_data(mm_c_group_data),
        .busy(mm_busy),
        .done(mm_done)
    );

    // Delay the packed result one cycle to align it with the synchronous bias ROM.
    logic result_valid;
    logic [OUT_GROUP_AW-1:0] result_group_addr;
    logic [P-1:0] result_mask;
    logic signed [P-1:0][31:0] result_data;
    logic mm_finished;

    assign busy = mm_busy | result_valid | out_group_we | mm_finished;
    assign mm_start = start;

    always_ff @(posedge clk) begin
        if (reset) begin
            result_valid <= 1'b0;
            result_group_addr <= '0;
            result_mask <= '0;
            result_data <= '0;
            mm_finished <= 1'b0;
            done <= 1'b0;
        end 
        else begin
            done <= 1'b0;
            result_valid <= mm_c_group_valid;
            result_group_addr <= c_addr;
            result_mask <= mm_c_group_mask;
            result_data <= mm_c_group_data;
            if (start) mm_finished <= 1'b0;
            if (mm_done) mm_finished <= 1'b1;
            if (mm_finished && !result_valid && !out_group_we) begin
                done <= 1'b1;
                mm_finished <= 1'b0;
            end
        end
    end

    addBias #(.P(P), .AW(OUT_GROUP_AW)) u_bias_add (
        .clk, .reset,
        .in_group_valid(result_valid),
        .in_group_addr(result_group_addr),
        .in_group_mask(result_mask),
        .in_group_acc(result_data), .in_group_bias(bias_data),
        .out_group_valid(out_group_we), .out_group_addr(out_group_addr),
        .out_group_mask(out_group_mask), .out_group_data(out_group_data)
    );

endmodule
