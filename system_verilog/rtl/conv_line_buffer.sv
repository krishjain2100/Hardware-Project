// Streams pixels into a sliding conv window, with optional zero paddding
module conv_line_buffer #(
    parameter int DATA_WIDTH = 8,
    parameter int IN_H = 32,
    parameter int IN_W = 32,
    parameter int IN_C = 1,
    parameter int KERNEL = 5,
    parameter int PADDING = 0,
    parameter int P = 16,
    parameter int K_PAR = 5,
    parameter int GROUPS = 1,
    parameter int ROW_CHUNKS = (KERNEL * IN_C + K_PAR - 1) / K_PAR,
    parameter int PPR = (P % IN_C == 0) ? P / IN_C : 1,
    parameter int CG = (P % IN_C == 0) ? 1 : (IN_C + P - 1) / P,
    parameter int IN_ROWS = (P % IN_C == 0) ? (IN_H * IN_W + PPR - 1) / PPR
                                           : IN_H * IN_W * CG,
    parameter int ROW_AW = (IN_ROWS > 1) ? $clog2(IN_ROWS) : 1
) (
    input logic clk,
    input logic reset,
    input logic start,
    // Only read RAM words the producer has finised writing
    input logic stream_guard,
    input logic [ROW_AW:0] committed_rows,

    output logic [ROW_AW-1:0] row_addr,
    input logic [P-1:0][DATA_WIDTH-1:0] row_data,

    // Current window is filled
    output logic ready,
    // MAC takes one chunk
    input logic issue,
    // Selected chunk shows up one cycle later
    output logic [K_PAR-1:0][DATA_WIDTH-1:0] a_data
);
    localparam int PAD_W = IN_W + 2*PADDING;
    localparam int OUT_H = IN_H + 2*PADDING - KERNEL + 1;
    localparam int OUT_W = PAD_W - KERNEL + 1;
    localparam int ROW_TERMS = KERNEL*IN_C;
    localparam int GAP = PAD_W - KERNEL;  // Delay between window rows
    localparam int FILL = (KERNEL-1)*PAD_W + KERNEL;
    localparam int PIX_W = IN_C*DATA_WIDTH;
    localparam int PEND_W = $clog2(FILL+1);
    localparam int KW = (KERNEL > 1) ? $clog2(KERNEL) : 1;
    localparam int CHW = (ROW_CHUNKS > 1) ? $clog2(ROW_CHUNKS) : 1;
    localparam int GW = (GROUPS > 1) ? $clog2(GROUPS) : 1;
    localparam int XW = (OUT_W > 1) ? $clog2(OUT_W) : 1;
    localparam int YW = (OUT_H > 1) ? $clog2(OUT_H) : 1;
    localparam int SW = (PPR > 1) ? $clog2(PPR) : 1;
    localparam int CGW = (CG > 1) ? $clog2(CG) : 1;
    localparam int PAD_H = IN_H + 2*PADDING;
    localparam int PXW = (PAD_W > 1) ? $clog2(PAD_W) : 1;
    localparam int PYW = (PAD_H > 1) ? $clog2(PAD_H) : 1;

    initial if (PADDING < 0 || KERNEL < 1 || IN_H + 2*PADDING < KERNEL || PAD_W < KERNEL)
        $fatal(1, "conv_line_buffer: invalid kernel or padding dimensions");

    // Keep a FIFO slot free for the read still in flight
    logic [ROW_AW:0] rows_left;
    logic read_pending, active;
    logic [P-1:0][DATA_WIDTH-1:0] fifo [3];
    logic [1:0] write_ptr, read_ptr, fifo_count;
    logic read_request, pop_word;

    assign read_request = active && (rows_left != 0) && ({1'b0, fifo_count} + read_pending < 3) &&
                          (!stream_guard || ({1'b0, row_addr} < committed_rows));

    always_ff @(posedge clk) begin
        if (reset || start) begin
            row_addr <= '0;
            rows_left <= (ROW_AW+1)'(IN_ROWS);
            read_pending <= 1'b0;
            active <= start;
            write_ptr <= '0;
            read_ptr <= '0;
            fifo_count <= '0;
        end else begin
            read_pending <= read_request;
            if (read_request) begin
                row_addr <= row_addr + 1'b1;
                rows_left <= rows_left - 1'b1;
            end
            if (read_pending) begin
                fifo[write_ptr] <= row_data;
                write_ptr <= (write_ptr == 2) ? 2'd0 : write_ptr + 1'b1;
            end
            if (pop_word) read_ptr <= (read_ptr == 2) ? 2'd0 : read_ptr + 1'b1;
            fifo_count <= fifo_count + read_pending - pop_word;
        end
    end

    // Pull a full pixel out of the packed FIFO words
    logic [PIX_W-1:0] pixel;
    logic pixel_valid, consume_pixel, window_shift, is_padding;
    logic [P*DATA_WIDTH-1:0] fifo_head;
    assign fifo_head = fifo[read_ptr];

    if (P % IN_C == 0) begin : g_compact
        // One RAM word has PPR pixels
        logic [SW-1:0] pixel_index;
        assign pixel = fifo_head[pixel_index*PIX_W +: PIX_W];
        assign pixel_valid = (fifo_count != 0);
        assign pop_word = consume_pixel && (pixel_index == SW'(PPR-1));
        always_ff @(posedge clk) begin
            if (reset || start) pixel_index <= '0;
            else if (consume_pixel)
                pixel_index <= (pixel_index == SW'(PPR-1)) ? '0 : pixel_index + 1'b1;
        end
    end else begin : g_grouped
        // A pixel's chanels can be spread across several RAM words
        localparam int ROW_W = P*DATA_WIDTH;
        logic [CG*ROW_W-1:0] gathered;
        logic [ROW_W-1:0] saved_words [CG];
        logic [CGW-1:0] group_index;
        always_comb begin
            gathered = '0;
            for (int i = 0; i < CG-1; i++) gathered[i*ROW_W +: ROW_W] = saved_words[i];
            gathered[(CG-1)*ROW_W +: ROW_W] = fifo_head;
        end
        assign pixel = gathered[PIX_W-1:0];
        assign pixel_valid = (fifo_count != 0) && (group_index == CGW'(CG-1));
        assign pop_word = (fifo_count != 0) &&
                          ((group_index != CGW'(CG-1)) || consume_pixel);
        always_ff @(posedge clk) begin
            if (reset || start) group_index <= '0;
            else if (pop_word) begin
                if (group_index == CGW'(CG-1)) group_index <= '0;
                else begin
                    saved_words[group_index] <= fifo_head;
                    group_index <= group_index + 1'b1;
                end
            end
        end
    end

    // Track the chunk the MAC is reading for this output posiiton
    logic [KW-1:0] ky;
    logic [CHW-1:0] chunk;
    logic [GW-1:0] grp;
    logic [XW-1:0] out_x;
    logic [YW-1:0] out_y;
    logic [PEND_W-1:0] pending;
    logic last_term, last_pos, advance;

    assign last_term = (ky == KW'(KERNEL-1)) && (chunk == CHW'(ROW_CHUNKS-1)) &&
                       (grp == GW'(GROUPS-1));
    assign last_pos = (out_x == XW'(OUT_W-1)) && (out_y == YW'(OUT_H-1));
    // The final chunk is sampled on the same edge that moves the window
    assign advance = issue && last_term && !last_pos;
    assign window_shift = (is_padding || pixel_valid) && ((pending != 0) || advance);
    assign consume_pixel = window_shift && !is_padding;
    assign ready = (pending == 0);

    logic [PXW-1:0] scan_x;
    logic [PYW-1:0] scan_y;
    assign is_padding = (PADDING != 0) &&
                       ((scan_x < PXW'(PADDING)) ||
                        (scan_x >= PXW'(PADDING+IN_W)) ||
                        (scan_y < PYW'(PADDING)) ||
                        (scan_y >= PYW'(PADDING+IN_H)));
    always_ff @(posedge clk) begin
        if (reset || start) begin
            scan_x <= '0;
            scan_y <= '0;
        end else if (window_shift) begin
            if (scan_x == PXW'(PAD_W-1)) begin
                scan_x <= '0;
                scan_y <= scan_y + 1'b1;
            end else scan_x <= scan_x + 1'b1;
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            pending <= '0;
        end else if (start) begin
            pending <= PEND_W'(FILL);
        end else begin
            pending <= (advance ? ((out_x == XW'(OUT_W-1)) ? PEND_W'(KERNEL) : PEND_W'(1))
                                : pending) - window_shift;
        end
    end

    always_ff @(posedge clk) begin
        if (reset || start) begin
            ky <= '0;
            chunk <= '0;
            grp <= '0;
            out_x <= '0;
            out_y <= '0;
        end else if (issue) begin
            if (chunk == CHW'(ROW_CHUNKS-1)) begin
                chunk <= '0;
                if (ky == KW'(KERNEL-1)) begin
                    ky <= '0;
                    if (grp == GW'(GROUPS-1)) begin
                        grp <= '0;
                        if (out_x == XW'(OUT_W-1)) begin
                            out_x <= '0;
                            out_y <= out_y + 1'b1;
                        end else begin
                            out_x <= out_x + 1'b1;
                        end
                    end else begin
                        grp <= grp + 1'b1;
                    end
                end else begin
                    ky <= ky + 1'b1;
                end
            end else begin
                chunk <= chunk + 1'b1;
            end
        end
    end

    // Old pixels wait GAP shifts before entering the window row above
    logic [PIX_W-1:0] win [KERNEL][KERNEL];
    logic [PIX_W-1:0] row_in [KERNEL];
    assign row_in[KERNEL-1] = is_padding ? '0 : pixel;

    for (genvar r = 0; r < KERNEL-1; r++) begin : g_lb
        if (GAP == 0) begin : g_direct
            assign row_in[r] = win[r+1][0];
        end else begin : g_delay
            logic [PIX_W-1:0] lb [GAP];
            always_ff @(posedge clk) begin
                if (window_shift) begin
                    lb[0] <= win[r+1][0];
                    for (int i = 1; i < GAP; i++) lb[i] <= lb[i-1];
                end
            end
            assign row_in[r] = lb[GAP-1];
        end
    end

    always_ff @(posedge clk) begin
        if (window_shift) begin
            for (int r = 0; r < KERNEL; r++) begin
                for (int c = 0; c < KERNEL-1; c++) win[r][c] <= win[r][c+1];
                win[r][KERNEL-1] <= row_in[r];
            end
        end
    end

    // Fill unused lanes in the last chunk with zero
    localparam int CHUNK_W = K_PAR*DATA_WIDTH;
    logic [CHUNK_W-1:0] chunks [KERNEL*ROW_CHUNKS];
    for (genvar r = 0; r < KERNEL; r++) begin : g_row
        logic [ROW_CHUNKS*CHUNK_W-1:0] terms;
        for (genvar c = 0; c < KERNEL; c++) begin : g_col
            assign terms[c*PIX_W +: PIX_W] = win[r][c];
        end
        if (ROW_CHUNKS*K_PAR > ROW_TERMS) begin : g_pad
            assign terms[ROW_CHUNKS*CHUNK_W-1:ROW_TERMS*DATA_WIDTH] = '0;
        end
        for (genvar c = 0; c < ROW_CHUNKS; c++) begin : g_chunk
            assign chunks[r*ROW_CHUNKS + c] = terms[c*CHUNK_W +: CHUNK_W];
        end
    end

    // Register this to match the RAM's one-cycle delay
    always_ff @(posedge clk) a_data <= chunks[ky*ROW_CHUNKS + chunk];
endmodule
