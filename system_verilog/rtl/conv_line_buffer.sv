// Line-buffer front end for a stride-1, unpadded convolution.
//
// The input tensor is read once, in raster order, from a single-port packed
// row RAM. Pixels (all IN_C channels of one position) shift through
// KERNEL-1 line buffers into a KERNEL x KERNEL window register. For a new
// output column only one pixel enters the window; a new output row needs
// KERNEL pixels. The MAC side reads K_PAR contiguous HWC terms of one window
// row per issue, so K_PAR is not limited by RAM ports.
//
// Source layout:
//   P % IN_C == 0 : compact HWC, P/IN_C pixels per row (input image, Pool2)
//   otherwise     : one pixel per ceil(IN_C/P) rows, unused lanes ignored
//                   (poolWrapper with COMPACT_OUT = 0)
module conv_line_buffer #(
    parameter int DATA_WIDTH = 8,
    parameter int IN_H = 32,
    parameter int IN_W = 32,
    parameter int IN_C = 1,
    parameter int KERNEL = 5,
    parameter int P = 16,
    parameter int K_PAR = 5,
    // output-channel groups visited for every window
    parameter int GROUPS = 1,
    parameter int ROW_CHUNKS = (KERNEL*IN_C+K_PAR-1)/K_PAR,
    parameter int PPR = (P % IN_C == 0) ? P/IN_C : 1,
    parameter int CG = (P % IN_C == 0) ? 1 : (IN_C+P-1)/P,
    parameter int IN_ROWS = (P % IN_C == 0) ? (IN_H*IN_W+PPR-1)/PPR : IN_H*IN_W*CG,
    parameter int ROW_AW = (IN_ROWS > 1) ? $clog2(IN_ROWS) : 1
) (
    input logic clk,
    input logic reset,
    input logic start,
    // When enabled, only rows already committed by the upstream stage may
    // enter the prefetch FIFO. The count is exclusive (next unwritten row).
    input logic stream_guard,
    input logic [ROW_AW:0] committed_rows,

    output logic [ROW_AW-1:0] row_addr,
    input logic [P-1:0][DATA_WIDTH-1:0] row_data,

    // the window for the current output position is complete
    output logic ready,
    // matmul consumed one chunk of the window this cycle
    input logic issue,
    // chunk data, one cycle after the issue that selected it
    output logic [K_PAR-1:0][DATA_WIDTH-1:0] a_data
);
    localparam int OUT_H = IN_H - KERNEL + 1;
    localparam int OUT_W = IN_W - KERNEL + 1;
    localparam int ROW_TERMS = KERNEL*IN_C;
    localparam int GAP = IN_W - KERNEL;   // line-buffer depth per kernel row
    localparam int FILL = (KERNEL-1)*IN_W + KERNEL;
    localparam int PIX_W = IN_C*DATA_WIDTH;
    localparam int PEND_W = $clog2(FILL+1);
    localparam int KW = (KERNEL > 1) ? $clog2(KERNEL) : 1;
    localparam int CHW = (ROW_CHUNKS > 1) ? $clog2(ROW_CHUNKS) : 1;
    localparam int GW = (GROUPS > 1) ? $clog2(GROUPS) : 1;
    localparam int XW = (OUT_W > 1) ? $clog2(OUT_W) : 1;
    localparam int YW = (OUT_H > 1) ? $clog2(OUT_H) : 1;
    localparam int SW = (PPR > 1) ? $clog2(PPR) : 1;
    localparam int CGW = (CG > 1) ? $clog2(CG) : 1;

    // ---------------- row reader: sequential reads into a 3-row FIFO -------
    // A read is issued only when its data is guaranteed a FIFO slot, so the
    // RAM output never has to be held.
    logic [ROW_AW:0] rows_left;
    logic inflight, active;
    logic [P-1:0][DATA_WIDTH-1:0] fifo [3];
    logic [1:0] wr_ptr, rd_ptr, occ;
    logic rd_issue, pop;

    assign rd_issue = active && (rows_left != 0) && ({1'b0, occ} + inflight < 3) &&
                      (!stream_guard || ({1'b0, row_addr} < committed_rows));

    always_ff @(posedge clk) begin
        if (reset || start) begin
            row_addr <= '0;
            rows_left <= (ROW_AW+1)'(IN_ROWS);
            inflight <= 1'b0;
            active <= start;
            wr_ptr <= '0;
            rd_ptr <= '0;
            occ <= '0;
        end else begin
            inflight <= rd_issue;
            if (rd_issue) begin
                row_addr <= row_addr + 1'b1;
                rows_left <= rows_left - 1'b1;
            end
            if (inflight) begin
                fifo[wr_ptr] <= row_data;
                wr_ptr <= (wr_ptr == 2) ? 2'd0 : wr_ptr + 1'b1;
            end
            if (pop) rd_ptr <= (rd_ptr == 2) ? 2'd0 : rd_ptr + 1'b1;
            occ <= occ + inflight - pop;
        end
    end

    // ---------------- pixel assembler ----------------
    logic [PIX_W-1:0] pix;
    logic pix_valid, shift;
    logic [P*DATA_WIDTH-1:0] head;
    assign head = fifo[rd_ptr];

    if (P % IN_C == 0) begin : g_compact
        // PPR whole pixels per row
        logic [SW-1:0] sub;
        assign pix = head[sub*PIX_W +: PIX_W];
        assign pix_valid = (occ != 0);
        assign pop = shift && (sub == SW'(PPR-1));
        always_ff @(posedge clk) begin
            if (reset || start) sub <= '0;
            else if (shift) sub <= (sub == SW'(PPR-1)) ? '0 : sub + 1'b1;
        end
    end else begin : g_grouped
        // channel c of a pixel is lane c%P of its (c/P)-th row
        localparam int ROW_W = P*DATA_WIDTH;
        logic [CG*ROW_W-1:0] gathered;
        logic [ROW_W-1:0] asm_q [CG];
        logic [CGW-1:0] g;
        always_comb begin
            gathered = '0;
            for (int i = 0; i < CG-1; i++) gathered[i*ROW_W +: ROW_W] = asm_q[i];
            gathered[(CG-1)*ROW_W +: ROW_W] = head;
        end
        assign pix = gathered[PIX_W-1:0];
        assign pix_valid = (occ != 0) && (g == CGW'(CG-1));
        assign pop = (occ != 0) && ((g != CGW'(CG-1)) || shift);
        always_ff @(posedge clk) begin
            if (reset || start) g <= '0;
            else if (pop) begin
                if (g == CGW'(CG-1)) g <= '0;
                else begin
                    asm_q[g] <= head;
                    g <= g + 1'b1;
                end
            end
        end
    end

    // ---------------- window position bookkeeping ----------------
    // ky/chunk/group follow the matmul issue order: for every output position
    // and every group, kernel rows 0..KERNEL-1, each in ROW_CHUNKS chunks.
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
    // the window may move on the edge that issues its final chunk, because
    // that chunk is sampled into a_data on the same edge
    assign advance = issue && last_term && !last_pos;
    assign shift = pix_valid && ((pending != 0) || advance);
    assign ready = (pending == 0);

    always_ff @(posedge clk) begin
        if (reset) begin
            pending <= '0;
        end else if (start) begin
            pending <= PEND_W'(FILL);
        end else begin
            pending <= (advance ? ((out_x == XW'(OUT_W-1)) ? PEND_W'(KERNEL) : PEND_W'(1))
                                : pending) - shift;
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

    // ---------------- line buffers and window ----------------
    // win[ky][KERNEL-1] is the newest pixel of window row ky. A pixel leaving
    // win[ky+1][0] waits GAP shifts in line buffer ky before entering row ky.
    logic [PIX_W-1:0] win [KERNEL][KERNEL];
    logic [PIX_W-1:0] row_in [KERNEL];
    assign row_in[KERNEL-1] = pix;

    for (genvar r = 0; r < KERNEL-1; r++) begin : g_lb
        if (GAP == 0) begin : g_direct
            assign row_in[r] = win[r+1][0];
        end else begin : g_delay
            logic [PIX_W-1:0] lb [GAP];
            always_ff @(posedge clk) begin
                if (shift) begin
                    lb[0] <= win[r+1][0];
                    for (int i = 1; i < GAP; i++) lb[i] <= lb[i-1];
                end
            end
            assign row_in[r] = lb[GAP-1];
        end
    end

    always_ff @(posedge clk) begin
        if (shift) begin
            for (int r = 0; r < KERNEL; r++) begin
                for (int c = 0; c < KERNEL-1; c++) win[r][c] <= win[r][c+1];
                win[r][KERNEL-1] <= row_in[r];
            end
        end
    end

    // HWC terms of each window row, zero-padded to whole chunks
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

    // registered like the RAM it replaces: data follows the issue by a cycle
    always_ff @(posedge clk) a_data <= chunks[ky*ROW_CHUNKS + chunk];
endmodule
