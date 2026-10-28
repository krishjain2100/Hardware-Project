// Reusable 2x2/stride-2 packed max-pooling controller.
// The input and output memories are external ping/pong buffers.
module poolWrapper #(
    parameter int DATA_WIDTH = 8,
    parameter int P = 16,
    parameter int IN_H = 28,
    parameter int IN_W = 28,
    parameter int CHANNELS = 6,
    parameter int POOL = 2,
    parameter int STRIDE = 2,
    // 0: one output row per (position, channel group), unused lanes kept.
    // 1: compact HWC rows (row = scalar address / P), the layout convLayer reads.
    parameter bit COMPACT_OUT = 1'b0,
    parameter int IN_GROUPS = (CHANNELS+P-1)/P,
    parameter int IN_ROWS = IN_H*IN_W*IN_GROUPS,
    parameter int OUT_H = (IN_H-POOL)/STRIDE+1,
    parameter int OUT_W = (IN_W-POOL)/STRIDE+1,
    parameter int OUT_ADDR_WIDTH = ((OUT_H*OUT_W*IN_GROUPS) > 1) ?
                                    $clog2(OUT_H*OUT_W*IN_GROUPS) : 1,
    parameter int IN_ADDR_WIDTH = (IN_ROWS > 1) ? $clog2(IN_ROWS) : 1
) (
    input logic clk, reset, start,
    output logic busy, done,
    output logic [IN_ADDR_WIDTH-1:0] in_addr,
    input logic signed [P-1:0][DATA_WIDTH-1:0] in_data,
    output logic out_we,
    output logic [OUT_ADDR_WIDTH-1:0] out_addr,
    output logic signed [P-1:0][DATA_WIDTH-1:0] out_data
);
    localparam int IN_AW = (IN_ROWS > 1) ? $clog2(IN_ROWS) : 1;
    localparam int OUT_ROWS = OUT_H*OUT_W*IN_GROUPS;
    localparam int OUT_AW = (OUT_ROWS > 1) ? $clog2(OUT_ROWS) : 1;
    localparam int XW = (OUT_W > 1) ? $clog2(OUT_W) : 1;
    localparam int YW = (OUT_H > 1) ? $clog2(OUT_H) : 1;
    localparam int GW = (IN_GROUPS > 1) ? $clog2(IN_GROUPS) : 1;
    // channels in the last group, and whether rows need repacking at all
    localparam int LAST_N = CHANNELS - (IN_GROUPS-1)*P;
    localparam bit PACK = COMPACT_OUT && (CHANNELS % P != 0);
    localparam int TOTAL = OUT_H*OUT_W*CHANNELS;
    localparam int FW = (P > 1) ? $clog2(P) : 1;
    // an extra cycle is needed only if the last group spills over a row end
    localparam bit NEED_FLUSH = PACK && (((TOTAL-LAST_N) % P) + LAST_N > P);

    typedef enum logic [2:0] {IDLE, READ0, READ1, READ2, READ3, READ4, WRITE, FLUSH} state_t;
    state_t state;
    logic [XW-1:0] x;
    logic [YW-1:0] y;
    logic [GW-1:0] g;
    logic signed [P-1:0][DATA_WIDTH-1:0] r0, r1, r2, r3, pooled;
    wire [IN_AW-1:0] base = ((y*STRIDE*IN_W + x*STRIDE)*IN_GROUPS)+g;
    wire last = (g == IN_GROUPS-1) && (x == OUT_W-1) && (y == OUT_H-1);

    // packer: valid lanes of each group are appended after the fill values
    // already held in pack_buf; a row is written once P values are ready
    logic [P-1:0][DATA_WIDTH-1:0] pack_buf;
    logic [FW-1:0] fill;
    logic [OUT_ADDR_WIDTH-1:0] pack_row;
    logic [2*P-1:0][DATA_WIDTH-1:0] joined;
    int n_valid, total;
    always_comb begin
        n_valid = (g == IN_GROUPS-1) ? LAST_N : P;
        total = fill + n_valid;
        for (int i = 0; i < 2*P; i++) begin
            if (i < fill) joined[i] = pack_buf[i];
            else if (i - fill < n_valid) joined[i] = pooled[i - fill];
            else joined[i] = '0;
        end
    end

    packedMaxPool #(.DATA_WIDTH(DATA_WIDTH), .P(P)) u_pool (
        .inRow00(r0), .inRow01(r1), .inRow10(r2), .inRow11(r3), .outRow(pooled));

    always_comb begin
        in_addr = '0;
        case (state)
            READ0: in_addr = base;
            READ1: in_addr = base + IN_GROUPS;
            READ2: in_addr = base + IN_W*IN_GROUPS;
            READ3: in_addr = base + IN_W*IN_GROUPS + IN_GROUPS;
            READ4: in_addr = base + IN_W*IN_GROUPS + IN_GROUPS;
            default: in_addr = '0;
        endcase
        if (PACK) begin
            out_addr = pack_row;
            if (state == FLUSH) begin
                out_data = pack_buf;
                out_we = 1'b1;
            end else begin
                out_data = joined[P-1:0];
                out_we = (state == WRITE) && (total >= P || (last && !NEED_FLUSH));
            end
            done = NEED_FLUSH ? (state == FLUSH) : ((state == WRITE) && last);
        end else begin
            out_addr = ((y*OUT_W+x)*IN_GROUPS)+g;
            out_data = pooled;
            out_we = (state == WRITE);
            done = (state == WRITE) && last;
        end
        busy = (state != IDLE);
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= IDLE; x <= '0; y <= '0; g <= '0;
            r0 <= '0; r1 <= '0; r2 <= '0; r3 <= '0;
            pack_buf <= '0; fill <= '0; pack_row <= '0;
        end else begin
            case (state)
                IDLE: if (start) begin
                    state <= READ0;
                    pack_buf <= '0; fill <= '0; pack_row <= '0;
                end
                READ0: state <= READ1;
                READ1: begin r0 <= in_data; state <= READ2; end
                READ2: begin r1 <= in_data; state <= READ3; end
                READ3: begin r2 <= in_data; state <= READ4; end
                READ4: begin r3 <= in_data; state <= WRITE; end
                WRITE: begin
                    if (g == IN_GROUPS-1) begin
                        g <= '0;
                        if (x == OUT_W-1) begin x <= '0; y <= y + 1'b1; end
                        else x <= x + 1'b1;
                    end else g <= g + 1'b1;
                    if (total >= P) begin
                        pack_buf <= joined[2*P-1:P];
                        fill <= FW'(total - P);
                        pack_row <= pack_row + 1'b1;
                    end else begin
                        pack_buf <= joined[P-1:0];
                        fill <= FW'(total);
                    end
                    if (last) state <= NEED_FLUSH ? FLUSH : IDLE;
                    else state <= READ0;
                end
                FLUSH: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
