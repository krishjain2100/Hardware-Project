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

    typedef enum logic [2:0] {IDLE, READ0, READ1, READ2, READ3, READ4, WRITE} state_t;
    state_t state;
    logic [XW-1:0] x;
    logic [YW-1:0] y;
    logic [GW-1:0] g;
    logic signed [P-1:0][DATA_WIDTH-1:0] r0, r1, r2, r3, pooled;
    wire [IN_AW-1:0] base = ((y*STRIDE*IN_W + x*STRIDE)*IN_GROUPS)+g;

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
        out_addr = ((y*OUT_W+x)*IN_GROUPS)+g;
        out_data = pooled;
        out_we = (state == WRITE);
        busy = (state != IDLE);
        done = (state == WRITE) && (g == IN_GROUPS-1) &&
               (x == OUT_W-1) && (y == OUT_H-1);
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= IDLE; x <= '0; y <= '0; g <= '0;
            r0 <= '0; r1 <= '0; r2 <= '0; r3 <= '0;
        end else begin
            case (state)
                IDLE:  if (start) state <= READ0;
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
                    if (done) state <= IDLE;
                    else state <= READ0;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
