// 2x2/stride-2 max pool fused onto a conv output stream.
//
// Groups arrive in conv order (row, column, channel group), one in_valid per
// group, already requantized and ReLU'd. The even column of each pair is held
// per group; the horizontal max of an even row waits in a half-row buffer
// until the odd row arrives. Pooled groups leave in raster order, one output
// row per (pooled position, channel group), one cycle after the input that
// completes them. No separate pooling pass and no full conv map are needed.
module pool_stream #(
    parameter int DATA_WIDTH = 8,
    parameter int P = 16,
    parameter int IN_H = 28,
    parameter int IN_W = 28,
    parameter int GROUPS = 1,
    parameter int OUT_ROWS = (IN_H/2)*(IN_W/2)*GROUPS,
    parameter int OUT_AW = (OUT_ROWS > 1) ? $clog2(OUT_ROWS) : 1
) (
    input logic clk,
    input logic reset,
    input logic start,
    input logic in_valid,
    input logic signed [P-1:0][DATA_WIDTH-1:0] in_data,
    output logic out_we,
    output logic [OUT_AW-1:0] out_addr,
    output logic signed [P-1:0][DATA_WIDTH-1:0] out_data,
    output logic busy
);
    localparam int SLOTS = (IN_W/2)*GROUPS;
    localparam int XW = (IN_W > 1) ? $clog2(IN_W) : 1;
    localparam int GW = (GROUPS > 1) ? $clog2(GROUPS) : 1;
    localparam int SLW = (SLOTS > 1) ? $clog2(SLOTS) : 1;

    // An unpaired last row or column has no 2x2 window and is discarded.
    initial if (IN_W < 2 || IN_H < 2)
        $fatal(1, "pool_stream: input must contain a 2x2 window");

    logic [XW-1:0] x;
    logic y_odd;
    logic [GW-1:0] g;
    // half-row slot of the current group, (x/2)*GROUPS + g
    logic [SLW-1:0] slot;
    logic signed [P-1:0][DATA_WIDTH-1:0] held [GROUPS];
    logic signed [P-1:0][DATA_WIDTH-1:0] half_row [SLOTS];
    logic signed [P-1:0][DATA_WIDTH-1:0] h_max, v_max;

    always_comb begin
        for (int i = 0; i < P; i++) begin
            h_max[i] = ($signed(held[g][i]) > $signed(in_data[i])) ? held[g][i] : in_data[i];
            v_max[i] = ($signed(half_row[slot][i]) > $signed(h_max[i])) ?
                       half_row[slot][i] : h_max[i];
        end
    end

    always_ff @(posedge clk) begin
        if (reset || start) begin
            x <= '0;
            y_odd <= 1'b0;
            g <= '0;
            slot <= '0;
            out_we <= 1'b0;
            out_addr <= '0;
        end else begin
            out_we <= in_valid && x[0] && y_odd;
            if (out_we) out_addr <= out_addr + 1'b1;
            if (in_valid) begin
                if (x[0]) slot <= (slot == SLW'(SLOTS-1)) ? '0 : slot + 1'b1;
                if (g == GW'(GROUPS-1)) begin
                    g <= '0;
                    if (x == XW'(IN_W-1)) begin
                        x <= '0;
                        y_odd <= !y_odd;
                    end else begin
                        x <= x + 1'b1;
                    end
                end else begin
                    g <= g + 1'b1;
                end
            end
        end
    end

    // data only, so the buffers can map to distributed RAM
    always_ff @(posedge clk) begin
        if (in_valid) begin
            if (!x[0]) held[g] <= in_data;
            else if (!y_odd) half_row[slot] <= h_max;
            else out_data <= v_max;
        end
    end

    assign busy = out_we;
endmodule
