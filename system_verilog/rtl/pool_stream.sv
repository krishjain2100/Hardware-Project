// Streaming 2x2 max pool. Input groups arrive in (row, column, group) order.
module pool_stream #(
    parameter int DATA_WIDTH = 8,
    parameter int P = 16,
    parameter int IN_H = 28,
    parameter int IN_W = 28,
    parameter int STRIDE = 2,
    parameter int GROUPS = 1,
    parameter int OUT_ROWS = ((IN_H-2)/STRIDE+1)*((IN_W-2)/STRIDE+1)*GROUPS,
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
    localparam int OUT_W = (IN_W-2)/STRIDE+1;
    localparam int SLOTS = OUT_W*GROUPS;
    localparam int XW = (IN_W > 1) ? $clog2(IN_W) : 1;
    localparam int GW = (GROUPS > 1) ? $clog2(GROUPS) : 1;
    localparam int SLW = (SLOTS > 1) ? $clog2(SLOTS) : 1;
    localparam int PHW = (STRIDE > 1) ? $clog2(STRIDE) : 1;

    initial if (STRIDE < 1 || IN_W < 2 || IN_H < 2)
        $fatal(1, "pool_stream: input must contain a 2x2 window and stride must be positive");

    logic [XW-1:0] x;
    logic [GW-1:0] g;
    logic [SLW-1:0] slot;
    logic [PHW-1:0] row_phase;
    logic seen_row;
    logic first_col, second_col, output_row;
    logic signed [P-1:0][DATA_WIDTH-1:0] held [GROUPS];
    logic signed [P-1:0][DATA_WIDTH-1:0] half_row [SLOTS];
    logic signed [P-1:0][DATA_WIDTH-1:0] h_max, v_max;

    assign first_col = (x % STRIDE) == 0;
    assign second_col = (x != 0) && ((x % STRIDE) == (1 % STRIDE));
    assign output_row = (STRIDE == 1) ? seen_row : (row_phase == PHW'(1));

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
            g <= '0;
            slot <= '0;
            row_phase <= '0;
            seen_row <= 1'b0;
            out_we <= 1'b0;
            out_addr <= '0;
        end else begin
            out_we <= in_valid && second_col && output_row;
            if (out_we) out_addr <= out_addr + 1'b1;
            if (in_valid) begin
                if (second_col)
                    slot <= (slot == SLW'(SLOTS-1)) ? '0 : slot + 1'b1;
                if (g == GW'(GROUPS-1)) begin
                    g <= '0;
                    if (x == XW'(IN_W-1)) begin
                        x <= '0;
                        seen_row <= 1'b1;
                        row_phase <= (row_phase == PHW'(STRIDE-1)) ? '0 : row_phase + 1'b1;
                    end else x <= x + 1'b1;
                end else g <= g + 1'b1;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (in_valid) begin
            if (first_col) held[g] <= in_data;
            if (second_col) begin
                if (row_phase == 0) half_row[slot] <= h_max;
                if (output_row) out_data <= v_max;
            end
        end
    end

    assign busy = out_we;
endmodule
