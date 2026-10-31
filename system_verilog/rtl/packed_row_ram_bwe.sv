// packed_row_ram with one write enable per element, so a write can update a
// single lane of a row. Maps to block RAM byte-write enables.
module packed_row_ram_bwe #(
    parameter int ELEMENT_WIDTH = 8,
    parameter int P = 16,
    parameter int NUM_ROWS = 8,
    parameter int ADDR_WIDTH = (NUM_ROWS > 1) ? $clog2(NUM_ROWS) : 1
)(
    input logic clk,
    input logic [P-1:0] we,
    input logic [ADDR_WIDTH-1:0] row_addr,
    input logic [P-1:0][ELEMENT_WIDTH-1:0] row_in,
    output logic [P-1:0][ELEMENT_WIDTH-1:0] row_out
);
    (* ram_style = "block" *)
    logic [P*ELEMENT_WIDTH-1:0] memory [0:NUM_ROWS-1];

    initial begin
        for (int i = 0; i < NUM_ROWS; i++) memory[i] = '0;
    end

    always_ff @(posedge clk) begin
        for (int l = 0; l < P; l++)
            if (we[l]) memory[row_addr][l*ELEMENT_WIDTH +: ELEMENT_WIDTH] <= row_in[l];
        row_out <= memory[row_addr];
    end
endmodule
