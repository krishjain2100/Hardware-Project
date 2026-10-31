// packed_row_ram with a second read-only port, used to fetch two adjacent rows
// in one cycle (port a reads/writes, port b only reads).
module packed_row_ram_2r #(
    parameter int ELEMENT_WIDTH = 8,
    parameter int P = 16,
    parameter int NUM_ROWS = 8,
    parameter int ADDR_WIDTH = (NUM_ROWS > 1) ? $clog2(NUM_ROWS) : 1,
    parameter INIT_FILE = ""
)(
    input logic clk,
    input logic we,
    input logic [ADDR_WIDTH-1:0] row_addr,
    input logic signed [P-1:0][ELEMENT_WIDTH-1:0] row_in,
    output logic signed [P-1:0][ELEMENT_WIDTH-1:0] row_out,
    input logic [ADDR_WIDTH-1:0] row_addr_b,
    output logic signed [P-1:0][ELEMENT_WIDTH-1:0] row_out_b
);
    localparam int ROW_WIDTH = ELEMENT_WIDTH * P;

    (* ram_style = "block" *)
    logic [ROW_WIDTH-1:0] memory [0:NUM_ROWS-1];

    initial begin
        for (int i = 0; i < NUM_ROWS; i++) memory[i] = '0;
        if (INIT_FILE != "") $readmemh(INIT_FILE, memory);
    end

    always_ff @(posedge clk) begin
        if (we) memory[row_addr] <= row_in;
        row_out <= memory[row_addr];
    end

    // a row past the end can only feed masked lanes, so its value never matters
    always_ff @(posedge clk) begin
        row_out_b <= memory[row_addr_b];
    end
endmodule
