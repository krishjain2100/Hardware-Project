// One synchronous read port and one independent write port. A consumer must
// only request committed addresses; simultaneous read/write of one address is
// deliberately not assigned a portable read-during-write meaning.
module packed_row_ram_rw #(
    parameter int ELEMENT_WIDTH=8,
    parameter int P=16,
    parameter int NUM_ROWS=8,
    parameter int ADDR_WIDTH=(NUM_ROWS>1)?$clog2(NUM_ROWS):1
) (
    input logic clk,
    input logic we,
    input logic [ADDR_WIDTH-1:0] write_addr,
    input logic signed [P-1:0][ELEMENT_WIDTH-1:0] row_in,
    input logic [ADDR_WIDTH-1:0] read_addr,
    output logic signed [P-1:0][ELEMENT_WIDTH-1:0] row_out
);
    bram_rw #(.DATA_WIDTH(P*ELEMENT_WIDTH),.MEM_DEPTH(NUM_ROWS),
              .ADDR_WIDTH(ADDR_WIDTH)) myBram (
        .clk(clk),.we(we),.write_addr(write_addr),.data_in(row_in),
        .read_addr(read_addr),.data_out(row_out));
endmodule

module bram_rw #(
    parameter int DATA_WIDTH=8,
    parameter int MEM_DEPTH=8,
    parameter int ADDR_WIDTH=(MEM_DEPTH>1)?$clog2(MEM_DEPTH):1
) (
    input logic clk, we,
    input logic [ADDR_WIDTH-1:0] write_addr, read_addr,
    input logic signed [DATA_WIDTH-1:0] data_in,
    output logic signed [DATA_WIDTH-1:0] data_out
);
    (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] memory [0:MEM_DEPTH-1];
    always_ff @(posedge clk) begin
        if (we) memory[write_addr] <= data_in;
        data_out <= memory[read_addr];
    end
endmodule
