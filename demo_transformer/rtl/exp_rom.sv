// exp lookup for softmax: addr = s_max - s_j, output = 127 * exp(-addr * STEP_SIZE)
`timescale 1ns / 1ps

module exp_rom #(
    parameter int ADDR_WIDTH = 8,
    parameter int ROM_DEPTH = 256,
    parameter real SCALE = 127.0,
    parameter real STEP_SIZE = 0.125,
    parameter INIT_FILE = ""
)(
    input logic clk,
    input logic [ADDR_WIDTH-1:0] addr,
    output logic [7:0] exp_out
);
    logic [7:0] rom [0:ROM_DEPTH-1];

    initial begin
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, rom);
        end else begin
            for (int i = 0; i < ROM_DEPTH; i++) begin
                real val;
                val = SCALE * $exp(-1.0 * real'(i) * STEP_SIZE);
                rom[i] = 8'($rtoi(val + 0.5));
            end
        end
    end

    always_ff @(posedge clk) begin
        exp_out <= rom[addr];
    end
endmodule
