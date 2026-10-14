`include "mlp_params.svh"

// Version-2 configuration. Override MATMUL_IMPL to plug in either engine.
module mlp_v2 #(
    parameter int MATMUL_IMPL = 2,
    parameter int P = 16,
    parameter bit ZERO_SKIP = 1'b1,
    parameter W_FILE = "../MLP/mem/weights_p16.hex",
    parameter B_FILE = "../MLP/mem/bias.hex"
) (
    input logic clk, reset, in_we,
    input logic [$clog2(`MLP_D0)-1:0] in_addr,
    input logic signed [7:0] in_data,
    input logic start,
    output logic busy, done,
    input logic [$clog2(`MLP_D3)-1:0] out_addr,
    output logic signed [31:0] out_data,
    output logic [$clog2(`MLP_D3)-1:0] pred_class
);
    mlp_core #(.MATMUL_IMPL(MATMUL_IMPL), .P(P), .ZERO_SKIP(ZERO_SKIP),
               .W_FILE(W_FILE), .B_FILE(B_FILE)) u_core (.*);
endmodule
