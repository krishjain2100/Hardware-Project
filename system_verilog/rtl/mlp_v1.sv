// Compatibility name for the packed single-layer FC core.
module mlp_v1 #(
    parameter int IN_DIM=120, OUT_DIM=84, P=16,
    parameter bit RELU=1'b1,
    parameter logic signed [16:0] MULT=17'sd1,
    parameter logic [5:0] SHIFT=6'd0,
    parameter W_FILE="", B_FILE="",
    parameter int IN_GAW=(((IN_DIM+P-1)/P)>1)?$clog2((IN_DIM+P-1)/P):1,
    parameter int OUT_GAW=(((OUT_DIM+P-1)/P)>1)?$clog2((OUT_DIM+P-1)/P):1
)(
    input logic clk,reset,start,in_group_we,
    input logic [IN_GAW-1:0] in_group_addr,
    input logic [P-1:0] in_group_mask,
    input logic signed [P-1:0][7:0] in_group_data,
    output logic busy,done,out_group_we,
    output logic [OUT_GAW-1:0] out_group_addr,
    output logic [P-1:0] out_group_mask,
    output logic signed [P-1:0][31:0] out_group_raw,
    output logic signed [P-1:0][7:0] out_group_data
);
    mlp_core #(.IN_DIM(IN_DIM),.OUT_DIM(OUT_DIM),.P(P),.RELU(RELU),
        .MULT(MULT),.SHIFT(SHIFT),.W_FILE(W_FILE),.B_FILE(B_FILE)) u_core(.*);
endmodule
