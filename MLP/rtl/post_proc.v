// Output post-processing, one neuron per cycle (2-stage pipeline):
//   stage A : sum  = acc + bias                       (int32)
//   stage B : prod = sum * M                          (48-bit)
//   output  : q    = clamp((prod + 2^(S-1)) >>> S)    (int8; [0,127] if relu else [-128,127])
//             raw  = sum                              (int32, used for the last layer's logits)
module post_proc #(
    parameter NW = 16                       // neuron index width
) (
    input wire clk,
    input wire reset,
    input wire in_valid,
    input wire [NW-1:0] in_n,
    input wire signed [31:0] in_acc,
    input wire signed [31:0] in_bias,
    input wire signed [16:0] mult,          // M (positive)
    input wire [5:0] shift,                 // S (>= 1)
    input wire relu,
    output reg out_valid,
    output reg [NW-1:0] out_n,
    output reg signed [31:0] out_raw,
    output wire signed [7:0] out_q,
    output wire busy
);

    reg a_valid;
    reg [NW-1:0] a_n;
    reg signed [31:0] a_sum;
    reg signed [47:0] b_prod;

    always @(posedge clk) begin
        if (reset) begin
            a_valid <= 0;
            out_valid <= 0;
        end else begin
            a_valid <= in_valid;
            out_valid <= a_valid;
        end
        a_n <= in_n;
        a_sum <= in_acc + in_bias;
        out_n <= a_n;
        out_raw <= a_sum;
        b_prod <= a_sum * mult;
    end

    wire signed [47:0] rnd = 48'sd1 <<< (shift - 6'd1);
    wire signed [47:0] rounded = b_prod + rnd;
    wire signed [47:0] shifted = rounded >>> shift;

    assign out_q = relu ? ((shifted < 0)    ? 8'd0   : (shifted > 127) ? 8'd127 : shifted[7:0])
                        : ((shifted < -128) ? 8'h80  : (shifted > 127) ? 8'd127 : shifted[7:0]);

    assign busy = a_valid | out_valid;

endmodule
