module post_proc #(
    parameter int NW = 16
) (
    input logic clk,
    input logic reset,
    input logic in_valid,
    input logic [NW-1:0] in_n,
    input logic signed [31:0] in_acc,
    input logic signed [31:0] in_bias,
    input logic signed [16:0] mult,
    input logic [5:0] shift,
    input logic relu,
    output logic out_valid,
    output logic [NW-1:0] out_n,
    output logic signed [31:0] out_raw,
    output logic signed [7:0] out_q,
    output logic busy
);
    logic a_valid;
    logic [NW-1:0] a_n;
    logic signed [31:0] a_sum;
    logic signed [47:0] b_prod;
    logic signed [47:0] rnd, rounded, shifted;

    always_ff @(posedge clk) begin
        if (reset) begin
            a_valid <= 1'b0;
            out_valid <= 1'b0;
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

    always_comb begin
        rnd = 48'sd1 <<< (shift - 6'd1);
        rounded = b_prod + rnd;
        shifted = rounded >>> shift;
        if (relu)
            out_q = (shifted < 0) ? 8'sd0 : (shifted > 127) ? 8'sd127 : shifted[7:0];
        else
            out_q = (shifted < -128) ? 8'sh80 : (shifted > 127) ? 8'sd127 : shifted[7:0];
        busy = a_valid | out_valid;
    end
endmodule
