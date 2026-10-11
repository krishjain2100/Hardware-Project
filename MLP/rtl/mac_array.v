// P parallel int8 x int8 MAC lanes with int32 accumulators.
// The activation x is broadcast to all lanes; lane p uses weight w[p*WIDTH_IN +: WIDTH_IN].
// first = 1 starts a new dot product (acc = x*w), otherwise acc += x*w.
module mac_array #(
    parameter P = 16,
    parameter WIDTH_IN = 8,
    parameter WIDTH_ACC = 32
) (
    input wire clk,
    input wire en,
    input wire first,
    input wire signed [WIDTH_IN-1:0] x,
    input wire [P*WIDTH_IN-1:0] w,
    output wire [P*WIDTH_ACC-1:0] acc_flat
);

    genvar p;
    generate
        for (p = 0; p < P; p = p + 1) begin : lane
            reg signed [WIDTH_ACC-1:0] acc;
            wire signed [WIDTH_IN-1:0] wp = w[p*WIDTH_IN +: WIDTH_IN];
            wire signed [2*WIDTH_IN-1:0] prod = x * wp;

            always @(posedge clk) begin
                if (en) begin
                    if (first) acc <= prod;          // sign-extended
                    else acc <= acc + prod;
                end
            end

            assign acc_flat[p*WIDTH_ACC +: WIDTH_ACC] = acc;
        end
    endgenerate

endmodule
