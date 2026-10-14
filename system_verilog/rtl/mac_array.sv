module mac_array #(
    parameter int P = 16,
    parameter int WIDTH_IN = 8,
    parameter int WIDTH_ACC = 32
) (
    input logic clk,
    input logic en,
    input logic first,
    input logic signed [WIDTH_IN-1:0] x,
    input logic [P-1:0][WIDTH_IN-1:0] w,
    output logic [P*WIDTH_ACC-1:0] acc_flat
);
    for (genvar p = 0; p < P; p++) begin : g_lane
        logic signed [WIDTH_ACC-1:0] acc;
        logic signed [2*WIDTH_IN-1:0] product;

        assign product = x * $signed(w[p]);

        always_ff @(posedge clk) begin
            if (en) acc <= first ? product : acc + product;
        end

        assign acc_flat[p*WIDTH_ACC +: WIDTH_ACC] = acc;
    end
endmodule
