// P output lanes, each reducing K_PAR products per cycle.
// products are summed and registered first, then added to the int32 accumulator,
// so results appear one cycle later than in mac_array.
module mac_tree_array #(
    parameter int P = 16,
    parameter int K_PAR = 5,
    parameter int WIDTH_IN = 8,
    parameter int WIDTH_ACC = 32
) (
    input logic clk,
    input logic en,
    input logic first,
    input logic [K_PAR-1:0][WIDTH_IN-1:0] x,
    input logic [K_PAR*P-1:0][WIDTH_IN-1:0] w,   // term i, lane p is w[i*P + p]
    output logic [P*WIDTH_ACC-1:0] acc_flat
);
    // one int8 x int8 product fits in 2*WIDTH_IN bits; the sum of K_PAR of them
    // needs $clog2(K_PAR) more bits
    localparam int SUM_W = 2*WIDTH_IN + $clog2(K_PAR) + 1;

    logic en_q, first_q;
    always_ff @(posedge clk) begin
        en_q <= en;
        first_q <= first;
    end

    for (genvar p = 0; p < P; p++) begin : g_lane
        logic signed [SUM_W-1:0] sum, sum_q;
        logic signed [WIDTH_ACC-1:0] acc;

        always_comb begin
            sum = '0;
            for (int i = 0; i < K_PAR; i++)
                sum = sum + $signed(x[i]) * $signed(w[i*P + p]);
        end

        always_ff @(posedge clk) begin
            sum_q <= sum;
            if (en_q) acc <= first_q ? WIDTH_ACC'(sum_q) : acc + sum_q;
        end

        assign acc_flat[p*WIDTH_ACC +: WIDTH_ACC] = acc;
    end
endmodule
