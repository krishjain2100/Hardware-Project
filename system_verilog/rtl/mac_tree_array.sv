// Each lane adds K_PAR products before updating its accumulator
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
    input logic [K_PAR*P-1:0][WIDTH_IN-1:0] w,
    output logic [P*WIDTH_ACC-1:0] acc_flat
);
    // Extra bits leave room for the sum of K_PAR signed products
    localparam int PARTIAL_SUM_W = 2 * WIDTH_IN + $clog2(K_PAR) + 1;

    logic en_delayed, first_delayed;
    always_ff @(posedge clk) begin
        en_delayed <= en;
        first_delayed <= first;
    end

    for (genvar p = 0; p < P; p++) begin : g_lane
        logic signed [PARTIAL_SUM_W-1:0] partial_sum, partial_sum_q;
        logic signed [WIDTH_ACC-1:0] acc;

        always_comb begin
            partial_sum = '0;
            for (int i = 0; i < K_PAR; i++)
                partial_sum = partial_sum + $signed(x[i]) * $signed(w[i*P + p]);
        end

        // Register the partial sum before adding it to the accumulator
        always_ff @(posedge clk) begin
            partial_sum_q <= partial_sum;
            if (en_delayed)
                acc <= first_delayed ? WIDTH_ACC'(partial_sum_q) : acc + partial_sum_q;
        end

        assign acc_flat[p*WIDTH_ACC +: WIDTH_ACC] = acc;
    end
endmodule
