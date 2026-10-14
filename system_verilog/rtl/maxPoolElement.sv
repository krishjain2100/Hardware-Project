module maxPoolElement #(
    parameter int DATA_WIDTH = 8
)(
    input logic signed [DATA_WIDTH-1:0] in00,
    input logic signed [DATA_WIDTH-1:0] in01,
    input logic signed [DATA_WIDTH-1:0] in10,
    input logic signed [DATA_WIDTH-1:0] in11,
    output logic signed [DATA_WIDTH-1:0] out_data
);

    logic signed [DATA_WIDTH-1:0] max01;
    logic signed [DATA_WIDTH-1:0] max10;

    assign max01 = (in00 > in01) ? in00 : in01;
    assign max10 = (in10 > in11) ? in10 : in11;
    assign out_data = (max01 > max10) ? max01 : max10;

endmodule