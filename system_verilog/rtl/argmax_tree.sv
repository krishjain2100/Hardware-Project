// Balanced masked signed maximum. Lower lane wins ties, including negatives.
// Combinational; the caller registers the result with its valid group.
module argmax_tree #(
    parameter int LANES=10, WIDTH=32,
    parameter int INDEX_WIDTH=(LANES>1)?$clog2(LANES):1
)(
    input logic signed [LANES-1:0][WIDTH-1:0] values,
    input logic [LANES-1:0] mask,
    output wire valid,
    output wire signed [WIDTH-1:0] value,
    output wire [INDEX_WIDTH-1:0] index
);
    localparam int LEAVES=1<<$clog2(LANES);
    wire [2*LEAVES-1:1] node_valid;
    wire signed [WIDTH-1:0] node_value[2*LEAVES];
    wire [INDEX_WIDTH-1:0] node_index[2*LEAVES];
    for(genvar lane=0;lane<LEAVES;lane++) begin : g_leaf
        if(lane<LANES) begin : g_real
            assign node_valid[LEAVES+lane]=mask[lane];
            assign node_value[LEAVES+lane]=values[lane];
            assign node_index[LEAVES+lane]=INDEX_WIDTH'(lane);
        end else begin : g_pad
            assign node_valid[LEAVES+lane]=1'b0;
            assign node_value[LEAVES+lane]='0;
            assign node_index[LEAVES+lane]='0;
        end
    end
    for(genvar n=1;n<LEAVES;n++) begin : g_node
        wire left_wins=node_valid[2*n] && (!node_valid[2*n+1] ||
                           $signed(node_value[2*n]) >= $signed(node_value[2*n+1]));
        assign node_valid[n]=node_valid[2*n] || node_valid[2*n+1];
        assign node_value[n]=left_wins ? node_value[2*n] : node_value[2*n+1];
        assign node_index[n]=left_wins ? node_index[2*n] : node_index[2*n+1];
    end
    assign valid=node_valid[1];
    assign value=node_value[1];
    assign index=node_index[1];
endmodule
