// P-lane fixed-point requantization pipeline (int32 to saturated int8).
module post_proc #(
    parameter int P = 16,
    parameter int NW = 16
)(
    input logic clk,
    input logic reset,
    input logic in_group_valid,
    input logic [NW-1:0] in_group_base,
    input logic [P-1:0] in_group_mask,
    input logic signed [P-1:0][31:0] in_group_data,
    input logic signed [16:0] mult,
    input logic [5:0] shift,
    output logic out_group_valid,
    output logic [NW-1:0] out_group_base,
    output logic [P-1:0] out_group_mask,
    output logic signed [P-1:0][31:0] out_group_raw,
    output logic signed [P-1:0][7:0] out_group_q,
    output logic busy
);
    logic s1_valid;
    logic [NW-1:0] s1_base;
    logic [P-1:0] s1_mask;
    logic signed [P-1:0][31:0] s1_data;
    logic s2_valid;
    logic [NW-1:0] s2_base;
    logic [P-1:0] s2_mask;
    logic signed [P-1:0][31:0] s2_data;
    logic signed [P-1:0][47:0] s2_prod;
    logic signed [P-1:0][7:0] q_sat;

    always_ff @(posedge clk) begin
        if (reset) begin
            s1_valid <= 1'b0;
            s2_valid <= 1'b0;
            out_group_valid <= 1'b0;
        end else begin
            s1_valid <= in_group_valid;
            s2_valid <= s1_valid;
            out_group_valid <= s2_valid;
        end
        s1_base <= in_group_base;
        s1_mask <= in_group_mask;
        s2_base <= s1_base;
        s2_mask <= s1_mask;
        out_group_base <= s2_base;
        out_group_mask <= s2_mask;
        for (int lane = 0; lane < P; lane++) begin
            s1_data[lane] <= in_group_data[lane];
            s2_prod[lane] <= $signed(s1_data[lane]) * $signed(mult);
            s2_data[lane] <= s1_data[lane];
            out_group_raw[lane] <= s2_data[lane];
            // registered with raw, so q matches the group flagged valid
            // even when the input changes on the next cycle
            out_group_q[lane] <= q_sat[lane];
        end
    end

    always @* begin
        for (int lane = 0; lane < P; lane++) begin
            logic signed [47:0] rounded;
            logic signed [47:0] scaled;
            rounded = (shift == 0) ? $signed(s2_prod[lane])
                                   : $signed(s2_prod[lane]) + (48'sd1 <<< (shift - 1'b1));
            scaled = (shift == 0) ? rounded : (rounded >>> shift);
            if ($signed(scaled) < -128) q_sat[lane] = -8'sd128;
            else if ($signed(scaled) > 127) q_sat[lane] = 8'sd127;
            else q_sat[lane] = scaled[7:0];
        end
    end

    assign busy = s1_valid | s2_valid | out_group_valid;
endmodule
