// int8 layernorm over one row of D values
// mean, variance, rsqrt from rom, then norm = (x - mean) * rsqrt, scaled by gamma + beta
`timescale 1ns / 1ps

module layernorm #(
    parameter int D = 64,
    parameter int EPSILON = 1,
    parameter int ROM_DEPTH = 1024,
    // SHIFT = 8 cancels the q8.8 rsqrt, leaving gamma's q3.4 scale
    parameter logic signed [16:0] MULT = 17'sd1,
    parameter logic [5:0] SHIFT = 6'd8
)(
    input logic clk,
    input logic reset,
    input logic start,
    input logic signed [D-1:0][7:0] in_data, // stable from start until done
    input logic signed [D-1:0][7:0] in_gamma, // sampled on start
    input logic signed [D-1:0][31:0] in_beta,
    output logic out_valid,
    output logic signed [D-1:0][7:0] out_data,
    output logic busy,
    output logic done
);
    localparam int ROM_AW = (ROM_DEPTH > 1) ? $clog2(ROM_DEPTH) : 1;
    // exact widths for int8: x - mean fits 9 bits, rsqrt <= 256 fits 9 bits
    localparam int DIFF_W = 9;
    localparam int VSUM_W = 16 + ((D > 1) ? $clog2(D) : 1);
    localparam int RSQ_W = 9;
    localparam int NORM_W = DIFF_W + RSQ_W + 1;

    initial if (EPSILON < 1) $fatal(1, "layernorm: EPSILON must be >= 1");

    logic [ROM_AW-1:0] rsqrt_addr;
    logic [15:0] rsqrt_val;

    rsqrt_rom #(.ADDR_WIDTH(ROM_AW), .ROM_DEPTH(ROM_DEPTH), .EPSILON(EPSILON))
    u_rsqrt_rom (.clk(clk), .addr(rsqrt_addr), .rsqrt_out(rsqrt_val));

    logic pp_in_valid;
    logic signed [D-1:0][31:0] pp_in_data;
    logic pp_out_valid;
    logic signed [D-1:0][7:0] pp_out_q;

    post_proc #(.P(D), .NW(1), .MULT_IS_ONE(MULT == 17'sd1))
    u_post_proc (.clk(clk), .reset(reset), .in_group_valid(pp_in_valid), .in_group_base('0), .in_group_mask('1), .in_group_data(pp_in_data), .mult(MULT), .shift(SHIFT), .out_group_valid(pp_out_valid), .out_group_base(), .out_group_mask(), .out_group_raw(), .out_group_q(pp_out_q), .busy());

    typedef enum logic [2:0] {
        IDLE,
        CALC_MEAN,
        CALC_VAR,
        CALC_ADDR,
        RSQRT_WAIT,
        SCALE_NORM,
        DRAIN_PP
    } state_t;

    state_t state;

    logic signed [D-1:0][7:0] gamma_reg;
    logic signed [D-1:0][31:0] beta_reg;
    logic signed [31:0] mean_val;
    logic signed [D-1:0][DIFF_W-1:0] diff_reg;
    logic [1:0] rsqrt_shift;

    localparam int MSUM_W = 8 + ((D > 1) ? $clog2(D) : 1) + 1;

    logic signed [MSUM_W-1:0] tree_xsum;
    tree_sum #(.N(D), .IN_W(8), .OUT_W(MSUM_W), .SIGNED(1'b1)) u_xsum (.in(in_data), .sum(tree_xsum));

    logic signed [D-1:0][DIFF_W-1:0] lane_d;
    logic [D-1:0][2*DIFF_W-1:0] lane_sq;
    logic [VSUM_W-1:0] tree_vsum;
    always_comb begin
        for (int i = 0; i < D; i++) begin
            logic signed [2*DIFF_W-1:0] sq;
            lane_d[i] = DIFF_W'($signed(in_data[i]) - mean_val);
            sq = $signed(lane_d[i]) * $signed(lane_d[i]);
            lane_sq[i] = unsigned'(sq);
        end
    end
    tree_sum #(.N(D), .IN_W(2*DIFF_W), .OUT_W(VSUM_W), .SIGNED(1'b0)) u_vsum (.in(lane_sq), .sum(tree_vsum));

    logic [VSUM_W-1:0] vsum_reg;

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            out_valid <= 1'b0;
            done <= 1'b0;
            busy <= 1'b0;
            pp_in_valid <= 1'b0;
            pp_in_data <= '0;
            rsqrt_addr <= '0;
            rsqrt_shift <= '0;
            mean_val <= '0;
            diff_reg <= '0;
            out_data <= '0;
        end else begin
            out_valid <= 1'b0;
            done <= 1'b0;
            pp_in_valid <= 1'b0;
            case (state)
                IDLE: begin
                    if (start) begin
                        busy <= 1'b1;
                        gamma_reg <= in_gamma;
                        beta_reg <= in_beta;
                        state <= CALC_MEAN;
                    end else begin
                        busy <= 1'b0;
                    end
                end
                CALC_MEAN: begin
                    mean_val <= $signed(32'(tree_xsum)) / $signed(D);
                    state <= CALC_VAR;
                end
                CALC_VAR: begin
                    diff_reg <= lane_d;
                    vsum_reg <= tree_vsum;
                    state <= CALC_ADDR;
                end
                CALC_ADDR: begin
                    // large variance: 1 / sqrt(4^k * v) = (1 / 2^k) * (1 / sqrt(v))
                    logic signed [31:0] var_val;
                    var_val = signed'(32'(vsum_reg / D));
                    if (var_val < ROM_DEPTH) begin
                        rsqrt_addr <= (ROM_AW)'(var_val);
                        rsqrt_shift <= 2'd0;
                    end else if ((var_val >>> 2) < ROM_DEPTH) begin
                        rsqrt_addr <= (ROM_AW)'(var_val >>> 2);
                        rsqrt_shift <= 2'd1;
                    end else if ((var_val >>> 4) < ROM_DEPTH) begin
                        rsqrt_addr <= (ROM_AW)'(var_val >>> 4);
                        rsqrt_shift <= 2'd2;
                    end else begin
                        rsqrt_addr <= (ROM_AW)'(ROM_DEPTH - 1);
                        rsqrt_shift <= 2'd2;
                    end
                    state <= RSQRT_WAIT;
                end
                RSQRT_WAIT: begin
                    state <= SCALE_NORM;
                end
                SCALE_NORM: begin
                    pp_in_valid <= 1'b1;
                    for (int i = 0; i < D; i++) begin
                        // only [31:0] is kept, so wrapping at 32 bits is safe
                        logic signed [NORM_W-1:0] norm_step;
                        norm_step = ($signed(diff_reg[i]) * $signed({1'b0, rsqrt_val[RSQ_W-1:0]})) >>> rsqrt_shift;
                        pp_in_data[i] <= 32'(norm_step) * 32'($signed(gamma_reg[i])) + $signed(beta_reg[i]);
                    end
                    state <= DRAIN_PP;
                end
                DRAIN_PP: begin
                    if (pp_out_valid) begin
                        out_valid <= 1'b1;
                        out_data <= pp_out_q;
                        done <= 1'b1;
                        busy <= 1'b0;
                        state <= IDLE;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
