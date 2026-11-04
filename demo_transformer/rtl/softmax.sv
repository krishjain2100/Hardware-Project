// softmax over one score row: subtract the max, exp rom lookup, sum, then divide
// the divider runs over DIV_CYCLES cycles and is exact floor division
`timescale 1ns / 1ps

module softmax #(
    parameter int P = 16,
    parameter int SCORE_WIDTH = 8,
    parameter int EXP_ROM_DEPTH = 256,
    parameter real EXP_STEP_SIZE = 0.125,
    parameter int DIV_SCALE_BITS = 15,
    parameter int DIV_CYCLES = 8,
    // (quotient * 127) >>> 15 gives int8 [0, 127]
    parameter logic signed [16:0] MULT = 17'sd127,
    parameter logic [5:0] SHIFT = 6'd15,
    parameter EXP_INIT_FILE = ""
)(
    input logic clk,
    input logic reset,
    input logic start,
    input logic signed [P-1:0][SCORE_WIDTH-1:0] in_data, // stable for two cycles after start
    input logic [P-1:0] in_mask, // stable from start until done
    output logic out_valid,
    output logic [P-1:0] out_mask,
    output logic signed [P-1:0][7:0] out_data,
    output logic busy,
    output logic done
);
    localparam int EXP_AW = (EXP_ROM_DEPTH > 1) ? $clog2(EXP_ROM_DEPTH) : 1;
    // exact divider widths
    localparam int SUM_W = $clog2(P * 255 + 1);
    localparam int NUM_W = 8 + DIV_SCALE_BITS;
    localparam int QUO_W = DIV_SCALE_BITS + 1;
    // DIV_STEPS division steps per cycle, numerator padded to NUM_PW bits
    localparam int DIV_STEPS = (NUM_W + DIV_CYCLES - 1) / DIV_CYCLES;
    localparam int NUM_PW = DIV_STEPS * DIV_CYCLES;
    localparam int REM_W = SUM_W + 1;
    localparam int DCNT_W = (DIV_CYCLES > 1) ? $clog2(DIV_CYCLES) : 1;

    logic [P-1:0][EXP_AW-1:0] exp_rom_addr;
    logic [P-1:0][7:0] exp_rom_out;

    generate
        for (genvar lane = 0; lane < P; lane++) begin : gen_exp_rom
            exp_rom #(.ADDR_WIDTH(EXP_AW), .ROM_DEPTH(EXP_ROM_DEPTH), .SCALE(127.0), .STEP_SIZE(EXP_STEP_SIZE), .INIT_FILE(EXP_INIT_FILE))
            u_exp_lut (.clk(clk), .addr(exp_rom_addr[lane]), .exp_out(exp_rom_out[lane]));
        end
    endgenerate

    logic pp_in_valid;
    logic [P-1:0] pp_in_mask;
    logic signed [P-1:0][31:0] pp_in_data;
    logic pp_out_valid;
    logic [P-1:0] pp_out_mask;
    logic signed [P-1:0][7:0] pp_out_q;

    post_proc #(.P(P), .NW(1), .MULT_IS_ONE(MULT == 17'sd1))
    u_post_proc (.clk(clk), .reset(reset), .in_group_valid(pp_in_valid), .in_group_base('0), .in_group_mask(pp_in_mask), .in_group_data(pp_in_data), .mult(MULT), .shift(SHIFT), .out_group_valid(pp_out_valid), .out_group_base(), .out_group_mask(pp_out_mask), .out_group_raw(), .out_group_q(pp_out_q), .busy());

    typedef enum logic [2:0] {
        IDLE,
        STEP1_MAX,
        STEP1_MAX_SUB,
        STEP2_EXP_WAIT,
        STEP3_SUM,
        STEP3_DIVIDE,
        DRAIN_PP
    } state_t;

    state_t state;

    logic [SUM_W-1:0] exp_sum;

    // restoring divider, one per lane
    logic [P-1:0][NUM_PW-1:0] div_num;
    logic [P-1:0][REM_W-1:0] div_rem;
    logic [P-1:0][QUO_W-1:0] div_q;
    logic [DCNT_W-1:0] div_cnt;
    logic [P-1:0][NUM_PW-1:0] nx_num;
    logic [P-1:0][REM_W-1:0] nx_rem;
    logic [P-1:0][QUO_W-1:0] nx_q;

    // each step: bring down a bit, subtract if it fits
    always_comb begin
        for (int j = 0; j < P; j++) begin
            logic [NUM_PW-1:0] nm;
            logic [REM_W-1:0] r;
            logic [QUO_W-1:0] q;
            nm = div_num[j];
            r = div_rem[j];
            q = div_q[j];
            for (int t = 0; t < DIV_STEPS; t++) begin
                r = {r[REM_W-2:0], nm[NUM_PW-1]};
                nm = nm << 1;
                if (r >= REM_W'(exp_sum)) begin
                    r = r - REM_W'(exp_sum);
                    q = {q[QUO_W-2:0], 1'b1};
                end else begin
                    q = {q[QUO_W-2:0], 1'b0};
                end
            end
            nx_num[j] = nm;
            nx_rem[j] = r;
            nx_q[j] = q;
        end
    end
    logic signed [SCORE_WIDTH-1:0] max_reg;

    // max over active lanes
    logic signed [SCORE_WIDTH-1:0] max_val;
    logic max_ok;
    logic signed [SCORE_WIDTH-1:0] tree_max;
    tree_argmax #(.N(P), .W(SCORE_WIDTH)) u_max (.val(in_data), .ok(in_mask), .max_val(max_val), .max_idx(), .max_ok(max_ok));
    assign tree_max = max_ok ? max_val : '0;

    // sum of active exponents
    logic [P-1:0][7:0] exp_masked;
    logic [SUM_W-1:0] tree_sum_out;
    always_comb
        for (int j = 0; j < P; j++) exp_masked[j] = in_mask[j] ? exp_rom_out[j] : 8'd0;
    tree_sum #(.N(P), .IN_W(8), .OUT_W(SUM_W), .SIGNED(1'b0)) u_sum (.in(exp_masked), .sum(tree_sum_out));

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            out_valid <= 1'b0;
            done <= 1'b0;
            busy <= 1'b0;
            pp_in_valid <= 1'b0;
            pp_in_mask <= '0;
            pp_in_data <= '0;
            exp_rom_addr <= '0;
            exp_sum <= '0;
            div_cnt <= '0;
            out_mask <= '0;
            out_data <= '0;
        end else begin
            out_valid <= 1'b0;
            done <= 1'b0;
            pp_in_valid <= 1'b0;
            case (state)
                IDLE: begin
                    if (start) begin
                        busy <= 1'b1;
                        state <= STEP1_MAX;
                    end else begin
                        busy <= 1'b0;
                    end
                end
                STEP1_MAX: begin
                    max_reg <= tree_max;
                    state <= STEP1_MAX_SUB;
                end
                STEP1_MAX_SUB: begin
                    // masked lanes are ignored later, so their address doesn't matter
                    for (int j = 0; j < P; j++) begin
                        logic signed [SCORE_WIDTH:0] diff;
                        diff = $signed(max_reg) - $signed(in_data[j]);
                        if (diff < EXP_ROM_DEPTH)
                            exp_rom_addr[j] <= (EXP_AW)'(diff);
                        else
                            exp_rom_addr[j] <= (EXP_AW)'(EXP_ROM_DEPTH - 1);
                    end
                    state <= STEP2_EXP_WAIT;
                end
                STEP2_EXP_WAIT: begin
                    state <= STEP3_SUM;
                end
                STEP3_SUM: begin
                    // load the divider with e_j << DIV_SCALE_BITS
                    for (int j = 0; j < P; j++)
                        div_num[j] <= NUM_PW'(exp_masked[j]) << DIV_SCALE_BITS;
                    div_rem <= '0;
                    div_q <= '0;
                    div_cnt <= '0;
                    exp_sum <= tree_sum_out;
                    state <= STEP3_DIVIDE;
                end
                STEP3_DIVIDE: begin
                    div_num <= nx_num;
                    div_rem <= nx_rem;
                    div_q <= nx_q;
                    div_cnt <= div_cnt + 1'b1;
                    if (div_cnt == DCNT_W'(DIV_CYCLES - 1)) begin
                        pp_in_valid <= 1'b1;
                        pp_in_mask <= in_mask;
                        for (int j = 0; j < P; j++)
                            pp_in_data[j] <= (in_mask[j] && (exp_sum > 0)) ? 32'(nx_q[j]) : 32'sd0;
                        state <= DRAIN_PP;
                    end
                end
                DRAIN_PP: begin
                    if (pp_out_valid) begin
                        out_valid <= 1'b1;
                        out_mask <= pp_out_mask;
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
