// ============================================================================
// softmax.sv
//
// Synthesizable Softmax module for INT8 Transformer Encoder.
//
// Operates on row-wise attention score vectors:
//   Step 1 (Numerical Stability):
//     Finds row maximum s_max and subtracts: delta_s = s_j - s_max <= 0.
//   Step 2 (Exponentials):
//     Maps negative integer indices to pre-scaled integers using an exponential
//     ROM lookup table (exp_rom) where 1.0 is represented as 127.
//   Step 3 (Summation & Division):
//     Accumulates exponent outputs into an INT32 sum, performs fixed-point
//     scaled division, and passes the resulting probability values into
//     post_proc.sv for INT8 requantization and saturation.
//
// Follows all strict specifications:
//   - Inputs/Outputs: signed INT8 (logic signed [7:0], range [-128, 127])
//   - Intermediates, means, variances, sums: INT32 (logic signed [31:0])
//   - Routes through post_proc.sv for round-half-up, right-shift, and saturation.
//   - Pure, synthesizable SystemVerilog without external IP dependencies.
// ============================================================================
`timescale 1ns / 1ps

module softmax #(
    parameter int P               = 16,     // Parallel lanes (vector length)
    parameter int SCORE_WIDTH     = 8,      // Input score bitwidth (default signed INT8)
    parameter int EXP_ROM_DEPTH   = 256,    // Depth of exponential lookup table
    parameter int DIV_SCALE_BITS  = 15,     // Fixed-point division scale (1.0 = 2^15 = 32768)
    // post_proc requantization parameters:
    // MULT=127 and SHIFT=15 scale (quotient * 127) >>> 15 to INT8 [0, 127]
    parameter logic signed [16:0] MULT  = 17'sd127,
    parameter logic        [5:0]  SHIFT = 6'd15,
    parameter EXP_INIT_FILE       = ""
)(
    input  logic                                clk,
    input  logic                                reset,
    input  logic                                start,

    // Row-wise attention scores input
    input  logic signed [P-1:0][SCORE_WIDTH-1:0] in_data,
    input  logic [P-1:0]                        in_mask,

    // Normalized INT8 probability outputs
    output logic                                out_valid,
    output logic [P-1:0]                        out_mask,
    output logic signed [P-1:0][7:0]            out_data,
    output logic signed [P-1:0][31:0]           out_raw,

    output logic                                busy,
    output logic                                done
);

    localparam int EXP_AW = (EXP_ROM_DEPTH > 1) ? $clog2(EXP_ROM_DEPTH) : 1;

    // ─── Parallel Exponential ROM Lookup Tables ─────────────────────────────
    logic [P-1:0][EXP_AW-1:0] exp_rom_addr;
    logic [P-1:0][7:0]        exp_rom_out;

    generate
        for (genvar lane = 0; lane < P; lane++) begin : gen_exp_rom
            exp_rom #(
                .ADDR_WIDTH(EXP_AW),
                .ROM_DEPTH(EXP_ROM_DEPTH),
                .SCALE(127.0),
                .INIT_FILE(EXP_INIT_FILE)
            ) u_exp_lut (
                .clk(clk),
                .addr(exp_rom_addr[lane]),
                .exp_out(exp_rom_out[lane])
            );
        end
    endgenerate

    // ─── post_proc Requantization Pipeline ───────────────────────────────────
    logic                      pp_in_valid;
    logic [15:0]               pp_in_base;
    logic [P-1:0]              pp_in_mask;
    logic signed [P-1:0][31:0] pp_in_data;
    logic                      pp_out_valid;
    logic [15:0]               pp_out_base;
    logic [P-1:0]              pp_out_mask;
    logic signed [P-1:0][31:0] pp_out_raw;
    logic signed [P-1:0][7:0]  pp_out_q;
    logic                      pp_busy;

    post_proc #(
        .P(P),
        .NW(16)
    ) u_post_proc (
        .clk(clk),
        .reset(reset),
        .in_group_valid(pp_in_valid),
        .in_group_base(pp_in_base),
        .in_group_mask(pp_in_mask),
        .in_group_data(pp_in_data),
        .mult(MULT),
        .shift(SHIFT),
        .out_group_valid(pp_out_valid),
        .out_group_base(pp_out_base),
        .out_group_mask(pp_out_mask),
        .out_group_raw(pp_out_raw),
        .out_group_q(pp_out_q),
        .busy(pp_busy)
    );

    // ─── FSM & Datapath ──────────────────────────────────────────────────────
    typedef enum logic [2:0] {
        IDLE,
        STEP1_MAX_SUB,
        STEP2_EXP_WAIT,
        STEP3_SUM,
        STEP3_DIVIDE,
        DRAIN_PP
    } state_t;

    state_t state;

    logic signed [P-1:0][SCORE_WIDTH-1:0] s_reg;
    logic [P-1:0]                         mask_reg;
    logic signed [SCORE_WIDTH-1:0]        s_max;
    logic [P-1:0][7:0]                    exp_vals;
    logic signed [31:0]                   exp_sum;
    logic signed [P-1:0][31:0]            div_quotients;

    always_ff @(posedge clk) begin
        if (reset) begin
            state         <= IDLE;
            out_valid     <= 1'b0;
            done          <= 1'b0;
            busy          <= 1'b0;
            pp_in_valid   <= 1'b0;
            pp_in_base    <= '0;
            pp_in_mask    <= '0;
            pp_in_data    <= '0;
            exp_rom_addr  <= '0;
            s_reg         <= '0;
            mask_reg      <= '0;
            s_max         <= '0;
            exp_vals      <= '0;
            exp_sum       <= '0;
            div_quotients <= '0;
            out_mask      <= '0;
            out_data      <= '0;
            out_raw       <= '0;
        end else begin
            out_valid   <= 1'b0;
            done        <= 1'b0;
            pp_in_valid <= 1'b0;

            case (state)
                IDLE: begin
                    if (start) begin
                        busy     <= 1'b1;
                        s_reg    <= in_data;
                        mask_reg <= in_mask;
                        state    <= STEP1_MAX_SUB;
                    end else begin
                        busy     <= 1'b0;
                    end
                end

                STEP1_MAX_SUB: begin
                    // Step 1: Find maximum across active lanes for numerical stability
                    logic signed [SCORE_WIDTH-1:0] max_val;
                    logic first_active;
                    first_active = 1'b1;
                    max_val = '0;
                    for (int j = 0; j < P; j++) begin
                        if (mask_reg[j]) begin
                            if (first_active || ($signed(s_reg[j]) > $signed(max_val))) begin
                                max_val = s_reg[j];
                                first_active = 1'b0;
                            end
                        end
                    end
                    s_max <= max_val;

                    // Address into exp_rom: non-negative magnitude u = s_max - s_j >= 0
                    for (int j = 0; j < P; j++) begin
                        if (mask_reg[j]) begin
                            logic signed [31:0] diff;
                            diff = $signed(max_val) - $signed(s_reg[j]);
                            if (diff < EXP_ROM_DEPTH)
                                exp_rom_addr[j] <= (EXP_AW)'(diff);
                            else
                                exp_rom_addr[j] <= (EXP_AW)'(EXP_ROM_DEPTH - 1);
                        end else begin
                            exp_rom_addr[j] <= (EXP_AW)'(EXP_ROM_DEPTH - 1);
                        end
                    end

                    state <= STEP2_EXP_WAIT;
                end

                STEP2_EXP_WAIT: begin
                    // Wait for synchronous ROM lookup to produce exponent values
                    state <= STEP3_SUM;
                end

                STEP3_SUM: begin
                    // Step 3 (Summation): Accumulate exponent outputs into INT32 sum
                    integer acc;
                    acc = 0;
                    for (int j = 0; j < P; j++) begin
                        if (mask_reg[j]) begin
                            exp_vals[j] <= exp_rom_out[j];
                            acc = acc + 32'(exp_rom_out[j]);
                        end else begin
                            exp_vals[j] <= 8'd0;
                        end
                    end
                    exp_sum <= signed'(32'(acc));
                    state   <= STEP3_DIVIDE;
                end

                STEP3_DIVIDE: begin
                    // Step 3 (Division): Fixed-point scaled division: (E_j << DIV_SCALE_BITS) / sum
                    for (int j = 0; j < P; j++) begin
                        if (mask_reg[j] && (exp_sum > 0)) begin
                            logic [47:0] scaled_num;
                            scaled_num = (48'(exp_vals[j])) << DIV_SCALE_BITS;
                            div_quotients[j] <= signed'(32'(scaled_num / exp_sum));
                        end else begin
                            div_quotients[j] <= 32'sd0;
                        end
                    end

                    // Pass quotients to post_proc for INT8 requantization and saturation
                    pp_in_valid <= 1'b1;
                    pp_in_base  <= 16'd0;
                    pp_in_mask  <= mask_reg;
                    for (int j = 0; j < P; j++) begin
                        if (mask_reg[j] && (exp_sum > 0)) begin
                            logic [47:0] scaled_num;
                            scaled_num = (48'(exp_vals[j])) << DIV_SCALE_BITS;
                            pp_in_data[j] <= signed'(32'(scaled_num / exp_sum));
                        end else begin
                            pp_in_data[j] <= 32'sd0;
                        end
                    end

                    state <= DRAIN_PP;
                end

                DRAIN_PP: begin
                    if (pp_out_valid) begin
                        out_valid <= 1'b1;
                        out_mask  <= pp_out_mask;
                        out_data  <= pp_out_q;
                        out_raw   <= pp_out_raw;
                        done      <= 1'b1;
                        busy      <= 1'b0;
                        state     <= IDLE;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
