// ============================================================================
// softmax.sv
//
// Synthesizable Softmax module for INT8 Transformer Encoder.
//
// Operates on row-wise attention score vectors:
//   Step 1 (Numerical Stability):
//     Finds row maximum s_max (registered max tree) and subtracts:
//     delta_s = s_j - s_max <= 0.
//   Step 2 (Exponentials):
//     Maps negative integer indices to pre-scaled integers using an exponential
//     ROM lookup table (exp_rom) where 1.0 is represented as 127.
//   Step 3 (Summation & Division):
//     Sums the exponents with an adder tree, performs fixed-point scaled
//     division, and passes the resulting probability values into
//     post_proc.sv for INT8 requantization and saturation.
//
// Widths:
//   - Inputs: SCORE_WIDTH-bit signed scores; outputs: signed INT8.
//   - The exponent sum and the divider are sized to their exact ranges
//     (SUM_W, NUM_W, QUO_W below), not to 32 bits.
//   - Routes through post_proc.sv for round-half-up, right-shift, and saturation.
//   - Pure, synthesizable SystemVerilog without external IP dependencies.
// ============================================================================
`timescale 1ns / 1ps

module softmax #(
    parameter int P               = 16,     // Parallel lanes (vector length)
    parameter int SCORE_WIDTH     = 8,      // Input score bitwidth (default signed INT8)
    parameter int EXP_ROM_DEPTH   = 256,    // Depth of exponential lookup table
    parameter real EXP_STEP_SIZE  = 0.125,  // Score LSB represented by one ROM address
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
    // Exact divider widths: the sum of P 8-bit exponents, the exponent shifted
    // by DIV_SCALE_BITS, and a quotient <= 2^DIV_SCALE_BITS (sum >= each term)
    localparam int SUM_W = $clog2(P * 255 + 1);
    localparam int NUM_W = 8 + DIV_SCALE_BITS;
    localparam int QUO_W = DIV_SCALE_BITS + 1;

    // ─── Parallel Exponential ROM Lookup Tables ─────────────────────────────
    logic [P-1:0][EXP_AW-1:0] exp_rom_addr;
    logic [P-1:0][7:0]        exp_rom_out;

    generate
        for (genvar lane = 0; lane < P; lane++) begin : gen_exp_rom
            exp_rom #(
                .ADDR_WIDTH(EXP_AW),
                .ROM_DEPTH(EXP_ROM_DEPTH),
                .SCALE(127.0),
                .STEP_SIZE(EXP_STEP_SIZE),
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
        .NW(16),
        .MULT_IS_ONE(MULT == 17'sd1)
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
        STEP1_MAX,
        STEP1_MAX_SUB,
        STEP2_EXP_WAIT,
        STEP3_SUM,
        STEP3_DIVIDE,
        DRAIN_PP
    } state_t;

    state_t state;

    logic signed [P-1:0][SCORE_WIDTH-1:0] s_reg;
    logic [P-1:0]                         mask_reg;
    logic [P-1:0][7:0]                    exp_vals;
    logic [SUM_W-1:0]                     exp_sum;
    logic signed [SCORE_WIDTH-1:0]        max_reg;

    // Reductions are pairwise trees (log2(P) levels) rather than P-long chains.
    // Max: masked lanes never win; the value is the same as a serial scan.
    logic signed [SCORE_WIDTH-1:0] tree_max;
    always_comb begin
        logic signed [SCORE_WIDTH-1:0] v [P];
        logic                          ok [P];
        for (int j = 0; j < P; j++) begin
            v[j]  = s_reg[j];
            ok[j] = mask_reg[j];
        end
        for (int st = 1; st < P; st = st * 2)
            for (int i = 0; i + st < P; i = i + 2 * st)
                if (ok[i + st] && (!ok[i] || (v[i + st] > v[i]))) begin
                    v[i]  = v[i + st];
                    ok[i] = 1'b1;
                end
        tree_max = ok[0] ? v[0] : '0;
    end

    logic [SUM_W-1:0] tree_sum;
    always_comb begin
        logic [SUM_W-1:0] t [P];
        for (int j = 0; j < P; j++) t[j] = mask_reg[j] ? SUM_W'(exp_rom_out[j]) : '0;
        for (int st = 1; st < P; st = st * 2)
            for (int i = 0; i + st < P; i = i + 2 * st)
                t[i] = t[i] + t[i + st];
        tree_sum = t[0];
    end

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
            exp_vals      <= '0;
            exp_sum       <= '0;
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
                        state    <= STEP1_MAX;
                    end else begin
                        busy     <= 1'b0;
                    end
                end

                STEP1_MAX: begin
                    // Step 1a: maximum across active lanes for numerical stability
                    max_reg <= tree_max;
                    state   <= STEP1_MAX_SUB;
                end

                STEP1_MAX_SUB: begin
                    // Address into exp_rom: non-negative magnitude u = s_max - s_j >= 0
                    for (int j = 0; j < P; j++) begin
                        if (mask_reg[j]) begin
                            logic signed [SCORE_WIDTH:0] diff;
                            diff = $signed(max_reg) - $signed(s_reg[j]);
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
                    // Step 3 (Summation): register the exponents and their tree sum
                    for (int j = 0; j < P; j++)
                        exp_vals[j] <= mask_reg[j] ? exp_rom_out[j] : 8'd0;
                    exp_sum <= tree_sum;
                    state   <= STEP3_DIVIDE;
                end

                STEP3_DIVIDE: begin
                    // Step 3 (Division): Fixed-point scaled division: (E_j << DIV_SCALE_BITS) / sum
                    // Pass quotients to post_proc for INT8 requantization and saturation
                    pp_in_valid <= 1'b1;
                    pp_in_base  <= 16'd0;
                    pp_in_mask  <= mask_reg;
                    for (int j = 0; j < P; j++) begin
                        if (mask_reg[j] && (exp_sum > 0)) begin
                            logic [NUM_W-1:0] scaled_num;
                            scaled_num = NUM_W'(exp_vals[j]) << DIV_SCALE_BITS;
                            pp_in_data[j] <= 32'(QUO_W'(scaled_num / exp_sum));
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
