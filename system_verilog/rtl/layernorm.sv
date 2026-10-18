// ============================================================================
// layernorm.sv
//
// Synthesizable LayerNorm module for INT8 Transformer Encoder.
//
// Computes row-wise mean and variance across the hidden dimension D:
//   1. mu       = sum(x) / D
//   2. var      = sum((x - mu)^2) / D
//   3. rsqrt    = 1 / sqrt(var + epsilon) via Q8.8 ROM lookup
//   4. norm     = (x - mu) * rsqrt
//   5. scaled   = (norm * gamma) + beta
//   6. post_proc: round-half-up, arithmetic right-shift (default >> 8),
//                 saturation to signed INT8 [-128, 127].
//
// Follows all strict specifications:
//   - Inputs/Outputs: signed INT8 (logic signed [7:0], range [-128, 127])
//   - Intermediates, means, variances, sums: INT32 (logic signed [31:0])
//   - Routes through post_proc.sv for requantization and saturation.
//   - Pure, synthesizable SystemVerilog without external IP dependencies.
// ============================================================================
`timescale 1ns / 1ps

module layernorm #(
    parameter int D          = 16,     // Hidden dimension d
    parameter int P          = 16,     // Parallel lanes (must equal D or <= D)
    parameter int EPSILON    = 1,      // Epsilon added to variance
    parameter int ROM_DEPTH  = 1024,   // Reciprocal square root ROM depth
    // Requantization parameters for post_proc:
    // SHIFT=8 cancels the Q8.8 (2^8 = 256) scale factor of rsqrt.
    parameter logic signed [16:0] MULT  = 17'sd1,
    parameter logic        [5:0]  SHIFT = 6'd8,
    // Optional weight files for gamma and beta
    parameter GAMMA_FILE     = "",
    parameter BETA_FILE      = ""
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      start,

    // Token input vector: D signed INT8 elements
    input  logic signed [P-1:0][7:0]  in_data,
    input  logic [P-1:0]              in_mask,

    // Optional dynamic gamma (gain) and beta (bias) overrides
    // If not driven / unused, internal defaults (gamma=1, beta=0) apply.
    input  logic                      weights_override,
    input  logic signed [P-1:0][7:0]  gamma_in,
    input  logic signed [P-1:0][31:0] beta_in,

    // Normalized INT8 output vector
    output logic                      out_valid,
    output logic [P-1:0]              out_mask,
    output logic signed [P-1:0][7:0]  out_data,
    output logic signed [P-1:0][31:0] out_raw,

    output logic                      busy,
    output logic                      done
);

    localparam int ROM_AW = (ROM_DEPTH > 1) ? $clog2(ROM_DEPTH) : 1;

    // ─── Learnable parameters ROM / Registers ────────────────────────────────
    logic signed [7:0]  gamma_mem [0:P-1];
    logic signed [31:0] beta_mem  [0:P-1];
    logic signed [P-1:0][7:0]  gamma_rom;
    logic signed [P-1:0][31:0] beta_rom;

    initial begin
        for (int i = 0; i < P; i++) begin
            gamma_mem[i] = 8'sd1;   // Default identity scaling
            beta_mem[i]  = 32'sd0;  // Default zero bias
        end
        if (GAMMA_FILE != "") $readmemh(GAMMA_FILE, gamma_mem);
        if (BETA_FILE != "")  $readmemh(BETA_FILE,  beta_mem);
        for (int i = 0; i < P; i++) begin
            gamma_rom[i] = gamma_mem[i];
            beta_rom[i]  = beta_mem[i];
        end
    end

    // Selected weights
    logic signed [P-1:0][7:0]  gamma_active;
    logic signed [P-1:0][31:0] beta_active;
    assign gamma_active = weights_override ? gamma_in : gamma_rom;
    assign beta_active  = weights_override ? beta_in  : beta_rom;

    // ─── Reciprocal Square Root ROM ──────────────────────────────────────────
    logic [ROM_AW-1:0] rsqrt_addr;
    logic [15:0]       rsqrt_val;

    rsqrt_rom #(
        .ADDR_WIDTH(ROM_AW),
        .ROM_DEPTH(ROM_DEPTH),
        .EPSILON(EPSILON)
    ) u_rsqrt_rom (
        .clk(clk),
        .addr(rsqrt_addr),
        .rsqrt_out(rsqrt_val)
    );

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

    // ─── FSM & Datapath Registers ────────────────────────────────────────────
    typedef enum logic [2:0] {
        IDLE,
        CALC_MEAN,
        CALC_VAR,
        RSQRT_WAIT,
        SCALE_NORM,
        DRAIN_PP
    } state_t;

    state_t state;

    logic signed [P-1:0][7:0]  x_reg;
    logic [P-1:0]              mask_reg;
    logic signed [P-1:0][7:0]  gamma_reg;
    logic signed [P-1:0][31:0] beta_reg;

    logic signed [31:0] sum_acc;
    logic signed [31:0] mean_val;
    logic signed [P-1:0][31:0] diff_reg;
    logic signed [31:0] var_acc;
    logic signed [31:0] var_val;

    always_ff @(posedge clk) begin
        if (reset) begin
            state        <= IDLE;
            out_valid    <= 1'b0;
            done         <= 1'b0;
            busy         <= 1'b0;
            pp_in_valid  <= 1'b0;
            pp_in_base   <= '0;
            pp_in_mask   <= '0;
            pp_in_data   <= '0;
            rsqrt_addr   <= '0;
            sum_acc      <= '0;
            mean_val     <= '0;
            var_acc      <= '0;
            var_val      <= '0;
            diff_reg     <= '0;
            out_mask     <= '0;
            out_data     <= '0;
            out_raw      <= '0;
        end else begin
            out_valid   <= 1'b0;
            done        <= 1'b0;
            pp_in_valid <= 1'b0;

            case (state)
                IDLE: begin
                    if (start) begin
                        busy      <= 1'b1;
                        x_reg     <= in_data;
                        mask_reg  <= in_mask;
                        gamma_reg <= gamma_active;
                        beta_reg  <= beta_active;
                        state     <= CALC_MEAN;
                    end else begin
                        busy      <= 1'b0;
                    end
                end

                CALC_MEAN: begin
                    // Compute sum across hidden dimension D (INT32)
                    integer s;
                    s = 0;
                    for (int i = 0; i < D; i++) begin
                        if (mask_reg[i]) s = s + $signed(x_reg[i]);
                    end
                    sum_acc  <= signed'(32'(s));
                    mean_val <= signed'(32'(s)) / $signed(D);
                    state    <= CALC_VAR;
                end

                CALC_VAR: begin
                    // Compute centered differences and variance (INT32)
                    integer v_sum;
                    logic signed [31:0] cur_mean;
                    v_sum = 0;
                    cur_mean = mean_val;
                    for (int i = 0; i < D; i++) begin
                        logic signed [31:0] d;
                        d = mask_reg[i] ? ($signed(x_reg[i]) - cur_mean) : 32'sd0;
                        diff_reg[i] <= d;
                        v_sum = v_sum + (d * d);
                    end
                    var_acc <= signed'(32'(v_sum));
                    var_val <= signed'(32'(v_sum)) / $signed(D);

                    // Issue address to rsqrt ROM lookup table
                    if ((v_sum / $signed(D)) < ROM_DEPTH)
                        rsqrt_addr <= (ROM_AW)'(v_sum / $signed(D));
                    else
                        rsqrt_addr <= (ROM_AW)'(ROM_DEPTH - 1);

                    state <= RSQRT_WAIT;
                end

                RSQRT_WAIT: begin
                    // Synchronous ROM read completes; proceed to normalization & scaling
                    state <= SCALE_NORM;
                end

                SCALE_NORM: begin
                    // Multiplies centered token vector by Q8.8 rsqrt, applies gamma and beta
                    pp_in_valid <= 1'b1;
                    pp_in_base  <= 16'd0;
                    pp_in_mask  <= mask_reg;

                    for (int i = 0; i < P; i++) begin
                        if (mask_reg[i]) begin
                            logic signed [47:0] norm_step;
                            logic signed [47:0] scaled_step;
                            // Multiply (x - mu) by Q8.8 rsqrt value
                            norm_step   = $signed(diff_reg[i]) * $signed({1'b0, rsqrt_val});
                            // Apply learnable gamma scaling and beta bias
                            scaled_step = (norm_step * $signed(gamma_reg[i])) + $signed(beta_reg[i]);
                            pp_in_data[i] <= signed'(scaled_step[31:0]);
                        end else begin
                            pp_in_data[i] <= 32'sd0;
                        end
                    end

                    state <= DRAIN_PP;
                end

                DRAIN_PP: begin
                    // Wait for post_proc pipeline to emit the rounded, saturated INT8 result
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
