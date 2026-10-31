// ============================================================================
// tb_encoder_block.sv
//
// Self-checking testbench for the transformer block (transformer_block.sv) in
// encoder mode (CAUSAL=0, one logical layer).
// Loads inputs, weights, and biases from hex files, executes the RTL, and
// rigorously compares all elements of output Y against the bit-exact golden reference.
// ============================================================================
`timescale 1ns / 1ps

module tb_encoder_block #(
    parameter int SEQ_LEN           = 16,
    parameter int D_MODEL           = 16,
    parameter int NUM_HEADS         = 2,
    parameter int D_K               = D_MODEL / NUM_HEADS, // 8
    parameter int D_V               = D_MODEL / NUM_HEADS, // 8
    parameter int D_FF              = 64,
    parameter int P                 = 16,
    // Shift parameters
    parameter logic signed [16:0] PROJ_MULT    = 17'sd1,
    parameter logic        [5:0]  PROJ_SHIFT   = 6'd1,
    parameter int                 SCALE_SHIFT  = 7,
    parameter logic signed [16:0] WO_MULT      = 17'sd1,
    parameter logic        [5:0]  WO_SHIFT     = 6'd3,
    parameter logic signed [16:0] LN_MULT      = 17'sd1,
    parameter logic        [5:0]  LN_SHIFT     = 6'd8,
    parameter logic signed [16:0] FC1_MULT     = 17'sd1,
    parameter logic        [5:0]  FC1_SHIFT    = 6'd3,
    parameter logic signed [16:0] FC2_MULT     = 17'sd1,
    parameter logic        [5:0]  FC2_SHIFT    = 6'd3,
    // File parameters
    parameter WQ_FILE               = "",
    parameter WK_FILE               = "",
    parameter WV_FILE               = "",
    parameter WO_FILE               = "",
    parameter LN1_GAMMA_FILE        = "",
    parameter LN1_BETA_FILE         = "",
    parameter W1_FILE               = "",
    parameter B1_FILE               = "",
    parameter W2_FILE               = "",
    parameter B2_FILE               = "",
    parameter LN2_GAMMA_FILE        = "",
    parameter LN2_BETA_FILE         = "",
    parameter X_FILE                = "",
    parameter GOLDEN_FILE           = ""
);

    logic clk = 0;
    always #5 clk = ~clk;

    logic reset;
    logic start;
    logic x_we;
    logic [15:0] x_waddr;
    logic [P-1:0][7:0] x_wdata;

    logic                      out_valid;
    logic [15:0]               out_row;
    logic [15:0]               out_base_col;
    logic [P-1:0]              out_mask;
    logic signed [P-1:0][7:0]  out_data_q;
    logic                      busy;
    logic                      done;

    transformer_block #(
        .CAUSAL(1'b0),
        .NUM_LAYERS(1),
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .NUM_HEADS(NUM_HEADS),
        .D_K(D_K),
        .D_V(D_V),
        .D_FF(D_FF),
        .P(P),
        .PROJ_MULT(PROJ_MULT),
        .PROJ_SHIFT(PROJ_SHIFT),
        .SCALE_SHIFT(SCALE_SHIFT),
        .WO_MULT(WO_MULT),
        .WO_SHIFT(WO_SHIFT),
        .LN_MULT(LN_MULT),
        .LN_SHIFT(LN_SHIFT),
        .FC1_MULT(FC1_MULT),
        .FC1_SHIFT(FC1_SHIFT),
        .FC2_MULT(FC2_MULT),
        .FC2_SHIFT(FC2_SHIFT),
        .WQ_FILE(WQ_FILE),
        .WK_FILE(WK_FILE),
        .WV_FILE(WV_FILE),
        .WO_FILE(WO_FILE),
        .LN1_GAMMA_FILE(LN1_GAMMA_FILE),
        .LN1_BETA_FILE(LN1_BETA_FILE),
        .W1_FILE(W1_FILE),
        .B1_FILE(B1_FILE),
        .W2_FILE(W2_FILE),
        .B2_FILE(B2_FILE),
        .LN2_GAMMA_FILE(LN2_GAMMA_FILE),
        .LN2_BETA_FILE(LN2_BETA_FILE)
    ) dut (
        .clk(clk),
        .reset(reset),
        .start(start),
        .x_we(x_we),
        .x_waddr(x_waddr),
        .x_wdata(x_wdata),
        .out_valid(out_valid),
        .out_row(out_row),
        .out_base_col(out_base_col),
        .out_mask(out_mask),
        .out_data_q(out_data_q),
        .busy(busy),
        .done(done)
    );

    localparam int TOTAL_ELEMENTS = SEQ_LEN * D_MODEL;
    localparam int DM_GROUPS      = (D_MODEL + P - 1) / P;
    logic signed [7:0] x_mem    [0:TOTAL_ELEMENTS-1];
    logic signed [7:0] y_golden [0:TOTAL_ELEMENTS-1];

    logic signed [7:0] y_out [0:SEQ_LEN-1][0:D_MODEL-1];
    int valid_groups;
    int cyc_cnt;
    int errors, total_checked;

    always_ff @(posedge clk) begin
        if (out_valid) begin
            valid_groups++;
            for (int lane = 0; lane < P; lane++) begin
                if (out_mask[lane] && (out_base_col + lane < D_MODEL)) begin
                    y_out[out_row][out_base_col + lane] <= out_data_q[lane];
                end
            end
        end
    end

    initial begin
        valid_groups  = 0;
        errors        = 0;
        total_checked = 0;
        reset         = 1'b1;
        start         = 1'b0;
        x_we          = 1'b0;
        x_waddr       = '0;
        x_wdata       = '0;

        if (X_FILE != "") begin
            $readmemh(X_FILE, x_mem);
        end else begin
            for (int i = 0; i < TOTAL_ELEMENTS; i++) x_mem[i] = 8'sd1;
        end

        if (GOLDEN_FILE != "") begin
            $readmemh(GOLDEN_FILE, y_golden);
        end

        repeat (4) @(posedge clk);
        reset = 1'b0;
        repeat (2) @(posedge clk);

        $display("=================================================");
        $display("   TESTBENCH: Complete Transformer Encoder Block");
        $display("   SEQ_LEN=%0d, D_MODEL=%0d, D_FF=%0d, NUM_HEADS=%0d",
                 SEQ_LEN, D_MODEL, D_FF, NUM_HEADS);
        $display("=================================================");

        // Write input matrix X, one P-lane group at a time
        for (int r = 0; r < SEQ_LEN; r++) begin
            for (int g = 0; g < DM_GROUPS; g++) begin
                @(negedge clk);
                x_we    = 1'b1;
                x_waddr = 16'(r * DM_GROUPS + g);
                for (int l = 0; l < P; l++)
                    x_wdata[l] = (g * P + l < D_MODEL) ? x_mem[r * D_MODEL + g * P + l] : 8'd0;
            end
        end
        @(negedge clk);
        x_we = 1'b0;

        // Launch Encoder
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        cyc_cnt = 0;
        while (!done && cyc_cnt < 5000000) begin
            @(posedge clk);
            cyc_cnt++;
        end

        if (!done) begin
            $fatal(1, "[FAIL] Timeout waiting for encoder_block done! (%0d cycles)", cyc_cnt);
        end

        $display("encoder_block finished in %0d cycles with %0d output groups emitted.",
                 cyc_cnt, valid_groups);

        // Rigorous check against golden reference
        if (GOLDEN_FILE != "") begin
            $display("Checking RTL output Y against golden reference file: %s ...", GOLDEN_FILE);
            for (int r = 0; r < SEQ_LEN; r++) begin
                for (int c = 0; c < D_MODEL; c++) begin
                    logic signed [7:0] exp_val;
                    exp_val = y_golden[r * D_MODEL + c];
                    total_checked++;
                    if (y_out[r][c] !== exp_val) begin
                        $display("[MISMATCH] Y[%0d][%0d]: got %0d, expected %0d",
                                 r, c, y_out[r][c], exp_val);
                        errors++;
                    end
                end
            end

            $display("Sample Row 0 comparison:");
            $write("  RTL:     ");
            for (int c = 0; c < D_MODEL; c++) $write("%4d", y_out[0][c]);
            $write("\n  Golden:  ");
            for (int c = 0; c < D_MODEL; c++) $write("%4d", y_golden[c]);
            $write("\n");

            if (errors != 0) begin
                $fatal(1, "[FAIL] %0d / %0d mismatches detected in encoder_block output!",
                       errors, total_checked);
            end else begin
                $display("=================================================");
                $display(">>> PASS encoder_block: ALL %0d ELEMENTS BIT-EXACT WITH GOLDEN REFERENCE! <<<", total_checked);
                $display("=================================================");
            end
        end else begin
            $display("Sample Output Y (row 0):");
            for (int c = 0; c < D_MODEL; c++) $write(" %0d", y_out[0][c]);
            $write("\n");
            $display("[WARN] GOLDEN_FILE not provided, reference verification skipped.");
        end

        $finish;
    end

endmodule
