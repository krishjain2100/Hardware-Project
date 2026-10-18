// ============================================================================
// tb_embedding.sv
//
// Self-checking testbench for embedding.sv.
// Feeds an array of token IDs, runs on-chip token & positional ROM lookups,
// element-wise vector addition, and LayerNorm.
// Compares the output matrix X bit-exact against golden reference.
// ============================================================================
`timescale 1ns / 1ps

module tb_embedding #(
    parameter int VOCAB_SIZE       = 2048,
    parameter int SEQ_LEN          = 16,
    parameter int D_MODEL          = 16,
    parameter int P                = 16,
    parameter int VOCAB_AW         = (VOCAB_SIZE > 1) ? $clog2(VOCAB_SIZE) : 1,
    parameter logic signed [16:0] LN_MULT  = 17'sd1,
    parameter logic        [5:0]  LN_SHIFT = 6'd8,
    parameter TOKEN_ROM_FILE       = "",
    parameter POS_ROM_FILE         = "",
    parameter LN_GAMMA_FILE        = "",
    parameter LN_BETA_FILE         = "",
    parameter TOKEN_IDS_FILE       = "",
    parameter GOLDEN_FILE          = ""
);

    logic clk = 0;
    always #5 clk = ~clk;

    logic reset;
    logic start;
    logic token_we;
    logic [15:0] token_waddr;
    logic [VOCAB_AW-1:0] token_wdata;

    logic out_valid;
    logic [15:0] out_row;
    logic [15:0] out_base_col;
    logic [P-1:0] out_mask;
    logic signed [P-1:0][31:0] out_data;
    logic signed [P-1:0][7:0]  out_data_q;
    logic busy;
    logic done;

    embedding #(
        .VOCAB_SIZE(VOCAB_SIZE),
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .P(P),
        .VOCAB_AW(VOCAB_AW),
        .LN_MULT(LN_MULT),
        .LN_SHIFT(LN_SHIFT),
        .TOKEN_ROM_FILE(TOKEN_ROM_FILE),
        .POS_ROM_FILE(POS_ROM_FILE),
        .LN_GAMMA_FILE(LN_GAMMA_FILE),
        .LN_BETA_FILE(LN_BETA_FILE)
    ) dut (
        .clk(clk),
        .reset(reset),
        .start(start),
        .token_we(token_we),
        .token_waddr(token_waddr),
        .token_wdata(token_wdata),
        .token_parallel_valid(1'b0),
        .token_parallel(),
        .out_valid(out_valid),
        .out_row(out_row),
        .out_base_col(out_base_col),
        .out_mask(out_mask),
        .out_data(out_data),
        .out_data_q(out_data_q),
        .busy(busy),
        .done(done)
    );

    localparam int TOTAL_ELEMENTS = SEQ_LEN * D_MODEL;
    logic [15:0] token_ids_mem [0:SEQ_LEN-1];
    logic signed [7:0] x_golden [0:TOTAL_ELEMENTS-1];
    logic signed [7:0] x_out [0:SEQ_LEN-1][0:D_MODEL-1];

    int valid_groups;
    int cyc_cnt;
    int errors, total_checked;

    always_ff @(posedge clk) begin
        if (out_valid) begin
            valid_groups++;
            for (int lane = 0; lane < P; lane++) begin
                if (out_mask[lane] && (out_base_col + lane < D_MODEL)) begin
                    x_out[out_row][out_base_col + lane] <= out_data_q[lane];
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
        token_we      = 1'b0;
        token_waddr   = '0;
        token_wdata   = '0;

        if (TOKEN_IDS_FILE != "") begin
            $readmemh(TOKEN_IDS_FILE, token_ids_mem);
        end

        if (GOLDEN_FILE != "") begin
            $readmemh(GOLDEN_FILE, x_golden);
        end

        repeat (4) @(posedge clk);
        reset = 1'b0;
        repeat (2) @(posedge clk);

        $display("=================================================");
        $display("   TESTBENCH: On-Chip Embedding (embedding.sv)");
        $display("   VOCAB_SIZE=%0d, SEQ_LEN=%0d, D_MODEL=%0d, P=%0d",
                 VOCAB_SIZE, SEQ_LEN, D_MODEL, P);
        $display("=================================================");

        // Write token IDs into embedding module
        for (int i = 0; i < SEQ_LEN; i++) begin
            @(negedge clk);
            token_we    = 1'b1;
            token_waddr = 16'(i);
            token_wdata = (VOCAB_AW)'(token_ids_mem[i]);
        end
        @(negedge clk);
        token_we = 1'b0;

        // Launch Embedding processing
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        cyc_cnt = 0;
        while (!done && cyc_cnt < 5000) begin
            @(posedge clk);
            cyc_cnt++;
        end

        if (!done) begin
            $fatal(1, "[FAIL] Timeout waiting for embedding done! (%0d cycles)", cyc_cnt);
        end

        $display("embedding finished in %0d cycles with %0d output groups emitted.",
                 cyc_cnt, valid_groups);

        // Rigorous check against golden reference
        if (GOLDEN_FILE != "") begin
            $display("Checking RTL output X against golden reference file: %s ...", GOLDEN_FILE);
            for (int r = 0; r < SEQ_LEN; r++) begin
                for (int c = 0; c < D_MODEL; c++) begin
                    logic signed [7:0] exp_val;
                    exp_val = x_golden[r * D_MODEL + c];
                    total_checked++;
                    if (x_out[r][c] !== exp_val) begin
                        $display("[MISMATCH] X[%0d][%0d]: got %0d, expected %0d",
                                 r, c, x_out[r][c], exp_val);
                        errors++;
                    end
                end
            end

            $display("Sample Row 0 comparison:");
            $write("  RTL:     ");
            for (int c = 0; c < D_MODEL; c++) $write("%4d", x_out[0][c]);
            $write("\n  Golden:  ");
            for (int c = 0; c < D_MODEL; c++) $write("%4d", x_golden[c]);
            $write("\n");

            if (errors != 0) begin
                $fatal(1, "[FAIL] %0d / %0d mismatches detected in embedding output!",
                       errors, total_checked);
            end else begin
                $display("=================================================");
                $display(">>> PASS embedding: ALL %0d ELEMENTS BIT-EXACT WITH GOLDEN REFERENCE! <<<", total_checked);
                $display("=================================================");
            end
        end

        $finish;
    end

endmodule
