// ============================================================================
// tb_mhsa.sv
//
// Self-checking testbench for Multi-Head Self-Attention (mhsa_core.sv).
// Loads inputs and weights from hex files, executes the RTL, and rigorously
// compares every element of output Y against the bit-exact golden reference.
// ============================================================================
`timescale 1ns / 1ps

module tb_mhsa #(
    parameter int SEQ_LEN     = 16,
    parameter int D_MODEL     = 16,
    parameter int NUM_HEADS   = 2,
    parameter int D_K         = D_MODEL / NUM_HEADS, // 8
    parameter int D_V         = D_MODEL / NUM_HEADS, // 8
    parameter int P           = 16,
    parameter logic signed [16:0] PROJ_MULT  = 17'sd1,
    parameter logic        [5:0]  PROJ_SHIFT = 6'd1,
    parameter int                 SCALE_SHIFT = 7,
    parameter logic signed [16:0] WO_MULT    = 17'sd1,
    parameter logic        [5:0]  WO_SHIFT   = 6'd3,
    parameter WQ_FILE         = "",
    parameter WK_FILE         = "",
    parameter WV_FILE         = "",
    parameter WO_FILE         = "",
    parameter X_FILE          = "",
    parameter GOLDEN_FILE     = ""
);

    logic clk = 0;
    always #5 clk = ~clk;

    logic reset;
    logic start;
    logic x_we;
    logic [15:0] x_waddr;
    logic signed [7:0] x_wdata;

    logic                      out_valid;
    logic [15:0]               out_addr;
    logic [15:0]               out_row;
    logic [15:0]               out_base_col;
    localparam int DM_GROUPS_TB = (D_MODEL + P - 1) / P;
    assign out_row      = out_addr / DM_GROUPS_TB;
    assign out_base_col = (out_addr % DM_GROUPS_TB) * P;
    logic [P-1:0]              out_mask;
    logic signed [P-1:0][7:0]  out_data_q;
    logic                      busy;
    logic                      done;

    mhsa_core #(
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .NUM_HEADS(NUM_HEADS),
        .D_K(D_K),
        .D_V(D_V),
        .P(P),
        .NUM_LAYERS(1),
        .PROJ_MULT(PROJ_MULT),
        .PROJ_SHIFT(PROJ_SHIFT),
        .SCALE_SHIFT(SCALE_SHIFT),
        .WO_MULT(WO_MULT),
        .WO_SHIFT(WO_SHIFT),
        .WQ_FILE(WQ_FILE),
        .WK_FILE(WK_FILE),
        .WV_FILE(WV_FILE),
        .WO_FILE(WO_FILE)
    ) dut (
        .clk(clk),
        .reset(reset),
        .start(start),
        .x_we(x_we),
        .x_waddr(x_waddr),
        .x_wdata(x_wdata),
        .out_valid(out_valid),
        .out_addr(out_addr),
        .out_mask(out_mask),
        .out_data_q(out_data_q),
        .busy(busy),
        .done(done)
    );

    // Flat memories for loading X and Golden reference
    localparam int TOTAL_ELEMENTS = SEQ_LEN * D_MODEL;
    localparam int SCORE_RAW_W    = $clog2(D_K * 16384 + 1) + 1;  // matches attention_core
    logic signed [7:0] x_mem      [0:TOTAL_ELEMENTS-1];
    logic signed [7:0] y_golden   [0:TOTAL_ELEMENTS-1];

    // Capture outputs from RTL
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
        reset = 1'b1;
        start = 1'b0;
        x_we  = 1'b0;
        x_waddr = '0;
        x_wdata = '0;

        // Load files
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
        $display("   TESTBENCH: Multi-Head Self-Attention (MHSA)");
        $display("   SEQ_LEN=%0d, D_MODEL=%0d, NUM_HEADS=%0d, D_K=%0d",
                 SEQ_LEN, D_MODEL, NUM_HEADS, D_K);
        $display("=================================================");

        // Write input matrix X
        for (int i = 0; i < TOTAL_ELEMENTS; i++) begin
            @(negedge clk);
            x_we    = 1'b1;
            x_waddr = 16'(i);
            x_wdata = x_mem[i];
        end
        @(negedge clk);
        x_we = 1'b0;

        // Launch MHSA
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
            $fatal(1, "[FAIL] Timeout waiting for mhsa_core done! (%0d cycles)", cyc_cnt);
        end

        $display("mhsa_core finished in %0d cycles with %0d output groups emitted.",
                 cyc_cnt, valid_groups);

`ifdef MHSA_DEBUG
        // Debug only (compile with -DMHSA_DEBUG): peeks inside head 0's
        // memories, so it is excluded by default to keep the test independent
        // of attention_core's internal names and layouts.
        $display("RTL Q0 row 0: %0d %0d %0d %0d %0d %0d %0d %0d",
            $signed(dut.gen_heads[0].u_head.u_q.myBram.memory[0][7:0]),
            $signed(dut.gen_heads[0].u_head.u_q.myBram.memory[0][15:8]),
            $signed(dut.gen_heads[0].u_head.u_q.myBram.memory[0][23:16]),
            $signed(dut.gen_heads[0].u_head.u_q.myBram.memory[0][31:24]),
            $signed(dut.gen_heads[0].u_head.u_q.myBram.memory[0][39:32]),
            $signed(dut.gen_heads[0].u_head.u_q.myBram.memory[0][47:40]),
            $signed(dut.gen_heads[0].u_head.u_q.myBram.memory[0][55:48]),
            $signed(dut.gen_heads[0].u_head.u_q.myBram.memory[0][63:56]));

        $display("RTL K0 row 0: %0d %0d %0d %0d %0d %0d %0d %0d",
            $signed(dut.gen_heads[0].u_head.u_k.myBram.memory[0][7:0]),
            $signed(dut.gen_heads[0].u_head.u_k.myBram.memory[0][15:8]),
            $signed(dut.gen_heads[0].u_head.u_k.myBram.memory[0][23:16]),
            $signed(dut.gen_heads[0].u_head.u_k.myBram.memory[0][31:24]),
            $signed(dut.gen_heads[0].u_head.u_k.myBram.memory[0][39:32]),
            $signed(dut.gen_heads[0].u_head.u_k.myBram.memory[0][47:40]),
            $signed(dut.gen_heads[0].u_head.u_k.myBram.memory[0][55:48]),
            $signed(dut.gen_heads[0].u_head.u_k.myBram.memory[0][63:56]));

        $display("RTL V0 row 0: %0d %0d %0d %0d %0d %0d %0d %0d",
            $signed(dut.gen_heads[0].u_head.u_v.myBram.memory[0][7:0]),
            $signed(dut.gen_heads[0].u_head.u_v.myBram.memory[0][15:8]),
            $signed(dut.gen_heads[0].u_head.u_v.myBram.memory[0][23:16]),
            $signed(dut.gen_heads[0].u_head.u_v.myBram.memory[0][31:24]),
            $signed(dut.gen_heads[0].u_head.u_v.myBram.memory[0][39:32]),
            $signed(dut.gen_heads[0].u_head.u_v.myBram.memory[0][47:40]),
            $signed(dut.gen_heads[0].u_head.u_v.myBram.memory[0][55:48]),
            $signed(dut.gen_heads[0].u_head.u_v.myBram.memory[0][63:56]));

        $display("RTL S0 raw scores in score_ram row 0:");
        for (int i = 0; i < 16; i++) $write("%0d ", $signed(dut.gen_heads[0].u_head.u_score_ram.myBram.memory[0][i*SCORE_RAW_W +: SCORE_RAW_W]));
        $write("\n");

        $display("RTL A0 all 16 elements row 0:");
        for (int i = 0; i < 16; i++) $write("%0d ", $signed(dut.gen_heads[0].u_head.u_a.myBram.memory[0][i*8 +: 8]));
        $write("\n");
`endif

        $display("RTL A0 all 16 elements row 1:");
        for (int i = 0; i < 16; i++) $write("%0d ", $signed(dut.gen_heads[0].u_head.u_a.myBram.memory[1][i*8 +: 8]));
        $write("\n");

        $display("RTL Concat row 0: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
            $signed(dut.u_concat_ram.myBram.memory[0][7:0]),
            $signed(dut.u_concat_ram.myBram.memory[0][15:8]),
            $signed(dut.u_concat_ram.myBram.memory[0][23:16]),
            $signed(dut.u_concat_ram.myBram.memory[0][31:24]),
            $signed(dut.u_concat_ram.myBram.memory[0][39:32]),
            $signed(dut.u_concat_ram.myBram.memory[0][47:40]),
            $signed(dut.u_concat_ram.myBram.memory[0][55:48]),
            $signed(dut.u_concat_ram.myBram.memory[0][63:56]),
            $signed(dut.u_concat_ram.myBram.memory[0][71:64]),
            $signed(dut.u_concat_ram.myBram.memory[0][79:72]),
            $signed(dut.u_concat_ram.myBram.memory[0][87:80]),
            $signed(dut.u_concat_ram.myBram.memory[0][95:88]),
            $signed(dut.u_concat_ram.myBram.memory[0][103:96]),
            $signed(dut.u_concat_ram.myBram.memory[0][111:104]),
            $signed(dut.u_concat_ram.myBram.memory[0][119:112]),
            $signed(dut.u_concat_ram.myBram.memory[0][127:120]));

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
                $fatal(1, "[FAIL] %0d / %0d mismatches detected in mhsa_core output!",
                       errors, total_checked);
            end else begin
                $display("=================================================");
                $display(">>> PASS mhsa_core: ALL %0d ELEMENTS BIT-EXACT WITH GOLDEN REFERENCE! <<<", total_checked);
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
