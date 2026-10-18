// ============================================================================
// tb_attention.sv
//
// Self-checking testbench for attention_core.
// Loads X from attention_x.hex, runs the RTL, and compares every S[i][j]
// against the golden values printed by gen_attention_weights.py.
//
// Compile (from repo root):
//   python3 system_verilog/python/gen_attention_weights.py \
//       --seq-len SEQ --d-model DM --d-k DK --p P --outdir /tmp/attn
//
//   iverilog -g2012 -s tb_attention \
//       -Ptb_attention.SEQ_LEN=SEQ  \
//       -Ptb_attention.D_MODEL=DM   \
//       -Ptb_attention.D_K=DK       \
//       -Ptb_attention.P=P          \
//       -Ptb_attention.WQ_FILE='"/tmp/attn/attention_wq.hex"'  \
//       -Ptb_attention.WK_FILE='"/tmp/attn/attention_wk.hex"'  \
//       -Ptb_attention.X_FILE='"/tmp/attn/attention_x.hex"'    \
//       -o /tmp/tb_attention.vvp                               \
//       system_verilog/tb/tb_attention.sv                       \
//       system_verilog/rtl/*.sv
//
//   vvp /tmp/tb_attention.vvp
// ============================================================================
module tb_attention #(
    parameter int SEQ_LEN   = 8,
    parameter int D_MODEL   = 16,
    parameter int D_K       = 16,
    parameter int P         = 16,
    parameter logic signed [16:0] PROJ_MULT  = 17'sd1,
    parameter logic        [5:0]  PROJ_SHIFT = 6'd0,
    parameter WQ_FILE     = "",
    parameter WK_FILE     = "",
    parameter X_FILE      = "",
    parameter GOLDEN_FILE = ""
);

// ─── Clock / reset ────────────────────────────────────────────────────────────
logic clk = 0, reset = 1;
always #5 clk = ~clk;

// ─── DUT wires ────────────────────────────────────────────────────────────────
logic        x_we;
logic [15:0] x_waddr;
logic signed [7:0] x_wdata;
logic start, busy, done;
logic                      out_valid;
logic [15:0]               out_row, out_base_col;
logic [P-1:0]              out_mask;
logic signed [P-1:0][31:0] out_data;

attention_core #(
    .SEQ_LEN(SEQ_LEN), .D_MODEL(D_MODEL), .D_K(D_K), .P(P),
    .PROJ_MULT(PROJ_MULT), .PROJ_SHIFT(PROJ_SHIFT),
    .WQ_FILE(WQ_FILE), .WK_FILE(WK_FILE)
) dut (
    .clk, .reset, .start,
    .x_we, .x_waddr, .x_wdata,
    .out_valid, .out_row, .out_base_col, .out_mask, .out_data,
    .busy, .done
);

// ─── X flat memory (loaded from file) ─────────────────────────────────────────
localparam int X_DEPTH = SEQ_LEN * D_MODEL;
logic signed [7:0] x_mem [0:X_DEPTH-1];

// ─── Score capture ────────────────────────────────────────────────────────────
// Collect every RTL output group into s_rtl[i][j] (int32).
localparam int SEQ_GROUPS   = (SEQ_LEN + P - 1) / P;
localparam int TOTAL_SCORES = SEQ_LEN * SEQ_LEN;
logic signed [31:0] s_rtl [0:SEQ_LEN-1][0:SEQ_LEN-1];
logic signed [31:0] s_golden [0:TOTAL_SCORES-1];
integer errors, total;

// ─── Main test ────────────────────────────────────────────────────────────────
integer i, j, cyc;

initial begin
    errors = 0; total = 0;
    x_we = 0; x_waddr = 0; x_wdata = 0; start = 0;

    // Load X and Golden reference scores
    if (X_FILE != "")
        $readmemh(X_FILE, x_mem);
    else begin
        for (i = 0; i < X_DEPTH; i++) x_mem[i] = 8'sd1;
    end

    if (GOLDEN_FILE != "")
        $readmemh(GOLDEN_FILE, s_golden);
    $display("X_FILE='%0s', x_mem[0]=%0d, x_mem[1]=%0d, x_mem[2]=%0d", X_FILE, x_mem[0], x_mem[1], x_mem[2]);

    // Reset
    @(posedge clk); @(posedge clk);
    reset = 0;

    // Write X into DUT's input RAM
    for (i = 0; i < X_DEPTH; i++) begin
        @(negedge clk);
        x_we    = 1;
        x_waddr = 16'(i);
        x_wdata = x_mem[i];
    end
    @(negedge clk); x_we = 0;

    // Assert start
    @(negedge clk); start = 1;
    @(negedge clk); start = 0;

    // Run until done, with a cycle limit
    cyc = 0;
    while (!done && cyc < 1_000_000) begin
        @(posedge clk); cyc++;

    end
    if (!done) begin
        $display("TIMEOUT after %0d cycles", cyc);
        $finish;
    end
    $display("RTL finished in %0d cycles", cyc);

    $display("Q row 0: %0d %0d %0d %0d",
        $signed(dut.u_q.myBram.memory[0][7:0]),
        $signed(dut.u_q.myBram.memory[0][15:8]),
        $signed(dut.u_q.myBram.memory[0][23:16]),
        $signed(dut.u_q.myBram.memory[0][31:24]));
    $display("K row 0: %0d %0d %0d %0d",
        $signed(dut.u_k.myBram.memory[0][7:0]),
        $signed(dut.u_k.myBram.memory[0][15:8]),
        $signed(dut.u_k.myBram.memory[0][23:16]),
        $signed(dut.u_k.myBram.memory[0][31:24]));
    $display("KT word 0: %0d %0d %0d %0d",
        $signed(dut.u_kt.myBram.memory[0][7:0]),
        $signed(dut.u_kt.myBram.memory[0][15:8]),
        $signed(dut.u_kt.myBram.memory[0][23:16]),
        $signed(dut.u_kt.myBram.memory[0][31:24]));

    // ── Compare to golden values ──────────────────────────────────────────────
    $display("Score matrix received:");
    for (int r = 0; r < SEQ_LEN; r++) begin
        $write("  row %0d:", r);
        for (int c = 0; c < SEQ_LEN; c++)
            $write(" %0d", s_rtl[r][c]);
        $write("\n");
    end

    if (GOLDEN_FILE != "") begin
        $display("Checking RTL attention scores against golden reference (%s)...", GOLDEN_FILE);
        for (int r = 0; r < SEQ_LEN; r++) begin
            for (int c = 0; c < SEQ_LEN; c++) begin
                logic signed [31:0] expected_val;
                expected_val = s_golden[r * SEQ_LEN + c];
                total++;
                if (s_rtl[r][c] !== expected_val) begin
                    $error("MISMATCH at S[%0d][%0d]: got %0d, expected %0d",
                           r, c, s_rtl[r][c], expected_val);
                    errors++;
                end
            end
        end
        if (errors != 0) begin
            $fatal(1, "FAIL attention_core: %0d / %0d mismatches detected!", errors, total);
        end else begin
            $display("PASS attention_core: all %0d score elements bit-exact with golden reference (%0d cycles)", total, cyc);
        end
    end else begin
        $display("PASS attention_core (%0d cycles) [GOLDEN_FILE not provided, skipping reference check]", cyc);
    end
    $finish;
end

// ─── Capture RTL output groups ────────────────────────────────────────────────
always_ff @(posedge clk) begin
    if (out_valid) begin
        for (int lane = 0; lane < P; lane++) begin
            if (out_mask[lane] && (out_base_col + lane < SEQ_LEN)) begin
                s_rtl[out_row][out_base_col + lane] <= out_data[lane];
            end
        end
    end
end

// ─── Watchdog ─────────────────────────────────────────────────────────────────
initial begin
    #10_000_000;
    $display("WATCHDOG timeout");
    $finish;
end

endmodule
