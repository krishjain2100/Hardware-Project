// ============================================================================
// tb_attention.sv
//
// Self-checking testbench for attention_core (one head, layer 0, no mask).
// Loads X from attention_x.hex, runs the RTL, then compares
//   - every raw score S[i][j] = Q·Kᵀ as the matmul produces it, and
//   - every element of the module output O = softmax(S >> SCALE_SHIFT)·V
// against the golden files written by gen_attention_weights.py.
//
// Compile (from repo root):
//   python3 system_verilog/python/weight_gen/gen_attention_weights.py \
//       --seq-len SEQ --d-model DM --d-k DK --p P \
//       --proj-shift PS --scale-shift SS --outdir system_verilog/mem/blocks/attention
//
//   iverilog -g2012 -s tb_attention \
//       -Ptb_attention.SEQ_LEN=SEQ  \
//       -Ptb_attention.D_MODEL=DM   \
//       -Ptb_attention.D_K=DK       \
//       -Ptb_attention.P=P          \
//       -Ptb_attention.PROJ_SHIFT=PS \
//       -Ptb_attention.SCALE_SHIFT=SS \
//       -Ptb_attention.WQ_FILE='"system_verilog/mem/blocks/attention/attention_wq.hex"'  \
//       -Ptb_attention.WK_FILE='"system_verilog/mem/blocks/attention/attention_wk.hex"'  \
//       -Ptb_attention.WV_FILE='"system_verilog/mem/blocks/attention/attention_wv.hex"'  \
//       -Ptb_attention.X_FILE='"system_verilog/mem/blocks/attention/attention_x.hex"'    \
//       -Ptb_attention.SCORES_FILE='"system_verilog/mem/blocks/attention/attention_scores_golden.hex"' \
//       -Ptb_attention.GOLDEN_FILE='"system_verilog/mem/blocks/attention/attention_out_golden.hex"'    \
//       -o /tmp/tb_attention.vvp                               \
//       system_verilog/tb/tb_attention.sv                       \
//       system_verilog/rtl/*.sv
//
//   vvp /tmp/tb_attention.vvp
// ============================================================================
module tb_attention #(
    parameter int SEQ_LEN   = 16,
    parameter int D_MODEL   = 16,
    parameter int D_K       = 16,
    parameter int D_V       = D_K,
    parameter int P         = 16,
    parameter logic signed [16:0] PROJ_MULT  = 17'sd1,
    parameter logic        [5:0]  PROJ_SHIFT = 6'd1,
    parameter int                 SCALE_SHIFT = 7,
    parameter WQ_FILE     = "",
    parameter WK_FILE     = "",
    parameter WV_FILE     = "",
    parameter X_FILE      = "",
    parameter SCORES_FILE = "",
    parameter GOLDEN_FILE = ""
);

// ─── Clock / reset ────────────────────────────────────────────────────────────
logic clk = 0, reset = 1;
always #5 clk = ~clk;

// ─── DUT wires ────────────────────────────────────────────────────────────────
logic [15:0] x_raddr;
logic [P-1:0][7:0] x_rdata;
logic start, busy, done;
logic                      out_valid;
logic [15:0]               out_row, out_base_col;
logic [P-1:0]              out_mask;
logic signed [P-1:0][7:0]  out_data_q;

attention_core #(
    .SEQ_LEN(SEQ_LEN), .D_MODEL(D_MODEL), .D_K(D_K), .D_V(D_V), .P(P),
    .NUM_HEADS(1), .NUM_LAYERS(1),
    .PROJ_MULT(PROJ_MULT), .PROJ_SHIFT(PROJ_SHIFT), .SCALE_SHIFT(SCALE_SHIFT),
    .WQ_FILE(WQ_FILE), .WK_FILE(WK_FILE), .WV_FILE(WV_FILE)
) dut (
    .clk, .reset, .start,
    .x_raddr, .x_rdata,
    .out_valid, .out_row, .out_base_col, .out_mask, .out_data_q,
    .busy, .done
);

// ─── X flat memory (loaded from file) ─────────────────────────────────────────
localparam int X_DEPTH = SEQ_LEN * D_MODEL;
logic signed [7:0] x_mem [0:X_DEPTH-1];

// The block's X RAM: packed rows with a one-cycle read
localparam int DM_GROUPS = (D_MODEL + P - 1) / P;
logic [P-1:0][7:0] x_ram [0:SEQ_LEN*DM_GROUPS-1];
always_ff @(posedge clk) x_rdata <= x_ram[x_raddr];

// ─── Golden references and output capture ────────────────────────────────────
localparam int TOTAL_SCORES = SEQ_LEN * SEQ_LEN;
localparam int TOTAL_OUT    = SEQ_LEN * D_V;
logic signed [31:0] s_golden [0:TOTAL_SCORES-1];
logic signed [31:0] s_rtl    [0:TOTAL_SCORES-1];
logic signed [7:0]  o_golden [0:TOTAL_OUT-1];
logic signed [7:0]  o_rtl [0:SEQ_LEN-1][0:D_V-1];
integer errors, total;

// ─── Main test ────────────────────────────────────────────────────────────────
integer i, cyc;

initial begin
    errors = 0; total = 0;
    start = 0;

    // Load X and golden references
    if (X_FILE != "")
        $readmemh(X_FILE, x_mem);
    else begin
        for (i = 0; i < X_DEPTH; i++) x_mem[i] = 8'sd1;
    end

    if (SCORES_FILE != "")
        $readmemh(SCORES_FILE, s_golden);
    if (GOLDEN_FILE != "")
        $readmemh(GOLDEN_FILE, o_golden);

    // Reset
    @(posedge clk); @(posedge clk);
    reset = 0;

    // Pack X into the RAM
    for (int r = 0; r < SEQ_LEN; r++)
        for (int g = 0; g < DM_GROUPS; g++) begin
            logic [P-1:0][7:0] x_row;
            for (int l = 0; l < P; l++)
                x_row[l] = (g * P + l < D_MODEL) ? x_mem[r * D_MODEL + g * P + l] : 8'd0;
            x_ram[r * DM_GROUPS + g] = x_row;
        end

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

    // ── Raw scores S = Q·Kᵀ ───────────────────────────────────────────────────
    if (SCORES_FILE != "") begin
        $display("Checking raw scores S against %s ...", SCORES_FILE);
        for (int r = 0; r < SEQ_LEN; r++) begin
            for (int c = 0; c < SEQ_LEN; c++) begin
                logic signed [31:0] got;
                got = s_rtl[r * SEQ_LEN + c];
                total++;
                if (got !== s_golden[r * SEQ_LEN + c]) begin
                    $error("MISMATCH at S[%0d][%0d]: got %0d, expected %0d",
                           r, c, got, s_golden[r * SEQ_LEN + c]);
                    errors++;
                end
            end
        end
    end

    // ── Module output O = softmax(S >> SCALE_SHIFT)·V ─────────────────────────
    if (GOLDEN_FILE != "") begin
        $display("Checking attention output O against %s ...", GOLDEN_FILE);
        for (int r = 0; r < SEQ_LEN; r++) begin
            for (int c = 0; c < D_V; c++) begin
                total++;
                if (o_rtl[r][c] !== o_golden[r * D_V + c]) begin
                    $error("MISMATCH at O[%0d][%0d]: got %0d, expected %0d",
                           r, c, o_rtl[r][c], o_golden[r * D_V + c]);
                    errors++;
                end
            end
        end

        $display("Sample row 0 comparison:");
        $write("  RTL:    ");
        for (int c = 0; c < D_V; c++) $write("%5d", o_rtl[0][c]);
        $write("\n  Golden: ");
        for (int c = 0; c < D_V; c++) $write("%5d", o_golden[c]);
        $write("\n");
    end

    if (SCORES_FILE == "" && GOLDEN_FILE == "") begin
        $display("PASS attention_core (%0d cycles) [no golden files provided, skipping reference check]", cyc);
    end else if (errors != 0) begin
        $fatal(1, "FAIL attention_core: %0d / %0d mismatches detected!", errors, total);
    end else begin
        $display("PASS attention_core: all %0d score and output elements bit-exact with golden reference (%0d cycles)", total, cyc);
    end
    $finish;
end

// ─── Capture RTL output groups ────────────────────────────────────────────────
always_ff @(posedge clk) begin
    if (dut.mm_c_valid && dut.state == dut.SCORES) begin
        for (int lane = 0; lane < P; lane++) begin
            if (dut.mm_c_mask[lane])
                s_rtl[dut.mm_c_row * SEQ_LEN + dut.mm_c_base + lane] <= $signed(dut.mm_c_data[lane]);
        end
    end
    if (out_valid) begin
        for (int lane = 0; lane < P; lane++) begin
            if (out_mask[lane] && (out_base_col + lane < D_V)) begin
                o_rtl[out_row][out_base_col + lane] <= out_data_q[lane];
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
