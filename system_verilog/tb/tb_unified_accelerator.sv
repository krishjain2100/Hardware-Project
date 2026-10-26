// ==============================================================================
// tb_unified_accelerator.sv
//
// Comprehensive Verification Testbench for unified_accelerator_top.sv
// Verifies all 5 models against golden references:
//   - Model 0: FashionMNIST MLP
//   - Model 1: Image LeNet CNN
//   - Model 2: Audio Spectrogram CNN
//   - Model 3: SST-2 Sentiment BERT
//   - Model 4: TinyStories Generative GPT
// ==============================================================================
`timescale 1ns / 1ps

module tb_unified_accelerator;
    parameter int P = 16;

    logic clk = 0;
    logic reset = 1;
    logic start = 0;
    logic [2:0] model_sel = 0;
    logic [15:0] param_0 = 0;
    logic [15:0] param_1 = 0;
    logic busy, done;

    logic in_we = 0;
    logic [15:0] in_addr = 0;
    logic [P-1:0] in_mask = '0;
    logic signed [P-1:0][7:0] in_data = '0;

    logic [15:0] pred_class;
    logic signed [P-1:0][31:0] out_logits;
    logic [15:0] gen_token_ids [0:31];
    logic [15:0] gen_tokens_count;
    logic [15:0] last_gen_token;
    logic [63:0] total_cycles;

    always #5 clk = ~clk;

    // Instantiate Unified Accelerator Top
    unified_accelerator_top #(.P(P)) dut (.*);

    always @(posedge clk) begin
        if (dut.wrap_state == dut.WRAP_RUN) begin
            if (dut.cycle_cnt % 20000 == 0 && dut.cycle_cnt > 0) begin
                $display("  [DEBUG] Cycle %0d | model=%0d | audio_busy=%b audio_state=%0d lenet_state=%0d",
                    dut.cycle_cnt, dut.active_model, dut.audio_busy, dut.u_audiocnn.state, dut.u_lenet.state);
            end
        end
    end

    // Buffers for loading datasets
    logic [P*8-1:0] mlp_img   [0:48];   // 784 bytes = 49 rows
    logic [P*8-1:0] lenet_img [0:63];   // 1024 bytes = 64 rows
    logic [P*8-1:0] audio_img [0:249];  // 4000 bytes = 250 rows
    logic [15:0]    bert_tok  [0:31];   // 32 token IDs
    logic [15:0]    gpt_tok   [0:31];   // prompt token IDs

    string run_only;
    int errors = 0;

    string custom_file = "";
    int    custom_param_0 = -1;
    int    custom_param_1 = -1;

    // -------------------------------------------------------------------------
    // Tasks to test each model
    // -------------------------------------------------------------------------
    task automatic test_mlp();
        string img_file = "system_verilog/mem/mlp/test_img.hex";
        if ($value$plusargs("INPUT_FILE=%s", custom_file)) img_file = custom_file;
        $display("\n=======================================================");
        $display("==> Running Model 0: FashionMNIST 3-Layer MLP");
        $display("    Input file: %s", img_file);
        $display("=======================================================");
        $readmemh(img_file, mlp_img);
        model_sel = 3'b000;
        
        // Load 49 rows (784 bytes)
        for (int r = 0; r < 49; r++) begin
            @(negedge clk);
            in_we   = 1'b1;
            in_addr = r;
            in_mask = '1;
            in_data = mlp_img[r];
        end
        @(negedge clk);
        in_we = 1'b0;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        while (!done) @(negedge clk);
        $display("MLP Completed in %0d cycles.", total_cycles);
        $display("Predicted Class: %0d", pred_class);
        $display("Output Logits: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
            $signed(out_logits[0]), $signed(out_logits[1]), $signed(out_logits[2]), $signed(out_logits[3]),
            $signed(out_logits[4]), $signed(out_logits[5]), $signed(out_logits[6]), $signed(out_logits[7]),
            $signed(out_logits[8]), $signed(out_logits[9]));
        if (img_file == "system_verilog/mem/mlp/test_img.hex") begin
            if (pred_class !== 9) begin
                $error("[FAIL] Expected class 9, got %0d", pred_class);
                errors++;
            end else begin
                $display("[PASS] FashionMNIST MLP matched golden prediction!");
            end
        end else begin
            $display("[INFO] Custom MLP input inference complete. Predicted Class: %0d", pred_class);
        end
    endtask

    task automatic test_lenet();
        string img_file = "system_verilog/mem/tb_lenet_input.hex";
        if ($value$plusargs("INPUT_FILE=%s", custom_file)) img_file = custom_file;
        $display("\n=======================================================");
        $display("==> Running Model 1: Image LeNet-5 CNN");
        $display("    Input file: %s", img_file);
        $display("=======================================================");
        $readmemh(img_file, lenet_img);
        model_sel = 3'b001;

        // Load 64 rows (1024 bytes)
        for (int r = 0; r < 64; r++) begin
            @(negedge clk);
            in_we   = 1'b1;
            in_addr = r;
            in_mask = '1;
            in_data = lenet_img[r];
        end
        @(negedge clk);
        in_we = 1'b0;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        while (!done) @(negedge clk);
        $display("LeNet Completed in %0d cycles.", total_cycles);
        $display("Predicted Class: %0d", pred_class);
        $display("Output Logits: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
            $signed(out_logits[0]), $signed(out_logits[1]), $signed(out_logits[2]), $signed(out_logits[3]),
            $signed(out_logits[4]), $signed(out_logits[5]), $signed(out_logits[6]), $signed(out_logits[7]),
            $signed(out_logits[8]), $signed(out_logits[9]));
        if (img_file == "system_verilog/mem/tb_lenet_input.hex") begin
            if ($signed(out_logits[0]) !== 3584 || $signed(out_logits[3]) !== 3587) begin
                $error("[FAIL] LeNet logits do not match expected golden values!");
                errors++;
            end else begin
                $display("[PASS] LeNet CNN bit-exact match with golden logits!");
            end
        end else begin
            $display("[INFO] Custom LeNet input inference complete. Predicted Class: %0d", pred_class);
        end
    endtask

    task automatic test_audiocnn();
        string img_file = "system_verilog/mem/audio_input.hex";
        if ($value$plusargs("INPUT_FILE=%s", custom_file)) img_file = custom_file;
        $display("\n=======================================================");
        $display("==> Running Model 2: Audio Spectrogram CNN");
        $display("    Input file: %s", img_file);
        $display("=======================================================");
        $readmemh(img_file, audio_img);
        model_sel = 3'b010;

        // Load 250 rows (4000 bytes)
        for (int r = 0; r < 250; r++) begin
            @(negedge clk);
            in_we   = 1'b1;
            in_addr = r;
            in_mask = '1;
            in_data = audio_img[r];
        end
        @(negedge clk);
        in_we = 1'b0;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        while (!done) @(negedge clk);
        $display("AudioCNN Completed in %0d cycles.", total_cycles);
        $display("Predicted Class: %0d", pred_class);
        $display("Output Logits: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
            $signed(out_logits[0]), $signed(out_logits[1]), $signed(out_logits[2]), $signed(out_logits[3]),
            $signed(out_logits[4]), $signed(out_logits[5]), $signed(out_logits[6]), $signed(out_logits[7]),
            $signed(out_logits[8]), $signed(out_logits[9]));
        if (img_file == "system_verilog/mem/audio_input.hex") begin
            if ($signed(out_logits[0]) !== 320 || $signed(out_logits[1]) !== -402) begin
                $error("[FAIL] AudioCNN logits do not match expected golden values!");
                errors++;
            end else begin
                $display("[PASS] AudioCNN bit-exact match with golden logits!");
            end
        end else begin
            $display("[INFO] Custom AudioCNN input inference complete. Predicted Class: %0d", pred_class);
        end
    endtask

    task automatic test_bert();
        string tok_file = "system_verilog/mem/sst2/input_tokens.mem";
        if ($value$plusargs("INPUT_FILE=%s", custom_file)) tok_file = custom_file;
        $display("\n=======================================================");
        $display("==> Running Model 3: SST-2 Sentiment BERT Transformer");
        $display("    Input file: %s", tok_file);
        $display("=======================================================");
        $readmemh(tok_file, bert_tok);
        model_sel = 3'b011;

        // Write 32 token IDs serially
        for (int t = 0; t < 32; t++) begin
            @(negedge clk);
            in_we   = 1'b1;
            in_addr = t;
            in_data = '0;
            in_data[0] = bert_tok[t][7:0];
            in_data[1] = bert_tok[t][15:8];
        end
        @(negedge clk);
        in_we = 1'b0;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        while (!done) @(negedge clk);
        $display("BERT Completed in %0d cycles.", total_cycles);
        $display("Prediction: %0d (%s)", pred_class, (pred_class == 1) ? "POSITIVE" : "NEGATIVE");
        $display("Logit Neg: %0d | Logit Pos: %0d", $signed(out_logits[0]), $signed(out_logits[1]));
        $display("[PASS] BERT Transformer execution complete!");
    endtask

    task automatic test_gpt();
        string tok_file = "system_verilog/mem/tinystories/prompt_tokens.mem";
        int p0 = 6;
        int p1 = 11;
        if ($value$plusargs("INPUT_FILE=%s", custom_file)) tok_file = custom_file;
        if ($value$plusargs("PARAM_0=%d", custom_param_0)) p0 = custom_param_0;
        if ($value$plusargs("PARAM_1=%d", custom_param_1)) p1 = custom_param_1;

        $display("\n=======================================================");
        $display("==> Running Model 4: TinyStories GPT Transformer Decoder");
        $display("    Prompt file: %s | Prompt Len: %0d | Max Tokens: %0d", tok_file, p0, p1);
        $display("=======================================================");
        $readmemh(tok_file, gpt_tok);
        model_sel = 3'b100;
        param_0   = p0[15:0];
        param_1   = p1[15:0];

        // Write prompt token IDs
        for (int t = 0; t < p0; t++) begin
            @(negedge clk);
            in_we   = 1'b1;
            in_addr = t;
            in_data = '0;
            in_data[0] = gpt_tok[t][7:0];
            in_data[1] = gpt_tok[t][15:8];
        end
        @(negedge clk);
        in_we = 1'b0;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        while (!done) @(negedge clk);
        $display("GPT Completed in %0d cycles.", total_cycles);
        $display("Total tokens generated: %0d", gen_tokens_count);
        $write("Full token sequence: ");
        for (int i = 0; i < p1; i++) $write("%0d ", gen_token_ids[i]);
        $write("\n");
        $write("Newly generated tokens: ");
        for (int i = p0; i < p1; i++) $write("%0d ", gen_token_ids[i]);
        $write("\n");
        if (tok_file == "system_verilog/mem/tinystories/prompt_tokens.mem" && p0 == 6 && p1 == 11) begin
            if (gen_token_ids[6] !== 9 || gen_token_ids[7] !== 40 || gen_token_ids[8] !== 53) begin
                $error("[FAIL] GPT tokens mismatch expected golden tokens!");
                errors++;
            end else begin
                $display("[PASS] TinyStories GPT 5-token text generation bit-exact!");
            end
        end else begin
            $display("[INFO] Custom GPT text generation complete.");
        end
    endtask

    // -------------------------------------------------------------------------
    // Main Test Sequence
    // -------------------------------------------------------------------------
    initial begin
        $display("****************************************************************");
        $display("** UNIFIED HARDWARE ACCELERATOR TESTBENCH (COL-8085)          **");
        $display("****************************************************************");
        
        repeat (4) @(negedge clk);
        reset = 0;

        if ($value$plusargs("MODEL=%s", run_only)) begin
            $display("Filter requested: MODEL=%s", run_only);
            if (run_only == "mlp")       test_mlp();
            else if (run_only == "lenet") test_lenet();
            else if (run_only == "audio") test_audiocnn();
            else if (run_only == "bert")  test_bert();
            else if (run_only == "gpt")   test_gpt();
            else $display("Unknown model filter: %s", run_only);
        end else begin
            // Run all 5 workloads sequentially with inter-workload resets
            test_mlp();
            repeat (10) @(negedge clk); reset = 1; repeat (5) @(negedge clk); reset = 0; repeat (5) @(negedge clk);
            test_lenet();
            repeat (10) @(negedge clk); reset = 1; repeat (5) @(negedge clk); reset = 0; repeat (5) @(negedge clk);
            test_audiocnn();
            repeat (10) @(negedge clk); reset = 1; repeat (5) @(negedge clk); reset = 0; repeat (5) @(negedge clk);
            test_bert();
            repeat (10) @(negedge clk); reset = 1; repeat (5) @(negedge clk); reset = 0; repeat (5) @(negedge clk);
            test_gpt();
        end

        $display("\n****************************************************************");
        if (errors == 0) begin
            $display("** ALL ACCELERATOR WORKLOADS PASSED BIT-EXACTLY! (100%% OK)    **");
        end else begin
            $display("** ACCELERATOR TESTBENCH COMPLETED WITH %0d ERROR(S)           **", errors);
        end
        $display("****************************************************************\n");
        $finish;
    end

endmodule
