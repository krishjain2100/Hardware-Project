`timescale 1ns/1ps
`include "gpt_params.svh"
module tb_submission_accuracy;
parameter MEM_DIR="__MEM__";
parameter INPUT_FILE="__IN__";
parameter LOGIT_FILE="__LOGITS__";
parameter TARGET_FILE="__TARGET__";
parameter integer N=__N__;
localparam VOCAB_SIZE=512, SEQ_LEN=32, D_MODEL=64, VOCAB_AW=9, P=16, PROMPT_LEN=1;
logic clk=0;always #5 clk=~clk;
logic reset=1,start=0,kv_cache_en=1;
logic [15:0] prompt_len_in=1,max_gen_len_in=33;
logic [8:0] prompt_token_ids[0:31],gen_token_ids[0:31];
logic [15:0] gen_tokens_count,last_gen_token,cur_pos_out;
logic [63:0] total_cycles;
logic [3:0] fsm_state;
logic ap_idle,ap_ready,ap_done;
reg [15:0] inputs[0:N*32-1],targets[0:N*32-1];
reg signed [31:0] expected[0:N*32*512-1];
integer sample_id=0,groups=0,checks=0,predictions=0,correct=0,limit=1,offset=0,fd,cycles=0;
integer position,idx,lane,token_id,best_id;
reg signed[31:0] actual,best;
string log_path;
    gpt_decoder_top #(
        .VOCAB_SIZE(VOCAB_SIZE),
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .NUM_HEADS(`GPT_NUM_HEADS),
        .D_K(`GPT_D_K),
        .D_V(`GPT_D_V),
        .D_FF(`GPT_D_FF),
        .NUM_LAYERS(`GPT_NUM_LAYERS),
        .P(P),
        .VOCAB_AW(VOCAB_AW),
        .PROMPT_LEN(PROMPT_LEN),
        .TOKEN_EMBED_FILE   ({MEM_DIR, "/token_embed.mem"}),
        .POS_EMBED_FILE     ({MEM_DIR, "/pos_embed.mem"}),
        .EMBED_LN_GAMMA_FILE({MEM_DIR, "/top_embed_ln_gamma.mem"}),
        .EMBED_LN_BETA_FILE ({MEM_DIR, "/top_embed_ln_beta.mem"}),
        .WQ_FILE            ({MEM_DIR, "/top_wq.mem"}),
        .WK_FILE            ({MEM_DIR, "/top_wk.mem"}),
        .WV_FILE            ({MEM_DIR, "/top_wv.mem"}),
        .WO_FILE            ({MEM_DIR, "/top_wo.mem"}),
        .LN1_GAMMA_FILE     ({MEM_DIR, "/top_ln1_gamma.mem"}),
        .LN1_BETA_FILE      ({MEM_DIR, "/top_ln1_beta.mem"}),
        .W1_FILE            ({MEM_DIR, "/top_w1.mem"}),
        .B1_FILE            ({MEM_DIR, "/top_b1.mem"}),
        .W2_FILE            ({MEM_DIR, "/top_w2.mem"}),
        .B2_FILE            ({MEM_DIR, "/top_b2.mem"}),
        .LN2_GAMMA_FILE     ({MEM_DIR, "/top_ln2_gamma.mem"}),
        .LN2_BETA_FILE      ({MEM_DIR, "/top_ln2_beta.mem"}),
        .W_LM_FILE          ({MEM_DIR, "/w_lm.mem"}),
        .B_LM_FILE          ({MEM_DIR, "/b_lm.mem"})
    ) dut (
        .clk(clk),
        .reset(reset),
        .start(start),
        .kv_cache_en(kv_cache_en),
        .prompt_len_in(prompt_len_in),
        .max_gen_len_in(max_gen_len_in),
        .prompt_token_ids(prompt_token_ids),
        .gen_token_ids(gen_token_ids),
        .gen_tokens_count(gen_tokens_count),
        .last_gen_token(last_gen_token),
        .total_cycles(total_cycles),
        .cur_pos_out(cur_pos_out),
        .fsm_state(fsm_state),
        .ap_idle(ap_idle),
        .ap_ready(ap_ready),
        .ap_done(ap_done)
    );


initial begin
  if (!$value$plusargs("LIMIT=%d",limit)) limit=1;
  if (!$value$plusargs("OFFSET=%d",offset)) offset=0;
  if (!$value$plusargs("LOG=%s",log_path)) log_path="rtl_predictions.csv";
  if (limit+offset>N) $fatal(1,"sample range invalid");
  fd=$fopen(log_path,"w");$fdisplay(fd,"sample,position,prediction,target");
  $readmemh(INPUT_FILE,inputs);$readmemh(LOGIT_FILE,expected);$readmemh(TARGET_FILE,targets);
  for(sample_id=offset;sample_id<offset+limit;sample_id=sample_id+1)begin
    reset=1;start=0;groups=0;predictions=0;cycles=0;
    for(integer j=0;j<32;j=j+1)prompt_token_ids[j]=inputs[sample_id*32+j][8:0];
    repeat(5)@(negedge clk);reset=0;
    repeat(5)@(negedge clk);start=1;@(negedge clk);start=0;
    while(!ap_done)begin
      @(negedge clk);cycles=cycles+1;
      if(cycles>1000000)$fatal(1,"timeout");
      position=dut.cur_pos;
      if(dut.u_lm_head.s1_valid)begin
        for(lane=0;lane<16;lane=lane+1)begin
          idx=(sample_id*32+position)*512+dut.u_lm_head.s1_base+lane;
          actual=$signed(dut.u_lm_head.s1_logit[lane]);
          if(actual !== expected[idx])begin
            $display("MISMATCH sample=%0d pos=%0d token=%0d rtl=%0d ref=%0d",sample_id,position,dut.u_lm_head.s1_base+lane,actual,expected[idx]);
            $fatal(1,"logit mismatch");
          end
          checks=checks+1;
        end
        groups=groups+1;
      end
      if(fsm_state==6)begin
        if(groups!=32)$fatal(1,"missing logit groups %0d",groups);
        groups=0;predictions=predictions+1;
        $display("CHECK sample=%0d position=%0d",sample_id,position);$fflush();
        best=expected[(sample_id*32+position)*512];best_id=0;
        for(token_id=1;token_id<512;token_id=token_id+1)
          if(expected[(sample_id*32+position)*512+token_id]>best)begin
            best=expected[(sample_id*32+position)*512+token_id];best_id=token_id;
          end
        if(dut.last_gen_token !== 16'(best_id))$fatal(1,"argmax mismatch");
        if(best_id==targets[sample_id*32+position])correct=correct+1;
        $fdisplay(fd,"%0d,%0d,%0d,%0d",sample_id,position,best_id,targets[sample_id*32+position]);
        // Teacher forcing: replace feedback with the recorded next input AFTER
        // observing all logits and argmax. Submitted RTL/ROMs are unchanged.
        if(position<31)dut.gen_token_ids[position+1]=inputs[sample_id*32+position+1][8:0];
      end
    end
    if(predictions!=32)$fatal(1,"early termination %0d predictions",predictions);
    $display("PASS sample=%0d predictions=%0d cycles=%0d",sample_id,predictions,total_cycles);
    @(negedge clk);
  end
  $display("PASS total_logit_checks=%0d positions=%0d correct=%0d",checks,limit*32,correct);
  $fclose(fd);$finish;
end
endmodule
