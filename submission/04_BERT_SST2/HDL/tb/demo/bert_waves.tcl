# Launch behavioral simulation with tb_bert_encoder_top as the top, then source this file.
set bert_wave_script [info script]
if {$bert_wave_script eq {}} {
    set bert_wave_dir [pwd]
} else {
    set bert_wave_dir [file dirname [file normalize $bert_wave_script]]
}
set bert_wave_signals {
    {/tb_bert_encoder_top/fsm_state {fsm_state} unsigned}
    {/tb_bert_encoder_top/dut/embed_start {dut.embed_start} bin}
    {/tb_bert_encoder_top/dut/enc_start {dut.enc_start} bin}
    {/tb_bert_encoder_top/dut/enc_done {dut.enc_done} bin}
    {/tb_bert_encoder_top/dut/enc_layer_id {dut.enc_layer_id} unsigned}
    {/tb_bert_encoder_top/dut/enc_is_last_layer {dut.enc_is_last_layer} bin}
    {/tb_bert_encoder_top/dut/cls_start {dut.cls_start} bin}
    {/tb_bert_encoder_top/dut/cls_done {dut.cls_done} bin}
    {/tb_bert_encoder_top/dut/u_encoder/state {u_encoder.state} default}
    {/tb_bert_encoder_top/dut/u_encoder/num_rows {u_encoder.num_rows} unsigned}
    {/tb_bert_encoder_top/dut/u_encoder/u_ln/en {u_encoder.u_ln.en} bin}
    {/tb_bert_encoder_top/dut/u_encoder/u_ln/sel_embed {u_encoder.u_ln.sel_embed} bin}
    {/tb_bert_encoder_top/dut/u_encoder/u_ln/sel_ln2 {u_encoder.u_ln.sel_ln2} bin}
    {/tb_bert_encoder_top/dut/u_encoder/u_mhsa/state {u_mhsa.state} default}
    {/tb_bert_encoder_top/dut/u_encoder/u_mhsa/gen_heads[0]/u_head/state {head 0 u_head.state} default}
    {/tb_bert_encoder_top/dut/u_encoder/u_mhsa/gen_heads[0]/u_head/mm_c_row {head 0 u_head.mm_c_row} unsigned}
    {/tb_bert_encoder_top/dut/u_encoder/u_ffn/state {u_ffn.state} default}
    {/tb_bert_encoder_top/ap_done {ap_done} bin}
    {/tb_bert_encoder_top/logit_neg {logit_neg} dec}
    {/tb_bert_encoder_top/logit_pos {logit_pos} dec}
    {/tb_bert_encoder_top/prediction {prediction} bin}
    {/tb_bert_encoder_top/total_cycles {total_cycles} unsigned}
}

# Resolve all signals before restarting so a missing signal cannot go unnoticed.
set bert_wave_objects {}
set bert_wave_missing {}
foreach entry $bert_wave_signals {
    lassign $entry path label radix
    set objects [get_objects -quiet $path]
    if {[llength $objects] != 1} {
        lappend bert_wave_missing $path
    } else {
        lappend bert_wave_objects [list $objects $label $radix]
    }
}
if {[llength $bert_wave_missing]} {
    error "Missing or ambiguous BERT signals:\n[join $bert_wave_missing \n]\nUse behavioral simulation with tb_bert_encoder_top as the top. Check the source hierarchy and Simulation Settings > Elaboration > Debug level, then close and relaunch simulation."
}

restart
create_wave_config
foreach entry $bert_wave_objects {
    lassign $entry objects label radix
    log_wave $objects
    add_wave -name $label -radix $radix $objects
}
set bert_wave_config [file join $bert_wave_dir t1_bert_flow.wcfg]
save_wave_config $bert_wave_config
puts "Saved BERT waveform layout: $bert_wave_config"
run all
