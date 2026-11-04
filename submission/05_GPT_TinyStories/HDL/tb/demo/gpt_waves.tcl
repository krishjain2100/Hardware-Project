# Launch behavioral simulation with tb_gpt_decoder_top as the top, then source this file.
set gpt_wave_script [info script]
if {$gpt_wave_script eq {}} {
    set gpt_wave_dir [pwd]
} else {
    set gpt_wave_dir [file dirname [file normalize $gpt_wave_script]]
}
set gpt_wave_signals {
    {/tb_gpt_decoder_top/fsm_state {fsm_state} unsigned}
    {/tb_gpt_decoder_top/cur_pos_out {cur_pos_out} unsigned}
    {/tb_gpt_decoder_top/kv_cache_en {kv_cache_en} bin}
    {/tb_gpt_decoder_top/dut/embed_start {dut.embed_start} bin}
    {/tb_gpt_decoder_top/dut/dec_start {dut.dec_start} bin}
    {/tb_gpt_decoder_top/dut/dec_done {dut.dec_done} bin}
    {/tb_gpt_decoder_top/dut/dec_layer_id {dut.dec_layer_id} unsigned}
    {/tb_gpt_decoder_top/dut/lm_start {dut.lm_start} bin}
    {/tb_gpt_decoder_top/dut/lm_done {dut.lm_done} bin}
    {/tb_gpt_decoder_top/dut/u_decoder/state {u_decoder.state} default}
    {/tb_gpt_decoder_top/dut/u_decoder/num_rows {u_decoder.num_rows} unsigned}
    {/tb_gpt_decoder_top/dut/u_decoder/u_ln/en {u_decoder.u_ln.en} bin}
    {/tb_gpt_decoder_top/dut/u_decoder/u_ln/sel_embed {u_decoder.u_ln.sel_embed} bin}
    {/tb_gpt_decoder_top/dut/u_decoder/u_ln/sel_ln2 {u_decoder.u_ln.sel_ln2} bin}
    {/tb_gpt_decoder_top/dut/u_decoder/u_mhsa/state {u_mhsa.state} default}
    {/tb_gpt_decoder_top/dut/u_decoder/u_mhsa/gen_heads[0]/u_head/state {head 0 u_head.state} default}
    {/tb_gpt_decoder_top/dut/u_decoder/u_ffn/state {u_ffn.state} default}
    {/tb_gpt_decoder_top/dut/u_lm_head/state {u_lm_head.state} default}
    {/tb_gpt_decoder_top/gen_tokens_count {gen_tokens_count} unsigned}
    {/tb_gpt_decoder_top/last_gen_token {last_gen_token} unsigned}
    {/tb_gpt_decoder_top/ap_done {ap_done} bin}
    {/tb_gpt_decoder_top/total_cycles {total_cycles} unsigned}
}

# Resolve all signals before restarting so a missing signal cannot go unnoticed.
set gpt_wave_objects {}
set gpt_wave_missing {}
foreach entry $gpt_wave_signals {
    lassign $entry path label radix
    set objects [get_objects -quiet $path]
    if {[llength $objects] != 1} {
        lappend gpt_wave_missing $path
    } else {
        lappend gpt_wave_objects [list $objects $label $radix]
    }
}
if {[llength $gpt_wave_missing]} {
    error "Missing or ambiguous GPT signals:\n[join $gpt_wave_missing \n]\nUse behavioral simulation with tb_gpt_decoder_top as the top. Check the source hierarchy and Simulation Settings > Elaboration > Debug level, then close and relaunch simulation."
}

restart
create_wave_config
foreach entry $gpt_wave_objects {
    lassign $entry objects label radix
    log_wave $objects
    add_wave -name $label -radix $radix $objects
}
set gpt_wave_config [file join $gpt_wave_dir t1_gpt_flow.wcfg]
save_wave_config $gpt_wave_config
puts "Saved GPT waveform layout: $gpt_wave_config"
run all
