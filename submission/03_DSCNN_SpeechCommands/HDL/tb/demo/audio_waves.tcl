# Source after launching behavioral simulation with tb_audio_stream as the top.
set audio_wave_script [info script]
if {$audio_wave_script eq {}} {
    set audio_wave_dir [pwd]
} else {
    set audio_wave_dir [file dirname [file normalize $audio_wave_script]]
}
set audio_wave_signals {
    {/tb_audio_stream/clk clk bin}
    {/tb_audio_stream/start start bin}
    {/tb_audio_stream/input_ready input_ready bin}
    {/tb_audio_stream/busy busy bin}
    {/tb_audio_stream/dut/stage_done stage_done bin}
    {/tb_audio_stream/result_valid result_valid bin}
    {/tb_audio_stream/result_ready result_ready bin}
    {/tb_audio_stream/result_id result_id unsigned}
    {/tb_audio_stream/pred_class pred_class unsigned}
    {/tb_audio_stream/out_group_addr out_group_addr unsigned}
    {/tb_audio_stream/out_group_mask out_group_mask bin}
    {/tb_audio_stream/dut/logits[0] rtl_logit_0 dec}
    {/tb_audio_stream/dut/logits[1] rtl_logit_1 dec}
    {/tb_audio_stream/dut/logits[2] rtl_logit_2 dec}
    {/tb_audio_stream/dut/logits[3] rtl_logit_3 dec}
    {/tb_audio_stream/dut/logits[4] rtl_logit_4 dec}
    {/tb_audio_stream/dut/logits[5] rtl_logit_5 dec}
    {/tb_audio_stream/dut/logits[6] rtl_logit_6 dec}
    {/tb_audio_stream/dut/logits[7] rtl_logit_7 dec}
    {/tb_audio_stream/dut/logits[8] rtl_logit_8 dec}
    {/tb_audio_stream/dut/logits[9] rtl_logit_9 dec}
    {/tb_audio_stream/dut/logits[10] rtl_logit_10 dec}
    {/tb_audio_stream/dut/logits[11] rtl_logit_11 dec}
}

# Extra signals for explaining input loading, engine overlap, and result handling.
set audio_wave_explanation {
    {/tb_audio_stream/reset reset bin}
    {/tb_audio_stream/in_group_we in_group_we bin}
    {/tb_audio_stream/in_group_addr in_group_addr unsigned}
    {/tb_audio_stream/in_group_mask in_group_mask bin}
    {/tb_audio_stream/dut/allocated allocated bin}
    {/tb_audio_stream/dut/pending0 pending0 bin}
    {/tb_audio_stream/dut/pending1 pending1 bin}
    {/tb_audio_stream/dut/pending2 pending2 bin}
    {/tb_audio_stream/dut/write_bank write_bank unsigned}
    {/tb_audio_stream/dut/retire_bank retire_bank unsigned}
    {/tb_audio_stream/dut/sample_ids sample_ids unsigned}
    {/tb_audio_stream/dut/state[0] engine_0_state default}
    {/tb_audio_stream/dut/stage[0] engine_0_layer unsigned}
    {/tb_audio_stream/dut/active_bank[0] engine_0_slot unsigned}
    {/tb_audio_stream/dut/state[1] engine_1_state default}
    {/tb_audio_stream/dut/stage[1] engine_1_layer unsigned}
    {/tb_audio_stream/dut/active_bank[1] engine_1_slot unsigned}
    {/tb_audio_stream/dut/state[2] engine_2_state default}
    {/tb_audio_stream/dut/stage[2] engine_2_layer unsigned}
    {/tb_audio_stream/dut/active_bank[2] engine_2_slot unsigned}
    {/tb_audio_stream/dut/tree_value winning_logit dec}
    {/tb_audio_stream/done done bin}
    {/tb_audio_stream/ticks ticks unsigned}
    {/tb_audio_stream/received received unsigned}
    {/tb_audio_stream/overlap_cycles overlap_cycles unsigned}
}

# Resolve parent arrays for logging; preserve element selections for add_wave.
set audio_wave_resolved {}
set audio_wave_missing {}
foreach entry [concat $audio_wave_signals $audio_wave_explanation] {
    lassign $entry path label radix
    set base $path
    set indexed [regexp {^(.*)\[[0-9]+\]$} $path -> base]
    set objects [get_objects -quiet $base]
    if {[llength $objects] != 1} {
        lappend audio_wave_missing $base
    } else {
        if {$indexed} {
            set display_path $path
        } else {
            set display_path $objects
        }
        lappend audio_wave_resolved [list $objects $display_path $label $radix]
    }
}
if {[llength $audio_wave_missing]} {
    error "Missing or ambiguous AudioCNN signals:\n[join [lsort -unique $audio_wave_missing] \n]\nUse tb_audio_stream as the behavioral simulation top. Check the project sources and Elaboration > Debug level, then close and relaunch simulation."
}

restart
create_wave_config
set audio_wave_logged {}
foreach entry $audio_wave_resolved {
    lassign $entry objects display_path label radix
    if {[lsearch -exact $audio_wave_logged $objects] < 0} {
        log_wave $objects
        lappend audio_wave_logged $objects
    }
    set wave [add_wave -name $label -radix $radix $display_path]
    if {[llength $wave] != 1} {
        error "Vivado could not add $label from $display_path. The waveform selection is incomplete."
    }
}
set audio_wave_config [file join $audio_wave_dir t1_audio_flow.wcfg]
save_wave_config $audio_wave_config
puts "Saved AudioCNN waveform layout: $audio_wave_config"
run all
