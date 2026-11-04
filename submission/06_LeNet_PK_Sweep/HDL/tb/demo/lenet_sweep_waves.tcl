# Source with tb_lenet_stream running; use matching P/K parameters and ROM_DIR.
set sweep_script [info script]
if {$sweep_script eq {}} {
    set sweep_dir [pwd]
} else {
    set sweep_dir [file dirname [file normalize $sweep_script]]
}
set sweep_signals {
    {/tb_lenet_stream/clk clk bin}
    {/tb_lenet_stream/reset reset bin}
    {/tb_lenet_stream/start start bin}
    {/tb_lenet_stream/in_group_we in_group_we bin}
    {/tb_lenet_stream/input_ready input_ready bin}
    {/tb_lenet_stream/busy busy bin}
    {/tb_lenet_stream/result_valid result_valid bin}
    {/tb_lenet_stream/result_ready result_ready bin}
    {/tb_lenet_stream/result_id result_id unsigned}
    {/tb_lenet_stream/dut/allocated allocated bin}
    {/tb_lenet_stream/dut/c1_busy c1_busy bin}
    {/tb_lenet_stream/dut/c2_busy c2_busy bin}
    {/tb_lenet_stream/dut/c3_busy c3_busy bin}
    {/tb_lenet_stream/dut/fc1_busy fc1_busy bin}
    {/tb_lenet_stream/dut/fc2_busy fc2_busy bin}
    {/tb_lenet_stream/dut/p1_we p1_we bin}
    {/tb_lenet_stream/dut/p2_we p2_we bin}
    {/tb_lenet_stream/dut/c1_bank c1_bank unsigned}
    {/tb_lenet_stream/dut/c2_bank c2_bank unsigned}
    {/tb_lenet_stream/dut/c3_bank c3_bank unsigned}
    {/tb_lenet_stream/dut/image_ids image_ids unsigned}
    {/tb_lenet_stream/dut/c2_committed c2_committed unsigned}
    {/tb_lenet_stream/dut/best_class best_class unsigned}
    {/tb_lenet_stream/ticks ticks unsigned}
    {/tb_lenet_stream/accepted accepted unsigned}
    {/tb_lenet_stream/received received unsigned}
    {/tb_lenet_stream/accepted_tick accepted_tick unsigned}
    {/tb_lenet_stream/first_done first_done unsigned}
    {/tb_lenet_stream/last_done last_done unsigned}
    {/tb_lenet_stream/min_gap min_gap unsigned}
    {/tb_lenet_stream/max_gap max_gap unsigned}
    {/tb_lenet_stream/max_active max_active unsigned}
    {/tb_lenet_stream/cross_overlap cross_overlap unsigned}
}
set sweep_resolved {}
foreach entry $sweep_signals {
    lassign $entry path label radix
    set objects [get_objects -quiet $path]
    if {[llength $objects] != 1} {
        error "Missing or ambiguous signal $path. Launch tb_lenet_stream with debug visibility enabled."
    }
    lappend sweep_resolved [list $objects $label $radix]
}
restart
create_wave_config
foreach entry $sweep_resolved {
    lassign $entry objects label radix
    log_wave $objects
    add_wave -name $label -radix $radix $objects
}
if {[info exists ::lenet_sweep_config]} {
    set sweep_config $::lenet_sweep_config
} else {
    set sweep_config [file join $sweep_dir lenet_sweep_flow.wcfg]
}
save_wave_config $sweep_config
puts "Saved sweep layout: $sweep_config"
run all
