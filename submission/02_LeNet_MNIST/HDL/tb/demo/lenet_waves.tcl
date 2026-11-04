# Source after launching behavioral simulation with tb_demo_lenet as the top.
set lenet_wave_dir [file dirname [file normalize [info script]]]
set lenet_wave_signals {
    {/tb_demo_lenet/clk clk}
    {/tb_demo_lenet/in_group_we in_group_we}
    {/tb_demo_lenet/start start}
    {/tb_demo_lenet/input_ready input_ready}
    {/tb_demo_lenet/dut/allocated allocated}
    {/tb_demo_lenet/dut/c1_busy c1_busy}
    {/tb_demo_lenet/dut/c2_busy c2_busy}
    {/tb_demo_lenet/dut/p1_we p1_we}
    {/tb_demo_lenet/dut/conv2/stream_guard c2_stream_guard}
    {/tb_demo_lenet/dut/conv2/g_line_buf/u_line_buf/read_request c2_read_issue}
    {/tb_demo_lenet/dut/conv2/mm_a_issue c2_mac_issue}
    {/tb_demo_lenet/dut/c2_committed p1_committed}
    {/tb_demo_lenet/dut/c2_row_addr c2_read_row}
    {/tb_demo_lenet/dut/c3_busy c3_busy}
    {/tb_demo_lenet/dut/fc1_busy fc1_busy}
    {/tb_demo_lenet/dut/fc2_busy fc2_busy}
    {/tb_demo_lenet/result_valid result_valid}
    {/tb_demo_lenet/result_ready result_ready}
    {/tb_demo_lenet/result_id result_id}
    {/tb_demo_lenet/dut/best_class best_class}
    {/tb_demo_lenet/pred pred}
    {/tb_demo_lenet/dut/logits_valid logits_valid}
    {/tb_demo_lenet/dut/logits_flat[31:0] {logit 0}}
    {/tb_demo_lenet/dut/logits_flat[63:32] {logit 1}}
    {/tb_demo_lenet/dut/logits_flat[95:64] {logit 2}}
    {/tb_demo_lenet/dut/logits_flat[127:96] {logit 3}}
    {/tb_demo_lenet/dut/logits_flat[159:128] {logit 4}}
    {/tb_demo_lenet/dut/logits_flat[191:160] {logit 5}}
    {/tb_demo_lenet/dut/logits_flat[223:192] {logit 6}}
    {/tb_demo_lenet/dut/logits_flat[255:224] {logit 7}}
    {/tb_demo_lenet/dut/logits_flat[287:256] {logit 8}}
    {/tb_demo_lenet/dut/logits_flat[319:288] {logit 9}}
}

# These aliases were calculated in the old testbench and are not HDL objects.
# Show their source signals separately instead of relabeling them as equivalents.
set lenet_wave_sources {
    {/tb_demo_lenet/dut/c1_bank c1_bank}
    {/tb_demo_lenet/dut/c2_bank c2_bank}
    {/tb_demo_lenet/dut/image_ids image_ids}
    {/tb_demo_lenet/dut/c2_running c2_running}
    {/tb_demo_lenet/dut/conv2/g_line_buf/u_line_buf/ready c2_buffer_ready}
    {/tb_demo_lenet/dut/conv2/g_line_buf/u_line_buf/pixel_valid c2_pixel_valid}
    {/tb_demo_lenet/dut/conv2/g_line_buf/u_line_buf/is_padding c2_is_padding}
    {/tb_demo_lenet/dut/conv2/g_line_buf/u_line_buf/read_pending c2_read_pending}
}

# Search only within conv2 if Vivado presents its generated scopes differently.
proc lenet_resolve_wave {path} {
    set objects [get_objects -quiet $path]
    if {[llength $objects] == 1} { return $objects }
    if {[string match /tb_demo_lenet/dut/conv2/* $path]} {
        set leaf [lindex [split $path /] end]
        set matches {}
        foreach object [get_objects -quiet -r /tb_demo_lenet/dut/conv2/*] {
            if {[lindex [split $object /] end] eq $leaf} {
                lappend matches $object
            }
        }
        if {[llength $matches] == 1} { return $matches }
    }
    return {}
}

if {[llength [get_objects -quiet /tb_demo_lenet/clk]] != 1} {
    error "Launch behavioral simulation with tb_demo_lenet as the top before sourcing this script."
}

set lenet_missing_waves {}
proc lenet_add_wave {entry} {
    lassign $entry path label
    # get_objects can return the whole bus even when its input contains a slice.
    set sliced [regexp {^(.*)\[([0-9]+):([0-9]+)\]$} $path -> base high low]
    if {$sliced} {
        set objects [lenet_resolve_wave $base]
    } else {
        set objects [lenet_resolve_wave $path]
    }
    if {[llength $objects] != 1} {
        lappend ::lenet_missing_waves $label
        puts "WARNING: Skipping $label: no unique visible object at $path"
        return
    }
    log_wave $objects
    if {$sliced} {
        # Vivado rejects range selections; concatenate individual bits, MSB first.
        set bus [add_wave_virtual_bus -radix dec $label]
        for {set bit $high} {$bit >= $low} {incr bit -1} {
            set bit_path [format {%s[%d]} $base $bit]
            set wave [add_wave -into $bus -radix bin $bit_path]
            if {[llength $wave] != 1} {
                error "Vivado could not add bit $bit_path to $label; no valid 32-bit waveform was created."
            }
        }
    } elseif {$label eq "logits_valid" || $label eq "allocated"} {
        add_wave -name $label -radix bin $objects
    } else {
        add_wave -name $label $objects
    }
}

restart
create_wave_config
foreach entry [concat $lenet_wave_signals $lenet_wave_sources] {
    lenet_add_wave $entry
}
if {[llength $lenet_missing_waves]} {
    puts "WARNING: Incomplete waveform selection: $lenet_missing_waves"
    puts "Check Simulation Settings > Elaboration > Debug level, then close and relaunch behavioral simulation."
    puts "Also check that the project compiles the current conv_line_buffer.sv from submission/common/HDL/rtl."
}
save_wave_config [file join $lenet_wave_dir lenet_demo.wcfg]
run all
