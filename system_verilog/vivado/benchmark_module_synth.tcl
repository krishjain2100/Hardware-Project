# Batch-mode Vivado synthesis benchmark for a parameterized RTL module.
#
# Usage from the repository root:
#   vivado -mode batch -source system_verilog/vivado/benchmark_module_synth.tcl \
#     -tclargs <fpga_part> <top> <P> <clock_period_ns> <output_directory> \
#       [K_PAR [LINE_BUF [C1_K_PAR C2_K_PAR C3_K_PAR]]]
#
# K_PAR (lenet only) sets the conv reduction parallelism and selects the
# matching benchmark_mem_sweeps/lenet/p<P>_k<K_PAR>/ memories. LINE_BUF
# (lenet only, default 1 when K_PAR is given) selects the line-buffer conv
# front end and the p<P>_k<K_PAR>_lb/ memories.

if {$argc < 5 || $argc > 10 || ($argc > 7 && $argc != 10)} {
    puts stderr "Usage: benchmark_module_synth.tcl <fpga_part> <top> <P> <clock_period_ns> <output_directory> ?K_PAR? ?LINE_BUF? ?C1_K_PAR C2_K_PAR C3_K_PAR?"
    exit 2
}

set part       [lindex $argv 0]
set top        [lindex $argv 1]
set p          [lindex $argv 2]
set clock_ns   [lindex $argv 3]
set output_dir [file normalize [lindex $argv 4]]
set k_par      [expr {$argc >= 6 ? [lindex $argv 5] : ""}]
set line_buf   [expr {$argc >= 7 ? [lindex $argv 6] : 1}]
set c1_k_par   [expr {$argc == 10 ? [lindex $argv 7] : $k_par}]
set c2_k_par   [expr {$argc == 10 ? [lindex $argv 8] : $k_par}]
set c3_k_par   [expr {$argc == 10 ? [lindex $argv 9] : $k_par}]
set repo_root  [file normalize [file join [file dirname [info script]] ../..]]
set rtl_dir    [file join $repo_root system_verilog rtl]
set include_dir [file join $repo_root system_verilog include]

file mkdir $output_dir
cd $repo_root
set rtl_sources [glob -nocomplain [file join $rtl_dir *.sv]]
read_verilog -sv $rtl_sources
set_property include_dirs [list $include_dir] [current_fileset]

set generics [list P=$p]
if {$top eq "lenet"} {
    if {[info exists ::env(LENET_ROM_DIR)]} {
        set mem_dir [file normalize $::env(LENET_ROM_DIR)]
        lappend generics K_PAR=$k_par LINE_BUF=$line_buf C1_K_PAR=$c1_k_par C2_K_PAR=$c2_k_par C3_K_PAR=$c3_k_par
    } elseif {$k_par ne ""} {
        lappend generics K_PAR=$k_par LINE_BUF=$line_buf
        if {$argc == 10} {
            lappend generics C1_K_PAR=$c1_k_par C2_K_PAR=$c2_k_par C3_K_PAR=$c3_k_par
        }
        set suffix [expr {$line_buf ? "_lb" : ""}]
        if {$c1_k_par eq $k_par && $c2_k_par eq $k_par && $c3_k_par eq $k_par} {
            set factor_suffix k${k_par}
        } else {
            set factor_suffix k${c1_k_par}_${c2_k_par}_${c3_k_par}
        }
        set mem_dir [file join $repo_root benchmark_mem_sweeps lenet p${p}_${factor_suffix}${suffix}]
        if {![file isdirectory $mem_dir]} {
            puts stderr "missing $mem_dir; run prepare_sweep.sh with K_PAR=$k_par LINE_BUF=$line_buf"
            exit 2
        }
    } else {
        set mem_dir [file join $repo_root benchmark_mem_sweeps lenet p$p]
    }
    if {![file isdirectory $mem_dir]} {
        set mem_dir [file join $repo_root system_verilog mem]
    }
    foreach rom {tb_c1_weights.hex tb_c1_bias.hex tb_c2_weights.hex tb_c2_bias.hex tb_c3_weights.hex tb_c3_bias.hex tb_fc1_weights.hex tb_fc1_bias.hex tb_fc2_weights.hex tb_fc2_bias.hex} {
        set rom_path [file join $mem_dir $rom]
        if {![file exists $rom_path] || [file size $rom_path] == 0} {
            puts stderr "missing or empty LeNet ROM: $rom_path"
            exit 2
        }
    }
    lappend generics \
        C1_W_FILE=[file join $mem_dir tb_c1_weights.hex] \
        C1_B_FILE=[file join $mem_dir tb_c1_bias.hex] \
        C2_W_FILE=[file join $mem_dir tb_c2_weights.hex] \
        C2_B_FILE=[file join $mem_dir tb_c2_bias.hex] \
        C3_W_FILE=[file join $mem_dir tb_c3_weights.hex] \
        C3_B_FILE=[file join $mem_dir tb_c3_bias.hex] \
        FC1_W_FILE=[file join $mem_dir tb_fc1_weights.hex] \
        FC1_B_FILE=[file join $mem_dir tb_fc1_bias.hex] \
        FC2_W_FILE=[file join $mem_dir tb_fc2_weights.hex] \
        FC2_B_FILE=[file join $mem_dir tb_fc2_bias.hex]
} elseif {$top eq "audioCNN"} {
    set c1_k_par 3; set c2_k_par 3
    if {[info exists ::env(AUDIO_C1_K_PAR)]} {set c1_k_par $::env(AUDIO_C1_K_PAR)}
    if {[info exists ::env(AUDIO_C2_K_PAR)]} {set c2_k_par $::env(AUDIO_C2_K_PAR)}
    set mem_dir [file join $repo_root benchmark_mem_sweeps audio p$p]
    if {[info exists ::env(AUDIO_ROM_DIR)]} {
        set mem_dir [file normalize $::env(AUDIO_ROM_DIR)]
    } elseif {![file isdirectory $mem_dir]} {
        set mem_dir [file join $repo_root system_verilog mem audio]
    }
    foreach name {C1_K_PAR C2_K_PAR C1_SHIFT C2_SHIFT FC1_SHIFT IMAGE_SLOTS MEMORY_OPT OUTPUT_BACKPRESSURE} {
        if {[info exists ::env(AUDIO_$name)]} {lappend generics $name=$::env(AUDIO_$name)}
    }
    foreach layer {c1 c2 fc1 fc2} {
        foreach kind {weights bias} {
            set rom_path [file join $mem_dir audio_${layer}_${kind}.hex]
            if {![file exists $rom_path] || [file size $rom_path] == 0} {
                puts stderr "missing or empty AudioCNN ROM: $rom_path"
                exit 2
            }
        }
    }
    lappend generics \
        C1_W_FILE=[file join $mem_dir audio_c1_weights.hex] \
        C1_B_FILE=[file join $mem_dir audio_c1_bias.hex] \
        C2_W_FILE=[file join $mem_dir audio_c2_weights.hex] \
        C2_B_FILE=[file join $mem_dir audio_c2_bias.hex] \
        FC1_W_FILE=[file join $mem_dir audio_fc1_weights.hex] \
        FC1_B_FILE=[file join $mem_dir audio_fc1_bias.hex] \
        FC2_W_FILE=[file join $mem_dir audio_fc2_weights.hex] \
        FC2_B_FILE=[file join $mem_dir audio_fc2_bias.hex]
} elseif {$top eq "bert_encoder_top" || $top eq "gpt_decoder_top"} {
    # The RTL defaults leave layer weights empty (BERT) or use bare filenames
    # (GPT), which would synthesize zero ROMs; pass every table explicitly.
    set model [expr {$top eq "bert_encoder_top" ? "bert" : "gpt"}]
    set mem_dir [file join $repo_root system_verilog mem $model]
    set tables {
        TOKEN_EMBED_FILE token_embed POS_EMBED_FILE pos_embed
        EMBED_LN_GAMMA_FILE top_embed_ln_gamma EMBED_LN_BETA_FILE top_embed_ln_beta
        WQ_FILE top_wq WK_FILE top_wk WV_FILE top_wv WO_FILE top_wo
        LN1_GAMMA_FILE top_ln1_gamma LN1_BETA_FILE top_ln1_beta
        W1_FILE top_w1 B1_FILE top_b1 W2_FILE top_w2 B2_FILE top_b2
        LN2_GAMMA_FILE top_ln2_gamma LN2_BETA_FILE top_ln2_beta
    }
    if {$model eq "bert"} {
        lappend tables W_CLS_FILE w_cls B_CLS_FILE b_cls
    } else {
        lappend tables W_LM_FILE w_lm B_LM_FILE b_lm
    }
    foreach {generic name} $tables {
        set rom_path [file join $mem_dir $name.mem]
        if {![file exists $rom_path] || [file size $rom_path] == 0} {
            puts stderr "missing or empty $model ROM: $rom_path"
            exit 2
        }
        lappend generics $generic=$rom_path
    }
}
# Optional controlled LeNet experiments; original command-line interface stays valid.
if {$top eq "lenet"} {
    foreach name {IMAGE_SLOTS MEMORY_OPT PACK_ACTIVATIONS OUTPUT_BACKPRESSURE C1_SHIFT C2_SHIFT C3_SHIFT FC1_SHIFT} {
        if {[info exists ::env(LENET_$name)]} {
            lappend generics $name=$::env(LENET_$name)
        }
    }
}
set manifest [open [file join $output_dir generics.txt] w]
puts $manifest $generics
close $manifest
# benchmark_module_impl.tcl sets ::OOC to synthesize out of context (no I/O
# buffers) before place and route.
set synth_mode {}
if {[info exists ::OOC] && $::OOC} { set synth_mode {-mode out_of_context} }
synth_design -top $top -part $part -generic $generics {*}$synth_mode
create_clock -name clk -period $clock_ns [get_ports clk]

write_checkpoint -force [file join $output_dir post_synth.dcp]
report_utilization -hierarchical -file [file join $output_dir utilization_hierarchical.rpt]
report_utilization -file [file join $output_dir utilization.rpt]
set utilization_text [report_utilization -return_string]
report_timing_summary -delay_type max -max_paths 10 -file [file join $output_dir timing_summary.rpt]
report_high_fanout_nets -timing -load_types -max_nets 50 -file [file join $output_dir high_fanout.rpt]
report_clock_utilization -file [file join $output_dir clock_utilization.rpt]
report_power -file [file join $output_dir power_vectorless.rpt]

set timing_path [get_timing_paths -delay_type max -max_paths 1]
set wns "NA"
if {[llength $timing_path] > 0} {
    set wns [get_property SLACK $timing_path]
}

# Extract the same architectural totals printed in utilization.rpt.  Counting
# cells via PRIMITIVE_GROUP is not portable across Vivado versions and returned
# zero (plus Vivado 12-180 warnings) on 2022.1.
set lut_count "NA"
set ff_count "NA"
set bram_count "NA"
set dsp_count "NA"
regexp -line {\|[[:space:]]*CLB LUTs\*?[[:space:]]*\|[[:space:]]*([0-9.]+)} $utilization_text -> lut_count
regexp -line {\|[[:space:]]*CLB Registers[[:space:]]*\|[[:space:]]*([0-9.]+)} $utilization_text -> ff_count
regexp -line {\|[[:space:]]*Block RAM Tile[[:space:]]*\|[[:space:]]*([0-9.]+)} $utilization_text -> bram_count
regexp -line {\|[[:space:]]*DSPs[[:space:]]*\|[[:space:]]*([0-9.]+)} $utilization_text -> dsp_count

set csv [open [file join $output_dir summary.csv] w]
puts $csv "part,top,p,k_par,line_buf,c1_k_par,c2_k_par,c3_k_par,clock_period_ns,wns_ns,clb_luts,clb_registers,bram_tiles,dsps"
puts $csv "$part,$top,$p,$k_par,$line_buf,$c1_k_par,$c2_k_par,$c3_k_par,$clock_ns,$wns,$lut_count,$ff_count,$bram_count,$dsp_count"
close $csv

puts "BENCHMARK_COMPLETE part=$part top=$top P=$p clock_ns=$clock_ns WNS=$wns LUT=$lut_count FF=$ff_count BRAM=$bram_count DSP=$dsp_count out=$output_dir"
