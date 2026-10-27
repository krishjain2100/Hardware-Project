# Batch-mode Vivado synthesis benchmark for unified_accelerator_top.
#
# Usage from the repository root:
#   vivado -mode batch -source system_verilog/vivado/benchmark_synth.tcl \
#     -tclargs <fpga_part> <P> <clock_period_ns> <output_directory>

if {$argc != 4} {
    puts stderr "Usage: benchmark_synth.tcl <fpga_part> <P> <clock_period_ns> <output_directory>"
    exit 2
}

set part       [lindex $argv 0]
set p          [lindex $argv 1]
set clock_ns   [lindex $argv 2]
set output_dir [file normalize [lindex $argv 3]]
set repo_root  [file normalize [file join [file dirname [info script]] ../..]]
set rtl_dir    [file join $repo_root system_verilog rtl]
set include_dir [file join $repo_root system_verilog include]

file mkdir $output_dir
cd $repo_root

set rtl_sources [glob -nocomplain [file join $rtl_dir *.sv]]
if {[llength $rtl_sources] == 0} {
    puts stderr "No SystemVerilog sources found in $rtl_dir"
    exit 2
}

read_verilog -sv $rtl_sources
set_property include_dirs [list $include_dir] [current_fileset]
synth_design -top unified_accelerator_top -part $part -generic P=$p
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

set lut_count "NA"
set ff_count "NA"
set bram_count "NA"
set dsp_count "NA"
regexp -line {\|[[:space:]]*CLB LUTs\*?[[:space:]]*\|[[:space:]]*([0-9.]+)} $utilization_text -> lut_count
regexp -line {\|[[:space:]]*CLB Registers[[:space:]]*\|[[:space:]]*([0-9.]+)} $utilization_text -> ff_count
regexp -line {\|[[:space:]]*Block RAM Tile[[:space:]]*\|[[:space:]]*([0-9.]+)} $utilization_text -> bram_count
regexp -line {\|[[:space:]]*DSPs[[:space:]]*\|[[:space:]]*([0-9.]+)} $utilization_text -> dsp_count

set csv_path [file join $output_dir summary.csv]
set csv [open $csv_path w]
puts $csv "part,p,clock_period_ns,wns_ns,clb_luts,clb_registers,bram_tiles,dsps"
puts $csv "$part,$p,$clock_ns,$wns,$lut_count,$ff_count,$bram_count,$dsp_count"
close $csv

puts "BENCHMARK_COMPLETE part=$part P=$p clock_ns=$clock_ns WNS=$wns LUT=$lut_count FF=$ff_count BRAM=$bram_count DSP=$dsp_count out=$output_dir"
