#!/usr/bin/env bash
# User-facing inference uses trained weights. Synthetic vectors are explicit.
set -euo pipefail
cd "$(dirname "$0")/.."
export P=${P:-16} C1_K_PAR=${C1_K_PAR:-3} C2_K_PAR=${C2_K_PAR:-6}
wavs=()
while (($#)); do
  case "$1" in
    -p|--p) export P=${2:?missing P}; shift 2 ;;
    --c1-kpar) export C1_K_PAR=${2:?missing factor}; shift 2 ;;
    --c2-kpar) export C2_K_PAR=${2:?missing factor}; shift 2 ;;
    --synthetic) shift; exec bash system_verilog/run_audio_regression.sh -p "$P" --c1-kpar "$C1_K_PAR" --c2-kpar "$C2_K_PAR" "$@" ;;
    -h|--help) echo 'Usage: bash system_verilog/run_audio_cnn.sh [-p P] [--c1-kpar K] [--c2-kpar K] sample1.wav [sample2.wav ...]'; exit 0 ;;
    -*) echo "Unknown option: $1" >&2; exit 2 ;;
    *) wavs+=("$1"); shift ;;
  esac
done
if ((${#wavs[@]}==0)); then
  echo 'Supply one or more WAV paths; see --help. For synthetic regression use --synthetic.' >&2
  exit 2
fi
exec bash system_verilog/run_audio_stream.sh "${wavs[@]}"
