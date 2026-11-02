#!/usr/bin/env bash
set -euo pipefail
cd "${SUBMISSION_ROOT:-$(dirname "$0")/../../submission}"
folders=(unused 01_MLP_FashionMNIST 02_LeNet_MNIST 03_DSCNN_SpeechCommands 04_BERT_SST2 05_GPT_TinyStories 06_LeNet_PK_Sweep 07_Unified_Accelerator)
scenario=${1:-all}
if [[ $scenario == all ]]; then selected=(1 2 3 4 5 6 7)
elif [[ $scenario =~ ^[1-7]$ ]]; then selected=("$scenario")
else echo 'Scenario must be 1..7 or all' >&2; exit 2; fi
for i in "${selected[@]}"; do
 "${PYTHON:-python3}" "${folders[$i]}/Python/inference.py"
done
