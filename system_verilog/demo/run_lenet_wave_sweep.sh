#!/usr/bin/env bash
# Five self-checking LeNet stream traces. Run from any directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RESULT_DIR=system_verilog/out/lenet_wave_sweep
export WAVE=1

# Hold reduction parallelism and slot count fixed while changing lane width.
for p in 4 8 16; do
  bash system_verilog/run_lenet_stream.sh "$p" 8 3 4
done

# Hold P=8 and three slots fixed while reducing per-layer work per cycle.
C1_K_PAR=5 C2_K_PAR=8 C3_K_PAR=3 bash system_verilog/run_lenet_stream.sh 8 8 3 4
C1_K_PAR=5 C2_K_PAR=8 C3_K_PAR=2 bash system_verilog/run_lenet_stream.sh 8 8 3 4

python3 - <<'PY'
from pathlib import Path
import re
out = Path('system_verilog/out/lenet_wave_sweep')
print('\nP / K factors / first image / mean interval / pass')
for path in sorted(out.glob('*/simulation.log')):
    match = re.search(r'^PASS stream .*$', path.read_text(), re.M)
    if not match:
        raise SystemExit(f'No PASS line in {path}')
    fields = dict(re.findall(r'(\w+)=([^ ]+)', match.group()))
    print(fields['P'], fields['K'], fields['first'], fields['interval_mean'], path.parent / 'stream.fst')
PY
