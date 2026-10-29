#!/usr/bin/env python3
"""Compare direct CNN synthesis reports at a common timing-supported clock.

Uses the same complete resource-capacity accounting as the LeNet report tool.
The projected multi-copy array has not been placed/routed or measured on board.
"""
import argparse
import json
from pathlib import Path
from summarize_lenet_stream import summarize

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest',type=Path)
    ap.add_argument('--clock-mhz',type=float,default=80)
    ap.add_argument('--json-out',type=Path)
    args=ap.parse_args()
    if args.clock_mhz<=0:ap.error('clock must be positive')
    rows=[summarize(point,args.manifest.parent) for point in json.loads(args.manifest.read_text())]
    if not rows:ap.error('empty manifest')
    base=rows[0]
    for r in rows:
        r['common_clock_mhz']=args.clock_mhz
        r['supports_common_clock']=r['critical_ns']<=1000/args.clock_mhz
        r['per_core_samples_per_second']=args.clock_mhz*1e6/r['interval_cycles'] if r['supports_common_clock'] else None
        r['chip_samples_per_second']=r['copies']*r['per_core_samples_per_second'] if r['supports_common_clock'] else None
        r['core_cycle_speedup']=base['interval_cycles']/r['interval_cycles']
        r['chip_common_clock_speedup']=(r['copies']/base['copies'])*r['core_cycle_speedup'] if r['supports_common_clock'] and base['critical_ns']<=1000/args.clock_mhz else None
    if args.json_out:args.json_out.write_text(json.dumps(rows,indent=2)+'\n')
    print(f'| Design | First / interval cycles | LUT | FF | BRAM | DSP | WNS ns at 100 MHz | Critical ns | Est. Fmax MHz | Copies / limit | Chip samples/s at {args.clock_mhz:g} MHz | Chip speedup |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|')
    for r in rows:
        u={k:v['used'] for k,v in r['resources'].items()}
        rate=f"{r['chip_samples_per_second']:,.0f}" if r['chip_samples_per_second'] is not None else 'misses timing'
        speed=f"{r['chip_common_clock_speedup']:.3f}×" if r['chip_common_clock_speedup'] is not None else 'n/a'
        print(f"| {r['name']} | {r['first_cycles']:,} / {r['interval_cycles']:,} | {u['LUT']:,.0f} | {u['FF']:,.0f} | {u['BRAM']:g} | {u['DSP']:g} | {r['wns_ns']:+.3f} | {r['critical_ns']:.3f} | {r['fmax_est_mhz']:.2f} | {r['copies']} / {r['limiting']} | {rate} | {speed} |")

if __name__=='__main__':main()
