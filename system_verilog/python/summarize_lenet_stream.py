#!/usr/bin/env python3
"""Resource-arithmetic throughput bounds from direct full-top Vivado reports.

Input: JSON list of {name, report_dir, interval_cycles, first_cycles,
interval_evidence}. Paths are relative to the manifest. Output JSON and Markdown
include every resource limit; this is not a physical multicopy implementation.
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

RESOURCES = {
    'LUT': 'CLB LUTs', 'FF': 'CLB Registers', 'BRAM': 'Block RAM Tile',
    'DSP': 'DSPs', 'LUT_memory': 'LUT as Memory', 'CARRY8': 'CARRY8',
    'F7': 'F7 Muxes', 'F8': 'F8 Muxes', 'F9': 'F9 Muxes', 'URAM': 'URAM',
}


def summarize(point, root):
    report_dir = root / point['report_dir']
    text = (report_dir / 'utilization.rpt').read_text()
    resources = {}
    for name, label in RESOURCES.items():
        match = re.search(r'^\|\s*' + re.escape(label) + r'\*?\s*\|([^\n]+)', text, re.M)
        if match is None:
            raise ValueError(f'{report_dir}: missing resource {label}')
        cells = [c.strip() for c in match.group(1).split('|')]
        used, available = float(cells[0]), int(cells[3])
        resources[name] = dict(used=used, available=available,
                               copies=math.floor(available / used) if used else None)
    limits = [v['copies'] for v in resources.values() if v['copies'] is not None]
    copies = min(limits)
    limiting = ','.join(k for k, v in resources.items() if v['copies'] == copies)
    with (report_dir / 'summary.csv').open() as f:
        summary = next(csv.DictReader(f))
    period, wns = float(summary['clock_period_ns']), float(summary['wns_ns'])
    critical = period - wns
    interval = float(point['interval_cycles'])
    if interval <= 0 or critical <= 0:
        raise ValueError('Invalid measured interval or critical path')
    return dict(**point, resources=resources, copies=copies, limiting=limiting,
                wns_ns=wns, critical_ns=critical, fmax_est_mhz=1000 / critical,
                chip_ips_100mhz=copies * 1e8 / interval if wns >= 0 and period == 10 else None,
                chip_ips_est_fmax=copies * 1e9 / critical / interval)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest', type=Path)
    ap.add_argument('--json-out', type=Path)
    args = ap.parse_args()
    rows = [summarize(p, args.manifest.parent) for p in json.loads(args.manifest.read_text())]
    if args.json_out:
        args.json_out.write_text(json.dumps(rows, indent=2) + '\n')
    print('| Design | First / interval cycles | LUT | FF | BRAM | DSP | WNS ns | Critical ns | Est. MHz | Copies / limit | Chip images/s at 100 MHz | Chip images/s at est. Fmax |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|')
    for row in rows:
        used = {k: v['used'] for k, v in row['resources'].items()}
        fixed = f"{row['chip_ips_100mhz']:,.0f}" if row['chip_ips_100mhz'] is not None else 'misses timing'
        print(f"| {row['name']} | {row['first_cycles']} / {row['interval_cycles']} | "
              f"{used['LUT']:,.0f} | {used['FF']:,.0f} | {used['BRAM']:g} | {used['DSP']:g} | "
              f"{row['wns_ns']:+.3f} | {row['critical_ns']:.3f} | {row['fmax_est_mhz']:.2f} | "
              f"{row['copies']} / {row['limiting']} | {fixed} | {row['chip_ips_est_fmax']:,.0f} |")


if __name__ == '__main__':
    main()
