#!/usr/bin/env python3
"""Render selected, unchanged values from a saved Vivado hierarchy report.

This is a readable report excerpt, not a capture of the Vivado GUI. The source
is an earlier pre-sharing BERT revision, not the adjacent comparison in the deck.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "benchmark_results/transformers_20261031_current/bert/utilization_hierarchical.rpt"
OUTPUT = ROOT / "assets/bert_layernorm_report_excerpt.png"


def report_row(lines, instance):
    for line in lines:
        fields = [field.strip() for field in line.split("|")]
        if len(fields) >= 12 and fields[1] == instance:
            return fields[1], fields[2], fields[3], fields[11]
    raise ValueError(f"Missing report instance: {instance}")


def main():
    lines = SOURCE.read_text().splitlines()
    rows = [report_row(lines, name) for name in ("u_ln", "u_ln1", "u_ln2")]
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
    regular = ImageFont.truetype(font_path, 27)
    bold = ImageFont.truetype(font_path.replace("SansMono.ttf", "SansMono-Bold.ttf"), 27)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 23)

    im = Image.new("RGB", (1400, 270), "#12252E")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((1, 1, 1398, 268), radius=12, fill="#12252E", outline="#4A6B71", width=2)
    d.rounded_rectangle((2, 2, 1397, 52), radius=11, fill="#23404A")
    d.rectangle((2, 37, 1397, 52), fill="#23404A")
    d.text((27, 12), "Vivado 2022.1  /  BERT hierarchy  /  earlier pre-sharing revision", font=small, fill="#DCECE9")
    d.text((34, 69), f"{'Instance':<20} {'Module':<23} {'Total LUTs':>10} {'DSP':>6}", font=bold, fill="#81DDD0")
    d.line((30, 107, 1368, 107), fill="#4A6B71", width=2)
    d.rounded_rectangle((19, 113, 1107, 252), radius=6, outline="#EAB56C", width=3)
    for y, (instance, module, luts, dsp) in zip((120, 163, 206), rows):
        short_module = module if len(module) <= 23 else module[:20] + "..."
        d.text((34, y), f"{instance:<20} {short_module:<23} {int(luts):>10,} {int(dsp):>6,}", font=regular,
               fill="#F1F5F2")
    d.text((1130, 152), "3 separate", font=small, fill="#EAB56C")
    d.text((1130, 183), "instances", font=small, fill="#EAB56C")
    OUTPUT.parent.mkdir(exist_ok=True)
    im.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
