#!/usr/bin/env python3
"""Render saved Vivado values/messages using the BERT report excerpt style.

These are typeset extracts, not screenshots of the Vivado GUI.
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT.parent / 'benchmark_results/lenet_stream_27907eb/scheduler'
MONO = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
SANS = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def panel(width, height, title):
    im = Image.new('RGB', (width, height), '#12252E')
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((1, 1, width-2, height-2), radius=12, fill='#12252E', outline='#4A6B71', width=2)
    d.rounded_rectangle((2, 2, width-3, 52), radius=11, fill='#23404A')
    d.rectangle((2, 37, width-3, 52), fill='#23404A')
    d.text((25, 12), title, font=ImageFont.truetype(SANS, 25), fill='#DCECE9')
    return im, d


def main():
    lines = (REPORTS / 'vivado.log').read_text().splitlines()
    mapping = lines[lines.index('Block RAM: Final Mapping Report'):]
    rows = []
    hierarchy = (REPORTS / 'utilization_hierarchical.rpt').read_text()
    for instance, module in [('u_biases', 'bram__parameterized3'), ('u_weights', 'bram__parameterized2')]:
        fields = next([v.strip() for v in line.split('|')] for line in mapping if line.startswith('|' + module + ':'))
        shape = fields[3].split('(')[0]
        ramb18, ramb36 = int(fields[10]), int(fields[11])
        assert module in hierarchy
        rows.append((instance, shape, ramb36, ramb18))
    assert rows == [('u_biases', '2 x 256', 4, 0), ('u_weights', '40 x 512', 7, 1)]
    im, d = panel(1000, 245, 'Vivado 2022.1  /  Conv2 memory mapping')
    regular = ImageFont.truetype(MONO, 30)
    bold = ImageFont.truetype(MONO.replace('.ttf', '-Bold.ttf'), 30)
    fmt = '{:<10} {:>13} {:>7} {:>7}'
    d.text((28, 68), fmt.format('Instance', 'Depth x width', 'RAMB36', 'RAMB18'), font=bold, fill='#81DDD0')
    d.line((25, 108, 975, 108), fill='#4A6B71', width=2)
    d.rounded_rectangle((18, 115, 979, 166), radius=6, outline='#EAB56C', width=3)
    for y, (name, shape, r36, r18) in zip((122, 184), rows):
        d.text((28, y), fmt.format(name, shape, r36, r18), font=regular, fill='#F1F5F2')
    im.save(ROOT / 'assets/lenet_memory_report_excerpt.png')

    message = next(line for line in lines if line.startswith('INFO: [Synth 8-7082]'))
    quote = 'The depth (1 address bits) is shallow.'
    advice = 'Please use attribute (* ram_style = "distributed" *)'
    assert quote in message and advice in message
    im, d = panel(1400, 110, 'Vivado synthesis log  /  INFO: [Synth 8-7082]')
    font = ImageFont.truetype(MONO, 27)
    d.text((28, 65), quote, font=font, fill='#EAB56C')
    d.text((680, 65), '(* ram_style = "distributed" *)', font=font, fill='#F1F5F2')
    im.save(ROOT / 'assets/lenet_shallow_memory_message.png')


if __name__ == '__main__':
    main()
