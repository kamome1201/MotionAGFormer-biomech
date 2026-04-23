#!/usr/bin/env python3
import argparse
import re
from pathlib import Path
import pandas as pd

HEADER_RE = re.compile(r'^(baseline|proposal)\s+ratio=([0-9.]+),\s*win=([0-9]+)')
FLOAT_RE = re.compile(r'([0-9]+(?:\.[0-9]+)?)')

def extract_value(line: str) -> float:
    m = FLOAT_RE.search(line.split(':')[-1])
    if not m:
        raise ValueError(f'Could not parse numeric value from line: {line}')
    return float(m.group(1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    lines = Path(args.input).read_text(encoding='utf-8', errors='ignore').splitlines()
    rows = []
    current = None

    for line in lines:
        m = HEADER_RE.match(line.strip())
        if m:
            model = 'baseline' if m.group(1) == 'baseline' else 'proposal_vabone'
            current = {
                'mask_ratio': float(m.group(2)),
                'window_len': int(m.group(3)),
                'model': model,
            }
            rows.append(current)
            continue

        if current is None:
            continue

        s = line.strip()
        if s.startswith('Overall MPJPE:'):
            current['overall_mpjpe'] = extract_value(s)
        elif s.startswith('Overall P-MPJPE:'):
            current['overall_pmpjpe'] = extract_value(s)
        elif s.startswith('Overall Acc. error:'):
            current['acc_error'] = extract_value(s)
        elif s.startswith('Occluded-joint MPJPE:'):
            current['occluded_mpjpe'] = extract_value(s)
        elif s.startswith('Visible-joint MPJPE:'):
            current['visible_mpjpe'] = extract_value(s)

    df = pd.DataFrame(rows)
    wanted = [
        'mask_ratio', 'window_len', 'model',
        'overall_mpjpe', 'overall_pmpjpe', 'acc_error',
        'occluded_mpjpe', 'visible_mpjpe'
    ]
    df = df.reindex(columns=wanted)
    df = df.sort_values(['mask_ratio', 'window_len', 'model']).reset_index(drop=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f'Saved CSV to {args.output}')
    print(df)

if __name__ == '__main__':
    main()
