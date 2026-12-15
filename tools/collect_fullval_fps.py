#!/usr/bin/env python
"""Collect the full-DanceTrack-val FPS sweep into one table.

Reads the per-sequence FPS lines that track.py only ever prints on stderr (kept
in logs/fullval_batched/<name>.log by the sweep script) plus the TrackEval
abstract.txt that each run writes next to its results. One row per log file, so a
per-track rerun of the same sweep (MOTION_MODEL_TYPE=knet, whose result dirs get a
"-knet" suffix) is picked up alongside the batched ones.

    python tools/collect_fullval_fps.py
    python tools/collect_fullval_fps.py --logs logs/fullval_batched --tracker bytetrack
"""
import argparse
import glob
import os
import re
import statistics

FPS_RE = re.compile(r'fps of seq (\S+): ([0-9.eE+-]+)')
AVG_RE = re.compile(r'average fps: ([0-9.eE+-]+)')
BANK_RE = re.compile(r'mean_tracks_per_predict=([0-9.]+)')


def parse_log(path):
    fps, avg, density = [], None, None
    with open(path, errors='ignore') as f:
        for line in f:
            m = FPS_RE.search(line)
            if m:
                fps.append((m.group(1), float(m.group(2))))
            m = AVG_RE.search(line)
            if m:
                avg = float(m.group(1))
            m = BANK_RE.search(line)
            if m:
                density = float(m.group(1))
    return fps, avg, density


def read_metrics(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        header = f.readline().strip().split(',')
        row = f.readline().strip().split(',')
    return dict(zip(header, row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logs', default='logs/fullval_batched')
    ap.add_argument('--dataset', default='dancetrack-val')
    ap.add_argument('--tracker', default='bytetrack')
    args = ap.parse_args()

    rows = []
    for log in sorted(glob.glob(os.path.join(args.logs, '*.log'))):
        name = os.path.splitext(os.path.basename(log))[0]
        fps, avg, density = parse_log(log)
        csv_dir = os.path.join('results_tracked', args.dataset, args.tracker, name, 'val', 'trackeval')
        met = read_metrics(os.path.join(csv_dir, 'abstract.txt'))
        rows.append((name, len(fps), avg, density, met, fps))

    print('| model | seqs | mean FPS (over seqs) | median FPS | min FPS | mean tracks/frame | '
          'HOTA | DetA | AssA | MOTA | IDF1 | IDSW |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for name, n, avg, density, met, fps in rows:
        vals = [v for _, v in fps]
        med = statistics.median(vals) if vals else float('nan')
        lo = min(vals) if vals else float('nan')
        avg = sum(vals) / len(vals) if vals else float('nan')
        m = met or {}
        print(f'| {name} | {n} | {avg:.2f} | {med:.2f} | {lo:.2f} | '
              f'{"-" if density is None else f"{density:.2f}"} | '
              f'{m.get("HOTA", "-")} | {m.get("DetA", "-")} | {m.get("AssA", "-")} | '
              f'{m.get("MOTA", "-")} | {m.get("IDF1", "-")} | {m.get("IDSW", "-")} |')


if __name__ == '__main__':
    main()
