#!/usr/bin/env python3
# gputime_weights.py OUT_CSV RUN_OUT_TXT... [--tmin 70] [--names NAMES_TSV --names-out FILE]
# Builds per-program GPU weights (ms per frame) from the emulator's KYTY_GPU_TIMING report lines.
#  - "[gpu-time-total-top]" lines (top 20 over windows t >= tmin, last report wins) are exact.
#  - "[gpu-time-top]" lines (top 10 per 5 s window) are frame-weighted over all windows t >= tmin of
#    all runs; a program missing from a window's top 10 counts 0 there, so these are LOWER bounds.
# Output CSV: hash,kind,ms_per_frame,calls_per_frame,source   (source = total | windows)
# Program names (title-identifying) go only to --names-out, never into OUT_CSV.
import re, sys, collections
args = sys.argv[1:]
tmin = 70.0; names_path = None; names_out = None
if '--tmin' in args: i = args.index('--tmin'); tmin = float(args[i+1]); del args[i:i+2]
if '--names' in args: i = args.index('--names'); names_path = args[i+1]; del args[i:i+2]
if '--names-out' in args: i = args.index('--names-out'); names_out = args[i+1]; del args[i:i+2]
out_csv, runs = args[0], args[1:]
win_re = re.compile(r'\[gpu-time\] t=(\d+) secs=[\d.]+ frames=(\d+) ')
top_re = re.compile(r'\[gpu-time-top\] t=(\d+) #\d+ ([0-9a-f]{16}) (\w+) ([\d.]+) ms/f \([\d.]+% of guest\) n=([\d.]+)/f avg=[\d.]+us (.*)')
tot_re = re.compile(r'\[gpu-time-total-top\] t=(\d+) #\d+ ([0-9a-f]{16}) (\w+) ([\d.]+) ms/f n=([\d.]+)/f avg=[\d.]+us (.*)')
win_sum = collections.defaultdict(float); calls_sum = collections.defaultdict(float)
kind = {}; label = {}; frames_total = 0; total = {}
for run in runs:
    frames = {}; last_tot_t = -1; tot_run = {}
    for l in open(run, errors='replace'):
        m = win_re.match(l)
        if m and float(m[1]) >= tmin: frames[int(m[1])] = int(m[2]); continue
        m = top_re.match(l)
        if m and float(m[1]) >= tmin and int(m[1]) in frames:
            f = frames[int(m[1])]; h = m[2]
            win_sum[h] += float(m[4]) * f; calls_sum[h] += float(m[5]) * f
            kind[h] = m[3]; label[h] = m[6].strip(); continue
        m = tot_re.match(l)
        if m:
            t = int(m[1])
            if t != last_tot_t: tot_run = {}; last_tot_t = t
            tot_run[m[2]] = (m[3], float(m[4]), float(m[5])); label[m[2]] = m[6].strip()
    frames_total += sum(frames.values())
    for h, v in tot_run.items():
        total[h] = v
rows = {}
for h, s in win_sum.items():
    rows[h] = (kind[h], s / max(frames_total, 1), calls_sum[h] / max(frames_total, 1), 'windows')
for h, (k, ms, n) in total.items():
    rows[h] = (k, ms, n, 'total')
with open(out_csv, 'w') as f:
    f.write('hash,kind,ms_per_frame,calls_per_frame,source\n')
    for h, (k, ms, n, src) in sorted(rows.items(), key=lambda kv: -kv[1][1]):
        f.write(f'{h},{k},{ms:.3f},{n:.2f},{src}\n')
if names_out:
    names = {}
    if names_path:
        for l in open(names_path, errors='replace'):
            p = l.rstrip('\n').split('\t')
            if len(p) >= 2: names[p[0].lower()] = p[1]
    with open(names_out, 'w') as f:
        for h in rows:
            f.write(f'{h}\t{names.get(h, label.get(h, "?"))}\n')
print(f'{len(rows)} programs, {frames_total} frames', file=sys.stderr)
