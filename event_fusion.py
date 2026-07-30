#!/usr/bin/env python3
# event_fusion.py  –  Cam-2 dominates + price log

import os, glob
from collections import Counter
import pandas as pd
import numpy as np

# ─── 1. paths (edit if needed) ─────────────────────────────────────────────
excel_path = '/home/majo/yolov7/runs/detect/testset/60_product_prices_usd (2).xlsx'
root_dir   = '/home/majo/yolov7/runs/detect/testset/old'
cam_dirs   = ['cam0_results','cam1_results','cam2_results','cam3_results','cam4_results']
# ───────────────────────────────────────────────────────────────────────────

# ─── 2. Excel → class→name,  name→price ───────────────────────────────────
df = pd.read_excel(excel_path)
CLASS2NAME = dict(zip(df['Class Number'], df['Product Name']))
PRICE      = dict(zip(df['Product Name'], df['Price (USD)']))

# ─── 3. load YOLO label files into events dict ────────────────────────────
def parse_line(line):
    p = line.split()
    cls = int(float(p[0]))
    cx, cy, w, h = map(float, p[1:5])        # confidence not used here
    return cls

events = {}                                      # event_id → camX → [cls,…]
for idx,folder in enumerate(cam_dirs):
    cam = f'cam{idx}'
    for lab in glob.glob(os.path.join(root_dir, folder, 'labels', '*.txt')):
        eid = os.path.basename(lab).split('_')[2]                # 10001 …
        with open(lab) as fh:
            clses = [parse_line(l.strip()) for l in fh if l.strip()]
        events.setdefault(eid, {})[cam] = clses

event_ids = sorted(events, key=int)

# ─── 4. build inventory per event (Cam-2 dominates rule) ──────────────────
inventory = {}          # eid → Counter{name:count}

for eid in event_ids:
    cam2_classes = events[eid].get('cam2', [])
    cam2_names   = [CLASS2NAME[c] for c in cam2_classes]
    counts = Counter(cam2_names)               # start with every Cam2 product

    # side cameras may add ONE instance per class if Cam2 had zero
    side_cams = [c for c in events[eid] if c != 'cam2']
    for cam in side_cams:
        for cls in events[eid][cam]:
            name = CLASS2NAME[cls]
            if counts[name] == 0:              # Cam2 never saw this class
                counts[name] = 1               # add exactly one
    inventory[eid] = counts

# ─── 5. write human-readable log with diffs & prices ──────────────────────
out_file = 'event_inventory_cam2dominates.txt'
with open(out_file,'w',encoding='utf-8') as f:
    prev = None
    for eid in event_ids:
        cur = inventory[eid]

        # inventory block
        f.write(f"Event:{eid}s:\n")
        f.write("Item in stock :\n")
        for name in sorted(cur):
            f.write(f"{name} x{cur[name]} (unit ${PRICE.get(name,0):.2f})\n")
        f.write("\n")

        # diff block
        if prev:
            outs  = {k: prev[k]-cur.get(k,0) for k in prev if prev[k]>cur.get(k,0)}
            ins   = {k: cur[k]-prev.get(k,0) for k in cur  if cur[k]>prev.get(k,0)}

            total_out = sum(v*PRICE.get(k,0) for k,v in outs.items())
            total_in  = sum(v*PRICE.get(k,0) for k,v in ins.items())

            for k,v in sorted(ins.items()):
                f.write(f"Item In :{k} x{v} (${PRICE.get(k,0):.2f} ea, total ${v*PRICE.get(k,0):.2f})\n")
            for k,v in sorted(outs.items()):
                f.write(f"Item Out:{k} x{v} (${PRICE.get(k,0):.2f} ea, total ${v*PRICE.get(k,0):.2f})\n")
            if outs:
                f.write(f"Total Out Value : ${total_out:.2f}\n")
            if ins:
                f.write(f"Total In  Value : ${total_in:.2f}\n")
            f.write("\n")

        prev = cur.copy()

print(f"✓  Log written to  {out_file}")
