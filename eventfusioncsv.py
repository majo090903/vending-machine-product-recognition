import os, glob
from collections import Counter
import pandas as pd

# 1. paths
excel_path = '/home/majo/yolov7/runs/detect/testset/60_product_prices_usd (2).xlsx'
root_dir   = '/home/majo/yolov7/runs/detect/testset/old'
cam_dirs   = ['cam0_results','cam1_results','cam2_results','cam3_results','cam4_results']

# 2. Excel → class→name, name→price
df = pd.read_excel(excel_path)
CLASS2NAME = dict(zip(df['Class Number'], df['Product Name']))
PRICE      = dict(zip(df['Product Name'], df['Price (USD)']))

# 3. load YOLO label files into events dict
def parse_line(line):
    p = line.split()
    cls = int(float(p[0]))
    return cls

events = {}  # event_id → camX → [cls,…]
for idx,folder in enumerate(cam_dirs):
    cam = f'cam{idx}'
    for lab in glob.glob(os.path.join(root_dir, folder, 'labels', '*.txt')):
        eid = os.path.basename(lab).split('_')[2]   # 10001 …
        with open(lab) as fh:
            clses = [parse_line(l.strip()) for l in fh if l.strip()]
        events.setdefault(eid, {})[cam] = clses

event_ids = sorted(events, key=int)

# 4. build inventory per event (Cam-2 dominates rule)
rows = []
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

    # for this event, add every product as a CSV row
    for name in sorted(counts):
        cnt = counts[name]
        price = PRICE.get(name, 0)
        total = cnt * price
        rows.append({
            '상품명': name,
            '이벤트번호': int(eid),
            '재고수량': cnt,
            '총액': total
        })

# 5. Write as CSV
csv_file = 'event_inventory_cam2dominates.csv'
pd.DataFrame(rows)[['상품명','이벤트번호','재고수량','총액']].to_csv(csv_file, index=False, encoding='utf-8-sig')
print(f'✓  CSV 저장됨: {csv_file}')
