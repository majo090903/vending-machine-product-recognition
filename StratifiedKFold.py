import os
import glob
import numpy as np
from sklearn.model_selection import StratifiedKFold

data_dir = '/home/majo/datasets/vending_machine/1.competition_trainset/1_dataset'
img_exts = ['.jpg', '.jpeg', '.png']

all_images = []
all_labels = []

for fname in os.listdir(data_dir):
    if not any(fname.lower().endswith(ext) for ext in img_exts):
        continue
    img_path = os.path.join(data_dir, fname)
    label_path = os.path.splitext(img_path)[0] + '.txt'
    if not os.path.exists(label_path):
        continue
    # 첫 줄의 클래스 인덱스 추출
    with open(label_path, 'r') as f:
        first_line = f.readline().strip()
        if not first_line:
            continue
        class_idx = int(first_line.split()[0])
    all_images.append(os.path.abspath(img_path))
    all_labels.append(class_idx)

all_images = np.array(all_images)
all_labels = np.array(all_labels)

# Stratified split (1회, n_splits=5 중 첫 fold)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, val_idx = next(skf.split(all_images, all_labels))
train_images = all_images[train_idx]
val_images = all_images[val_idx]

with open('train.txt', 'w') as f:
    for img_path in train_images:
        f.write(img_path + '\n')

with open('val.txt', 'w') as f:
    for img_path in val_images:
        f.write(img_path + '\n')

print(f'train: {len(train_images)}, val: {len(val_images)}')
