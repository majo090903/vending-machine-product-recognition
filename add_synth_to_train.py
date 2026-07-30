import os
from glob import glob

# ======== CONFIGURATION ========
# Absolute path to your train.txt file (edit if needed)
train_txt_path = '/home/majo/yolov7/data/train.txt'

# List of synthetic image folders to add
synth_dirs = [
    '/home/majo/datasets/vending_machine/synth_cam0_output',
    '/home/majo/datasets/vending_machine/synth_cam1_output',
    '/home/majo/datasets/vending_machine/synth_cam2_output',
    '/home/majo/datasets/vending_machine/synth_cam3_output',
    '/home/majo/datasets/vending_machine/synth_cam4_output',
    '/home/majo/datasets/vending_machine/synth_fractal_output'  # <-- add or remove dirs as needed
]

# Image extensions to include
img_exts = ['.jpg', '.jpeg', '.png']

# ======== LOAD EXISTING TRAIN DATA ========
with open(train_txt_path, 'r') as f:
    original_paths = set(line.strip() for line in f if line.strip())

print(f'Loaded {len(original_paths)} original image paths from train.txt')

# ======== FIND SYNTHETIC IMAGES ========
new_paths = set()
for synth_dir in synth_dirs:
    for ext in img_exts:
        for img in glob(os.path.join(synth_dir, '*' + ext)):
            img_abs = os.path.abspath(img)
            if img_abs not in original_paths:
                new_paths.add(img_abs)
print(f'Found {len(new_paths)} synthetic images to add')

# ======== UPDATE TRAIN.TXT ========
all_paths = list(original_paths) + list(new_paths)

with open(train_txt_path, 'w') as f:
    for img_path in all_paths:
        f.write(img_path + '\n')
print(f'Wrote {len(all_paths)} total image paths to {train_txt_path}')
