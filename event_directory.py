import os
import glob

root_dir = '/home/majo/yolov7/runs/detect/testset/old'
cams = ['cam0_results', 'cam1_results', 'cam2_results', 'cam3_results', 'cam4_results']

events = {}

for cam_idx, cam_folder in enumerate(cams):
    cam_path = os.path.join(root_dir, cam_folder)
    cam_name = f'cam{cam_idx}'
    # LOOK IN THE 'labels' SUBFOLDER!
    for label_file in glob.glob(os.path.join(cam_path, 'labels', '*.txt')):
        base = os.path.basename(label_file)
        parts = base.replace('.txt', '').split('_')
        event_id = parts[2]
        with open(label_file, 'r') as f:
            detections = [line.strip() for line in f.readlines()]
        if event_id not in events:
            events[event_id] = {}
        events[event_id][cam_name] = detections

print(f"Events found: {list(events.keys())[:3]}")
print(f"Sample from Event 10001, cam0: {events['10001']['cam0']}")
print(sorted(events.keys()))
