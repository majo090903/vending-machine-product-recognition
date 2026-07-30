import os
import cv2
import numpy as np
import random
from glob import glob

# --- CONFIGURATION ---
BG_DIR = "/home/majo/datasets/vending_machine/3.Background_Images/cam0"  # Change for cam0~cam4
PRODUCT_ROOT = "/home/majo/datasets/vending_machine/2.backsub_images_100"
OUTPUT_DIR = "/home/majo/datasets/vending_machine/synth_cam0_output"
N_SYNTH = 2000  # Number of synthetic images to make
MAX_PRODUCTS_PER_IMAGE = 6
MIN_PRODUCTS_PER_IMAGE = 1

os.makedirs(OUTPUT_DIR, exist_ok=True)

product_classes = [
    '0.aunt_jemima_original_syrup', '1.band_aid_clear_strips', '2.bumblebee_albacore',
    '3.cholula_chipotle_hot_sauce', '4.crayola_24_crayons', '5.hersheys_cocoa',
    '6.honey_bunches_of_oats_honey_roasted', '7.honey_bunches_of_oats_with_almonds',
    '8.hunts_sauce', '9.listerine_green', '10.mahatma_rice', '11.white_rain_body_wash',
    '12.pringles_bbq', '13.cheeze_it', '14.hersheys_bar', '15.redbull',
    '16.mom_to_mom_sweet_potato_corn_apple', '17.a1_steak_sauce', '18.jif_creamy_peanut_butter',
    '19.cinnamon_toast_crunch', '20.arm_hammer_baking_soda', '21.dr_pepper', '22.haribo_gold_bears_gummi_candy',
    '23.bulls_eye_bbq_sauce_original', '24.reeses_pieces', '25.clif_crunch_peanut_butter',
    '26.mom_to_mom_butternut_squash_pear', '27.pop_trarts_strawberry', '28.quaker_big_chewy_chocolate_chip',
    '29.spam', '30.coffee_mate_french_vanilla', '31.pepperidge_farm_milk_chocolate_macadamia_cookies',
    '32.kitkat_king_size', '33.snickers', '34.toblerone_milk_chocolate', '35.clif_z_bar_chocolate_chip',
    '36.nature_valley_crunchy_oats_n_honey', '37.ritz_crackers', '38.palmolive_orange',
    '39.crystal_hot_sauce', '40.tapatio_hot_sauce', '41.nabisco_nilla',
    '42.pepperidge_farm_milano_cookies_double_chocolate', '43.campbells_chicken_noodle_soup',
    '44.frappuccino_coffee', '45.chewy_dips_chocolate_chip', '46.chewy_dips_peanut_butter',
    '47.nature_vally_fruit_and_nut', '48.cheerios', '49.lindt_excellence_cocoa_dark_chocolate',
    '50.hersheys_symphony', '51.campbells_chunky_classic_chicken_noodle',
    '52.martinellis_apple_juice', '53.dove_pink', '54.dove_white', '55.david_sunflower_seeds',
    '56.monster_energy', '57.act_ii_butter_lovers_popcorn', '58.coca_cola_bottle', '59.twix'
]

def list_images(folder):
    images = []
    for ext in ('*.jpg', '*.jpeg', '*.png', '*.JPG'):
        images.extend(glob(os.path.join(folder, ext)))
    return images

bg_images = list_images(BG_DIR)
assert len(bg_images) > 0, "No background images found!"

product_image_dict = {}
for cls in product_classes:
    class_folder = os.path.join(PRODUCT_ROOT, cls)
    imgs = list_images(class_folder)
    assert imgs, f"No images found for class {cls}"
    product_image_dict[cls] = imgs

def iou_rect(a, b):
    xA = max(a[0], b[0])
    yA = max(a[1], b[1])
    xB = min(a[2], b[2])
    yB = min(a[3], b[3])
    interArea = max(0, xB-xA) * max(0, yB-yA)
    boxAArea = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    boxBArea = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

def resize_to_fit(bg_img, fg_img, min_scale=0.7, max_scale=1.0, max_area_ratio=0.32):
    h_bg, w_bg = bg_img.shape[:2]
    h_fg, w_fg = fg_img.shape[:2]
    scale = np.random.uniform(min_scale, max_scale)
    target_scale = scale * min(w_bg / w_fg, h_bg / h_fg, 0.6)
    # Reduce further if too large
    while ((h_fg * target_scale) * (w_fg * target_scale)) > (h_bg * w_bg * max_area_ratio):
        target_scale *= 0.9
        if target_scale < 0.4:
            break
    new_size = (int(w_fg * target_scale), int(h_fg * target_scale))
    fg_img = cv2.resize(fg_img, new_size, interpolation=cv2.INTER_AREA)
    return fg_img

def overlay_product(bg_img, fg_img, placed_boxes, max_attempts=40):
    h_bg, w_bg = bg_img.shape[:2]
    h_fg, w_fg = fg_img.shape[:2]
    pad = 10
    if w_bg - w_fg - 2*pad <= 0 or h_bg - h_fg - 2*pad <= 0:
        return fg_img, None, None, None, None
    for _ in range(max_attempts):
        x = np.random.randint(pad, w_bg - w_fg - pad)
        y = np.random.randint(pad, h_bg - h_fg - pad)
        this_box = [x, y, x + w_fg, y + h_fg]
        if not any(iou_rect(this_box, box) > 0.18 for box in placed_boxes):
            return fg_img, x, y, (h_fg, w_fg), this_box
    return fg_img, None, None, None, None

def match_brightness_if_dark(bg_img, fg_img, x, y, thresh=90, alpha=0.6):
    h_fg, w_fg = fg_img.shape[:2]
    bg_crop = bg_img[y:y+h_fg, x:x+w_fg]
    bg_brightness = np.mean(cv2.cvtColor(bg_crop, cv2.COLOR_BGR2GRAY))
    if bg_brightness < thresh:
        fg_gray = cv2.cvtColor(fg_img, cv2.COLOR_BGR2GRAY)
        mask = fg_gray > 10
        prod_brightness = np.mean(fg_gray[mask])
        shift = (bg_brightness - prod_brightness) * alpha
        fg_img_adj = fg_img.astype(np.float32)
        for c in range(3):
            fg_channel = fg_img_adj[..., c]
            fg_channel[mask] = np.clip(fg_channel[mask] + shift, 0, 255)
            fg_img_adj[..., c] = fg_channel
        return fg_img_adj.astype(np.uint8)
    else:
        return fg_img

def paste_product(bg_img, fg_img, x, y):
    h_fg, w_fg = fg_img.shape[:2]
    fg_gray = cv2.cvtColor(fg_img, cv2.COLOR_BGR2GRAY)
    mask = fg_gray > 10
    out = bg_img.copy()
    for c in range(3):
        out[y:y+h_fg, x:x+w_fg, c][mask] = fg_img[..., c][mask]
    h_bg, w_bg = bg_img.shape[:2]
    x_center = (x + w_fg / 2) / w_bg
    y_center = (y + h_fg / 2) / h_bg
    w_norm = w_fg / w_bg
    h_norm = h_fg / h_bg
    return out, (x_center, y_center, w_norm, h_norm)

for i in range(N_SYNTH):
    bg_path = random.choice(bg_images)
    bg_img = cv2.imread(bg_path)
    if bg_img is None:
        continue

    n_products = random.randint(MIN_PRODUCTS_PER_IMAGE, MAX_PRODUCTS_PER_IMAGE)
    selected_classes = random.sample(product_classes, n_products)
    out_img = bg_img.copy()
    yolo_labels = []
    placed_boxes = []
    num_placed = 0

    for cls in selected_classes:
        prod_path = random.choice(product_image_dict[cls])
        fg_img = cv2.imread(prod_path)
        if fg_img is None:
            continue
        fg_img = resize_to_fit(out_img, fg_img)
        fg_img_resized, x, y, shape, rect_box = overlay_product(out_img, fg_img, placed_boxes)
        if shape is None:
            continue
        fg_img_final = match_brightness_if_dark(out_img, fg_img_resized, x, y)
        new_img, box = paste_product(out_img, fg_img_final, x, y)
        if box is not None:
            out_img = new_img
            placed_boxes.append(rect_box)
            class_idx = product_classes.index(cls)
            yolo_labels.append(f"{class_idx} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
            num_placed += 1

    if num_placed < MIN_PRODUCTS_PER_IMAGE:
        continue  # skip images where we couldn't fit even one product

    img_filename = f"synth_cam1_{i:05d}.jpg"
    label_filename = img_filename.replace('.jpg', '.txt')
    cv2.imwrite(os.path.join(OUTPUT_DIR, img_filename), out_img)
    with open(os.path.join(OUTPUT_DIR, label_filename), 'w') as f:
        for line in yolo_labels:
            f.write(line + "\n")

    if (i + 1) % 100 == 0:
        print(f"{i + 1}/{N_SYNTH} synthetic images created.")

print("Done! Check your", OUTPUT_DIR)
