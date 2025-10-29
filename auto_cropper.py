"""
auto_cropper.py
Enhanced book auto-cropper with fallback model learning.

Usage:
    python auto_cropper.py /path/to/images_folder [debug]

Outputs:
    - Creates a folder 'cropped' inside the passed folder
    - Successful initial light-area crops:
        <name>-crop.jpg
        debug_contour_<name>.jpg (if debug enabled)
    - Fallback crops for failed images using learned average sizes:
        <name>-fallback.jpg
        debug_fallback_<name>.jpg (if debug enabled)
    - Prints model statistics for L/R sides
"""

import sys
import os
import cv2
import numpy as np
from statistics import mean

# Minimum acceptable dimensions to consider a crop "valid"
MIN_W, MIN_H = 300, 400


def find_largest_light_rect(img, threshold=200, morph_kernel=5):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_kernel, morph_kernel))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No light area detected")

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    crop = img[y:y+h, x:x+w]
    return crop, (x, y, w, h), largest


def get_side_from_geom(img_w, crop_x, crop_w):
    crop_center = crop_x + crop_w / 2
    return "L" if crop_center < img_w / 2 else "R"


def get_side_from_filename(fname):
    base = os.path.basename(fname).upper()
    if base.startswith("L"):
        return "L"
    if base.startswith("R"):
        return "R"
    return None


def avg(values):
    return mean(values) if values else None


def process_folder(folder_path, debug=False):
    cropped_folder = os.path.join(folder_path, "cropped")
    os.makedirs(cropped_folder, exist_ok=True)

    exts = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
    files = [f for f in os.listdir(folder_path)
             if os.path.splitext(f.lower())[1] in exts]

    if not files:
        print("❌ No images found.")
        return

    print(f"Processing {len(files)} images...")

    successes = {"L": [], "R": []}
    failed_files = []

    # -----------------------------
    # 1️⃣ FIRST PASS - Try normal crop
    # -----------------------------
    for fname in files:
        path = os.path.join(folder_path, fname)
        img = cv2.imread(path)
        if img is None:
            print(f"⚠️  Skipping {fname}: cannot read")
            continue

        img_h, img_w = img.shape[:2]

        try:
            crop, (x, y, w, h), contour = find_largest_light_rect(img)
        except Exception as e:
            print(f"⚠️  Initial detect fail: {fname} → {e}")
            failed_files.append(fname)
            continue

        # Size validation
        if w < MIN_W or h < MIN_H:
            print(f"⚠️  Too small: {fname} ({w}x{h}) => Fail")
            failed_files.append(fname)
            continue

        # ✅ Success!
        side = get_side_from_geom(img_w, x, w)

        successes[side].append({
            "filename": fname,
            "x": x, "y": y, "w": w, "h": h,
            "img_w": img_w, "img_h": img_h
        })

        # save crop
        name, ext = os.path.splitext(fname)
        crop_path = os.path.join(cropped_folder, f"{name}-crop.jpg")
        cv2.imwrite(crop_path, crop)

        if debug:
            debug_img = img.copy()
            cv2.drawContours(debug_img, [contour], -1, (0, 255, 0), 2)
            debug_path = os.path.join(cropped_folder, f"debug_contour_{name}.jpg")
            cv2.imwrite(debug_path, debug_img)

        print(f"✅ Success: {fname} as {side}")

    # -----------------------------
    # 2️⃣ LEARN MODEL
    # -----------------------------
    models = {}
    for side in ("L", "R"):
        data = successes[side]
        if not data:
            continue

        models[side] = {
            "avg_w": avg([d["w"] for d in data]),
            "avg_h": avg([d["h"] for d in data]),
            "avg_x": avg([d["x"] for d in data]),
            "avg_y": avg([d["y"] for d in data]),
        }

    print("\n📊 Learned Model:")
    for side, m in models.items():
        print(f" {side}: "
              f"avg_w={m['avg_w']:.1f}, avg_h={m['avg_h']:.1f}, "
              f"avg_x={m['avg_x']:.1f}, avg_y={m['avg_y']:.1f}")

    # -----------------------------
    # 3️⃣ SECOND PASS - Fallback crop
    # -----------------------------
    fallback_count = 0
    still_failed = []

    for fname in failed_files:
        img = cv2.imread(os.path.join(folder_path, fname))
        if img is None:
            still_failed.append(fname)
            continue

        img_h, img_w = img.shape[:2]
# Determine side from image brightness
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        left_mean = np.mean(gray[:, :int(w * 0.45)])
        right_mean = np.mean(gray[:, int(w * 0.55):])

        side = "L" if left_mean > right_mean else "R"

        if side not in models:
            print(f"❌ No model for detected side {side}, skipping fallback for {fname}")
            still_failed.append(fname)
            continue


        m = models[side]
        x = int(m["avg_x"])
        y = int(m["avg_y"])
        w = int(m["avg_w"])
        h = int(m["avg_h"])

        # clamp to image bounds
        x = max(0, min(img_w - 1, x))
        y = max(0, min(img_h - 1, y))
        w = min(w, img_w - x)
        h = min(h, img_h - y)

        crop = img[y:y+h, x:x+w]
        if crop.size == 0:
            still_failed.append(fname)
            print(f"❌ Fallback failed (empty crop): {fname}")
            continue

        name, _ = os.path.splitext(fname)
        crop_path = os.path.join(cropped_folder, f"{name}-fallback.jpg")
        cv2.imwrite(crop_path, crop)

        if debug:
            debug_img = img.copy()
            cv2.rectangle(debug_img, (x, y), (x+w, y+h), (255, 0, 0), 2)
            debug_path = os.path.join(cropped_folder, f"debug_fallback_{name}.jpg")
            cv2.imwrite(debug_path, debug_img)

        fallback_count += 1
        print(f"🔄 Fallback OK: {fname}")

    # -----------------------------
    # DONE
    # -----------------------------
    print("\n✅ Complete.")
    print("Success:", sum(len(v) for v in successes.values()))
    print("Fallback fixed:", fallback_count)
    print("Total fails:", len(still_failed))
    if still_failed:
        print("Unresolved:", still_failed)


def main():
    if len(sys.argv) < 2:
        print("Usage: python auto_cropper.py /path/to/images_folder [debug]")
        sys.exit(1)

    folder_path = sys.argv[1]
    debug_flag = len(sys.argv) > 2 and sys.argv[2].lower() == "debug"

    if not os.path.isdir(folder_path):
        print(f"❌ Invalid folder: {folder_path}")
        sys.exit(1)

    process_folder(folder_path, debug=debug_flag)


if __name__ == "__main__":
    main()
