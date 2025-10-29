"""
auto_cropper.py
Batch crop largest light rectangles from all images in a folder.
Usage:
    python auto_cropper.py /path/to/images_folder

Outputs:
    - Creates a folder 'cropped' inside the passed folder
    - For each image:
        - largest_light_crop_<original_name>.jpg
        - debug_contour_<original_name>.jpg
"""

import sys
import os
import cv2
import numpy as np

def find_largest_light_rect(img, threshold=200, morph_kernel=5):
    """
    img: BGR input image
    threshold: pixel intensity threshold for light areas (0-255)
    morph_kernel: size of morphological kernel to clean up mask
    returns: cropped image containing largest light rectangle, contour points
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # threshold for light areas
    _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_kernel, morph_kernel))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No light area detected")

    # select largest contour by area
    largest = max(contours, key=cv2.contourArea)

    # axis-aligned bounding box crop
    x, y, w, h = cv2.boundingRect(largest)
    crop = img[y:y+h, x:x+w]

    return crop, largest

def process_folder(folder_path, debug=False):
    # create cropped folder
    cropped_folder = os.path.join(folder_path, "cropped")
    os.makedirs(cropped_folder, exist_ok=True)

    # supported image extensions
    exts = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]

    files = [f for f in os.listdir(folder_path)
             if os.path.splitext(f.lower())[1] in exts]

    if not files:
        print("❌ No images found in folder:", folder_path)
        return

    print(f"Processing {len(files)} images...")

    for fname in files:
        path = os.path.join(folder_path, fname)
        img = cv2.imread(path)
        if img is None:
            print(f"⚠️  Skipping {fname}: failed to read")
            continue
        try:
            crop, contour = find_largest_light_rect(img)
        except Exception as e:
            print(f"⚠️  Skipping {fname}: {e}")
            continue

        # save cropped image
        name, ext = os.path.splitext(fname)
        crop_path = os.path.join(cropped_folder, f"{name}-crop.jpg")
        cv2.imwrite(crop_path, crop)

        # save debug overlay
        if debug:
            debug_img = img.copy()
            cv2.drawContours(debug_img, [contour], -1, (0, 255, 0), 2)
            debug_path = os.path.join(cropped_folder, f"debug_contour_{name}.jpg")
            cv2.imwrite(debug_path, debug_img)

        print(f"✅ {fname} → cropped saved" + (", debug saved" if debug else ""))

    print("✅ All done. Outputs in:", cropped_folder)


def main():
    if len(sys.argv) < 2:
        print("Usage: python auto_cropper.py /path/to/images_folder")
        sys.exit(1)

    folder_path = sys.argv[1]
    debug_flag = len(sys.argv) > 2 and sys.argv[2].lower() == "debug"
    if not os.path.isdir(folder_path):
        print(f"❌ Not a valid folder: {folder_path}")
        sys.exit(1)

    process_folder(folder_path, debug=debug_flag)


if __name__ == "__main__":
    main()
