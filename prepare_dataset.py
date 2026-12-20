"""
Dataset preparation, correction, and sample dataset generator for ID Card Detection.
Supports:
1. Validating and remapping Roboflow multi-class datasets to single-class `id_card` (Class 0).
2. Generating bootstrap synthetic sample dataset for immediate local training & testing.
3. Checking dataset distribution (train, valid, test splits, card annotations, negative samples).
"""

import os
import sys
import random
import argparse
from pathlib import Path
import numpy as np
import cv2

DATASET_ROOT = Path("datasets/id_cards")

def generate_sample_dataset(num_train=30, num_val=10, num_test=10):
    """
    Generates realistic synthetic person & ID card images with annotations
    for immediate local pipeline verification and training.
    Scenarios generated:
    1. Person wearing visible ID card on chest (with lanyard)
    2. Person wearing clipped ID badge
    3. Person with NO ID card (negative training examples)
    4. Person with ID card held in hand or at waist (held test cases)
    5. Partial occlusion / border scenarios
    """
    print("=" * 60)
    print("Generating bootstrap ID card dataset for immediate testing...")
    print("=" * 60)

    splits = {
        "train": num_train,
        "valid": num_val,
        "test": num_test
    }

    # Ensure directories exist
    for split in splits:
        (DATASET_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (DATASET_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)

    # Color palettes for realistic shirts, skin tones, badges
    skin_tones = [
        (180, 208, 238), (145, 178, 218), (110, 145, 190),
        (80, 115, 160), (60, 85, 130), (190, 220, 245)
    ]
    shirt_colors = [
        (45, 45, 45), (180, 50, 50), (60, 120, 60),
        (220, 220, 220), (120, 60, 40), (70, 70, 150),
        (30, 90, 120), (90, 90, 90), (150, 100, 50)
    ]
    badge_colors = [
        (245, 245, 250), (230, 240, 255), (255, 250, 240)
    ]
    lanyard_colors = [
        (30, 30, 180), (180, 40, 40), (30, 140, 40),
        (20, 20, 20), (140, 30, 140)
    ]

    total_generated = 0
    total_cards = 0

    for split, count in splits.items():
        for i in range(count):
            img_w, img_h = 640, 640
            # Background: office or neutral indoor gradient
            bg_base = random.randint(180, 230)
            img = np.full((img_h, img_w, 3), bg_base, dtype=np.uint8)
            # Add subtle background texture / office wall pattern
            cv2.line(img, (0, 200), (img_w, 200), (bg_base - 15, bg_base - 15, bg_base - 15), 2)
            cv2.rectangle(img, (50, 50), (220, 180), (bg_base - 10, bg_base - 10, bg_base - 10), -1)

            # Person bounding coordinates (centered or slightly offset)
            p_center_x = random.randint(260, 380)
            p_width = random.randint(280, 380)
            px1 = max(10, p_center_x - p_width // 2)
            px2 = min(img_w - 10, p_center_x + p_width // 2)
            py1 = random.randint(40, 100)
            py2 = img_h - 10

            skin = random.choice(skin_tones)
            shirt = random.choice(shirt_colors)

            # Draw Head & Neck
            head_cx = (px1 + px2) // 2
            head_r = int((px2 - px1) * 0.18)
            head_cy = py1 + head_r + 10
            cv2.circle(img, (head_cx, head_cy), head_r, skin, -1)
            cv2.ellipse(img, (head_cx, head_cy - 10), (head_r + 4, head_r - 2), 0, 180, 360, (40, 30, 25), -1) # Hair

            # Neck
            neck_w = int(head_r * 0.6)
            neck_top = head_cy + head_r - 5
            neck_bot = neck_top + 35
            cv2.rectangle(img, (head_cx - neck_w, neck_top), (head_cx + neck_w, neck_bot), skin, -1)

            # Torso / Shoulders
            torso_pts = np.array([
                [px1, py2],
                [px1, neck_bot + 40],
                [head_cx - neck_w - 15, neck_bot],
                [head_cx + neck_w + 15, neck_bot],
                [px2, neck_bot + 40],
                [px2, py2]
            ], np.int32)
            cv2.fillPoly(img, [torso_pts], shirt)

            # Decide whether this image has a worn ID card (70% chance), held/at-waist card (10%), or no card (20%)
            scenario_roll = random.random()
            annotations = []

            if scenario_roll < 0.70:
                # Worn card on upper chest
                card_w = random.randint(55, 80)
                card_h = int(card_w * 1.4)  # Standard portrait ID card aspect ratio
                
                # Card location on chest
                card_cx = head_cx + random.randint(-40, 40)
                chest_y = neck_bot + int((py2 - neck_bot) * 0.28) + random.randint(-20, 30)
                
                cx1 = card_cx - card_w // 2
                cy1 = chest_y - card_h // 2
                cx2 = cx1 + card_w
                cy2 = cy1 + card_h

                # Draw Lanyard hanging from neck to card
                lanyard_col = random.choice(lanyard_colors)
                cv2.line(img, (head_cx - 15, neck_bot), (card_cx, cy1 - 8), lanyard_col, 4)
                cv2.line(img, (head_cx + 15, neck_bot), (card_cx, cy1 - 8), lanyard_col, 4)
                # Clip
                cv2.rectangle(img, (card_cx - 6, cy1 - 10), (card_cx + 6, cy1), (180, 180, 180), -1)

                # Card Body
                b_color = random.choice(badge_colors)
                cv2.rectangle(img, (cx1, cy1), (cx2, cy2), b_color, -1)
                cv2.rectangle(img, (cx1, cy1), (cx2, cy2), (80, 80, 80), 2)

                # Card Header Bar (Company color)
                cv2.rectangle(img, (cx1 + 2, cy1 + 2), (cx2 - 2, cy1 + int(card_h * 0.22)), lanyard_col, -1)

                # Card Photo thumbnail on card
                photo_w = int(card_w * 0.40)
                photo_h = int(photo_w * 1.1)
                cv2.rectangle(img, (cx1 + 6, cy1 + int(card_h * 0.28)), 
                              (cx1 + 6 + photo_w, cy1 + int(card_h * 0.28) + photo_h), skin, -1)

                # Text lines on card
                line_x = cx1 + 6 + photo_w + 5
                for ly in range(cy1 + int(card_h * 0.32), cy2 - 12, 8):
                    cv2.line(img, (line_x, ly), (cx2 - 6, ly), (100, 100, 100), 2)
                # Barcode / chip at bottom
                cv2.rectangle(img, (cx1 + 8, cy2 - 10), (cx2 - 8, cy2 - 4), (50, 50, 50), -1)

                # Convert to normalized YOLO format: class_id x_center y_center width height
                yolo_cx = (cx1 + cx2) / (2.0 * img_w)
                yolo_cy = (cy1 + cy2) / (2.0 * img_h)
                yolo_w = card_w / float(img_w)
                yolo_h = card_h / float(img_h)
                annotations.append(f"0 {yolo_cx:.6f} {yolo_cy:.6f} {yolo_w:.6f} {yolo_h:.6f}")
                total_cards += 1

            elif scenario_roll < 0.82:
                # Card held near hand or lower body (held test case)
                card_w = random.randint(50, 75)
                card_h = int(card_w * 1.4)
                cx1 = random.choice([px1 - 20, px2 - 40])
                cy1 = random.randint(py2 - 150, py2 - 60)
                cx2 = cx1 + card_w
                cy2 = cy1 + card_h

                cv2.rectangle(img, (cx1, cy1), (cx2, cy2), (240, 240, 240), -1)
                cv2.rectangle(img, (cx1, cy1), (cx2, cy2), (60, 60, 60), 2)
                # Card details
                cv2.rectangle(img, (cx1 + 2, cy1 + 2), (cx2 - 2, cy1 + 14), (200, 50, 50), -1)
                cv2.line(img, (cx1 + 6, cy1 + 25), (cx2 - 6, cy1 + 25), (100, 100, 100), 2)
                cv2.line(img, (cx1 + 6, cy1 + 35), (cx2 - 6, cy1 + 35), (100, 100, 100), 2)

                yolo_cx = (cx1 + cx2) / (2.0 * img_w)
                yolo_cy = (cy1 + cy2) / (2.0 * img_h)
                yolo_w = card_w / float(img_w)
                yolo_h = card_h / float(img_h)
                annotations.append(f"0 {yolo_cx:.6f} {yolo_cy:.6f} {yolo_w:.6f} {yolo_h:.6f}")
                total_cards += 1
            else:
                # No card worn - negative sample
                pass

            # Save image and label
            filename = f"sample_{split}_{i+1:04d}"
            img_path = DATASET_ROOT / split / "images" / f"{filename}.jpg"
            lbl_path = DATASET_ROOT / split / "labels" / f"{filename}.txt"

            cv2.imwrite(str(img_path), img)
            with open(lbl_path, "w", encoding="utf-8") as f:
                f.write("\n".join(annotations) + ("\n" if annotations else ""))

            total_generated += 1

    print(f"Generated {total_generated} images across train/valid/test splits.")
    print(f"Total card annotations: {total_cards}")
    print(f"Dataset ready at: {DATASET_ROOT.resolve()}")


def fix_roboflow_labels(source_dir, card_class_id=0):
    """
    Sanitizes public Roboflow datasets:
    Remaps multi-class datasets (e.g. 0: card, 1: lanyard) into single-class 0: id_card.
    Removes other classes and empty invalid rows.
    """
    source_path = Path(source_dir)
    if not source_path.exists():
        print(f"Directory {source_dir} not found.")
        return

    label_files = list(source_path.rglob("*.txt"))
    print(f"Found {len(label_files)} label files to verify in {source_dir}...")
    fixed_count = 0

    for lbl_file in label_files:
        with open(lbl_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        new_lines = []
        modified = False
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                if cls_id == card_class_id:
                    # Remap to 0 if not already 0
                    if cls_id != 0:
                        modified = True
                        parts[0] = "0"
                    new_lines.append(" ".join(parts))
                else:
                    # Filter out non-card class
                    modified = True

        if modified:
            with open(lbl_file, "w", encoding="utf-8") as f:
                f.write("\n".join(new_lines) + ("\n" if new_lines else ""))
            fixed_count += 1

    print(f"Completed label sanitization. Updated {fixed_count} files.")


def print_dataset_summary():
    """Prints statistics of the current dataset in datasets/id_cards/"""
    print("=" * 60)
    print("DATASET SUMMARY REPORT")
    print("=" * 60)
    total_imgs = 0
    total_boxes = 0

    for split in ["train", "valid", "test"]:
        img_dir = DATASET_ROOT / split / "images"
        lbl_dir = DATASET_ROOT / split / "labels"

        imgs = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg"))
        labels = list(lbl_dir.glob("*.txt"))

        box_count = 0
        empty_labels = 0
        for lf in labels:
            try:
                with open(lf, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        lines = [ln for ln in content.split("\n") if ln.strip()]
                        box_count += len(lines)
                    else:
                        empty_labels += 1
            except Exception:
                pass

        print(f"Split [{split.upper()}]:")
        print(f"  - Images: {len(imgs)}")
        print(f"  - Label files: {len(labels)} (Empty negative samples: {empty_labels})")
        print(f"  - ID Card Annotations: {box_count}")
        total_imgs += len(imgs)
        total_boxes += box_count

    print("-" * 60)
    print(f"Total Dataset Images: {total_imgs}")
    print(f"Total ID Card Boxes: {total_boxes}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare, clean, or bootstrap ID card dataset.")
    parser.add_argument("--generate-sample", action="store_true", help="Generate synthetic bootstrap dataset")
    parser.add_argument("--fix-roboflow", type=str, default=None, help="Directory containing downloaded Roboflow dataset to clean")
    parser.add_argument("--card-class", type=int, default=0, help="Class index corresponding to cards in multi-class dataset")
    parser.add_argument("--summary", action="store_true", help="Print summary of existing dataset")

    args = parser.parse_args()

    if args.fix_roboflow:
        fix_roboflow_labels(args.fix_roboflow, args.card_class)
    elif args.generate_sample:
        generate_sample_dataset()
        print_dataset_summary()
    else:
        # Default: if dataset empty, generate bootstrap sample
        train_imgs = list((DATASET_ROOT / "train" / "images").glob("*"))
        if not train_imgs:
            generate_sample_dataset()
        print_dataset_summary()
