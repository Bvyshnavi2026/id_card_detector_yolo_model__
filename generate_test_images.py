"""
Generate realistic test scenario images for validating ID Card detection and association.
Covers all 4 core scenarios:
1. test_wearing_card.jpg - Clear visible ID card worn on chest (GREEN)
2. test_no_card.jpg - Person without any ID card (ORANGE)
3. test_held_card.jpg - Card held down by hand/waist, not worn on chest (BLUE/RED unassociated)
4. test_uncertain.jpg - Card partially occluded or ambiguous (YELLOW/GOLD uncertain)
"""

from pathlib import Path
import numpy as np
import cv2

MEDIA_DIR = Path("sample_media")
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

def create_base_person(w=640, h=640, shirt_color=(45, 55, 130), bg_val=220):
    img = np.full((h, w, 3), bg_val, dtype=np.uint8)
    # Background wall & decor
    cv2.line(img, (0, 220), (w, 220), (bg_val - 20, bg_val - 20, bg_val - 20), 2)
    cv2.rectangle(img, (40, 60), (200, 190), (bg_val - 12, bg_val - 12, bg_val - 12), -1)

    # Person dimensions
    px1, py1, px2, py2 = 160, 60, 480, 630
    head_cx = (px1 + px2) // 2
    head_r = 55
    head_cy = py1 + head_r + 10
    skin = (175, 205, 235)

    # Hair
    cv2.circle(img, (head_cx, head_cy), head_r + 2, (30, 25, 20), -1)
    # Face
    cv2.circle(img, (head_cx, head_cy + 5), head_r - 2, skin, -1)
    # Eyes & Mouth
    cv2.circle(img, (head_cx - 18, head_cy), 4, (40, 40, 40), -1)
    cv2.circle(img, (head_cx + 18, head_cy), 4, (40, 40, 40), -1)
    cv2.line(img, (head_cx - 12, head_cy + 25), (head_cx + 12, head_cy + 25), (60, 70, 150), 2)

    # Neck
    neck_w = 26
    neck_top = head_cy + head_r - 5
    neck_bot = neck_top + 40
    cv2.rectangle(img, (head_cx - neck_w, neck_top), (head_cx + neck_w, neck_bot), skin, -1)

    # Torso
    torso_pts = np.array([
        [px1, py2],
        [px1 + 10, neck_bot + 45],
        [head_cx - neck_w - 20, neck_bot],
        [head_cx + neck_w + 20, neck_bot],
        [px2 - 10, neck_bot + 45],
        [px2, py2]
    ], np.int32)
    cv2.fillPoly(img, [torso_pts], shirt_color)

    person_box = (px1, py1, px2, py2)
    return img, person_box, head_cx, neck_bot


def draw_card(img, cx, cy, w=70, h=95, clip_top_y=None, occluded=False):
    x1, y1 = cx - w // 2, cy - h // 2
    x2, y2 = x1 + w, y1 + h

    if clip_top_y is not None:
        # Lanyard strap
        cv2.line(img, (cx - 15, clip_top_y), (cx, y1 - 8), (30, 30, 160), 4)
        cv2.line(img, (cx + 15, clip_top_y), (cx, y1 - 8), (30, 30, 160), 4)
        # Metal clip
        cv2.rectangle(img, (cx - 6, y1 - 10), (cx + 6, y1), (180, 180, 180), -1)

    # Card background
    cv2.rectangle(img, (x1, y1), (x2, y2), (250, 250, 252), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (60, 60, 60), 2)

    # Card Header banner
    cv2.rectangle(img, (x1 + 2, y1 + 2), (x2 - 2, y1 + 20), (160, 40, 40), -1)

    # Photo box
    cv2.rectangle(img, (x1 + 6, y1 + 26), (x1 + 30, y1 + 56), (170, 200, 230), -1)
    cv2.circle(img, (x1 + 18, y1 + 38), 6, (40, 35, 30), -1)

    # Text details
    cv2.line(img, (x1 + 35, y1 + 32), (x2 - 6, y1 + 32), (80, 80, 80), 2)
    cv2.line(img, (x1 + 35, y1 + 42), (x2 - 6, y1 + 42), (80, 80, 80), 2)
    cv2.line(img, (x1 + 8, y1 + 66), (x2 - 8, y1 + 66), (100, 100, 100), 2)
    cv2.line(img, (x1 + 8, y1 + 76), (x2 - 8, y1 + 76), (100, 100, 100), 2)
    # Barcode
    cv2.rectangle(img, (x1 + 10, y2 - 10), (x2 - 10, y2 - 4), (30, 30, 30), -1)

    if occluded:
        # Draw hand or arm partially occluding card
        cv2.rectangle(img, (x1 + 20, y1 + 30), (x2 + 25, y2 + 10), (175, 205, 235), -1)

    return (x1, y1, x2, y2)


def main():
    print("Generating scenario test images in sample_media/...")

    # 1. Clear ID Card Worn
    img1, pbox, hcx, neck_bot = create_base_person(shirt_color=(50, 50, 50))
    chest_y = neck_bot + 95
    draw_card(img1, hcx, chest_y, clip_top_y=neck_bot)
    cv2.imwrite(str(MEDIA_DIR / "test_wearing_card.jpg"), img1)
    print(" - Created sample_media/test_wearing_card.jpg (Person wearing ID card)")

    # 2. No Card Worn
    img2, _, _, _ = create_base_person(shirt_color=(60, 110, 170))
    cv2.imwrite(str(MEDIA_DIR / "test_no_card.jpg"), img2)
    print(" - Created sample_media/test_no_card.jpg (Person without ID card)")

    # 3. Card Held in Hand at Waist
    img3, pbox, hcx, neck_bot = create_base_person(shirt_color=(120, 60, 40))
    # Card held down near bottom-right waist/hand area
    draw_card(img3, cx=450, cy=550, clip_top_y=None)
    # Draw hand holding it
    cv2.circle(img3, (470, 550), 25, (175, 205, 235), -1)
    cv2.imwrite(str(MEDIA_DIR / "test_held_card.jpg"), img3)
    print(" - Created sample_media/test_held_card.jpg (Card held near hand/waist)")

    # 4. Uncertain / Obscured Card
    img4, pbox, hcx, neck_bot = create_base_person(shirt_color=(50, 90, 60))
    draw_card(img4, hcx + 20, neck_bot + 90, clip_top_y=neck_bot, occluded=True)
    cv2.imwrite(str(MEDIA_DIR / "test_uncertain.jpg"), img4)
    print(" - Created sample_media/test_uncertain.jpg (Card occluded/uncertain)")

    # Also make a default test_person.jpg pointing to wearing card
    cv2.imwrite(str(MEDIA_DIR / "test_person.jpg"), img1)
    print(" - Created sample_media/test_person.jpg (Default sample test)")

if __name__ == "__main__":
    main()
