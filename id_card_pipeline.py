"""
Shared ID Card Detection & Validation Pipeline
==============================================
Centralizes YOLO inference, Non-Maximum Suppression (NMS), strict confidence
enforcement (>= 0.70), false-positive rejection (shirts, stripes, pockets,
uniform rectangles, non-card shapes), quality checks (sharpness, frame
coverage, completeness/clipping, size, tilt), lanyard-plus-card verification,
and 3-consecutive-frame temporal stabilization.

Note:
    Because the provided `best.pt` weights are single-class (`id_card`) and
    trained on a small dataset, the lanyard, stripe, border, and tilt checks
    are conservative OpenCV geometric/texture heuristics designed to suppress
    false positives until `best.pt` is retrained with a larger labeled dataset
    containing both `id_card` and `lanyard` classes plus negative clothing
    examples (blazers, striped shirts, pockets, phones).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Defaults & hard thresholds
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_CARD_MODEL = "runs/detect/id_card_training/weights/best.pt"
DEFAULT_PERSON_MODEL = "yolo11n.pt"
DEFAULT_PERSON_CONF = 0.35
DEFAULT_CARD_CONF = 0.70
MIN_CONF_FOR_WEARING = 0.70
DEFAULT_NMS_IOU = 0.45
DEFAULT_BLUR_THRESH = 100.0
DEFAULT_MIN_REL_H = 0.35
DEFAULT_CONFIRM_FRAMES = 3

# Status codes & canonical display labels
STATUS_WEARING = "WEARING_ID"
STATUS_NO_CARD = "NO_CARD"
STATUS_UNCERTAIN = "UNCERTAIN"

STATUS_LABELS = {
    STATUS_WEARING: "Wearing ID Card",
    STATUS_NO_CARD: "No ID Card",
    STATUS_UNCERTAIN: "Uncertain",
}

STATUS_COLORS = {
    STATUS_WEARING: (0, 200, 0),      # Green (BGR)
    STATUS_NO_CARD: (0, 120, 255),    # Orange (BGR)
    STATUS_UNCERTAIN: (0, 215, 255),  # Gold / Yellow (BGR)
}


# ─────────────────────────────────────────────────────────────────────────────
# Geometry & Non-Maximum Suppression (NMS)
# ─────────────────────────────────────────────────────────────────────────────
def box_center(box: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def box_area(box: Tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection_area(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def box_iou(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    inter = intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def apply_nms(
    detections: List[dict],
    iou_thresh: float = DEFAULT_NMS_IOU,
    score_thresh: float = 0.0,
) -> List[dict]:
    """
    Apply Non-Maximum Suppression using cv2.dnn.NMSBoxes to remove duplicate
    overlapping boxes while preserving exact confidence scores.
    """
    if not detections:
        return []

    bboxes = []
    scores = []
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        bboxes.append([float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))])
        scores.append(float(d["conf"]))

    idxs = cv2.dnn.NMSBoxes(bboxes, scores, float(score_thresh), float(iou_thresh))
    if idxs is None or len(idxs) == 0:
        return []

    flat = np.array(idxs).reshape(-1).tolist()
    kept = [detections[int(i)] for i in flat]
    kept.sort(key=lambda d: d["conf"], reverse=True)
    return kept


def _laplacian_var(bgr_crop: np.ndarray) -> float:
    if bgr_crop is None or bgr_crop.size == 0 or bgr_crop.shape[0] < 4 or bgr_crop.shape[1] < 4:
        return 0.0
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# ─────────────────────────────────────────────────────────────────────────────
# Card quality & false-positive rejection heuristics
# ─────────────────────────────────────────────────────────────────────────────
def _is_striped_fabric(gray_crop: np.ndarray) -> bool:
    """
    Detect repetitive vertical or horizontal fabric stripes (e.g., striped dress
    shirts inside blazers) that frequently trigger false ID-card detections.
    """
    h, w = gray_crop.shape[:2]
    if h < 20 or w < 20:
        return False

    gx = np.abs(cv2.Sobel(gray_crop, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray_crop, cv2.CV_32F, 0, 1, ksize=3))
    gx_mean = float(np.mean(gx))
    gy_mean = float(np.mean(gy))

    # Dominant vertical stripes: strong horizontal gradients, weak vertical ones
    if gx_mean > 2.2 * max(gy_mean, 1.0) and gx_mean > 12.0:
        mid_band = gray_crop[int(h * 0.25):int(h * 0.75), :].mean(axis=0)
        detrend = mid_band - np.mean(mid_band)
        if np.std(detrend) > 6.0:
            signs = np.sign(detrend)
            zero_crossings = int(np.sum(np.abs(np.diff(signs)) > 0))
            if zero_crossings >= 6:
                return True

    # Dominant horizontal stripes: strong vertical gradients, weak horizontal ones
    if gy_mean > 2.4 * max(gx_mean, 1.0) and gy_mean > 12.0:
        mid_band = gray_crop[:, int(w * 0.25):int(w * 0.75)].mean(axis=1)
        detrend = mid_band - np.mean(mid_band)
        if np.std(detrend) > 6.0:
            signs = np.sign(detrend)
            zero_crossings = int(np.sum(np.abs(np.diff(signs)) > 0))
            if zero_crossings >= 6:
                return True

    return False


def _estimate_card_tilt_deg(gray_crop: np.ndarray) -> Optional[float]:
    """
    Estimate dominant line tilt away from upright (0° / 90°) using Canny +
    HoughLinesP. Returns None if too few structural lines are found.
    """
    h, w = gray_crop.shape[:2]
    if min(h, w) < 28:
        return None

    edges = cv2.Canny(gray_crop, 50, 150)
    min_len = max(14, int(0.30 * min(h, w)))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=25, minLineLength=min_len, maxLineGap=6)
    if lines is None or len(lines) < 2:
        return None

    tilts = []
    weights = []
    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = line
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < min_len:
            continue
        angle = abs(np.degrees(np.arctan2(dy, dx))) % 90.0
        dev_from_axis = min(angle, 90.0 - angle)
        tilts.append(dev_from_axis)
        weights.append(length)

    if not tilts:
        return None

    # Weighted median-like estimate using long dominant lines
    order = np.argsort(tilts)
    cum = 0.0
    half = sum(weights) * 0.5
    for idx in order:
        cum += weights[idx]
        if cum >= half:
            return float(tilts[idx])
    return float(tilts[order[-1]])


def _count_visible_card_sides(img_bgr: np.ndarray, box: Tuple[float, float, float, float]) -> int:
    """
    Check how many of the 4 bounding-box sides exhibit clear edge contrast,
    used to verify that the complete ID card boundary is visible.
    """
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    pad = max(3, int(0.08 * min(max(x2 - x1, 1), max(y2 - y1, 1))))

    rx1 = max(0, x1 - pad)
    ry1 = max(0, y1 - pad)
    rx2 = min(w, x2 + pad)
    ry2 = min(h, y2 + pad)
    roi = img_bgr[ry1:ry2, rx1:rx2]
    if roi.size == 0 or roi.shape[0] < 12 or roi.shape[1] < 12:
        return 0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 130)

    bx1 = max(0, x1 - rx1)
    by1 = max(0, y1 - ry1)
    bx2 = min(roi.shape[1], x2 - rx1)
    by2 = min(roi.shape[0], y2 - ry1)
    strip = max(2, pad)

    top_band = edges[max(0, by1 - strip):min(roi.shape[0], by1 + strip), bx1:bx2]
    bot_band = edges[max(0, by2 - strip):min(roi.shape[0], by2 + strip), bx1:bx2]
    left_band = edges[by1:by2, max(0, bx1 - strip):min(roi.shape[1], bx1 + strip)]
    right_band = edges[by1:by2, max(0, bx2 - strip):min(roi.shape[1], bx2 + strip)]

    visible = 0
    for band in (top_band, bot_band, left_band, right_band):
        if band.size > 0 and float(np.mean(band > 0)) >= 0.045:
            visible += 1
    return visible


def validate_card_candidate(
    img_bgr: np.ndarray,
    card_box: Tuple[float, float, float, float],
    person_box: Tuple[float, float, float, float],
    blur_thresh: float = DEFAULT_BLUR_THRESH,
) -> Tuple[str, str, dict]:
    """
    Validate a candidate ID card box against completeness, size, shape/tilt,
    sharpness, and anti-false-positive clothing/object texture checks.

    Returns:
        (verdict, reason, metrics)
        where verdict is one of: "OK", STATUS_UNCERTAIN, STATUS_NO_CARD.
    """
    h, w = img_bgr.shape[:2]
    cx1, cy1, cx2, cy2 = card_box
    px1, py1, px2, py2 = person_box

    cw = max(cx2 - cx1, 1.0)
    ch = max(cy2 - cy1, 1.0)
    pw = max(px2 - px1, 1.0)
    ph = max(py2 - py1, 1.0)
    cx, cy = box_center(card_box)

    # 1. Completeness: card clipped by frame edge -> Uncertain
    edge_margin = max(2.0, 0.01 * min(w, h))
    if cx1 <= edge_margin or cy1 <= edge_margin or cx2 >= w - edge_margin or cy2 >= h - edge_margin:
        return STATUS_UNCERTAIN, "Card partially hidden (touches frame edge)", {}

    # 2. Containment inside person box
    c_area = box_area(card_box)
    p_area = box_area(person_box)
    contain_ratio = intersection_area(card_box, person_box) / max(c_area, 1.0)
    if contain_ratio < 0.75:
        return STATUS_UNCERTAIN, "Card partially outside person bounds", {}

    # 3. Torso placement (ignore waist/pocket/handheld at extreme bottom/sides)
    if not (px1 + 0.06 * pw <= cx <= px2 - 0.06 * pw):
        return STATUS_NO_CARD, "Object outside torso center zone", {}
    if not (py1 + 0.14 * ph <= cy <= py1 + 0.85 * ph):
        return STATUS_NO_CARD, "Object outside worn chest/torso zone", {}

    # 4. Very small card -> Uncertain
    rel_card_h = ch / ph
    rel_card_area = c_area / max(p_area, 1.0)
    if cw < 28 or ch < 36 or rel_card_h < 0.06 or rel_card_area < 0.008:
        return STATUS_UNCERTAIN, "ID card very small", {"rel_card_h": round(rel_card_h, 3)}

    # 5. Oversized region (shirt front / torso patch) -> No ID Card
    if rel_card_h > 0.45 or (cw / pw) > 0.50 or rel_card_area > 0.16:
        return STATUS_NO_CARD, "Rejected: region too large (likely shirt/clothing)", {}

    # 6. Aspect ratio check (reject thin lanyards or extreme shapes)
    aspect = cw / ch
    if not (0.48 <= aspect <= 2.05):
        return STATUS_NO_CARD, f"Rejected: non-card aspect ratio ({aspect:.2f})", {"aspect": round(aspect, 2)}

    # Extract crop for texture, sharpness, tilt, and border checks
    ix1, iy1 = max(0, int(cx1)), max(0, int(cy1))
    ix2, iy2 = min(w, int(cx2)), min(h, int(cy2))
    crop = img_bgr[iy1:iy2, ix1:ix2]
    if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
        return STATUS_UNCERTAIN, "Card crop unreadable", {}

    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # 7. Anti-shirt / plain uniform patch / striped fabric rejection
    #    (Checked before blur so a flat solid shirt/pocket isn't mislabeled as "blurred")
    if float(np.std(gray_crop)) < 14.0:
        return STATUS_NO_CARD, "Rejected: plain/low-contrast patch", {}

    if _is_striped_fabric(gray_crop):
        return STATUS_NO_CARD, "Rejected: striped shirt/fabric texture", {}

    # 8. Card sharpness (blur) -> Uncertain
    card_blur = _laplacian_var(crop)
    card_blur_min = max(40.0, float(blur_thresh) * 0.45)
    if card_blur < card_blur_min:
        return STATUS_UNCERTAIN, f"Card blurred ({card_blur:.0f} < {card_blur_min:.0f})", {"card_blur": round(card_blur, 1)}

    # 9. Complete card edges check (partially occluded / blended fabric)
    visible_sides = _count_visible_card_sides(img_bgr, card_box)
    if visible_sides < 3:
        return STATUS_UNCERTAIN, f"Card partially hidden ({visible_sides}/4 edges visible)", {
            "card_blur": round(card_blur, 1),
            "visible_sides": visible_sides,
        }

    # 10. Excessive tilt check -> Uncertain
    tilt_deg = _estimate_card_tilt_deg(gray_crop)
    if tilt_deg is not None and tilt_deg > 25.0:
        return STATUS_UNCERTAIN, f"Card tilted too much ({tilt_deg:.0f}°)", {
            "card_blur": round(card_blur, 1),
            "tilt_deg": round(tilt_deg, 1),
            "visible_sides": visible_sides,
        }

    return "OK", "Complete card visible", {
        "card_blur": round(card_blur, 1),
        "aspect": round(aspect, 2),
        "tilt_deg": round(tilt_deg, 1) if tilt_deg is not None else 0.0,
        "visible_sides": visible_sides,
    }


def detect_lanyard_above_card(
    img_bgr: np.ndarray,
    card_box: Tuple[float, float, float, float],
    person_box: Tuple[float, float, float, float],
) -> Tuple[bool, float, str]:
    """
    Heuristic check for a lanyard strap connecting upward from the top edge of
    the ID card toward the person's neck/shoulders.

    Looks for BOTH:
      1. Diagonal/vertical line segments originating near the top-center of the
         card and rising toward the collar area (HoughLinesP).
      2. Narrow contrasting color ribbon bands rising above the card relative
         to the surrounding shirt background (Lab delta-E).
    """
    h, w = img_bgr.shape[:2]
    cx1, cy1, cx2, cy2 = card_box
    px1, py1, px2, py2 = person_box
    cw = max(cx2 - cx1, 1.0)
    ch = max(cy2 - cy1, 1.0)
    pw = max(px2 - px1, 1.0)
    cx = (cx1 + cx2) / 2.0

    # Define strap search ROI directly above the ID card
    rx1 = max(int(px1), int(cx - max(cw * 1.15, pw * 0.22)), 0)
    rx2 = min(int(px2), int(cx + max(cw * 1.15, pw * 0.22)), w)
    ry1 = max(int(py1), int(cy1 - ch * 2.4), 0)
    ry2 = min(int(cy1) + 4, h)

    roi_h = ry2 - ry1
    roi_w = rx2 - rx1
    if roi_h < 22 or roi_w < 24:
        return False, 0.0, "Lanyard region too small/cropped"

    roi = img_bgr[ry1:ry2, rx1:rx2]
    card_anchor_x = cx - rx1

    # --- Signal 1: Hough line segments representing strap edges ---
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 45, 135)
    min_seg = max(14, int(0.24 * roi_h))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=18, minLineLength=min_seg, maxLineGap=8)

    left_hits = 0
    right_hits = 0
    center_hits = 0
    if lines is not None:
        for line in lines[:, 0, :]:
            lx1, ly1, lx2, ly2 = map(float, line)
            # Order bottom -> top (y decreases upward)
            if ly1 < ly2:
                lx1, ly1, lx2, ly2 = lx2, ly2, lx1, ly1
            dy = ly1 - ly2
            dx = lx2 - lx1
            if dy < min_seg * 0.5:
                continue
            angle_from_vert = abs(np.degrees(np.arctan2(abs(dx), max(dy, 1e-3))))
            if angle_from_vert > 52.0:
                continue
            # Segment bottom should lie reasonably near top of the card
            if ly1 < roi_h * 0.45:
                continue
            if abs(lx1 - card_anchor_x) <= cw * 0.58:
                if abs(dx) <= 6.0 and abs(lx1 - card_anchor_x) <= cw * 0.25:
                    center_hits += 1
                elif lx2 < lx1:
                    left_hits += 1
                else:
                    right_hits += 1

    has_hough_pair = (left_hits >= 1 and right_hits >= 1)
    has_hough_single = (center_hits >= 1) or (left_hits + right_hits >= 2)

    # --- Signal 2: Narrow color-contrasting ribbon band above card ---
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    num_slices = 6
    slice_h = max(3, roi_h // num_slices)
    contrast_slices = 0

    for s in range(num_slices):
        sy1 = roi_h - (s + 1) * slice_h
        sy2 = roi_h - s * slice_h
        if sy1 < 0:
            break
        strip = lab[sy1:sy2, :, :].mean(axis=0)  # (roi_w, 3)
        # Estimate shirt background using median across the slice
        bg = np.median(strip, axis=0)
        dist = np.linalg.norm(strip - bg, axis=1)
        # Narrow strap pixels stand out clearly from surrounding shirt
        strong = np.where(dist >= 18.0)[0]
        if len(strong) == 0:
            continue
        # Reject huge regions (> 45% width = jacket lapels / shirt opening)
        frac = len(strong) / float(roi_w)
        if 0.03 <= frac <= 0.42:
            # Ensure strong pixels stay reasonably near the card anchor corridor
            max_offset = cw * (0.55 + 0.14 * s)
            if np.any(np.abs(strong - card_anchor_x) <= max_offset):
                contrast_slices += 1

    color_ratio = contrast_slices / float(num_slices)
    line_score = 0.0
    if has_hough_pair:
        line_score = 0.60
    elif has_hough_single:
        line_score = 0.35

    score = min(1.0, line_score + color_ratio * 0.50)
    lanyard_present = (has_hough_pair and color_ratio >= 0.33) or (
        (has_hough_pair or has_hough_single) and color_ratio >= 0.50
    )

    if lanyard_present:
        return True, round(score, 2), f"Lanyard visible (score {score:.2f})"
    return False, round(score, 2), f"No lanyard detected above card (score {score:.2f})"


# ─────────────────────────────────────────────────────────────────────────────
# 3-consecutive-frame temporal stability tracker
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class _Track:
    track_id: int
    box: Tuple[float, float, float, float]
    confirmed_status: str
    pending_status: Optional[str] = None
    pending_count: int = 0
    missed: int = 0
    last_reason: str = ""
    last_conf: Optional[float] = None


class StatusStabilizer:
    """
    Confirms the same status for `confirm_frames` (default 3) consecutive frames
    before changing a tracked person's displayed status.
    """

    def __init__(self, confirm_frames: int = DEFAULT_CONFIRM_FRAMES, match_iou: float = 0.30, max_missed: int = 12):
        self.confirm_frames = max(1, int(confirm_frames))
        self.match_iou = float(match_iou)
        self.max_missed = int(max_missed)
        self._tracks: List[_Track] = []
        self._next_id = 1

    def reset(self):
        self._tracks.clear()
        self._next_id = 1

    def update(self, people_results: List[dict]) -> List[dict]:
        """
        Update tracks with the current frame's raw per-person results and return
        the list with stabilized `status`, `label`, `raw_status`, and
        `confirm_progress` (e.g., "2/3").
        """
        used_tracks = set()
        updated_tracks: List[_Track] = []

        for person in people_results:
            box = tuple(person["box"])
            raw_status = person["status"]

            best_track: Optional[_Track] = None
            best_score = 0.0
            for tr in self._tracks:
                if tr.track_id in used_tracks:
                    continue
                iou = box_iou(box, tr.box)
                if iou >= self.match_iou and iou > best_score:
                    best_score = iou
                    best_track = tr

            if best_track is None:
                # New person — start with current raw status (1/N for future transitions)
                tr = _Track(
                    track_id=self._next_id,
                    box=box,
                    confirmed_status=raw_status,
                    pending_status=None,
                    pending_count=0,
                    missed=0,
                    last_reason=person.get("reason", ""),
                    last_conf=person.get("card_conf"),
                )
                self._next_id += 1
                used_tracks.add(tr.track_id)
                updated_tracks.append(tr)
                person["track_id"] = tr.track_id
                person["raw_status"] = raw_status
                person["confirm_progress"] = f"{self.confirm_frames}/{self.confirm_frames}"
                person["status_changed_pending"] = False
                continue

            used_tracks.add(best_track.track_id)
            best_track.box = box
            best_track.missed = 0
            best_track.last_reason = person.get("reason", "")
            best_track.last_conf = person.get("card_conf")

            if raw_status == best_track.confirmed_status:
                best_track.pending_status = None
                best_track.pending_count = 0
                progress = f"{self.confirm_frames}/{self.confirm_frames}"
                pending_flag = False
            else:
                if best_track.pending_status == raw_status:
                    best_track.pending_count += 1
                else:
                    best_track.pending_status = raw_status
                    best_track.pending_count = 1

                if best_track.pending_count >= self.confirm_frames:
                    best_track.confirmed_status = raw_status
                    best_track.pending_status = None
                    best_track.pending_count = 0
                    progress = f"{self.confirm_frames}/{self.confirm_frames}"
                    pending_flag = False
                else:
                    progress = f"{best_track.pending_count}/{self.confirm_frames}"
                    pending_flag = True

            confirmed = best_track.confirmed_status
            person["track_id"] = best_track.track_id
            person["raw_status"] = raw_status
            person["status"] = confirmed
            person["label"] = STATUS_LABELS[confirmed]
            person["has_card"] = (confirmed == STATUS_WEARING)
            person["confirm_progress"] = progress
            person["status_changed_pending"] = pending_flag
            if pending_flag:
                person["reason"] = (
                    f"{person.get('reason', '')} — confirming "
                    f"{STATUS_LABELS[raw_status]} ({progress})"
                ).strip(" —")
            updated_tracks.append(best_track)

        # Retain recently missed tracks briefly so brief dropouts don't reset history
        for tr in self._tracks:
            if tr.track_id not in used_tracks:
                tr.missed += 1
                if tr.missed <= self.max_missed:
                    updated_tracks.append(tr)

        self._tracks = updated_tracks
        return people_results


# ─────────────────────────────────────────────────────────────────────────────
# Annotation helper
# ─────────────────────────────────────────────────────────────────────────────
def annotate_frame(
    img_bgr: np.ndarray,
    people_results: List[dict],
    display_cards: List[dict],
) -> np.ndarray:
    """Draw person and validated ID-card boxes using final (possibly stabilized) statuses."""
    h, w = img_bgr.shape[:2]
    annotated = img_bgr.copy()

    for p in people_results:
        px1, py1, px2, py2 = map(int, p["box"])
        code = p["status"]
        color = STATUS_COLORS[code]
        label = f"Person {p['id']}: {p['label']}"
        if p.get("card_conf") is not None and code == STATUS_WEARING:
            label += f" ({p['card_conf']:.0%})"

        cv2.rectangle(annotated, (px1, py1), (px2, py2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        by1 = max(py1 - th - 10, 8)
        by2 = by1 + th + 6
        bx2 = min(px1 + tw + 10, w - 5)
        cv2.rectangle(annotated, (px1, by1), (bx2, by2), color, cv2.FILLED)
        tc = (20, 20, 20) if code == STATUS_UNCERTAIN else (255, 255, 255)
        cv2.putText(annotated, label, (px1 + 5, by2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.50, tc, 2)

    # Only draw boxes for accepted WEARING_ID cards (green) and UNCERTAIN cards (yellow).
    # Never draw a green box for low-confidence or rejected detections.
    for c in display_cards:
        cx1, cy1, cx2, cy2 = map(int, c["box"])
        col = STATUS_COLORS[c["status"]]
        tag = f"ID {c['conf']:.0%}" if c["status"] == STATUS_WEARING else f"Uncertain {c['conf']:.0%}"
        cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), col, 2)
        cv2.putText(annotated, tag, (cx1, max(cy1 - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2)

    return annotated


# ─────────────────────────────────────────────────────────────────────────────
# Full detection pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run_id_detection(
    img_bgr: np.ndarray,
    person_model,
    card_model,
    person_conf: float = DEFAULT_PERSON_CONF,
    card_conf: float = DEFAULT_CARD_CONF,
    blur_thresh: float = DEFAULT_BLUR_THRESH,
    min_rel_h: float = DEFAULT_MIN_REL_H,
    nms_iou: float = DEFAULT_NMS_IOU,
    stabilizer: Optional[StatusStabilizer] = None,
) -> Tuple[np.ndarray, dict]:
    """
    Execute the complete, false-positive-hardened ID card detection pipeline.

    Strict rules enforced:
      - Non-Maximum Suppression (NMS) applied to both person and card detections.
      - People with low sharpness OR low frame coverage are marked "Uncertain"
        and their card detections are ignored.
      - Hard floor: confidence < 0.70 can NEVER produce "Wearing ID Card"
        (displays "No ID Card" with the accurate confidence score instead).
      - Complete card checks (frame clipping, size, aspect ratio, blur, tilt,
        border visibility, striped/uniform fabric rejection).
      - "Wearing ID Card" requires BOTH valid ID card (>= 0.70) AND visible
        lanyard connecting upward toward the neck.
      - Optional `StatusStabilizer` requires 3 consecutive frames before
        changing a tracked person's status.
    """
    h, w = img_bgr.shape[:2]
    effective_card_min = max(float(card_conf), MIN_CONF_FOR_WEARING)

    # ── Stage 1: Person detection + explicit NMS ──────────────────────────
    p_res = person_model.predict(
        img_bgr,
        classes=[0],
        conf=float(person_conf),
        iou=float(nms_iou),
        agnostic_nms=True,
        verbose=False,
    )[0]
    raw_people = []
    if p_res.boxes is not None:
        for b in p_res.boxes:
            raw_people.append({
                "box": tuple(b.xyxy[0].cpu().tolist()),
                "conf": float(b.conf[0].cpu()),
            })
    raw_people = apply_nms(raw_people, iou_thresh=nms_iou, score_thresh=person_conf)
    raw_people.sort(key=lambda p: p["box"][0])

    # ── Stage 2: Person sharpness & frame coverage checks (OR condition) ──
    people = []
    for p in raw_people:
        px1, py1, px2, py2 = map(int, p["box"])
        ph = max(py2 - py1, 1)
        rel_h = ph / float(h)
        crop = img_bgr[max(0, py1):min(h, py2), max(0, px1):min(w, px2)]
        blur = _laplacian_var(crop)
        low_cover = rel_h < float(min_rel_h)
        low_sharp = blur < float(blur_thresh)
        people.append({
            **p,
            "blur": blur,
            "rel_h": rel_h,
            "low_cover": low_cover,
            "low_sharp": low_sharp,
            "ignore_quality": (low_cover or low_sharp),
        })

    # ── Stage 3: ID card detection + explicit NMS ─────────────────────────
    cards = []
    if card_model is not None:
        c_res = card_model.predict(
            img_bgr,
            conf=float(card_conf),
            iou=float(nms_iou),
            agnostic_nms=True,
            verbose=False,
        )[0]
        raw_cards = []
        if c_res.boxes is not None:
            for b in c_res.boxes:
                if int(b.cls[0].cpu()) == 0:
                    coords = tuple(b.xyxy[0].cpu().tolist())
                    raw_cards.append({
                        "box": coords,
                        "conf": float(b.conf[0].cpu()),
                        "center": box_center(coords),
                    })
        cards = apply_nms(raw_cards, iou_thresh=nms_iou, score_thresh=card_conf)

    # ── Stage 4: Associate, enforce >= 0.70, validate card + lanyard ──────
    person_results: List[dict] = []
    display_cards: List[dict] = []
    assigned_cards = set()

    for idx, p in enumerate(people):
        pbox = p["box"]
        px1, py1, px2, py2 = pbox
        pw = max(px2 - px1, 1.0)
        ph = max(py2 - py1, 1.0)

        if p["ignore_quality"]:
            reasons = []
            if p["low_cover"]:
                reasons.append(f"Low frame coverage ({p['rel_h']:.0%} < {min_rel_h:.0%})")
            if p["low_sharp"]:
                reasons.append(f"Low sharpness ({p['blur']:.0f} < {blur_thresh:.0f})")
            person_results.append({
                "id": idx + 1,
                "box": pbox,
                "status": STATUS_UNCERTAIN,
                "label": STATUS_LABELS[STATUS_UNCERTAIN],
                "has_card": False,
                "card_conf": None,
                "lanyard_ok": False,
                "lanyard_score": 0.0,
                "sharpness": round(p["blur"], 1),
                "frame_cover": round(p["rel_h"], 3),
                "reason": "; ".join(reasons),
            })
            continue

        # Pick the highest-confidence unassigned card centered within this person
        best_ci = None
        best_card = None
        best_conf = -1.0
        for ci, c in enumerate(cards):
            if ci in assigned_cards:
                continue
            cx, cy = c["center"]
            if (px1 - 0.05 * pw <= cx <= px2 + 0.05 * pw) and (py1 + 0.08 * ph <= cy <= py1 + 0.95 * ph):
                if c["conf"] > best_conf:
                    best_conf = c["conf"]
                    best_ci = ci
                    best_card = c

        if best_card is None:
            person_results.append({
                "id": idx + 1,
                "box": pbox,
                "status": STATUS_NO_CARD,
                "label": STATUS_LABELS[STATUS_NO_CARD],
                "has_card": False,
                "card_conf": None,
                "lanyard_ok": False,
                "lanyard_score": 0.0,
                "sharpness": round(p["blur"], 1),
                "frame_cover": round(p["rel_h"], 3),
                "reason": "No ID card detected",
            })
            continue

        assigned_cards.add(best_ci)
        conf_val = best_card["conf"]

        # Hard confidence requirement: < 0.70 must NEVER be "Wearing ID Card"
        if conf_val < effective_card_min:
            person_results.append({
                "id": idx + 1,
                "box": pbox,
                "status": STATUS_NO_CARD,
                "label": STATUS_LABELS[STATUS_NO_CARD],
                "has_card": False,
                "card_conf": round(conf_val, 3),
                "lanyard_ok": False,
                "lanyard_score": 0.0,
                "sharpness": round(p["blur"], 1),
                "frame_cover": round(p["rel_h"], 3),
                "reason": f"Low confidence ({conf_val:.0%} < {effective_card_min:.0%})",
            })
            continue

        # Complete card quality & false-positive checks
        verdict, q_reason, _ = validate_card_candidate(img_bgr, best_card["box"], pbox, blur_thresh=blur_thresh)
        if verdict == STATUS_NO_CARD:
            person_results.append({
                "id": idx + 1,
                "box": pbox,
                "status": STATUS_NO_CARD,
                "label": STATUS_LABELS[STATUS_NO_CARD],
                "has_card": False,
                "card_conf": round(conf_val, 3),
                "lanyard_ok": False,
                "lanyard_score": 0.0,
                "sharpness": round(p["blur"], 1),
                "frame_cover": round(p["rel_h"], 3),
                "reason": q_reason,
            })
            continue

        if verdict == STATUS_UNCERTAIN:
            display_cards.append({**best_card, "status": STATUS_UNCERTAIN})
            person_results.append({
                "id": idx + 1,
                "box": pbox,
                "status": STATUS_UNCERTAIN,
                "label": STATUS_LABELS[STATUS_UNCERTAIN],
                "has_card": False,
                "card_conf": round(conf_val, 3),
                "lanyard_ok": False,
                "lanyard_score": 0.0,
                "sharpness": round(p["blur"], 1),
                "frame_cover": round(p["rel_h"], 3),
                "reason": q_reason,
            })
            continue

        # Require BOTH lanyard and complete ID card together
        lanyard_ok, lanyard_score, lanyard_reason = detect_lanyard_above_card(
            img_bgr, best_card["box"], pbox
        )
        if lanyard_ok:
            display_cards.append({**best_card, "status": STATUS_WEARING})
            status_code = STATUS_WEARING
            reason = f"Card ({conf_val:.0%}) + {lanyard_reason}"
        else:
            status_code = STATUS_NO_CARD
            reason = f"Card found ({conf_val:.0%}) without lanyard"

        person_results.append({
            "id": idx + 1,
            "box": pbox,
            "status": status_code,
            "label": STATUS_LABELS[status_code],
            "has_card": (status_code == STATUS_WEARING),
            "card_conf": round(conf_val, 3),
            "lanyard_ok": lanyard_ok,
            "lanyard_score": lanyard_score,
            "sharpness": round(p["blur"], 1),
            "frame_cover": round(p["rel_h"], 3),
            "reason": reason,
        })

    # Optional 3-consecutive-frame stabilization
    if stabilizer is not None:
        stabilizer.update(person_results)

    annotated = annotate_frame(img_bgr, person_results, display_cards)

    # Strip raw box tuples from public JSON-friendly summaries? Keep box out only in server.py
    stats = {
        "width": w,
        "height": h,
        "total_people": len(people),
        "total_cards": len([c for c in display_cards if c["status"] == STATUS_WEARING]),
        "raw_cards": len(cards),
        "detected": sum(1 for r in person_results if r["status"] == STATUS_WEARING),
        "no_card": sum(1 for r in person_results if r["status"] == STATUS_NO_CARD),
        "uncertain": sum(1 for r in person_results if r["status"] == STATUS_UNCERTAIN),
        "unassociated": len(cards) - len(assigned_cards),
        "people": person_results,
        "card_model_ok": card_model is not None,
    }
    return annotated, stats
