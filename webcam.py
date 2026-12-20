"""
Real-time Webcam and Video Detection for ID Card Wearing Detection.
Powered by YOLO + shared validation pipeline (NMS, >= 0.70 confidence floor,
sharpness/coverage filtering, card completeness & lanyard verification, and
3-consecutive-frame status stabilization).
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from id_card_pipeline import (
    DEFAULT_BLUR_THRESH,
    DEFAULT_CARD_CONF,
    DEFAULT_CARD_MODEL,
    DEFAULT_CONFIRM_FRAMES,
    DEFAULT_MIN_REL_H,
    DEFAULT_NMS_IOU,
    DEFAULT_PERSON_CONF,
    DEFAULT_PERSON_MODEL,
    StatusStabilizer,
    run_id_detection,
)


class IDCardDetector:
    def __init__(
        self,
        card_model_path=DEFAULT_CARD_MODEL,
        person_model_path=DEFAULT_PERSON_MODEL,
        person_conf=DEFAULT_PERSON_CONF,
        card_conf=DEFAULT_CARD_CONF,
        blur_thresh=DEFAULT_BLUR_THRESH,
        min_rel_h=DEFAULT_MIN_REL_H,
        nms_iou=DEFAULT_NMS_IOU,
        stabilize=True,
        confirm_frames=DEFAULT_CONFIRM_FRAMES,
    ):
        self.person_conf = person_conf
        self.card_conf = card_conf
        self.blur_thresh = blur_thresh
        self.min_rel_h = min_rel_h
        self.nms_iou = nms_iou
        self.stabilizer = StatusStabilizer(confirm_frames=confirm_frames) if stabilize else None

        self.person_model = YOLO(person_model_path)
        card_path = Path(card_model_path)
        self.card_model = YOLO(str(card_path)) if card_path.exists() else None

    def process_frame(self, frame, return_data=False):
        annotated, stats = run_id_detection(
            img_bgr=frame,
            person_model=self.person_model,
            card_model=self.card_model,
            person_conf=self.person_conf,
            card_conf=self.card_conf,
            blur_thresh=self.blur_thresh,
            min_rel_h=self.min_rel_h,
            nms_iou=self.nms_iou,
            stabilizer=self.stabilizer,
        )

        if return_data:
            people_details = [
                {
                    "person_id": p["id"],
                    "box": p["box"],
                    "status": p["label"],
                    "status_code": p["status"],
                    "card_conf": p["card_conf"],
                    "lanyard_ok": p["lanyard_ok"],
                    "blur_var": p["sharpness"],
                    "rel_h": p["frame_cover"],
                    "reason": p["reason"],
                }
                for p in stats["people"]
            ]
            summary = {
                "total_people": stats["total_people"],
                "total_cards": stats["total_cards"],
                "wearing_count": stats["detected"],
                "no_card_count": stats["no_card"],
                "uncertain_count": stats["uncertain"],
                "unassociated_cards": stats["unassociated"],
                "people_details": people_details,
            }
            return annotated, summary

        return annotated


def main():
    parser = argparse.ArgumentParser(description="Live ID Card Wearing Detection")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", type=str, default="")
    parser.add_argument("--person-conf", type=float, default=DEFAULT_PERSON_CONF)
    parser.add_argument("--card-conf", type=float, default=DEFAULT_CARD_CONF)
    parser.add_argument("--confirm-frames", type=int, default=DEFAULT_CONFIRM_FRAMES)
    args = parser.parse_args()

    detector = IDCardDetector(
        person_conf=args.person_conf,
        card_conf=args.card_conf,
        stabilize=True,
        confirm_frames=args.confirm_frames,
    )
    source = args.video if args.video else args.camera
    camera = cv2.VideoCapture(source)

    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera/video: {source}")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                break
            output = detector.process_frame(frame)
            cv2.imshow("ID Card Wearing Detection", output)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
