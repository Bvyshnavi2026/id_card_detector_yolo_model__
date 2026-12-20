"""
Detect ID cards and associate them with people in a single static image.
Usage:
    python detect_image.py path/to/photo.jpg
    python detect_image.py path/to/photo.jpg --output results/output.jpg
"""

import argparse
from pathlib import Path
import cv2

from webcam import IDCardDetector, DEFAULT_CARD_MODEL, DEFAULT_PERSON_MODEL
from id_card_pipeline import DEFAULT_CARD_CONF, DEFAULT_PERSON_CONF


def main():
    parser = argparse.ArgumentParser(
        description="Detect ID cards and associate them with people in an image."
    )
    parser.add_argument("image", help="Path to the input image file")
    parser.add_argument(
        "--output",
        default="output.jpg",
        help="Path for saving the annotated output image (default: output.jpg)",
    )
    parser.add_argument(
        "--card-model",
        default=DEFAULT_CARD_MODEL,
        help="Path to custom trained YOLO card model",
    )
    parser.add_argument(
        "--person-model",
        default=DEFAULT_PERSON_MODEL,
        help="Path to YOLO person model",
    )
    parser.add_argument(
        "--person-conf",
        type=float,
        default=DEFAULT_PERSON_CONF,
        help=f"Confidence threshold for person detector (default: {DEFAULT_PERSON_CONF})",
    )
    parser.add_argument(
        "--card-conf",
        type=float,
        default=DEFAULT_CARD_CONF,
        help=f"Confidence threshold for ID card detector (default: {DEFAULT_CARD_CONF}; hard floor 0.70)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display GUI popup window (useful for automated scripts and headless runs)",
    )
    args = parser.parse_args()

    input_path = Path(args.image)
    if not input_path.exists():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    image = cv2.imread(str(input_path))
    if image is None:
        raise ValueError(f"Could not read image (corrupt or unsupported format): {input_path}")

    detector = IDCardDetector(
        card_model_path=args.card_model,
        person_model_path=args.person_model,
        person_conf=args.person_conf,
        card_conf=args.card_conf,
        stabilize=False,  # Single static image
    )

    result_frame, summary = detector.process_frame(image, return_data=True)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), result_frame):
        raise RuntimeError(f"Could not save output image to: {output_path}")

    print("=" * 60)
    print("ID Card Wearing Detection Analysis:")
    print(f" - Input file:          {input_path.resolve()}")
    print(f" - Annotated saved to:  {output_path.resolve()}")
    print("-" * 60)
    print(f" - Total People Detected:       {summary['total_people']}")
    print(f" - Persons Wearing ID Card:     {summary['wearing_count']}")
    print(f" - Persons Uncertain (Review):  {summary['uncertain_count']}")
    print(f" - Persons Without ID Card:     {summary['no_card_count']}")
    print(f" - Valid Wearing Cards Shown:   {summary['total_cards']}")
    print("=" * 60)

    for person in summary["people_details"]:
        conf_str = f"{person['card_conf']:.0%}" if person["card_conf"] is not None else "N/A"
        print(
            f" [Person {person['person_id']}] -> {person['status']} "
            f"| Card Conf: {conf_str} | Reason: {person['reason']}"
        )

    if not args.no_show:
        try:
            cv2.imshow("ID Card Detection Result", result_frame)
            print("\nPress any key in the image window to close.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
