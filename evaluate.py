"""
Evaluate trained custom YOLO model on test or validation split.
Reports:
- Precision (P)
- Recall (R)
- mAP@0.50
- mAP@0.50:0.95
- Plots saved to runs/detect/
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

DEFAULT_MODEL_PATH = "runs/detect/id_card_training/weights/best.pt"

def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO ID Card detector.")
    parser.add_argument("--weights", default=DEFAULT_MODEL_PATH, help="Path to trained model weights")
    parser.add_argument("--data", default="data.yaml", help="Path to data.yaml dataset config")
    parser.add_argument("--split", default="test", choices=["test", "val"], help="Dataset split to evaluate")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"Error: Weights file '{weights_path}' not found.")
        print("Please train the model first by running: python train.py")
        return

    print("=" * 60)
    print(f"Evaluating Model: {weights_path.resolve()}")
    print(f"Dataset Config:   {Path(args.data).resolve()} (Split: {args.split})")
    print("=" * 60)

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        plots=True,
    )

    print("\n" + "=" * 60)
    print("CARD DETECTION EVALUATION METRICS:")
    print("=" * 60)
    print(f" - Precision (mp):    {metrics.box.mp:.4f}")
    print(f" - Recall (mr):       {metrics.box.mr:.4f}")
    print(f" - mAP50:             {metrics.box.map50:.4f}")
    print(f" - mAP50-95:          {metrics.box.map:.4f}")
    print("=" * 60)
    print("Evaluation curves, F1-confidence plots, and confusion matrices saved to:")
    print(f" -> {Path(metrics.save_dir).resolve()}")
    print("=" * 60)

if __name__ == "__main__":
    main()
