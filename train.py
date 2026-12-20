"""
Train custom YOLO model on ID Card dataset.
Saves checkpoints and metrics to runs/detect/id_card_training/
"""

import argparse
import sys
from pathlib import Path
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Train custom YOLO model for ID Card detection.")
    parser.add_argument("--data", default="data.yaml", help="Path to data.yaml dataset config")
    parser.add_argument("--epochs", type=int, default=60, help="Number of training epochs (default: 60)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution (default: 640)")
    parser.add_argument("--model", default="yolo11n.pt", help="Base model weights (default: yolo11n.pt)")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience (default: 15)")
    parser.add_argument("--workers", type=int, default=2, help="Worker threads (default: 2)")
    parser.add_argument("--device", default="", help="Device: 'cpu', '0', etc. (auto-detects if empty)")
    args = parser.parse_args()

    data_path = Path(args.data).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset config not found at: {data_path}")

    print("=" * 65)
    print(f"Starting YOLO ID Card detector training...")
    print(f"Base weights: {args.model}")
    print(f"Dataset config: {data_path}")
    print(f"Epochs: {args.epochs} | Batch: {args.batch} | ImgSz: {args.imgsz}")
    print("=" * 65)

    # Start with pretrained weights and fine-tune on card dataset.
    model = YOLO(args.model)

    train_kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "workers": args.workers,
        "project": "runs/detect",
        "name": "id_card_training",
        "exist_ok": True,
        "seed": 42,
    }
    if args.device:
        train_kwargs["device"] = args.device

    model.train(**train_kwargs)

    # Evaluate the best checkpoint on the validation set.
    best_weights = Path("runs/detect/id_card_training/weights/best.pt")
    if best_weights.exists():
        print("\nEvaluating best checkpoint on validation set...")
        best_model = YOLO(str(best_weights))
        metrics = best_model.val(data=str(data_path), split="val")
        print("\n" + "=" * 65)
        print("Training and validation complete.")
        print(f"Results are saved in: {best_weights.parent.resolve()}")
        print("Metrics summary:")
        print(f" - Precision (P): {metrics.box.mp:.4f}")
        print(f" - Recall (R):    {metrics.box.mr:.4f}")
        print(f" - mAP50:         {metrics.box.map50:.4f}")
        print(f" - mAP50-95:      {metrics.box.map:.4f}")
        print("=" * 65)
    else:
        print("Training finished. Check runs/detect/id_card_training for output files.")

if __name__ == "__main__":
    main()
