
from pathlib import Path
from ultralytics import YOLO
import torch
import shutil


# ==========================================
# AEROVISION AI - FAST OBJECT DETECTION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_YAML = BASE_DIR / "datasets" / "detection" / "data.yaml"
YOLO_WEIGHTS = BASE_DIR / "yolo11n.pt"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 60)
    print("AEROVISION AI - YOLO DETECTION TRAINING")
    print("=" * 60)

    print(f"PyTorch version: {torch.__version__}")
    print("Training device: CPU")

    # Verify dataset
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_YAML}")

    # Verify YOLO weights
    if not YOLO_WEIGHTS.exists():
        raise FileNotFoundError(f"YOLO weights not found: {YOLO_WEIGHTS}")

    # Load pretrained YOLO model
    print("\nLoading YOLO model...")
    model = YOLO(str(YOLO_WEIGHTS))

    print("Model loaded successfully!")

    # Faster CPU training configuration
    print("\nStarting faster training...\n")

    results = model.train(
        data=str(DATA_YAML),
        epochs=10,
        imgsz=416,
        batch=4,
        device="cpu",
        workers=0,
        patience=4,
        project=str(BASE_DIR / "runs" / "detect"),
        name="aerovision_bird_drone_fast",
        exist_ok=True,
        plots=True,
        save=True,
        verbose=True
    )

    # Find best checkpoint
    best_checkpoint = (
        Path(results.save_dir) / "weights" / "best.pt"
    )

    if not best_checkpoint.exists():
        raise FileNotFoundError(
            f"Best checkpoint not found: {best_checkpoint}"
        )

    # Save best model
    destination = MODEL_DIR / "best.pt"
    shutil.copy2(best_checkpoint, destination)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    print(f"Best model: {destination}")
    print(f"Training results: {results.save_dir}")


if __name__ == "__main__":
    main()
