
import argparse
import json
import copy
import random
import time

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from aerovision.model import BirdDroneCNN


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_transforms(image_size=224):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    evaluation_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    return train_transform, evaluation_transform


def prepare_datasets(data_path, image_size):
    root = Path(data_path)

    train_dir = root / "train"
    val_dir = root / "val"
    test_dir = root / "test"

    for folder in [train_dir, val_dir, test_dir]:
        if not folder.exists():
            raise FileNotFoundError(
                f"Dataset folder not found: {folder}"
            )

    train_transform, evaluation_transform = get_transforms(
        image_size
    )

    train_dataset = datasets.ImageFolder(
        train_dir,
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        val_dir,
        transform=evaluation_transform
    )

    test_dataset = datasets.ImageFolder(
        test_dir,
        transform=evaluation_transform
    )

    if not train_dataset.classes == val_dataset.classes:
        raise ValueError(
            "Training and validation class names do not match."
        )

    if not train_dataset.classes == test_dataset.classes:
        raise ValueError(
            "Training and test class names do not match."
        )

    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty.")

    if len(val_dataset) == 0:
        raise ValueError("Validation dataset is empty.")

    if len(test_dataset) == 0:
        raise ValueError("Test dataset is empty.")

    return train_dataset, val_dataset, test_dataset


def create_loaders(
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size
):
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader

def run_epoch(model, loader, criterion, optimizer, device, training):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "predictions": all_predictions,
        "labels": all_labels
    }


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs,
    learning_rate,
    patience,
    checkpoint_path,
    classes,
    image_size
):
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    best_val_loss = float("inf")
    best_accuracy = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    epochs_without_improvement = 0
    history = []

    for epoch in range(epochs):
        start_time = time.time()

        train_result = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            training=True
        )

        val_result = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer,
            device,
            training=False
        )

        scheduler.step(val_result["loss"])

        current_lr = optimizer.param_groups[0]["lr"]
        duration = time.time() - start_time

        record = {
            "epoch": epoch + 1,
            "train_loss": train_result["loss"],
            "train_accuracy": train_result["accuracy"],
            "val_loss": val_result["loss"],
            "val_accuracy": val_result["accuracy"],
            "learning_rate": current_lr,
            "duration_seconds": duration
        }

        history.append(record)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_result['loss']:.4f} | "
            f"Train Accuracy: {train_result['accuracy'] * 100:.2f}% | "
            f"Val Loss: {val_result['loss']:.4f} | "
            f"Val Accuracy: {val_result['accuracy'] * 100:.2f}% | "
            f"LR: {current_lr:.6f} | "
            f"Time: {duration:.1f}s"
        )

        if val_result["loss"] < best_val_loss:
            best_val_loss = val_result["loss"]
            best_accuracy = val_result["accuracy"]
            best_weights = copy.deepcopy(model.state_dict())

            torch.save(
                {
                    "model_state_dict": best_weights,
                    "classes": classes,
                    "image_size": image_size,
                    "best_val_accuracy": best_accuracy,
                    "best_val_loss": best_val_loss
                },
                checkpoint_path
            )

            epochs_without_improvement = 0

            print("Best model checkpoint saved.")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping triggered after "
                f"{epoch + 1} epochs."
            )
            break

    model.load_state_dict(best_weights)

    return model, history

def evaluate_model(model, test_loader, device, classes):
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    accuracy = accuracy_score(all_labels, all_predictions)

    precision = precision_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions
    )

    report = classification_report(
        all_labels,
        all_predictions,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "predictions": all_predictions,
        "labels": all_labels
    }


def save_evaluation(results, output_dir, classes):
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / "evaluation_metrics.json"

    serializable_results = {
        key: value
        for key, value in results.items()
        if key not in ["predictions", "labels"]
    }

    report_path.write_text(
        json.dumps(serializable_results, indent=4),
        encoding="utf-8"
    )

    report_df = pd.DataFrame(
        results["classification_report"]
    ).transpose()

    report_df.to_csv(
        output_dir / "classification_report.csv"
    )

    matrix = np.array(results["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(
        matrix,
        interpolation="nearest",
        cmap="Blues"
    )

    ax.set_title("Bird vs Drone Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))

    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center"
            )

    fig.colorbar(image)
    fig.tight_layout()

    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=200
    )

    plt.close(fig)

    print("\nTEST CLASSIFICATION REPORT")

    print(
        classification_report(
            results["labels"],
            results["predictions"],
            target_names=classes,
            zero_division=0
        )
    )


def save_training_history(history, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    history_path = output_dir / "training_history.json"

    history_path.write_text(
        json.dumps(history, indent=4),
        encoding="utf-8"
    )

    df = pd.DataFrame(history)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        df["epoch"],
        df["train_loss"],
        label="Training Loss"
    )

    ax.plot(
        df["epoch"],
        df["val_loss"],
        label="Validation Loss"
    )

    ax.set_title("Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_dir / "loss_curve.png",
        dpi=200
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        df["epoch"],
        df["train_accuracy"],
        label="Training Accuracy"
    )

    ax.plot(
        df["epoch"],
        df["val_accuracy"],
        label="Validation Accuracy"
    )

    ax.set_title("Training and Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_dir / "accuracy_curve.png",
        dpi=200
    )

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="AeroVision AI CNN Training Pipeline"
    )

    parser.add_argument(
        "--data",
        default="datasets/classification"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=224
    )

    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError("Epochs must be greater than zero.")

    if args.batch_size <= 0:
        raise ValueError("Batch size must be greater than zero.")

    if args.lr <= 0:
        raise ValueError("Learning rate must be greater than zero.")

    if args.patience <= 0:
        raise ValueError("Patience must be greater than zero.")

    if args.image_size <= 0:
        raise ValueError("Image size must be greater than zero.")

    set_seed(42)

    device = torch.device("cpu")

    print("=" * 60)
    print("AEROVISION AI - CNN TRAINING")
    print("=" * 60)

    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Early stopping patience: {args.patience}")

    train_dataset, val_dataset, test_dataset = prepare_datasets(
        args.data,
        args.image_size
    )

    classes = train_dataset.classes

    print("\nDATASET INFORMATION")
    print(f"Classes: {classes}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print(f"Testing images: {len(test_dataset)}")

    train_loader, val_loader, test_loader = create_loaders(
        train_dataset,
        val_dataset,
        test_dataset,
        args.batch_size
    )

    model = BirdDroneCNN(
        num_classes=len(classes)
    ).to(device)

    checkpoint_dir = Path("models")
    reports_dir = Path("reports")

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = (
        checkpoint_dir / "bird_drone_cnn.pth"
    )

    print("\nSTARTING TRAINING")

    model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        learning_rate=args.lr,
        patience=args.patience,
        checkpoint_path=checkpoint_path,
        classes=classes,
        image_size=args.image_size
    )

    save_training_history(
        history,
        reports_dir
    )

    print("\nSTARTING FINAL TEST EVALUATION")

    results = evaluate_model(
        model,
        test_loader,
        device,
        classes
    )

    save_evaluation(
        results,
        reports_dir,
        classes
    )

    print("\nFINAL TEST RESULTS")

    print(
        f"Accuracy: {results['accuracy'] * 100:.2f}%"
    )

    print(
        f"Precision: {results['precision'] * 100:.2f}%"
    )

    print(
        f"Recall: {results['recall'] * 100:.2f}%"
    )

    print(
        f"F1 Score: {results['f1_score'] * 100:.2f}%"
    )

    print("\nTRAINING COMPLETED")
    print(f"Best model: {checkpoint_path}")
    print(f"Reports directory: {reports_dir}")


if __name__ == "__main__":
    main()
