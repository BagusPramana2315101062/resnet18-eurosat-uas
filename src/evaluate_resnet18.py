from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)


# =========================
# KONFIGURASI
# =========================

TEST_CSV = Path("outputs/test.csv")
LABEL_MAP_PATH = Path("outputs/label_map.json")
MODEL_PATH = Path("models/best_resnet18_eurosat.pth")

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = 10
BATCH_SIZE = 32
RANDOM_STATE = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# DATASET CLASS
# =========================

class EuroSATDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.data = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path = self.data.iloc[idx]["image_path"]
        label = int(self.data.iloc[idx]["label_idx"])

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label, image_path


# =========================
# FUNGSI CONFUSION MATRIX
# =========================

def save_confusion_matrix(cm, class_names):
    plt.figure(figsize=(11, 9))
    plt.imshow(cm)
    plt.title("Confusion Matrix ResNet18-EuroSAT")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(np.arange(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(np.arange(len(class_names)), class_names)
    plt.colorbar()

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=8
            )

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()


def save_normalized_confusion_matrix(cm, class_names):
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(11, 9))
    plt.imshow(cm_normalized)
    plt.title("Normalized Confusion Matrix ResNet18-EuroSAT")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(np.arange(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(np.arange(len(class_names)), class_names)
    plt.colorbar()

    for i in range(cm_normalized.shape[0]):
        for j in range(cm_normalized.shape[1]):
            plt.text(
                j,
                i,
                f"{cm_normalized[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8
            )

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix_normalized.png", dpi=300, bbox_inches="tight")
    plt.close()


# =========================
# SAMPLE PREDICTIONS
# =========================

def denormalize_image(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image = tensor.cpu() * std + mean
    image = torch.clamp(image, 0, 1)
    image = image.permute(1, 2, 0).numpy()

    return image


def save_sample_predictions(model, dataset, class_names, device, num_samples=12):
    model.eval()

    random.seed(RANDOM_STATE)
    indices = random.sample(range(len(dataset)), num_samples)

    plt.figure(figsize=(14, 10))

    with torch.no_grad():
        for plot_idx, dataset_idx in enumerate(indices):
            image_tensor, true_label, _ = dataset[dataset_idx]

            input_tensor = image_tensor.unsqueeze(0).to(device)
            output = model(input_tensor)

            probabilities = torch.softmax(output, dim=1)
            confidence, predicted_label = torch.max(probabilities, 1)

            predicted_label = predicted_label.item()
            confidence = confidence.item()

            image = denormalize_image(image_tensor)

            plt.subplot(3, 4, plot_idx + 1)
            plt.imshow(image)
            plt.axis("off")

            title = (
                f"True: {class_names[true_label]}\n"
                f"Pred: {class_names[predicted_label]}\n"
                f"Conf: {confidence:.2f}"
            )

            plt.title(title, fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sample_predictions.png", dpi=300, bbox_inches="tight")
    plt.close()


# =========================
# MAIN PROGRAM
# =========================

def main():
    print("=== EVALUASI RESNET18 EUROSTAT ===")
    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("CUDA device:", torch.cuda.get_device_name(0))

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")

    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        label_map = json.load(f)

    # label_map format: {"AnnualCrop": 0, ...}
    idx_to_class = {
        int(idx): class_name
        for class_name, idx in label_map.items()
    }

    class_names = [
        idx_to_class[i]
        for i in range(NUM_CLASSES)
    ]

    print("\nClass names:")
    for idx, class_name in enumerate(class_names):
        print(f"{idx}: {class_name}")

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    test_dataset = EuroSATDataset(TEST_CSV, transform=test_transform)

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nJumlah data test:", len(test_dataset))

    # Buat arsitektur ResNet18 tanpa download ulang pretrained weights
    model = models.resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, NUM_CLASSES)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)

    model.eval()

    y_true = []
    y_pred = []

    print("\n=== MULAI EVALUASI TEST SET ===")

    with torch.no_grad():
        for images, labels, _ in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    test_accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True
    )

    print("\n=== TEST ACCURACY ===")
    print(f"{test_accuracy:.4f}")

    print("\n=== CLASSIFICATION REPORT ===")
    print(report_text)

    # Simpan hasil evaluasi
    with open(OUTPUT_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write("=== TEST ACCURACY ===\n")
        f.write(f"{test_accuracy:.4f}\n\n")
        f.write("=== CLASSIFICATION REPORT ===\n")
        f.write(report_text)

    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(OUTPUT_DIR / "classification_report.csv")

    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    save_confusion_matrix(cm, class_names)
    save_normalized_confusion_matrix(cm, class_names)

    save_sample_predictions(
        model=model,
        dataset=test_dataset,
        class_names=class_names,
        device=DEVICE,
        num_samples=12
    )

    print("\nFile evaluasi berhasil disimpan:")
    print("- outputs/classification_report.txt")
    print("- outputs/classification_report.csv")
    print("- outputs/confusion_matrix.csv")
    print("- outputs/confusion_matrix.png")
    print("- outputs/confusion_matrix_normalized.png")
    print("- outputs/sample_predictions.png")


if __name__ == "__main__":
    main()