from pathlib import Path
import json
import time
import copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms, models
from tqdm import tqdm


# =========================
# KONFIGURASI PROJECT
# =========================

TRAIN_CSV = Path("outputs/train.csv")
VAL_CSV = Path("outputs/val.csv")
LABEL_MAP_PATH = Path("outputs/label_map.json")

OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("models")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = 10
BATCH_SIZE = 32
NUM_EPOCHS = 30
LEARNING_RATE = 0.0001
PATIENCE_EARLY_STOPPING = 7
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

        return image, label


# =========================
# FUNGSI TRAINING
# =========================

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    running_correct = 0
    total_samples = 0

    loop = tqdm(dataloader, desc="Training", leave=False)

    for images, labels in loop:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        _, preds = torch.max(outputs, 1)

        running_loss += loss.item() * images.size(0)
        running_correct += torch.sum(preds == labels).item()
        total_samples += labels.size(0)

        loop.set_postfix(loss=loss.item())

    epoch_loss = running_loss / total_samples
    epoch_acc = running_correct / total_samples

    return epoch_loss, epoch_acc


def validate_one_epoch(model, dataloader, criterion, device):
    model.eval()

    running_loss = 0.0
    running_correct = 0
    total_samples = 0

    with torch.no_grad():
        loop = tqdm(dataloader, desc="Validation", leave=False)

        for images, labels in loop:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            _, preds = torch.max(outputs, 1)

            running_loss += loss.item() * images.size(0)
            running_correct += torch.sum(preds == labels).item()
            total_samples += labels.size(0)

            loop.set_postfix(loss=loss.item())

    epoch_loss = running_loss / total_samples
    epoch_acc = running_correct / total_samples

    return epoch_loss, epoch_acc


# =========================
# PLOT HISTORY
# =========================

def save_training_plot(history_df):
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
    plt.plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(OUTPUT_DIR / "loss_plot.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_acc"], label="Train Accuracy")
    plt.plot(history_df["epoch"], history_df["val_acc"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(OUTPUT_DIR / "accuracy_plot.png", dpi=300, bbox_inches="tight")
    plt.close()


# =========================
# MAIN PROGRAM
# =========================

def main():
    print("=== TRAINING RESNET18 EUROSTAT ===")
    print("Device:", DEVICE)

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(RANDOM_STATE)
        print("CUDA device:", torch.cuda.get_device_name(0))

    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        label_map = json.load(f)

    print("\nLabel map:")
    for class_name, label_idx in label_map.items():
        print(f"{label_idx}: {class_name}")

    # Transformasi data
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dataset = EuroSATDataset(TRAIN_CSV, transform=train_transform)
    val_dataset = EuroSATDataset(VAL_CSV, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nJumlah data training  :", len(train_dataset))
    print("Jumlah data validation:", len(val_dataset))

    # Load ResNet18 pretrained
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)

    # Ganti fully connected layer akhir menjadi 10 kelas
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, NUM_CLASSES)

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=3
    )

    best_val_loss = float("inf")
    best_model_wts = copy.deepcopy(model.state_dict())
    early_stop_counter = 0

    history = []

    start_time = time.time()

    print("\n=== MULAI TRAINING ===")

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE
        )

        val_loss, val_acc = validate_one_epoch(
            model, val_loader, criterion, DEVICE
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"LR: {current_lr:.8f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "learning_rate": current_lr
        })

        # Early stopping berdasarkan validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            early_stop_counter = 0

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_resnet18_eurosat.pth"
            )

            print("Model terbaik disimpan.")
        else:
            early_stop_counter += 1
            print(f"Early stopping counter: {early_stop_counter}/{PATIENCE_EARLY_STOPPING}")

            if early_stop_counter >= PATIENCE_EARLY_STOPPING:
                print("Early stopping aktif. Training dihentikan.")
                break

    total_time = time.time() - start_time
    print(f"\nTotal waktu training: {total_time / 60:.2f} menit")

    # Load best weights
    model.load_state_dict(best_model_wts)

    # Simpan history
    history_df = pd.DataFrame(history)
    history_df.to_csv(OUTPUT_DIR / "training_history.csv", index=False)

    save_training_plot(history_df)

    print("\nFile output training berhasil disimpan:")
    print("- models/best_resnet18_eurosat.pth")
    print("- outputs/training_history.csv")
    print("- outputs/loss_plot.png")
    print("- outputs/accuracy_plot.png")


if __name__ == "__main__":
    main()