from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 10
OUTPUT_PATH = Path("outputs/model_summary.txt")


def main():
    model = models.resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, NUM_CLASSES)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    fc_params = (num_features + 1) * NUM_CLASSES

    summary_text = f"""
=== MODEL SUMMARY RESNET18-EUROSAT ===

Model:
ResNet18

Modifikasi:
Fully connected layer akhir diganti dari 1000 kelas ImageNet menjadi 10 kelas EuroSAT.

Input model:
224 x 224 x 3

Output model:
10 kelas

Jumlah fitur sebelum fully connected:
{num_features}

Perhitungan parameter fully connected baru:
Parameter = (input fitur + bias) x jumlah kelas
Parameter = ({num_features} + 1) x {NUM_CLASSES}
Parameter = {fc_params}

Total parameter model setelah modifikasi:
{total_params:,}

Total trainable parameter:
{trainable_params:,}
"""

    print(summary_text)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(f"File disimpan: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
