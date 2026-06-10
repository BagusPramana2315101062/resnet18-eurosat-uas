from pathlib import Path
from PIL import Image
import pandas as pd

# Ganti path ini jika struktur folder dataset berbeda
DATASET_DIR = Path("dataset/EuroSAT")

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def find_class_folders(dataset_dir: Path):
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Folder dataset tidak ditemukan: {dataset_dir.resolve()}\n"
            "Pastikan dataset sudah diekstrak ke folder dataset/EuroSAT"
        )

    excluded_folders = {"allBands"}

    class_folders = [
        p for p in dataset_dir.iterdir()
        if p.is_dir() and p.name not in excluded_folders
    ]

    class_folders = sorted(class_folders, key=lambda x: x.name)

    if len(class_folders) == 0:
        raise ValueError(
            f"Tidak ada folder kelas di dalam: {dataset_dir.resolve()}"
        )

    return class_folders

def count_images(class_folders):
    rows = []

    for folder in class_folders:
        images = [
            p for p in folder.rglob("*")
            if p.suffix.lower() in VALID_EXTENSIONS
        ]

        rows.append({
            "class_name": folder.name,
            "num_images": len(images)
        })

    return pd.DataFrame(rows)

def check_sample_image(class_folders):
    for folder in class_folders:
        images = [
            p for p in folder.rglob("*")
            if p.suffix.lower() in VALID_EXTENSIONS
        ]

        if len(images) > 0:
            sample_path = images[0]
            with Image.open(sample_path) as img:
                print("\n=== SAMPLE IMAGE ===")
                print("Path        :", sample_path)
                print("Image size  :", img.size)
                print("Image mode  :", img.mode)
            return

    print("Tidak ditemukan file gambar pada seluruh folder kelas.")

def main():
    print("=== CEK DATASET EuroSAT ===")
    print("Dataset path:", DATASET_DIR.resolve())

    class_folders = find_class_folders(DATASET_DIR)
    df = count_images(class_folders)

    print("\n=== JUMLAH KELAS ===")
    print(len(df))

    print("\n=== DISTRIBUSI GAMBAR PER KELAS ===")
    print(df.to_string(index=False))

    print("\n=== TOTAL GAMBAR ===")
    print(df["num_images"].sum())

    check_sample_image(class_folders)

if __name__ == "__main__":
    main()