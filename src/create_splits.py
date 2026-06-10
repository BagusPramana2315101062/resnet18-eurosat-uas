from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_DIR = Path("dataset/EuroSAT")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXCLUDED_FOLDERS = {"allBands"}

RANDOM_STATE = 42
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15


def collect_image_paths(dataset_dir: Path) -> pd.DataFrame:
    class_folders = [
        p for p in dataset_dir.iterdir()
        if p.is_dir() and p.name not in EXCLUDED_FOLDERS
    ]
    class_folders = sorted(class_folders, key=lambda x: x.name)

    label_map = {
        class_folder.name: idx
        for idx, class_folder in enumerate(class_folders)
    }

    rows = []

    for class_folder in class_folders:
        label_name = class_folder.name
        label_idx = label_map[label_name]

        image_paths = [
            p for p in class_folder.rglob("*")
            if p.suffix.lower() in VALID_EXTENSIONS
        ]

        for image_path in image_paths:
            rows.append({
                "image_path": str(image_path).replace("\\", "/"),
                "label_name": label_name,
                "label_idx": label_idx
            })

    df = pd.DataFrame(rows)
    return df, label_map


def main():
    print("=== MEMBUAT STRATIFIED SPLIT EuroSAT ===")

    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {DATASET_DIR.resolve()}")

    df, label_map = collect_image_paths(DATASET_DIR)

    print("\nTotal data:", len(df))
    print("Jumlah kelas:", df["label_name"].nunique())

    print("\nDistribusi awal:")
    print(df["label_name"].value_counts().sort_index())

    # Split pertama: train 70%, temporary 30%
    train_df, temp_df = train_test_split(
        df,
        train_size=TRAIN_SIZE,
        stratify=df["label_idx"],
        random_state=RANDOM_STATE
    )

    # Split kedua: temporary 30% dibagi menjadi validation 15% dan test 15%
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["label_idx"],
        random_state=RANDOM_STATE
    )

    # Reset index
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Simpan CSV
    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUTPUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    # Simpan label map
    with open(OUTPUT_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=4)

    # Simpan distribusi dataset
    distribution = pd.DataFrame({
        "train": train_df["label_name"].value_counts().sort_index(),
        "validation": val_df["label_name"].value_counts().sort_index(),
        "test": test_df["label_name"].value_counts().sort_index()
    })

    distribution["total"] = distribution["train"] + distribution["validation"] + distribution["test"]
    distribution.to_csv(OUTPUT_DIR / "dataset_distribution.csv")

    print("\n=== HASIL SPLIT ===")
    print("Training data  :", len(train_df))
    print("Validation data:", len(val_df))
    print("Testing data   :", len(test_df))
    print("Total data     :", len(train_df) + len(val_df) + len(test_df))

    print("\n=== DISTRIBUSI PER KELAS ===")
    print(distribution)

    print("\nFile berhasil disimpan ke folder outputs:")
    print("- outputs/train.csv")
    print("- outputs/val.csv")
    print("- outputs/test.csv")
    print("- outputs/label_map.json")
    print("- outputs/dataset_distribution.csv")


if __name__ == "__main__":
    main()