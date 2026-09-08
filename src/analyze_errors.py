from pathlib import Path
import pandas as pd

CM_PATH = Path("outputs/confusion_matrix.csv")
OUTPUT_PATH = Path("outputs/misclassification_summary.csv")


def main():
    cm = pd.read_csv(CM_PATH, index_col=0)

    errors = []

    for true_label in cm.index:
        for pred_label in cm.columns:
            if true_label != pred_label:
                count = int(cm.loc[true_label, pred_label])
                if count > 0:
                    errors.append({
                        "true_label": true_label,
                        "predicted_label": pred_label,
                        "error_count": count
                    })

    error_df = pd.DataFrame(errors)
    error_df = error_df.sort_values(by="error_count", ascending=False)

    print("=== TOP MISCLASSIFICATION ===")
    print(error_df.head(20).to_string(index=False))

    error_df.to_csv(OUTPUT_PATH, index=False)

    print("\nFile disimpan:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
