from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics, inference, performance_on_categorical_slice,
    save_model, train_model,
)

PROJECT_DIR = Path(__file__).resolve().parent
CAT_FEATURES = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]


def main():
    data = pd.read_csv(PROJECT_DIR / "data" / "census.csv", skipinitialspace=True)
    data.columns = data.columns.str.strip()
    for column in CAT_FEATURES + ["salary"]:
        data[column] = data[column].str.strip()

    train, test = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data["salary"]
    )
    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=CAT_FEATURES, label="salary"
    )
    X_test, y_test, _, _ = process_data(
        test, categorical_features=CAT_FEATURES, label="salary",
        training=False, encoder=encoder, lb=lb
    )
    model = train_model(X_train, y_train)
    model_dir = PROJECT_DIR / "model"
    model_dir.mkdir(exist_ok=True)
    save_model(model, model_dir / "model.pkl.gz")
    save_model(encoder, model_dir / "encoder.pkl")
    save_model(lb, model_dir / "lb.pkl")

    precision, recall, f1 = compute_model_metrics(
        y_test, inference(model, X_test)
    )
    print(f"Precision: {precision:.4f}  Recall: {recall:.4f}  F1: {f1:.4f}")

    with open(PROJECT_DIR / "slice_output.txt", "w") as output:
        for column in CAT_FEATURES:
            for value in sorted(test[column].unique()):
                p, r, f = performance_on_categorical_slice(
                    test, column, value, CAT_FEATURES, "salary",
                    encoder, lb, model
                )
                count = (test[column] == value).sum()
                output.write(
                    f"{column}={value} (n={count}): "
                    f"precision={p:.4f}, recall={r:.4f}, F1={f:.4f}\n"
                )


if __name__ == "__main__":
    main()
