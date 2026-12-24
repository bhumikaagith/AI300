"""Train an Iris classifier and save it as an MLflow model.

Run locally:   python train.py
Run in Azure:  az ml job create --file train-job.yml
"""
import argparse
import shutil
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--C", type=float, default=1.0,
                        help="Inverse regularisation strength")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--flowers", default="flowers.csv",
                        help="CSV of new flowers to classify after training")
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Load the Iris dataset that ships with scikit-learn
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=FEATURES)
    y = pd.Series(iris.target_names[iris.target], name="species").astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    with mlflow.start_run():
        # 2. Train
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=args.C, max_iter=200)
        )
        model.fit(X_train, y_train)

        # 3. Evaluate
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        print(f"Accuracy: {accuracy:.4f}")
        print(classification_report(y_test, predictions))

        mlflow.log_param("C", args.C)
        mlflow.log_param("test_size", args.test_size)
        mlflow.log_metric("accuracy", accuracy)

        # 4. Save the model (Azure ML uploads the outputs folder automatically)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        model_dir = output_dir / "model"
        if model_dir.exists():
            shutil.rmtree(model_dir)
        mlflow.sklearn.save_model(
            model,
            str(model_dir),
            signature=infer_signature(X_train, model.predict(X_train)),
        )
        print(f"Model saved to {model_dir}")

        # 5. Classify the sample flowers
        flowers = pd.read_csv(args.flowers)
        flowers["prediction"] = model.predict(flowers[FEATURES])
        flowers.to_csv(output_dir / "predictions.csv", index=False)
        print(flowers.to_string(index=False))


if __name__ == "__main__":
    main()
