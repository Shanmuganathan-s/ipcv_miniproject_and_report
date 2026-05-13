import json
from pathlib import Path
from typing import Dict

import joblib
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import (
    CONFUSION_MATRIX_PATH,
    DATASET_DISTRIBUTION_PATH,
    DATASET_SUMMARY_PATH,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    TEST_DIR,
    TUNING_RESULTS_PATH,
    TRAIN_DIR,
)
from .dataset import load_dataset, summarize_dataset
from .features import build_gabor_filter_bank
from .utils import ensure_directories


def build_model_search(cv_splits: int = 3, kernels=None) -> GridSearchCV:
    if kernels is None:
        kernels = ["rbf", "linear"]

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.98, svd_solver="full")),
            ("svm", SVC(probability=False)),
        ]
    )
    param_grid = {
        "svm__kernel": kernels,
        "svm__C": [1, 10, 30],
        "svm__gamma": ["scale"] if kernels == ["linear"] else ["scale", 0.01],
        "svm__class_weight": [None, "balanced"],
    }
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    return GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=1,
        refit=True,
    )


def build_large_dataset_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=120, svd_solver="randomized", random_state=42)),
            ("svm", SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")),
        ]
    )


def save_dataset_distribution(train_summary: Dict[str, object], test_summary: Dict[str, object]) -> None:
    class_names = sorted(
        set(train_summary["class_counts"].keys()) | set(test_summary["class_counts"].keys())
    )
    train_counts = [train_summary["class_counts"].get(name, 0) for name in class_names]
    test_counts = [test_summary["class_counts"].get(name, 0) for name in class_names]

    x_positions = range(len(class_names))
    width = 0.4

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([x - width / 2 for x in x_positions], train_counts, width=width, label="Train")
    ax.bar([x + width / 2 for x in x_positions], test_counts, width=width, label="Test")
    ax.set_xticks(list(x_positions))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylabel("Images")
    ax.set_title("Dataset Distribution by Emotion Class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DATASET_DISTRIBUTION_PATH, dpi=200)
    plt.close(fig)


def train_model() -> Dict[str, object]:
    ensure_directories([MODELS_DIR, OUTPUTS_DIR])

    filters = build_gabor_filter_bank()
    X_train, y_train, class_names = load_dataset(TRAIN_DIR, filters)
    dataset_train_summary = summarize_dataset(TRAIN_DIR)
    dataset_test_summary = summarize_dataset(TEST_DIR)

    if not dataset_train_summary["class_counts"]:
        raise ValueError("Training dataset is empty. Add images under data/raw/train first.")

    if len(y_train) > 5000:
        model = build_large_dataset_model()
        model.fit(X_train, y_train)
        best_params = {
            "pca__n_components": 120,
            "svm__kernel": "rbf",
            "svm__C": 10,
            "svm__gamma": "scale",
            "svm__class_weight": "balanced",
        }
        best_cv_score = None
        cv_splits = None
        tuning_sample_size = 0
    else:
        cv_splits = min(5, min(dataset_train_summary["class_counts"].values()))
        cv_splits = max(2, cv_splits)

        tuning_sample_size = min(len(y_train), 3500)
        if tuning_sample_size < len(y_train):
            X_tune, _, y_tune, _ = train_test_split(
                X_train,
                y_train,
                train_size=tuning_sample_size,
                stratify=y_train,
                random_state=42,
            )
        else:
            X_tune, y_tune = X_train, y_train

        kernels = ["rbf", "linear"]
        search = build_model_search(cv_splits=cv_splits, kernels=kernels)
        search.fit(X_tune, y_tune)
        model = search.best_estimator_
        model.fit(X_train, y_train)
        best_params = search.best_params_
        best_cv_score = float(search.best_score_)
        tuning_sample_size = int(len(y_tune))

    artifact = {
        "model": model,
        "filters": filters,
        "class_names": class_names,
        "best_params": best_params,
        "best_cv_score": best_cv_score,
    }
    joblib.dump(artifact, MODEL_PATH)

    tuning_results = {
        "best_params": best_params,
        "best_cv_score": best_cv_score,
        "cv_splits": cv_splits,
        "tuning_sample_size": tuning_sample_size,
        "full_training_size": int(len(y_train)),
    }
    with open(TUNING_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(tuning_results, f, indent=2)

    with open(DATASET_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "train": dataset_train_summary,
                "test": dataset_test_summary,
            },
            f,
            indent=2,
        )

    save_dataset_distribution(dataset_train_summary, dataset_test_summary)

    metrics = {
        "train_samples": int(len(y_train)),
        "classes": class_names,
        "best_params": best_params,
        "best_cv_score": best_cv_score,
        "dataset_summary_path": str(DATASET_SUMMARY_PATH),
        "dataset_distribution_path": str(DATASET_DISTRIBUTION_PATH),
        "tuning_results_path": str(TUNING_RESULTS_PATH),
    }

    if TEST_DIR.exists() and dataset_test_summary["total_images"] > 0:
        metrics.update(evaluate_model(model, filters, class_names, TEST_DIR))

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def evaluate_model(
    model: Pipeline, filters, class_names, test_dir: Path
) -> Dict[str, object]:
    X_test, y_test, _ = load_dataset(test_dir, filters)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=class_names,
        xticks_rotation=45,
        cmap="Blues",
        ax=ax,
    )
    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=200)
    plt.close(fig)

    return {
        "test_samples": int(len(y_test)),
        "accuracy": float(accuracy),
        "classification_report": report,
        "confusion_matrix_path": str(CONFUSION_MATRIX_PATH),
    }


def print_metrics(metrics: Dict[str, object]) -> None:
    print("Training completed successfully.")
    print(f"Train samples: {metrics['train_samples']}")
    print(f"Classes: {', '.join(metrics['classes'])}")
    print(f"Best SVM params: {metrics['best_params']}")
    if metrics["best_cv_score"] is not None:
        print(f"Best CV score: {metrics['best_cv_score']:.4f}")
    else:
        print("Best CV score: skipped for large-dataset fast training mode")

    if "accuracy" in metrics:
        print(f"Test accuracy: {metrics['accuracy']:.4f}")
        print(f"Metrics saved to: {METRICS_PATH}")
        print(f"Confusion matrix saved to: {CONFUSION_MATRIX_PATH}")
    else:
        print("No test dataset found. Training-only mode completed.")

    print(f"Dataset summary saved to: {DATASET_SUMMARY_PATH}")
    print(f"Dataset distribution saved to: {DATASET_DISTRIBUTION_PATH}")
    print(f"Tuning results saved to: {TUNING_RESULTS_PATH}")
    print(f"Model saved to: {MODEL_PATH}")


def main() -> None:
    metrics = train_model()
    print_metrics(metrics)


if __name__ == "__main__":
    main()
