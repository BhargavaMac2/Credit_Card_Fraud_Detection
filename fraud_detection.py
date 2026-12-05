
"""
Credit Card Fraud Detection Using PyOD AutoEncoder.

This program applies unsupervised deep learning to detect
anomalous credit card transactions using reconstruction errors.
Ground-truth labels are reserved for splitting and evaluation.
"""

from pathlib import Path
from time import perf_counter

import matplotlib

# Save plots without requiring an interactive display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from pyod.models.auto_encoder import AutoEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "creditcard.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CONTAMINATION = 0.002
EPOCHS = 20
BATCH_SIZE = 256
LEARNING_RATE = 0.001
DEVICE = "cpu"


def print_section(title):
    """Display a formatted section heading."""
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def load_dataset():
    """Load and validate the credit card transaction dataset."""

    print_section("STEP 1: DATASET LOADING")

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    dataset = pd.read_csv(DATA_PATH)

    required_columns = [
        "Time",
        *[f"V{i}" for i in range(1, 29)],
        "Amount",
        "Class",
    ]

    if not set(required_columns).issubset(dataset.columns):
        raise ValueError("Required dataset columns are missing.")

    dataset = dataset[required_columns]

    if dataset.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if set(dataset["Class"].unique()) != {0, 1}:
        raise ValueError("Invalid transaction class labels.")

    print(f"Dataset shape: {dataset.shape}")
    print(f"Total transactions: {len(dataset):,}")
    print(f"Missing values: {dataset.isnull().sum().sum()}")
    print(f"Legitimate: {(dataset['Class'] == 0).sum():,}")
    print(f"Fraudulent: {(dataset['Class'] == 1).sum():,}")
    print(f"Fraud percentage: {dataset['Class'].mean() * 100:.4f}%")

    return dataset


def preprocess_data(dataset):
    """Split and standardize features without test-data leakage."""

    print_section("STEP 2: DATA PREPROCESSING")

    # Separate input features from ground-truth labels.
    features = dataset.drop(columns=["Class"])
    labels = dataset["Class"]

    # Preserve the class distribution in both subsets.
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    # Fit the scaler exclusively on training data.
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Training samples: {len(X_train):,}")
    print(f"Testing samples: {len(X_test):,}")
    print(f"Input features: {X_train.shape[1]}")
    print(f"Training fraud cases: {int(y_train.sum()):,}")
    print(f"Testing fraud cases: {int(y_test.sum()):,}")
    print("Feature standardization completed.")
    print("Class excluded from model input.")
    print("Preprocessing completed successfully.")

    return X_train_scaled, X_test_scaled, y_test.to_numpy()


def train_model(X_train):
    """Train the unsupervised PyOD AutoEncoder."""

    print_section("STEP 3: AUTOENCODER MODEL TRAINING")

    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Contamination: {CONTAMINATION:.4f}")
    print(f"Processing device: {DEVICE}")
    print("Starting unsupervised training...\n")

    model = AutoEncoder(
        contamination=CONTAMINATION,
        preprocessing=False,
        lr=LEARNING_RATE,
        epoch_num=EPOCHS,
        batch_size=BATCH_SIZE,
        optimizer_name="adam",
        hidden_neuron_list=[64, 32, 16],
        dropout_rate=0.1,
        batch_norm=True,
        random_state=RANDOM_STATE,
        device=DEVICE,
        verbose=2,
    )

    start_time = perf_counter()

    # Train using features only, without class labels.
    model.fit(X_train)

    training_time = perf_counter() - start_time

    print("\nAutoEncoder training completed successfully.")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Anomaly threshold: {model.threshold_:.6f}")

    return model, training_time


def evaluate_model(model, X_test, y_test, training_time):
    """Evaluate anomaly predictions using held-out test labels."""

    print_section("STEP 4: FRAUD DETECTION AND EVALUATION")

    # Higher reconstruction errors indicate greater abnormality.
    anomaly_scores = model.decision_function(X_test)

    # Apply the threshold learned during training.
    predictions = (
        anomaly_scores > model.threshold_
    ).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, anomaly_scores),
        "Average Precision": average_precision_score(
            y_test, anomaly_scores
        ),
    }

    matrix = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Legitimate", "Fraudulent"],
        digits=4,
        zero_division=0,
    )

    result_lines = [
        "CREDIT CARD FRAUD DETECTION RESULTS",
        "=" * 65,
        f"Testing transactions: {len(y_test):,}",
        f"Actual fraudulent transactions: {int(y_test.sum()):,}",
        f"Predicted anomalies: {int(predictions.sum()):,}",
        f"Training time: {training_time:.2f} seconds",
        f"Anomaly threshold: {model.threshold_:.6f}",
        "",
        "PERFORMANCE METRICS",
    ]

    for name, value in metrics.items():
        result_lines.append(f"{name:20}: {value:.6f}")

    result_lines.extend([
        "",
        "CONFUSION MATRIX",
        f"True Negatives  (TN): {tn:,}",
        f"False Positives (FP): {fp:,}",
        f"False Negatives (FN): {fn:,}",
        f"True Positives  (TP): {tp:,}",
        "",
        "CLASSIFICATION REPORT",
        report,
    ])

    results = "\n".join(result_lines)

    print(results)

    # Save numerical results for documentation.
    (OUTPUT_DIR / "evaluation_results.txt").write_text(
        results, encoding="utf-8"
    )

    return anomaly_scores, matrix, metrics


def save_figure(filename):
    """Save the current figure and release its resources."""

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {filename}")


def generate_visualizations(
    y_test, anomaly_scores, matrix, metrics, threshold
):
    """Generate and save model performance visualizations."""

    print_section("STEP 5: PERFORMANCE VISUALIZATIONS")

    sns.set_theme(style="whitegrid")

    # 1. Confusion matrix.
    plt.figure(figsize=(7, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate", "Fraudulent"],
        yticklabels=["Legitimate", "Fraudulent"],
    )

    plt.title("AutoEncoder Fraud Detection - Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    save_figure("confusion_matrix.png")

    # 2. Reconstruction error distribution.
    plt.figure(figsize=(10, 6))

    # Use a log transformation to display extreme errors.
    transformed_scores = np.log1p(anomaly_scores)

    bins = np.linspace(
        transformed_scores.min(),
        transformed_scores.max(),
        60,
    )

    plt.hist(
        transformed_scores[y_test == 0],
        bins=bins,
        density=True,
        alpha=0.6,
        label="Legitimate",
        color="steelblue",
    )

    plt.hist(
        transformed_scores[y_test == 1],
        bins=bins,
        density=True,
        alpha=0.6,
        label="Fraudulent",
        color="tomato",
    )

    plt.axvline(
        np.log1p(threshold),
        color="black",
        linestyle="--",
        label="Anomaly Threshold",
    )

    plt.title("Reconstruction Error Distribution")
    plt.xlabel("Log(1 + Reconstruction Error)")
    plt.ylabel("Probability Density")
    plt.legend()

    save_figure("reconstruction_errors.png")

    # 3. Receiver operating characteristic curve.
    fpr, tpr, _ = roc_curve(y_test, anomaly_scores)

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {metrics['ROC-AUC']:.4f}",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Classifier",
    )

    plt.title("Receiver Operating Characteristic Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")

    save_figure("roc_curve.png")

    # 4. Precision-recall curve for imbalanced data.
    precision, recall, _ = precision_recall_curve(
        y_test, anomaly_scores
    )

    plt.figure(figsize=(7, 6))

    plt.plot(
        recall,
        precision,
        label=f"AP = {metrics['Average Precision']:.4f}",
    )

    plt.axhline(
        y=y_test.mean(),
        color="gray",
        linestyle="--",
        label="Random Baseline",
    )

    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()

    save_figure("precision_recall_curve.png")


def main():
    """Execute the complete fraud detection experiment."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print_section("CREDIT CARD FRAUD DETECTION USING PYOD")

    dataset = load_dataset()

    X_train, X_test, y_test = preprocess_data(dataset)

    model, training_time = train_model(X_train)

    anomaly_scores, matrix, metrics = evaluate_model(
        model,
        X_test,
        y_test,
        training_time,
    )

    generate_visualizations(
        y_test,
        anomaly_scores,
        matrix,
        metrics,
        model.threshold_,
    )

    print_section("EXPERIMENT COMPLETED SUCCESSFULLY")

    print(f"Results saved in: {OUTPUT_DIR}")
    print("All performance visualizations generated.")


# Execute only when this script is run directly.
if __name__ == "__main__":
    main()
