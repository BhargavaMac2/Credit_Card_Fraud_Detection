
# Credit Card Fraud Detection Using PyOD AutoEncoder

## Project Overview

This project implements an unsupervised deep learning model
for credit card fraud detection using the PyOD AutoEncoder
algorithm. The model identifies potentially fraudulent
transactions by calculating reconstruction errors and
applying an anomaly detection threshold.

This project was developed for Hands-On Assignment 4
in Advanced Artificial Intelligence (MSCS-633-B01)
at the University of the Cumberlands.

## Objectives

- Implement unsupervised fraud detection using PyOD.
- Preprocess and standardize transaction features.
- Train a deep learning AutoEncoder model.
- Detect anomalous credit card transactions.
- Evaluate model performance using multiple metrics.
- Visualize and interpret experimental results.

## Dataset

Source:
https://www.kaggle.com/datasets/whenamancodes/fraud-detection

Dataset characteristics:

- Total transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Input features: 30
- Missing values: 0
- Fraud percentage: 0.1727%

The dataset is not included in this repository due to
its file size. Download creditcard.csv from Kaggle
and place it inside the data directory.

## Technologies Used

- Python 3.11.18
- PyOD 3.6.9
- PyTorch 2.15.0
- Pandas 3.1.2
- NumPy 2.4.6
- Scikit-learn 1.9.1
- Matplotlib 3.11.2
- Seaborn 0.13.2
- Visual Studio Code
- Git and GitHub

## Project Structure

    Credit_Card_Fraud_Detection/
    ├── data/
    │   └── creditcard.csv
    ├── outputs/
    │   ├── confusion_matrix.png
    │   ├── reconstruction_errors.png
    │   ├── roc_curve.png
    │   ├── precision_recall_curve.png
    │   ├── evaluation_results.txt
    │   └── experiment_log.txt
    ├── fraud_detection.py
    ├── requirements.txt
    ├── README.md
    └── .gitignore

The dataset and virtual environment are excluded
from version control.

## Installation and Execution

### 1. Create a virtual environment

    python3.11 -m venv .venv

### 2. Activate the virtual environment

macOS or Linux:

    source .venv/bin/activate

Windows:

    .venv\Scripts\activate

### 3. Install dependencies

    python -m pip install -r requirements.txt

### 4. Prepare the dataset

Download creditcard.csv from the Kaggle dataset URL
and place it in the data directory.

### 5. Run the experiment

    python fraud_detection.py

The experimental results and performance
visualizations are saved in the outputs directory.

## Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | PyOD AutoEncoder |
| Training split | 80% |
| Testing split | 20% |
| Training samples | 227,845 |
| Testing samples | 56,962 |
| Hidden layers | 64, 32, 16 |
| Epochs | 20 |
| Batch size | 256 |
| Learning rate | 0.001 |
| Contamination | 0.002 |
| Optimizer | Adam |
| Dropout rate | 0.1 |
| Random state | 42 |
| Device | CPU |

## Experimental Results

| Metric | Result |
|---|---:|
| Accuracy | 99.7209% |
| Precision | 23.9316% |
| Recall | 28.5714% |
| F1-score | 26.0465% |
| ROC-AUC | 0.944045 |
| Average Precision | 0.173564 |
| Training time | 30.42 seconds |
| Anomaly threshold | 9.479078 |
| Initial training loss | 0.7523 |
| Final training loss | 0.4398 |

## Confusion Matrix

| Actual / Predicted | Legitimate | Fraudulent |
|---|---:|---:|
| Legitimate | 56,775 | 89 |
| Fraudulent | 70 | 28 |

![Confusion Matrix](outputs/confusion_matrix.png)

## Reconstruction Error Distribution

![Reconstruction Errors](outputs/reconstruction_errors.png)

## ROC Curve

![ROC Curve](outputs/roc_curve.png)

## Precision-Recall Curve

![Precision Recall Curve](outputs/precision_recall_curve.png)

## Methodology

1. Load and validate the transaction dataset.
2. Separate input features from ground-truth labels.
3. Perform a stratified 80:20 training and testing split.
4. Fit StandardScaler exclusively on training data.
5. Train the AutoEncoder without class labels.
6. Calculate reconstruction-based anomaly scores.
7. Apply the learned anomaly threshold.
8. Evaluate predictions against testing labels.
9. Generate performance metrics and visualizations.

## Limitations

Although the AutoEncoder achieved a ROC-AUC of 0.9440,
the selected anomaly threshold detected only 28 of
98 fraudulent testing transactions.

The highly imbalanced dataset makes accuracy alone
an unreliable indicator of fraud detection performance.

Future improvements could include validation-based
threshold selection, hyperparameter tuning, alternative
AutoEncoder architectures, and evaluation on additional
transaction datasets.

This implementation is an educational experiment and
is not intended for production financial fraud detection.

## References

- PyOD Documentation:
  https://pyod.readthedocs.io/

- Kaggle Fraud Detection Dataset:
  https://www.kaggle.com/datasets/whenamancodes/fraud-detection

- PyOD GitHub Repository:
  https://github.com/yzhao062/pyod

- Russell, S. J., & Norvig, P. (2020).
  Artificial intelligence: A modern approach
  (4th ed.). Pearson.

## Author

Bhargava Machineni

University of the Cumberlands

Advanced Artificial Intelligence (MSCS-633-B01)

Hands-On Assignment 4

December 2026
