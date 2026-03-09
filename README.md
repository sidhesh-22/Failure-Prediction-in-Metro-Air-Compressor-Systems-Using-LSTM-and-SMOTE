# 🚇 Failure Prediction in Metro Air Compressor Systems Using LSTM and SMOTE

> **Domain: Predictive Maintenance & Deep Learning** | LSTM · SMOTE · TensorFlow · Python

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep_Learning-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![SMOTE](https://img.shields.io/badge/imbalanced--learn-SMOTE-green)](https://imbalanced-learn.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Evaluation-orange?logo=scikitlearn)](https://scikit-learn.org/)

---

## 📋 Table of Contents
- [Executive Summary](#-executive-summary)
- [Business Problem](#-business-problem)
- [Methodology](#-methodology)
- [Skills & Tools](#-skills--tools)
- [Results & Business Recommendations](#-results--business-recommendations)
- [Next Steps](#-next-steps)

---

## 📌 Executive Summary

Metro systems are the backbone of urban mobility — and their air compressor subsystems are critical to safe, uninterrupted operation. When compressors fail unexpectedly, the consequences range from costly service delays to passenger safety risks. This project builds a **deep learning-based predictive maintenance framework** to detect compressor failures *before* they occur, using real-world time-series sensor data.

The core model is a **Long Short-Term Memory (LSTM)** neural network — specifically chosen for its ability to capture long-range temporal dependencies in sequential sensor readings. The most significant technical challenge was severe **class imbalance**: failure events represent only a small fraction of operational records, causing naive models to achieve misleadingly high accuracy while missing almost all actual failures.

This imbalance was addressed using **SMOTE** (Synthetic Minority Oversampling Technique) for synthetic failure sample generation, combined with **dropout** and **L2 regularisation** to prevent overfitting. The model was evaluated using **stratified 5-fold cross-validation** across accuracy, F1-score, and ROC-AUC.

A critical and honest finding: the initial model achieved **99.94% accuracy — and was useless**. The optimised model achieved **76.31% accuracy with balanced precision and recall** — and is deployable. Understanding why that tradeoff matters is the central contribution of this project.

---

## 🧩 Business Problem

Unplanned metro compressor failures result in service disruptions, emergency maintenance costs, and passenger safety risks. Reactive maintenance — fixing failures after they occur — is both expensive and operationally disruptive. **Predictive maintenance** using sensor data offers a path to proactive scheduling: identifying at-risk components before they break down.

| Challenge | Detail |
|---|---|
| Severe class imbalance | Failure events are rare relative to normal operation — naive models predict "no failure" always and still score >90% accuracy |
| Temporal dependencies in sensor data | Standard ML classifiers treat each reading independently; compressor degradation unfolds over *sequences* of readings |
| Overfitting on synthetic minority samples | SMOTE generates interpolated failure samples that models can memorise without learning real failure dynamics |
| Operational cost of false alarms | Excessive false positives erode maintenance team trust and generate unnecessary downtime |

**Research Question:** Can LSTM-based deep learning models accurately predict metro air compressor failures from time-series sensor data in the presence of class imbalance and noise?

---

## 🔬 Methodology

This project followed the **CRISP-DM** (Cross-Industry Standard Process for Data Mining) framework across six structured phases.

### 1. Business Understanding
Defined the operational requirement: an early-warning system that flags compressors approaching failure thresholds, enabling proactive repair scheduling with minimal false alarms. The failure label was derived from discharge valve (DV) pressure — a reading below the critical operational threshold was classified as a failure event.

### 2. Data Understanding & EDA
- **Dataset:** Real-world metro system sensor logs containing time-stamped readings of oil temperature, motor current, DV pressure, reservoir pressure, and additional operational variables
- **Class distribution:** Significant imbalance confirmed — failure events represent a small fraction of total records
- **EDA conducted:**
  - Histograms of key sensor distributions (oil temperature, motor current, DV pressure)
  - Boxplots to identify outliers via z-score analysis
  - Scatter plot: motor current vs. oil temperature coloured by failure label — revealed visible clustering of failure events
  - Time-series anomaly detection plots for oil temperature and DV pressure
  - Correlation heatmap across all features and the failure label — moderate correlations found between reservoir pressure, oil temperature, and motor current

### 3. Data Preparation
- Removed non-informative columns (raw timestamps)
- Applied **StandardScaler** for feature normalisation — required for stable LSTM gradient flow
- Applied **SMOTE** to synthesise new failure-class samples by interpolating between existing minority instances, balancing the training distribution
- Applied **`compute_class_weight`** within the loss function to additionally penalise misclassification of the underrepresented failure class
- Validated SMOTE output using KDE distribution plots — confirming synthetic samples matched original feature distributions without distortion

### 4. Modelling — LSTM Architecture

```
Input (time-series sensor sequence)
        │
        ▼
LSTM Layer (units=64, return_sequences=False)
        │
        ▼
Dropout (rate=0.4)
        │
        ▼
Dense Layer (32 units, ReLU, L2 regularisation λ=0.01)
        │
        ▼
Dense Layer (16 units, ReLU)
        │
        ▼
Output (1 unit, Sigmoid — binary failure classification)
```

**Why LSTM?** Standard classifiers treat each sensor reading as independent. Compressor degradation manifests as patterns *across sequences* — gradual pressure drops, rising temperatures, changing current draws. LSTM's gated memory cells preserve long-range dependencies across these sequences, making them far more appropriate than tabular classifiers for this problem.

**Regularisation strategy:**
- Dropout (0.4) — randomly masks neurons during training to prevent co-adaptation and memorisation of SMOTE artefacts
- L2 regularisation (λ=0.01) — penalises large weight magnitudes, enforcing smoother decision boundaries across noisy sensor data

### 5. Evaluation
- **Stratified 5-fold cross-validation** — preserved class proportions across all folds; each sample used for validation exactly once
- **Metrics:** Accuracy, Precision, Recall, F1-score, Confusion Matrix, ROC-AUC
- Tracked confusion matrices across folds to monitor the precision-recall tradeoff evolution throughout hyperparameter tuning

### 6. Hyperparameter Tuning
Systematically tested:

| Hyperparameter | Range Tested | Finding |
|---|---|---|
| Dropout rate | 0.2 → 0.4 | Higher dropout (0.4) reduced overfitting; slower convergence |
| L2 coefficient | 0.001 → 0.01 | 0.01 improved generalisation; higher values risked underfitting minority class |
| Batch size | 16 → 64 | Smaller batches (22–32) stabilised loss on imbalanced data |
| SMOTE oversampling ratio | Default → adjusted | Excessive oversampling created unrepresentative synthetic points |

---

## 🛠 Skills & Tools

| Category | Tools / Skills |
|---|---|
| **Deep Learning** | TensorFlow / Keras (LSTM, Dense layers, Dropout, L2 regularisation, sigmoid output) |
| **Imbalanced Learning** | SMOTE (imbalanced-learn), `compute_class_weight` (scikit-learn) |
| **Model Evaluation** | Stratified K-Fold CV, confusion matrix, ROC-AUC, F1-score, precision-recall analysis |
| **EDA & Visualisation** | matplotlib, seaborn (histograms, boxplots, scatter plots, KDE plots, heatmaps, time-series anomaly plots) |
| **Data Preprocessing** | StandardScaler, z-score outlier detection, feature selection, timestamp removal |
| **Frameworks & Process** | CRISP-DM, KDD process for feature engineering |
| **Languages** | Python 3.10 |

---

## 📊 Results & Business Recommendations

### The Overfitting Story — Why 99.94% Was the Wrong Answer

| Stage | Accuracy | Reality |
|---|---|---|
| Initial model (post-SMOTE, single split) | **99.94%** | Memorised SMOTE patterns — failed on unseen data; high false positive rate |
| Optimised model (dropout + L2 + 5-fold CV) | **76.31%** | Balanced precision and recall; genuinely generalisable |

This is the most important result in the project. A model that achieves near-perfect accuracy on imbalanced data is almost always overfitting to the majority class or memorising synthetic minority samples. The drop from 99.94% to 76.31% is not a failure — it is evidence that the model now *works*.

### Confusion Matrix Comparison

**Before optimisation:** High false positive rate — model flagged almost everything as a failure, inflating recall while destroying precision.

**After optimisation:** True positives remained high (real failures detected); false positives dramatically reduced — only 253 non-failures incorrectly flagged vs. 86,713 before optimisation.

### Key Findings

- **LSTM successfully captured temporal failure patterns** in compressor sensor sequences that tabular classifiers would miss entirely
- **SMOTE + class weighting together** produced better generalisation than either technique alone
- **DV pressure and oil temperature** showed the strongest correlations with failure labels — consistent with domain knowledge that discharge pressure dropping below threshold is the primary failure indicator
- **Motor current** showed moderate but meaningful correlation — useful as an early-warning precursor signal *before* pressure drops become critical

### Business Recommendations

> **For metro operations teams:** Deploy the optimised model as a **first-pass screening layer** — any sensor window flagged as high-risk triggers a human review by the maintenance team, not an automatic shutdown. This preserves the value of high recall while giving engineers discretion over false alarms.

> **For maintenance scheduling:** Use the model's risk probability score (sigmoid output, not just the binary classification) to **tier maintenance priority**. Scores above 0.8 → immediate inspection; 0.5–0.8 → schedule within 48 hours; below 0.5 → standard cycle. This translates the model's continuous output into actionable operational tiers.

> **On the precision-recall tradeoff:** Each metro operator should tune the **classification threshold** based on their specific cost structure. A network with high daily ridership may prefer higher recall (catch every failure, accept more false alarms) over precision. Operators with limited maintenance capacity may need to tighten precision to avoid alert fatigue. The ROC-AUC curve provides the full operating characteristic to support this decision.

> **On model trust:** The journey from 99.94% → 76.31% should be documented and communicated to stakeholders. A model that honestly acknowledges its limitations builds more operational trust than one that reports inflated metrics.

---

## 🚀 Next Steps

1. **Replace SMOTE with GAN-based data augmentation** — a Generative Adversarial Network or LSTM Variational Autoencoder could produce more physically realistic failure scenarios than interpolation, capturing subtle non-linear degradation dynamics that SMOTE misses
2. **Real-time streaming inference** — wrap the trained LSTM in a streaming pipeline (Kafka + Spark Structured Streaming) to score live sensor windows continuously, rather than batch evaluation
3. **Bayesian hyperparameter optimisation** — replace manual grid search with Optuna or Hyperopt to efficiently explore the dropout / L2 / batch size / SMOTE ratio space
4. **Benchmark against alternative architectures** — compare LSTM against Temporal Convolutional Networks (TCN) and Transformer-based time-series classifiers to establish whether LSTM remains the best architecture for this specific failure pattern
5. **Interpretability layer** — apply SHAP values to the model's predictions to identify which sensor readings and time steps most strongly drive individual failure predictions, enabling maintenance engineers to understand *why* a specific compressor was flagged

