# MLP Architecture Tutorial — Effect of Depth and Width on Neural Network Performance

This repository contains all code, data, models, and documentation for a machine-learning project that investigates how the architecture of a **Multilayer Perceptron (MLP)**—specifically its **depth** (number of hidden layers) and **width** (number of neurons per layer)—affects predictive performance on a gender-classification dataset.

The goal is to understand the trade-offs between underfitting, overfitting, training time, and accuracy by systematically varying model capacity and comparing results.

---

## 📘 Project Overview

This project:

- Loads and preprocesses `gender_classification_v7.csv`
- Trains multiple MLP models with different depths (1–3 layers)
- Trains multiple MLP models with different widths (8–32 neurons)
- Uses **10-fold cross-validation** to estimate performance
- Plots:
  - Accuracy vs. depth  
  - Accuracy vs. width  
- Selects the best architecture
- Trains the final model on the full training set
- Evaluates on a separate test set
- Saves results, images, and model artifacts

All computation is performed using **scikit-learn**, **numpy**, and **matplotlib**.

---

## 🔬 Methodology

### 1. **Dataset**
The dataset contains facial image features (numerical measurements) and a binary class label:
- Male  
- Female

### 2. **Preprocessing**
- Missing values handled by pandas  
- Features standardized using `StandardScaler`  
- Labels encoded with `LabelEncoder`  
- Train/test split (80%/20%)

### 3. **Experiment 1 — Depth Sweep**
Architectures tested:

| Depth | Architecture |
|-------|--------------|
| 1 | (width,) |
| 2 | (width, width) |
| 3 | (width, width, width) |

Width is fixed (e.g., 16 neurons).

### 4. **Experiment 2 — Width Sweep**
Depth is fixed (e.g., 2 layers).

Widths tested:
- 8 neurons
- 32 neurons

### 5. **Model Selection**
The best model is chosen using highest **CV mean accuracy**.

### 6. **Final Training + Evaluation**
The winner architecture is trained on the entire training set.

Metrics computed:
- Accuracy  
- Precision  
- Recall  
- F1-score  
- Confusion Matrix  

Plots and model files are saved in the repo.

---

## 📊 Results Summary

### 🔹 Depth Matters
- 1 layer → Underfitting  
- 2 layers → Best performance (balanced bias/variance)
- 3 layers → No meaningful improvement; sometimes slight drop from overfit

### 🔹 Width Matters
- 8 neurons → Often underfit  
- 32 neurons → Higher accuracy, slightly higher variance  
- Diminishing returns beyond moderate widths

### 🔹 Final Model
- Test accuracy: ~85–90%  
- Balanced performance across both classes  
- Confusion matrix stored as `confusion_matrix_final.png`

---

## 📈 Included Figures

- **acc_vs_depth_small.png**  
  Shows how accuracy changes with hidden layer depth.

- **acc_vs_width_small.png**  
  Shows how model width impacts performance.

- **confusion_matrix_final.png**  
  Final model performance visualization.

---

## 💾 Saved Artifacts

These files allow the final model to be reused elsewhere:

- `final_mlp_model_final.joblib`  
- `scaler_full.joblib`

Load them anytime:

```python
import joblib

model = joblib.load("final_mlp_model_final.joblib")
scaler = joblib.load("scaler_full.joblib")


