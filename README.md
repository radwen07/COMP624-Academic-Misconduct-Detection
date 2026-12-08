[github_repository_readme (141).md](https://github.com/user-attachments/files/36064181/github_repository_readme.141.md)# COMP624-Academic-Misconduct-Detection
Leakage-free behavioral intelligence pipeline (ResNet50 + StratifiedKFold + SMOTE + SVM) for academic misconduct detection on ExamCheating_Dataset (COMP 624).
[Uploa# Behavioral Intelligence for Academic Misconduct Detection

**Course:** COMP 624 – Fraud Analysis (Mini-Project)  
**Institution:** Jazan University – College of Engineering & Computer Science (Data Science High Diploma)  
**Academic Year:** 2026 – 2027 (Second Semester)

---

## 👥 Group Members & Contributions

| Student Name | Student ID | Role & Key Contributions |
| :--- | :--- | :--- |
| `Radwan ahmad makbol` | `202609567` | Feature extraction pipeline (ResNet50), dataset structuring, binary target mapping, and technical report |
| `Ali Jaber Ghazi` | `202609528` | Leakage-free `imblearn` CV pipeline (`StandardScaler` + `SMOTE`), hyperparameter tuning across 8 classifiers, and evaluation visualizations (ROC/AUPRC/Confusion Matrix) |

---

## 📌 Project Overview
This repository implements an end-to-end, data-leakage-free machine learning pipeline to detect academic misconduct from examination imagery using the Kaggle **ExamCheating_Dataset**. 

- **Binary Target Formulation:** Consolidates normal behavior into `Class 0 (Normal)` and four misconduct categories (`looking friend`, `giving code`, `giving object`, `cheating`) into `Class 1 (Fraud)`.
- **Visual Feature Extraction:** Uses a frozen, pretrained **ResNet50** CNN backbone to convert raw images into 2,048-dimensional numerical feature vectors.
- **Leakage-Free Preprocessing:** Encapsulates `StandardScaler` and `SMOTE` strictly inside each fold of a 5-fold `StratifiedKFold` cross-validation loop, preserving the natural class distribution of validation folds and the hold-out test set.
- **Algorithm Shootout:** Evaluates and tunes **8 distinct classifiers** optimized for **AUPRC (Average Precision)**.

---

## 📊 Experimental Results (Hold-Out Test Set, N = 376)

| Rank | Model | Recall | Precision | AUPRC | ROC-AUC |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **SVM (Best Model)** | **0.8807** | **0.6154** | **0.6714** | **0.5975** |
| 2 | Logistic Regression | 0.7477 | 0.5699 | 0.6662 | 0.5604 |
| 3 | KNN | 0.2706 | 0.6484 | 0.6135 | 0.5298 |
| 4 | MLP (Neural Network) | 0.6789 | 0.5606 | 0.6080 | 0.5062 |
| 5 | LightGBM | 0.6055 | 0.5946 | 0.5976 | 0.5138 |
| 6 | Random Forest | 0.4771 | 0.5778 | 0.5899 | 0.5114 |
| 7 | XGBoost | 0.5000 | 0.5924 | 0.5872 | 0.5202 |
| 8 | Decision Tree | 0.6147 | 0.6119 | 0.5772 | 0.5094 |

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install imbalanced-learn xgboost lightgbm scikit-learn torch torchvision matplotlib seaborn pillow pandas numpy
```

### 2. Dataset Structure
Download `ExamCheating_Dataset` from Kaggle and organize it as follows:
```text
ExamCheatingDataset/
├── train/
│   ├── normal act/
│   ├── looking friend/
│   ├── giving code/
│   ├── giving object/
│   └── cheating/
└── test/
    └── images/   # Files prefixed with 'good*' (Normal=0) or 'cheat*' (Fraud=1)
```

### 3. Execute Pipeline
```bash
python fraud_detection_pipeline.py
```
This script extracts ResNet50 embeddings, runs 5-fold stratified hyperparameter tuning across all 8 models, exports `results.csv`, and generates `roc_auprc.png` and `confusion_matrix.png`.

---

## ⚖️ Ethical Note
Because false positives in academic integrity carry severe consequences for innocent students, the recommended **SVM** model is designed strictly as a **Human-in-the-Loop (HITL)** triage tool to assist human proctors rather than make autonomous disciplinary decisions.ding github_repository_readme (141).md…]()
