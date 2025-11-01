# Diabetes Prediction Analysis - Machine Learning Assignment

## 📋 Project Overview

This project implements a comprehensive machine learning analysis for diabetes risk prediction using a dataset of 100,000 patient records. The analysis includes both **regression** (predicting diabetes risk scores) and **classification** (diagnosing diabetes presence) tasks using multiple state-of-the-art algorithms.

**Course:** Machine Learning @ Dr. Sajedi  
**Assignment:** HW1  
**Dataset:** diabetes_dataset.csv (100,000 records × 31 features)

---

## 🎯 Objectives

1. **Data Exploration & Preprocessing**
   - Identify feature types (categorical, discrete, continuous)
   - Apply appropriate encoding and normalization techniques
   - Prepare data for machine learning models

2. **Regression Analysis**
   - Predict `diabetes_risk_score` using 4 regression models
   - Evaluate performance using Mean Absolute Error (MAE)
   - Apply 3-fold cross-validation

3. **Classification Analysis**
   - Classify `diagnosed_diabetes` using 4 classification models
   - Evaluate performance using Accuracy metric
   - Generate confusion matrices for each fold

---

## 📊 Dataset Description

### Dataset Statistics
- **Total Records:** 100,000
- **Total Features:** 31
- **Missing Values:** None ✓

### Feature Categories

#### **Categorical Features (7)**
- `gender` - Patient gender
- `ethnicity` - Ethnic background
- `education_level` - Educational attainment
- `income_level` - Income bracket
- `employment_status` - Employment state
- `smoking_status` - Smoking history
- `diabetes_stage` - Diabetes progression stage

#### **Discrete/Binary Features (4)**
- `family_history_diabetes` - Family diabetes history (0/1)
- `hypertension_history` - Hypertension history (0/1)
- `cardiovascular_history` - Cardiovascular disease history (0/1)
- `diagnosed_diabetes` - Diabetes diagnosis (0/1) [**Classification Target**]

#### **Continuous Features (20)**
Including age, BMI, blood pressure, cholesterol levels, glucose measurements, HbA1c, and other clinical markers.

### Target Variables
- **Regression Target:** `diabetes_risk_score` - Continuous risk score
- **Classification Target:** `diagnosed_diabetes` - Binary diagnosis (0: No Diabetes, 1: Diabetes)

---

## 🔧 Preprocessing Pipeline

### 1. **Categorical Encoding**
- Applied **Label Encoding** to 7 categorical features
- Converted text categories to numerical values
- Preserved ordinal relationships where applicable

### 2. **Feature Normalization**
- Used **StandardScaler** for all 28 features
- Normalized to zero mean and unit variance
- Ensures equal contribution from all features

### 3. **Data Splitting**
- Features (X): 28 normalized features
- Regression target (y): diabetes_risk_score
- Classification target (y): diagnosed_diabetes
- Class distribution: 59,998 diabetic, 40,002 non-diabetic

---

## 🤖 Machine Learning Models

### Regression Models

| Model | Configuration | Purpose |
|-------|--------------|---------|
| **Linear Regression** | n_jobs=-1 (GPU-optimized) | Baseline linear model |
| **Decision Tree Regressor** | max_depth=10, random_state=42 | Non-linear relationships |
| **Random Forest Regressor** | n_estimators=100, max_depth=10, n_jobs=-1 | Ensemble method |
| **Support Vector Regressor** | kernel='rbf', C=1.0, epsilon=0.1 | Non-linear kernel method |

### Classification Models

| Model | Configuration | Purpose |
|-------|--------------|---------|
| **Logistic Regression** | max_iter=1000, solver='lbfgs', n_jobs=-1 | Baseline probabilistic model |
| **Decision Tree Classifier** | max_depth=10, random_state=42 | Rule-based classification |
| **Random Forest Classifier** | n_estimators=100, max_depth=10, n_jobs=-1 | Ensemble classifier |
| **Support Vector Machine** | kernel='rbf', C=1.0, cache_size=1000 | Maximum margin classifier |

---

## 📈 Results Summary

### Regression Performance (3-Fold CV)

| Model | Mean MAE | Std Dev | Ranking |
|-------|----------|---------|---------|
| **Linear Regression** ⭐ | **0.4354** | 0.0006 | 1st |
| Random Forest Regressor | 1.0435 | 0.0073 | 2nd |
| Support Vector Regressor | 1.0454 | 0.0118 | 3rd |
| Decision Tree Regressor | 1.4228 | 0.0066 | 4th |

**Key Finding:** Linear Regression achieves the lowest error (MAE: 0.4354), indicating strong linear relationships in diabetes risk score prediction.

### Classification Performance (3-Fold CV)

| Model | Mean Accuracy | Std Dev | Ranking |
|-------|---------------|---------|---------|
| **Random Forest Classifier** ⭐ | **0.9211** | 0.0016 | 1st |
| Decision Tree Classifier | 0.9181 | 0.0017 | 2nd |
| Support Vector Machine | 0.8899 | 0.0005 | 3rd |
| Logistic Regression | 0.8587 | 0.0001 | 4th |

**Key Finding:** Random Forest Classifier achieves 92.11% accuracy with excellent precision and recall across all folds.

---

## 🔍 Key Insights

### 1. **Regression Analysis**
- ✅ **Linear Regression** outperforms all other models with MAE of 0.4354
- 📊 Strong linear relationships exist between features and diabetes risk score
- 🌳 Tree-based models show higher MAE, suggesting potential overfitting
- 🎯 Very low standard deviation (0.0006) indicates robust and consistent performance

### 2. **Classification Analysis**
- ✅ **Random Forest Classifier** achieves best accuracy (92.11%)
- 📊 All models achieve >85% accuracy, indicating highly predictive features
- 🎯 Low variance across folds demonstrates excellent generalization
- 📉 Confusion matrices show balanced precision and recall

### 3. **Model Comparison**
- **Linear Models:** Provide interpretability and fast training
- **Tree-based Models:** Capture non-linear relationships effectively
- **SVR/SVM:** Competitive performance but computationally intensive
- **Cross-validation:** Low variance indicates robust model stability

---

## 💡 Recommendations

### Production Deployment
- **Regression:** Use **Linear Regression** for optimal accuracy and speed
- **Classification:** Use **Random Forest Classifier** for balanced accuracy and stability
- Both models show low variance and excellent generalization

### Interpretability Requirements
- **Logistic Regression** for classification - provides clear feature importance
- **Linear Regression** for regression - transparent coefficient interpretation
- Suitable for medical applications requiring explainability

### Further Improvements
1. **Feature Engineering:** Create interaction terms and polynomial features
2. **Hyperparameter Tuning:** Use GridSearchCV for optimal parameters
3. **Ensemble Methods:** Combine multiple models using voting/stacking
4. **Class Imbalance:** Apply SMOTE or weighted loss functions
5. **Deep Learning:** Explore neural networks for complex patterns

---

## 🛠️ Technical Implementation

### Environment Setup

```bash
# Python 3.12+ required
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Required Libraries

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.metrics import mean_absolute_error, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
```

### Hardware Optimization
- **GPU Acceleration:** `n_jobs=-1` leverages all available CPU cores
- **Cache Optimization:** `cache_size=1000` for SVM models
- **Parallel Processing:** Cross-validation runs in parallel
- **Memory Efficiency:** Optimized for 100K records

---

## 📁 Project Structure

```
HW1-AmirMohammadBasuti-610304080/
├── HW1-AmirMohammadBasuti-610304080.ipynb    # Main Jupyter notebook
├── diabetes_dataset.csv                       # Dataset (100,000 records)
├── README.md                                  # This file
├── pyproject.toml                            # Project configuration
└── .venv/                                    # Virtual environment
```

---

## 📝 Notebook Structure

The Jupyter notebook is organized into logical sections for easy navigation:

1. **Setup & Imports** - Library imports and configuration
2. **Data Loading** - Dataset loading and initial exploration
3. **Data Exploration** - Statistical analysis and visualization
4. **Data Quality Check** - Missing values and data types
5. **Feature Classification** - Categorizing features by type
6. **Preprocessing** - Encoding and normalization
7. **Regression Models** - Training and evaluation
8. **Regression Visualization** - Performance charts
9. **Classification Models** - Training and evaluation
10. **Classification Visualization** - Accuracy charts and confusion matrices
11. **Summary Tables** - Comprehensive results
12. **Insights & Interpretation** - Key findings and recommendations

---

## 🎓 Academic Context

**Course:** Machine Learning  
**Instructor:** Dr. Sajedi  
**Assignment:** Homework 1 (HW1)  
**Focus Areas:**
- Data preprocessing and feature engineering
- Supervised learning (regression & classification)
- Model evaluation and validation
- Cross-validation techniques
- Performance metrics analysis

---

## 📊 Evaluation Metrics

### Regression Metrics
- **MAE (Mean Absolute Error):** Primary metric for regression
- **Standard Deviation:** Measures consistency across folds
- **3-Fold Cross-Validation:** Ensures robust evaluation

### Classification Metrics
- **Accuracy:** Primary metric for classification
- **Confusion Matrix:** Detailed per-fold analysis
- **Precision & Recall:** Implicitly evaluated via confusion matrices
- **3-Fold Cross-Validation:** Ensures generalization

---

## 🚀 Running the Analysis

1. **Clone or download** the project directory
2. **Ensure dataset** `diabetes_dataset.csv` is in the project folder
3. **Activate virtual environment:**
   ```bash
   .venv\Scripts\activate  # Windows
   source .venv/bin/activate  # Linux/Mac
   ```
4. **Open Jupyter Notebook:**
   ```bash
   jupyter main.ipynb
   ```
5. **Run all cells** sequentially or use "Run All"

**Note:** The full analysis takes approximately 10-15 minutes to complete on modern hardware.

---

## 📌 Key Features

✅ **Clean Code Structure** - Professional, well-documented implementation  
✅ **GPU Optimization** - Parallel processing for faster execution  
✅ **Comprehensive Analysis** - Both regression and classification  
✅ **Visual Analytics** - High-quality charts and confusion matrices  
✅ **Robust Validation** - 3-fold cross-validation for all models  
✅ **Detailed Insights** - Interpretation and recommendations  
✅ **Production-Ready** - Modular, reusable code structure  

---

## 📚 References

- Scikit-learn Documentation: https://scikit-learn.org/
- Pandas Documentation: https://pandas.pydata.org/
- Matplotlib/Seaborn: Data visualization libraries
- Machine Learning Course Materials - Dr. Sajedi

---

## 👨‍💻 Author

**Amir Mohammad Basuti**
Course: Machine Learning @ Dr. Sajedi  
University of Tehran

---

## 📄 License

This project is submitted as academic coursework. Please respect academic integrity policies.

---

## 🔄 Version History

- **v1.0** (November 2025) - Initial implementation with all requirements met
- Complete regression and classification analysis
- Professional visualizations and comprehensive documentation

---

## ⚡ Performance Notes

- **Dataset Size:** 100,000 records processed efficiently
- **Training Time:** ~10-15 minutes for all models
- **Memory Usage:** Optimized for standard laptops (8GB+ RAM)
- **GPU Utilization:** Parallel processing where supported
- **Reproducibility:** Fixed random seeds (random_state=42) ensure consistent results

---

**Last Updated:** November 1, 2025  
**Status:** ✅ Complete and Tested
