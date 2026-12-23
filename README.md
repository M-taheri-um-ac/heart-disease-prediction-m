# Heart Disease Prediction – Machine Learning Model Comparison

## Project Overview

This project focuses on predicting the presence of heart disease using machine learning classification algorithms.

The main objective is to build, evaluate, and compare multiple classification models under a consistent experimental setup. The project explores data preprocessing, feature transformation, model training, hyperparameter tuning, cross-validation, and ensemble learning techniques.

A particular emphasis is placed on preventing data leakage and evaluating model performance using multiple classification metrics.

## Dataset

The dataset contains **918 records and 12 columns**, including 11 input features and one target variable.

**Target Variable:**
- `HeartDisease`
  - `0`: No Heart Disease
  - `1`: Heart Disease

**Features:**

| Feature | Description |
|---|---|
| Age | Age of the patient |
| Sex | Gender |
| ChestPainType | Type of chest pain |
| RestingBP | Resting blood pressure |
| Cholesterol | Serum cholesterol |
| FastingBS | Fasting blood sugar |
| RestingECG | Resting ECG results |
| MaxHR | Maximum heart rate |
| ExerciseAngina | Exercise-induced angina |
| Oldpeak | ST depression |
| ST_Slope | Slope of the peak exercise ST segment |

## Project Workflow

### 1. Data Exploration and Analysis (EDA)
- Dataset structure and statistical overview
- Target variable distribution
- Identification of invalid zero values
- Numerical feature distributions
- Outlier detection using the IQR method
- Analysis of numerical and categorical features in relation to the target variable
- Group-based statistical analysis

### 2. Data Preprocessing
- Replacing invalid zero values in `Cholesterol` and `RestingBP` with missing values.
- Separating numerical, categorical, and binary features.
- Handling missing numerical values using median imputation.
- Handling missing categorical values using most frequent imputation.
- Applying StandardScaler to numerical features.
- Applying One-Hot Encoding to categorical features.

All preprocessing steps were implemented using Scikit-learn Pipelines and ColumnTransformer.

### 3. Train-Test Split

The dataset was divided into training and testing sets:

- Training set: 80% (734 records)
- Testing set: 20% (184 records)
- Random State: 42
- Stratified sampling was used to preserve class distribution.

The test set was kept separate from model training and cross-validation.

### 4. Classification Models

The following models were implemented and compared:

**Individual Models**
- Logistic Regression
- Decision Tree
- Pruned Decision Tree
- Random Forest
- Support Vector Machine (SVM)

**Ensemble Models**
- Bagging + Logistic Regression
- Bagging + Decision Tree
- Bagging + Random Forest
- Bagging + SVM

### 5. Cross-Validation and Hyperparameter Tuning

- Stratified 5-Fold Cross-Validation
- Evaluation of training and validation performance
- Analysis of mean scores and standard deviations
- Decision Tree post-pruning using Cost Complexity Pruning
- Hyperparameter tuning for Random Forest and SVM
- Comparison of individual models with their Bagging counterparts

### 6. Model Evaluation

The models were evaluated using the following metrics:

- Accuracy
- Precision
- Recall (Sensitivity)
- F1-score
- ROC-AUC
- Confusion Matrix
- False Positive (FP)
- False Negative (FN)

Special attention was given to False Negatives because failing to identify a patient with heart disease can be particularly important in a medical classification problem.

## Results and Model Comparison

The following table presents the final model comparison using 5-fold cross-validation and an independent test set.

| Model | CV ROC-AUC | Test Accuracy | Recall | Precision | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.9321 | 88.59% | 93.14% | 87.16% | 0.9287 |
| Bagging + Random Forest | 0.9310 | 88.59% | 93.14% | 87.16% | 0.9305 |
| Logistic Regression | 0.9219 | 89.13% | 91.18% | 89.42% | 0.9329 |
| Bagging + SVM | 0.9217 | 87.50% | 88.24% | 89.11% | 0.9412 |
| Bagging + Logistic Regression | 0.9215 | 89.13% | 91.18% | 89.42% | 0.9326 |
| SVM | 0.9206 | 85.87% | 86.27% | 88.00% | 0.9387 |
| Bagging + Decision Tree | 0.9105 | 84.78% | 86.27% | 86.27% | 0.9143 |
| Pruned Decision Tree | 0.8855 | 80.43% | 89.22% | 78.45% | 0.8688 |
| Unpruned Decision Tree | 0.7960 | 73.91% | 72.55% | 78.72% | 0.7408 |

### Key Observations

- Random Forest achieved the highest mean cross-validation ROC-AUC (0.9321).
- Logistic Regression achieved the highest test accuracy (89.13%) among the compared models.
- Random Forest achieved a recall of 93.14%, identifying a high proportion of positive cases.
- Bagging improved the performance of the Decision Tree compared with its individual implementation.
- Pruning reduced the Decision Tree's overfitting, although its performance remained below several other models.
- Bagging did not produce a substantial improvement over the original Logistic Regression model.

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Key Concepts Practiced

- Exploratory Data Analysis (EDA)
- Data Cleaning and Missing Value Imputation
- Outlier Detection
- Feature Scaling and Encoding
- Data Leakage Prevention
- Machine Learning Pipelines
- Logistic Regression
- Decision Trees and Pruning
- Random Forest
- Support Vector Machines
- Ensemble Learning
- Bootstrap Aggregating (Bagging)
- Stratified K-Fold Cross-Validation
- Hyperparameter Tuning
- Classification Evaluation Metrics
- ROC Curves and Confusion Matrices

## Project Structure

```text
Heart-Disease-Prediction/
│
├── FULL Models.html
├── heart.csv
└── README.md
```

## Disclaimer

This project is developed for educational and machine learning practice purposes. The models are not intended for clinical diagnosis or medical decision-making.

The results should not be interpreted as evidence of clinical reliability.

---

**Author:** [Your Name]

**GitHub:** [Your GitHub Profile]
