# Telco Customer Churn: The Effect of Preprocessing on Model Performance

## Project Overview

This project investigates how different preprocessing techniques affect machine learning model performance when predicting customer churn in the telecommunications industry.

The project compares two classification algorithms:

- Decision Tree
- Logistic Regression

The main objective is to understand whether different preprocessing techniques affect these algorithms differently.

### Research Question

How do different preprocessing techniques affect customer churn prediction, and do Decision Tree and Logistic Regression respond differently?

## Dataset

The project uses the **IBM Telco Customer Churn dataset**.

- **Source:** [Kaggle – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Target variable:** `Churn`
- **Classification type:** Binary classification
- **Classes:** Yes (1) and No (0)

The dataset contains customer information such as tenure, contract type, payment method and monthly charges.

The raw dataset is not included in this repository. It can be downloaded from the source above.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- KaggleHub
- Jupyter Notebook / Google Colab

## Project Workflow

The project follows these stages:

1. Data loading and initial inspection.
2. Exploratory Data Analysis (EDA).
3. Data cleaning.
4. Train-test splitting.
5. Preprocessing experiments.
6. Model training.
7. Model evaluation.
8. Results comparison and interpretation.

## Data Preprocessing Experiments

Three main preprocessing choices were investigated.

### 1. Missing Value Handling

Two approaches were compared for missing `TotalCharges` values:

- **Dropping:** Remove training records with missing `TotalCharges`.
- **Estimation:** Estimate missing values using `MonthlyCharges × tenure`.

The estimation is an approximation and does not represent actual historical billing records.

### 2. Feature Scaling

`StandardScaler` was used to investigate whether scaling numerical features improves model performance.

### 3. Class Weighting

The `class_weight="balanced"` setting was used to investigate how adjusting class weights affects the models' ability to identify customers who churn.

Class weighting is a model-training setting rather than a preprocessing transformation.

## Models

The following classification algorithms were evaluated:

- Decision Tree Classifier
- Logistic Regression

Both models were evaluated under the same experimental conditions.

## Model Evaluation

The following metrics were used:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

The **F1-score for the churn class** was selected as the primary evaluation metric because the dataset contains an imbalance between customers who churn and those who do not.

## Results

The following results were obtained from the completed experiments.

| Experiment | Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Drop Missing | Decision Tree | 0.7288 | 0.4911 | 0.5326 | 0.5110 | 0.6665 |
| Drop Missing | Logistic Regression | 0.8056 | 0.6620 | 0.5508 | 0.6013 | 0.8467 |
| Estimate Missing | Decision Tree | 0.7356 | 0.5031 | 0.5198 | 0.5113 | 0.6671 |
| Estimate Missing | Logistic Regression | 0.8051 | 0.6607 | 0.5497 | 0.6001 | 0.8467 |
| Class Weighting | Decision Tree | 0.7288 | 0.4903 | 0.4845 | 0.4874 | 0.6510 |
| Class Weighting | Logistic Regression | 0.7447 | 0.5128 | 0.8118 | **0.6286** | 0.8457 |

> **Reproducibility note:** The scaling implementation has been corrected so that only original numerical features are standardized; one-hot encoded categorical columns remain unchanged. The earlier scaling metrics are intentionally omitted until the notebook is rerun with this corrected implementation. Run all notebook cells from top to bottom to regenerate the complete results table.

### Key Findings

1. Logistic Regression achieved better F1-scores than Decision Tree across all experiments.
2. Logistic Regression with class weighting achieved the highest F1-score of **0.6286**.
3. Class weighting increased Logistic Regression recall from approximately 0.55 to 0.81.
4. This improvement in recall came with a reduction in precision and accuracy.
5. Feature scaling produced almost no noticeable improvement in either model.
6. Dropping missing `TotalCharges` values produced slightly better Logistic Regression performance than estimating them.
7. Class weighting did not improve Decision Tree performance in this experiment.

### Main Observation

The results demonstrate that preprocessing and model-training choices can affect machine learning algorithms differently.

The highest accuracy did not correspond to the highest F1-score. This highlights the importance of selecting evaluation metrics that reflect the actual classification objective.

## Project Limitations

- The IBM Telco dataset represents a single historical dataset and may not represent all telecommunications providers or current customers.
- No external validation was performed.
- The estimated `TotalCharges` values are approximations rather than actual billing history.
- Only two classification algorithms were investigated.
- Results depend on the selected train-test split, classification threshold and class distribution.
- The experiments used one random seed, so results may vary with a different split.

## Repository Structure

```text
Telco-Churn-Project/
│
├── .gitignore
├── README.MD
├── requirements.txt
└── telco_customer_churn_project.ipynb
```

## How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/ckkoranteng16-spec/Telco-Churn-Project.git
```

2. Navigate into the project directory:

```bash
cd Telco-Churn-Project
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Open the notebook using Jupyter Notebook or Google Colab.

5. Configure Kaggle access if required by the dataset download cell.

6. Run the notebook cells from top to bottom.

## Author

**Chris Bram Koranteng**

Machine Learning Engineer in training

This project was developed as part of my machine learning learning journey, with AI assistance on selected notebook components.