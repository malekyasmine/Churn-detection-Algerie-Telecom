[Français](README.md) | **English**

# Churn Detection – Algérie Télécom

Project completed during my internship at Algérie Télécom. It is my first AI project: an exploration of Machine Learning and Deep Learning through a complete pipeline, from data preparation to a prediction app.

**Goal:** predict whether a customer is likely to cancel their subscription (*churn*). This is a binary classification problem with imbalanced classes: 52,137 rows, about 16% of them churn.

## Pipeline

```mermaid
flowchart TD
    A[Excel file] --> B[Cleaning and column selection]
    B --> C[Categorical variable encoding]
    C --> D[Stratified 80 / 20 split]
    D -->|Train| E[SMOTE]
    E --> F[StandardScaler: fit on train]
    F --> G[Training and hyperparameter search]
    D -->|Test| H[StandardScaler: transform only]
    G --> I[Evaluation on the test set]
    H --> I
    I --> J[Model saving]
    J --> K[Streamlit app]
```

1. **Cleaning:** removal of identifiers, columns with too many categories, and columns that reveal the answer (such as the cancellation reason). Offers are grouped into 5 categories: ADSL, FTTH, VDSL, SHDSL and Other (`Autre`).
2. **Encoding:** mostly Label Encoding to compare the models, then One-Hot Encoding for the final model.
3. **Stratified split:** 80% train, 20% test, with the same churn rate in both.
4. **Rebalancing:** SMOTE is applied to the training set only. The test set keeps its original distribution.
5. **Scaling:** `StandardScaler` is fitted on the training set, then applied to the test set.
6. **Training:** `RandomizedSearchCV` (20 combinations, 3 folds, F1 score) for the Machine Learning models. The neural networks are trained for 10 epochs.
7. **Evaluation:** accuracy, precision, recall, F1, ROC AUC, confusion matrix, ROC and precision-recall curves.

## Results

Comparison on the test set (`main_churnAT.ipynb`), sorted by F1:

| Model | Type | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| **Random Forest** | ML | 0.898 | 0.699 | 0.670 | **0.684** | **0.928** |
| XGBoost | ML | 0.882 | 0.651 | 0.608 | 0.629 | 0.889 |
| MLP | DL | 0.875 | 0.622 | 0.607 | 0.614 | 0.888 |
| GRU | DL | 0.866 | 0.584 | 0.643 | 0.612 | 0.893 |
| Logistic Regression | ML | 0.806 | 0.443 | 0.711 | 0.546 | 0.867 |
| KNN | ML | 0.791 | 0.412 | 0.641 | 0.502 | 0.795 |

Model saved for the app (`Final_Model_save.ipynb`):

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| XGBoost + One-Hot Encoding | 0.904 | 0.798 | 0.560 | 0.658 | 0.897 |

**Key takeaways:**
- Predicting "no churn" for everyone would already give about 84% accuracy. F1, recall and ROC AUC are therefore more meaningful here.
- Tree-based models achieve the best F1 scores. On this tabular data, Deep Learning brings no improvement.
- One-Hot Encoding improves XGBoost's precision (0.65 → 0.80) but lowers its recall (0.61 → 0.56).

## Repository structure

```
├── README.md                     # French version
├── README.en.md                  # English version
├── requirements.txt
└── Churn/
    ├── main_churnAT.ipynb        # Exploration and model comparison
    ├── Final_Model_save.ipynb    # Final model training and saving
    ├── app.py                    # Streamlit app
    ├── xgboost_churn_model.pkl   # Final model
    ├── scaler.pkl                # StandardScaler fitted on the training set
    ├── train_columns.pkl         # Columns expected by the model
    └── label_encoder.pkl         # Not used by the app
```

The notebooks and the app interface are in French.

## Installation

With Python 3.13:

```bash
git clone https://github.com/malekyasmine/Churn-detection-Algerie-Telecom.git
cd Churn-detection-Algerie-Telecom
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run the app from the `Churn` folder:

```bash
cd Churn
streamlit run app.py
```

The dataset is not included. The notebooks can be read with their results, but running them again requires the `data_updated.xlsx` file in `Churn/`.

## Limitations and planned improvements

- **App:** the categorical fields in the form (region, contract, offer, etc.) are not yet taken into account in the prediction, because of an encoding issue that needs fixing.
- **Cross-validation:** SMOTE is applied before cross-validation. Including it in an imbalanced-learn `Pipeline` would give more reliable validation scores.
- **Model choice:** compare Random Forest and XGBoost with the same encoding, and tune the decision threshold.
- **SVM:** tried, but the training did not produce a usable result.
- **GRU:** each customer is treated as a sequence of length 1. A monthly history would be needed to make use of this type of network.
- **Interpretability:** add SHAP to explain each prediction.

## Technologies

Python, pandas, scikit-learn, imbalanced-learn, XGBoost, TensorFlow / Keras, Matplotlib, Seaborn, Streamlit
