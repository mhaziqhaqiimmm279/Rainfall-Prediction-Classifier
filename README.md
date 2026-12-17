# Rainfall Prediction Classifier (Melbourne Region)

A machine learning project that predicts whether it will rain on a given day in the Greater Melbourne area using historical Australian weather data and a tuned `RandomForestClassifier` pipeline.

## Project Overview
This notebook builds an end-to-end classification workflow—from data filtering and feature engineering to preprocessing pipelines, hyperparameter tuning with `GridSearchCV`, and model evaluation—to predict daily rainfall (`Yes` / `No`).

* **Target Region:** Melbourne, Melbourne Airport, and Watsonia
* **Dataset Size (filtered):** 7,557 observations
* **Class Distribution:**
  * `No` (dry days): 5,766 (~76.3%)
  * `Yes` (rainy days): 1,791 (~23.7%)
* **Baseline Accuracy:** ~76.3% (always predicting the majority class, `No`)

## Methodology
1. **Data Filtering & Feature Engineering:** Filtered the dataset to the Melbourne metropolitan area and engineered a `Season` feature from the `Date` column.
2. **Train/Test Split:** Split the data into training and testing sets.
3. **Preprocessing Pipeline:** Built a `scikit-learn` preprocessing pipeline to handle numerical and categorical features cleanly without data leakage.
4. **Model Training & Tuning:** Trained a `RandomForestClassifier` using `GridSearchCV` for hyperparameter optimization.
   * **Best Hyperparameters:** `n_estimators=100`, `max_depth=20`, `min_samples_split=2`
5. **Evaluation & Feature Importance:** Evaluated performance using accuracy, precision, recall, confusion matrix, and extracted feature importances.

## Results
| Metric | Score |
| :--- | :--- |
| **Best CV Accuracy** | 0.85 |
| **Test Accuracy** | 0.84 |
| **Precision (`Yes` / Rain)** | 0.75 |
| **Recall (`Yes` / Rain)** | 0.51 |

The tuned Random Forest outperforms the ~76.3% majority-class baseline, achieving 84% overall accuracy on the test set. While precision on rainy days is solid (0.75), recall (0.51) indicates there is room to improve the model's sensitivity to rain events—for example, through class weighting, threshold tuning, or comparing alternative models such as Logistic Regression.

## Tech Stack
* Python
* `pandas`, `numpy`
* `scikit-learn` (`Pipeline`, `GridSearchCV`, `RandomForestClassifier`)
* Jupyter Notebook

## How to Run
1. Clone this repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
