# Medical Insurance Cost Prediction

A supervised-learning regression project that predicts an individual's medical insurance charge from personal attributes, and compares linear, regularised polynomial, KNN and SVR models.

## Dataset

**Medical Cost Personal Datasets** on Kaggle: https://www.kaggle.com/datasets/mirichoi0218/insurance

| Property | Value |
|---|---|
| Observations | 1,338 (1,337 after removing one duplicate) |
| Target | `charges` (US dollars) |
| Features | `age`, `sex`, `bmi`, `children`, `smoker`, `region` |
| Missing values | None |

The notebook expects `insurance.csv` in the same folder. If it is not in this repository, download it from the Kaggle page above and place it next to the notebook.

## Methodology

1. Data inspection (types, missing values, duplicates)
2. Exploratory data analysis (target distribution, feature effects, correlations)
3. Preprocessing (duplicate removal, one-hot encoding, 80/20 train/test split)
4. Baselines (Dummy regressor and Linear Regression)
5. Polynomial features with Ridge and Lasso
6. KNN and Support Vector Regression with grid search
7. Final evaluation on the held-out test set and learning curves

Scaling is done inside scikit-learn pipelines, hyperparameters are tuned with 5-fold cross-validation on the training set only, and the test set is used once for the final comparison.

## Results

| Model | CV R² | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|
| Linear (degree 1) | 0.722 | 0.807 | 4,177 | 5,956 |
| Ridge (degree 2) | 0.819 | 0.882 | 2,896 | 4,659 |
| Lasso (degree 3) | 0.821 | 0.882 | 2,946 | 4,654 |
| KNN | 0.779 | 0.819 | 3,495 | 5,770 |
| **SVR (RBF)** | **0.822** | **0.887** | **2,433** | **4,563** |

Best model: **SVR with an RBF kernel**. Smoking is the dominant cost driver, followed by age and BMI. The interaction between smoking and BMI explains why a plain linear model underfits.

The test scores are higher than the cross-validated scores for every model because this particular test split is somewhat easier. The cross-validated R² (about 0.82) is the more conservative estimate of performance.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Medical_Insurance_Cost_Regression.ipynb
```

Then choose **Kernel > Restart & Run All**. The full run takes about one minute.

## Project structure

```
.
├── Medical_Insurance_Cost_Regression.ipynb
├── insurance.csv
├── requirements.txt
└── README.md
```

## Limitations and next steps

* Results come from a single train/test split on a small dataset (1,337 rows, 6 features).
* The best `C` and `epsilon` for SVR lie at the edge of the searched grid.
* Possible extensions: predicting `log(charges)`, tree-based ensembles, nested cross-validation.
