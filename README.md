# Obesity Level Prediction

Multi-class classification of obesity level from eating habits and physical condition, built as a CSE422 (Artificial Intelligence) lab project. Five supervised models and a K-Means clustering analysis are compared on the same preprocessed data.

## Dataset

`data/raw/Updated_Obesity_Dataset.csv`: 2,111 records, 16 features, 1 target (`NObeyesdad`, 7 classes).

| Group | Features |
|---|---|
| Demographics / body | `Age`, `Gender`, `Height`, `Weight`, `family_history_with_overweight` |
| Eating habits | `FAVC`, `FCVC`, `NCP`, `CAEC`, `CH2O`, `CALC` |
| Lifestyle | `SCC`, `SMOKE`, `FAF`, `TUE`, `MTRANS` |

Target classes: Insufficient_Weight, Normal_Weight, Overweight_Level_I, Overweight_Level_II, Obesity_Type_I, Obesity_Type_II, Obesity_Type_III. The classes are mildly imbalanced (272 to 351 samples each), so the split is stratified.

## Pipeline

1. **EDA**: feature types, correlation heatmap, histograms, density and box plots, pair plots, class balance.
2. **Preprocessing**
   - Ordinal and binary encoding of categorical columns; one-hot encoding of `MTRANS`.
   - Missing values: median for `CH2O`, mode for `Gender` and `family_history_with_overweight`.
   - Stratified 70/30 train/test split (`random_state=42`).
   - Per-feature scaling chosen from outlier behaviour (`RobustScaler` for `Age`, `NCP`, `CALC`, `CAEC`; `StandardScaler` for `Height`, `Weight`, `FCVC`, `CH2O`, `FAF`, `TUE`), fitted on the training set only.
3. **Models**: KNN (best K searched over 1-30), Logistic Regression, Gaussian Naive Bayes, Decision Tree (entropy), and a neural network (Dense 256-128-64-32 with BatchNorm, Dropout 0.3, Adam, early stopping).
4. **Clustering**: K-Means with elbow method (k=3), visualised with PCA.
5. **Comparison**: accuracy, macro precision/recall, confusion matrices and ROC curves.

## Results (test set, 634 samples)

| Model | Accuracy |
|---|---|
| Decision Tree | 94.01% |
| Neural Network | 94.79% |
| Logistic Regression | 88.01% |
| KNN (K=1) | 86.12% |
| Naive Bayes | 54.42% |

Precision, recall, confusion matrices and ROC curves are in the notebook and the report.

## Repository layout

```
.
├── data/
│   ├── raw/                # original dataset
│   └── processed/          # encoded dataset, train/test splits, scaled versions
├── notebooks/
│   └── obesity_level_prediction.ipynb   # full pipeline with outputs
├── reports/
│   └── AI_Project_Report.pdf
├── requirements.txt
└── README.md
```

## Running it

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/obesity_level_prediction.ipynb
```

The notebook uses paths relative to `notebooks/`, so launch it from there or via the command above, and run the cells top to bottom (it regenerates the files in `data/processed/`).
