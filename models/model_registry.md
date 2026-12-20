# Model registry

| version | file | training data | model type | key hyperparameters | test ROC AUC | test F1 (thr 0.5) | date |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80% train split) | Logistic regression (untuned) | see model defaults + max_iter=2000, StandardScaler | 0.7908 | 0.3429 | 2026-12-20 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv (80% train split) | XGBoost (tuned) | {'subsample': 0.6, 'n_estimators': 400, 'min_child_weight': 3, 'max_depth': 2, 'learning_rate': 0.01, 'colsample_bytree': 0.6} | 0.7986 | 0.3462 | 2026-12-20 |

v1 = best untuned baseline by cross-validated ROC AUC. v2 = champion by cross-validated ROC AUC after tuning; its F1 at RISK_THRESHOLD (0.2) is 0.4108.
