import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SVMSMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

# Подготовка данных (как в прошлый раз)
X = pd.read_csv('data/online_shoppers_features.csv')
y = pd.read_csv('data/online_shoppers_target.csv')['Revenue'].astype(int)
X_encoded = pd.get_dummies(X, columns=["Month", "VisitorType", "Weekend"])
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.3, stratify=y, random_state=42)

# Применяем лучший метод балансировки из твоего теста
resampler = SVMSMOTE(random_state=42)
X_res, y_res = resampler.fit_resample(X_train, y_train)

# Список новых моделей (Раздел 5.B)
models = {
    "XGBoost (Baseline)": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42, eval_metric='logloss'),
    "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.1, random_state=42, verbose=-1),
    "CatBoost": CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, random_state=42, verbose=0)
}

print("--- Сравнение современных классификаторов ---")
for name, model in models.items():
    model.fit(X_res, y_res)
    probs = model.predict_proba(X_test)[:, 1]
    
    auroc = roc_auc_score(y_test, probs)
    aupr = average_precision_score(y_test, probs)
    
    print(f"{name:18}: auROC = {auroc:.4f}, auPR = {aupr:.4f}")