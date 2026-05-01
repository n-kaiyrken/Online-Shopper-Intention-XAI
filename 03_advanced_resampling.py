import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import BorderlineSMOTE, SVMSMOTE
from imblearn.combine import SMOTEENN
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

# Загрузка и подготовка (как в прошлый раз)
X = pd.read_csv('data/online_shoppers_features.csv')
y = pd.read_csv('data/online_shoppers_target.csv')['Revenue'].astype(int)
X_encoded = pd.get_dummies(X, columns=["Month", "VisitorType", "Weekend"])
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.3, stratify=y, random_state=42)

# Список ресамплеров для теста (Раздел 5.A)
resamplers = {
    "SMOTE": BorderlineSMOTE(kind='borderline-1', random_state=42), # Базовый для сравнения
    "Borderline-SMOTE-2": BorderlineSMOTE(kind='borderline-2', random_state=42),
    "SVM-SMOTE": SVMSMOTE(random_state=42),
    "SMOTE-ENN": SMOTEENN(random_state=42)
}

for name, resampler in resamplers.items():
    # Балансируем данные
    X_res, y_res = resampler.fit_resample(X_train, y_train)
    
    # Обучаем ту же модель XGBoost
    model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42, eval_metric='logloss')
    model.fit(X_res, y_res)
    
    # Считаем метрики
    probs = model.predict_proba(X_test)[:, 1]
    auroc = roc_auc_score(y_test, probs)
    aupr = average_precision_score(y_test, probs) # auPR - важная метрика для дисбаланса!
    
    print(f"{name}: auROC = {auroc:.4f}, auPR = {aupr:.4f}")