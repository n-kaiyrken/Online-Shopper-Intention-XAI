import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score

# 1. Загрузка (Раздел 4.1)
X = pd.read_csv('data/online_shoppers_features.csv')
y = pd.read_csv('data/online_shoppers_target.csv')['Revenue'].astype(int)

# 2. Кодирование категорий (Month, VisitorType, Weekend) (Раздел 4.1)[cite: 1]
X_encoded = pd.get_dummies(X, columns=["Month", "VisitorType", "Weekend"])

# 3. Разделение 70/30 (Раздел 1.1)[cite: 1]
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.3, stratify=y, random_state=42
)

# 4. Балансировка SMOTE (Только для Train!) (Раздел 1.1 и 6.1)[cite: 1]
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

# 5. Обучение XGBoost (Параметры из Раздела 4.1)[cite: 1]
model = XGBClassifier(
    n_estimators=300, 
    max_depth=6, 
    learning_rate=0.1, 
    random_state=42,
    eval_metric='logloss'
)
model.fit(X_train_res, y_train_res)

# 6. Оценка (Ожидаем auROC ~0.937) (Раздел 4.3)[cite: 1]
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n--- Отчет по классификации (Baseline XGBoost) ---")
print(classification_report(y_test, y_pred))
print(f"auROC Score: {roc_auc_score(y_test, y_prob):.4f}")