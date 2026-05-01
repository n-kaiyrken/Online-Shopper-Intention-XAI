import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SVMSMOTE
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from statsmodels.stats.contingency_tables import mcnemar

# 1. Подготовка данных (как в прошлых шагах)
X = pd.read_csv('data/online_shoppers_features.csv')
y = pd.read_csv('data/online_shoppers_target.csv')['Revenue'].astype(int)
X_encoded = pd.get_dummies(X, columns=["Month", "VisitorType", "Weekend"])
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.3, stratify=y, random_state=42)

# 2. Обучение моделей для сравнения[cite: 1]
resampler = SVMSMOTE(random_state=42)
X_res, y_res = resampler.fit_resample(X_train, y_train)

xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42, eval_metric='logloss')
cat = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, random_state=42, verbose=0)

xgb.fit(X_res, y_res)
cat.fit(X_res, y_res)

# 3. Получение предсказаний
y_pred_xgb = xgb.predict(X_test)
y_pred_cat = cat.predict(X_test)

# 4. Тест Макнемара (Раздел 5.F)[cite: 1]
def get_mcnemar_table(y_true, p1, p2):
    # Таблица сопряженности
    a = np.sum((p1 == y_true) & (p2 == y_true))
    b = np.sum((p1 == y_true) & (p2 != y_true)) # XGB прав, Cat ошибся
    c = np.sum((p1 != y_true) & (p2 == y_true)) # Cat прав, XGB ошибся
    d = np.sum((p1 != y_true) & (p2 != y_true))
    return np.array([[a, b], [c, d]])

table = get_mcnemar_table(y_test, y_pred_xgb, y_pred_cat)
result = mcnemar(table, exact=True)

print(f"Таблица:\n{table}")
print(f"p-value: {result.pvalue:.4f}")

if result.pvalue < 0.05:
    print("Статистически значимое различие обнаружено!")
else:
    print("Различие статистически не значимо.")