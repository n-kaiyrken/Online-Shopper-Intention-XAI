import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SVMSMOTE
from catboost import CatBoostClassifier

# 1. Подготовка данных
X = pd.read_csv('data/online_shoppers_features.csv')
y = pd.read_csv('data/online_shoppers_target.csv')['Revenue'].astype(int)
X_encoded = pd.get_dummies(X, columns=["Month", "VisitorType", "Weekend"])
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.3, stratify=y, random_state=42)

# 2. Обучаем лучшую комбинацию (Раздел 5.B)
resampler = SVMSMOTE(random_state=42)
X_res, y_res = resampler.fit_resample(X_train, y_train)

model = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, random_state=42, verbose=0)
model.fit(X_res, y_res)

# 3. Применяем SHAP (Раздел 5.D)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# 4. Визуализация глобальной важности признаков
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.title("Global Feature Importance (SHAP values)")
plt.savefig("results/shap_importance.png")
plt.show()

# 5. Визуализация влияния конкретных значений (Beeswarm plot)
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, show=False)
plt.savefig("results/shap_beeswarm.png")
plt.show()