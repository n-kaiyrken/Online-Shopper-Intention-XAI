import os
import pandas as pd
from ucimlrepo import fetch_ucirepo

# Создаем папку для данных, если её нет (Раздел 7)
os.makedirs('data', exist_ok=True)

print("Загрузка данных из UCI (ID: 468)...")
dataset = fetch_ucirepo(id=468)

X = dataset.data.features
y = dataset.data.targets

# Сохраняем в CSV, чтобы не зависеть от интернета (Раздел 7)
X.to_csv('data/online_shoppers_features.csv', index=False)
y.to_csv('data/online_shoppers_target.csv', index=False)

print(f"Готово! Загружено {len(X)} строк.")
print(f"Целевая переменная (Revenue):\n{y['Revenue'].value_counts()}")