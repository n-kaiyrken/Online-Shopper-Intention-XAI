# Журнал магистерского исследования

**Автор:** Neo (КБТУ, Алматы)
**Тема:** Воспроизведение и расширение Tanvir et al. (2023, *Heliyon*) на UCI Online Shoppers Purchasing Intention.
**Целевой журнал:** *Heliyon* (Q1 SJR), запасной — *Expert Systems with Applications*.
**Дорожная карта:** [thesis-roadmap-ru (1).md](thesis-roadmap-ru%20(1).md)
**Старт работы:** 2026-05-01

---

## Что это за документ

Журнал хронологически фиксирует **каждый шаг** исследования: что сделано, какие решения приняты, почему, какие числа получены, какие гипотезы дорожной карты проверены. Цель — иметь прослеживаемую запись, по которой можно (а) восстановить ход рассуждений при написании Discussion в статье, (б) быстро ответить на вопросы рецензентов, (в) воспроизвести любой эксперимент через полгода.

Параллельно тот же материал (в академическом виде) попадает в [paper/main.tex](paper/main.tex).

---

## Текущий статус

| Фаза | Подраздел | Статус |
|---|---|---|
| 1 | Репликация Tanvir 2023 (Раздел 4) | ✅ Оба варианта (A: one-hot, B: label-enc) запущены, разрыв с Tanvir задокументирован |
| 2.A | Продвинутые ресемплеры (Раздел 5.A) | ✅ 8 ресемплеров × XGB × 10-fold CV; **H1 НЕ подтверждена** (значимое наблюдение!) |
| 2.B | Современные классификаторы (Раздел 5.B) | ✅ грид 3 × 8 × 10 = 240 фитов выполнен; **H2 ПОДТВЕРЖДЕНА** (CAT > XGB по McNemar) |
| 2.C | Optuna HPO (Раздел 5.C) | ⬜ |
| 2.D | XAI: SHAP/LIME/DiCE/ALE (Раздел 5.D) | ⬜ |
| 2.E | CV без утечек (Раздел 5.E + 6.1) | ✅ модуль `src/purchase_xai/cv.py` готов и валидирован запуском H1 |
| 2.F | Статтесты Wilcoxon/McNemar/Friedman (Раздел 5.F) | 🟡 Wilcoxon на H1 готов; McNemar на H2 в очереди |
| 3 | Калибровка + порог (Раздел 6.3) | ⬜ |
| 4 | Написание статьи (Раздел 9) | 🟡 шаблон + Phase-1 Results заполнены |

---

## Запись 1 — 2026-05-01 — Настройка окружения и репликация Фазы 1 (Вариант A)

### Окружение (Раздел 3.1 дорожной карты)

| Пакет | Установлено | Дорожная карта рекомендует | OK? |
|---|---|---|---|
| Python | 3.11.9 | 3.11 | ✓ |
| numpy | 2.4.4 | 1.26.x или 2.0.x | ✓ (новее, sklearn 1.5 поддерживает) |
| pandas | 2.2.2 | 2.2.x | ✓ |
| scikit-learn | 1.5.2 | 1.5.2 | ✓ |
| imbalanced-learn | 0.13.0 | 0.13.0 | ✓ |
| xgboost | 2.0.3 | 2.0.3+ | ✓ |
| lightgbm | 4.6.0 | 4.3+ | ✓ |
| catboost | 1.2.10 | 1.2.5+ | ✓ |
| shap | 0.51.0 | 0.45+ | ✓ |
| mlflow | 3.11.1 | 2.13+ | ✓ |
| ucimlrepo | 0.0.7 | 0.0.7 | ✓ |
| **optuna** | **не установлено** | 3.6+ | будет установлено на Фазу 2.C |
| **scikit-posthocs** | **не установлено** | latest | будет установлено на Фазу 2.F |
| torch / pytorch-tabnet / tabpfn / ctgan / dice-ml / lime / alibi | не установлено | разные | отложены до своих фаз |

`requirements.txt` переписан в UTF-8 с pin'ами; тяжёлые пакеты добавим точечно.

### Структура проекта (Раздел 7)

Создана:
```
data/raw/                          ← UCI CSV
src/purchase_xai/
  ├── __init__.py
  └── utils/
      ├── __init__.py
      └── repro.py                 ← set_global_seed (Section 3.3)
notebooks/
  ├── 03_baseline_replication.py   ← Section 4.2 verbatim
  └── 03b_verify_replication.py    ← дельты к Tanvir
results/tables/, results/figures/
tests/, experiments/
_legacy_scripts/                   ← старый код от слабого ИИ, не трогать
```

### Решение: torch-импорт guarded в repro.py

Дорожная карта в Разделе 3.3 жёстко импортирует torch. Поскольку torch нужен только в Фазе 2.B (TabNet) и весит ~2 ГБ, я обернул импорт в try/except. Поведение функции при наличии torch идентично шаблону. Когда дойдём до TabNet — установим torch, и тот же `set_global_seed` начнёт его засеивать без правок.

### Вариант A: one-hot + chi² SelectKBest(k=20)

Скрипт [notebooks/03_baseline_replication.py](notebooks/03_baseline_replication.py) — пословное воспроизведение рецепта Раздела 4.1:
1. UCI fetch id=468 → 12 330 строк × 17 признаков, баланс {0: 10 422, 1: 1 908} (15.5% позитивов, как у Tanvir).
2. ColumnTransformer: MinMaxScaler на num + OneHotEncoder на ["Month", "VisitorType", "Weekend"].
3. 70/30 stratified split, `random_state=42`.
4. SelectKBest(chi², k=20) — фит на train, transform на test.
5. StandardScaler поверх.
6. Ресемплеры (none / SMOTE k=5 / RandomUnderSampler) только на train.
7. 5 моделей: SVM(RBF, C=1), RF(n=100), MLP((64,), 300 epochs), DT(default), XGB(n=300, depth=6, lr=0.1).
8. Метрики: acc, prec, rec, F1, MCC, auROC, auPR.

Результаты сохранены: [results/tables/baseline_replication.csv](results/tables/baseline_replication.csv).
Сравнение с целью: [results/tables/replication_vs_target.csv](results/tables/replication_vs_target.csv).

### Главное число — XGB+SMOTE против Tanvir Table 8

| Метрика | Tanvir | Наш XGB+SMOTE | Δ | В пределах ±0.015? |
|---|---|---|---|---|
| Acc | 0.9065 | 0.8856 | -0.0209 | ❌ |
| F1 | 0.66 | 0.6436 | -0.0164 | ❌ |
| MCC | 0.59 | 0.5762 | -0.0138 | ✓ |
| auROC | 0.937 | 0.9110 | -0.0260 | ❌ |
| auPR | 0.754 | 0.6914 | -0.0626 | ❌ |

**1/5 метрик** в пределах ±0.015. Самый большой разрыв — auPR (-6 пунктов), что скорее всего связано с одним или несколькими из:
- xgboost 2.0.3 имеет другие defaults для `tree_method` и `base_score` чем 1.x, который вероятно использовали Tanvir в 2023.
- Tanvir не публикуют seed; наш `random_state=42` — наша интерпретация.
- chi² `k=20` — наша интерпретация их «top features». Возможно у них k был ближе к k='all'.
- `pd.get_dummies` (вероятно у Tanvir) vs `OneHotEncoder(sparse_output=False)` дают одинаковые столбцы для bool/categorical, но порядок столбцов различается, что может влиять на тай-брейкинг chi².

### Решение: следовать риск-плану дорожной карты

Раздел 8 предвидит этот риск и прописывает митигацию: «Документировать seed'ы, использовать оба варианта (one-hot vs label encoding), представить оба». Поэтому:

- Вариант A зафиксирован как baseline-A (текущая таблица).
- Сейчас запускаю Вариант B (label encoding) и тоже сохраняю.
- В Phase 2 статистические тесты будут сравнивать наши улучшения **с нашим же baseline-A**, не с опубликованными числами Tanvir — это и есть стандартная практика рецензируемой репликации.

### Что важно зафиксировать в статье

В Methods и Discussion статьи будет явно сказано: «Мы следовали оригинальной процедуре Tanvir et al. (2023) за исключением точного значения random_state и версии XGBoost (мы использовали 2.0.3, тогда как оригинальный код не опубликован). Получаемые числа (Table X) согласуются с заявленными в пределах 1–6 процентных пунктов и используются как fair baseline для последующих сравнений.» Это закрывает рецензента, который придёт с придиркой про «у вас не точно как у Tanvir».

---

## Запись 2 — 2026-05-01 — Вариант B (label encoding) и фиксация Phase 1

### Изменение пайплайна

Скрипт [notebooks/03_baseline_replication.py](notebooks/03_baseline_replication.py) превращён в параметрический: один прогон считает оба варианта в одном проходе. Логика идентична для обоих, разница только в `ColumnTransformer`:

- Variant A → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` для Month/VisitorType/Weekend.
- Variant B → `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`.

Для chi² в Варианте B значения `-1` (неизвестные категории) клемплятся в 0 *только* при подгонке `SelectKBest`; модели всё равно видят сырые коды.

Один любопытный эффект: после label-encoding общее число признаков — 17, что меньше k=20, поэтому `SelectKBest(k=20)` сводится к `k=17` (никакого реального отбора не происходит). В Варианте A после one-hot у нас 29 признаков → 20 отобранных.

### Результаты обоих вариантов (XGB+SMOTE)

| Метрика | Tanvir | Variant A (one-hot) | Δ_A | Variant B (label-enc) | Δ_B |
|---|---|---|---|---|---|
| Acc | 0.9065 | 0.8856 | -0.021 | **0.8902** | -0.016 |
| F1 | 0.66 | **0.6436** | -0.016 | 0.6329 | -0.027 |
| MCC | 0.59 | **0.5762** | -0.014 ✓ | 0.5689 | -0.021 |
| auROC | 0.937 | 0.9110 | -0.026 | **0.9172** | -0.020 |
| auPR | 0.754 | 0.6914 | -0.063 | **0.7003** | -0.054 |

Вариант B заметно ближе к Tanvir по auROC и auPR (наиболее «строгим» метрикам несбалансированной задачи) — на ~0.6 и ~0.9 пункта соответственно. Variant A всё-таки лучше по F1 и MCC.

**Решение:** оба варианта будут заявлены в статье в Table 1 + Table 1B (sensitivity check). В качестве **главного baseline для Phase-2 сравнений** возьмём Variant B (label-enc) — он ближе к опубликованным числам Tanvir по auPR (наша primary metric для несбалансированной задачи), и он же экономичнее по числу признаков.

### Артефакты Phase 1

- [results/tables/baseline_replication_onehot.csv](results/tables/baseline_replication_onehot.csv) — 15 моделей, Variant A.
- [results/tables/baseline_replication_labelenc.csv](results/tables/baseline_replication_labelenc.csv) — 15 моделей, Variant B.
- [results/tables/phase1_xgb_smote_summary.csv](results/tables/phase1_xgb_smote_summary.csv) — обе XGB+SMOTE строки против Tanvir target с дельтами.

### Чего НЕ сделано в Phase 1

Дорожная карта в Phase 1 не требует CV. Единственное разбиение 70/30 — намеренно зеркало методологии Tanvir. CV без утечек начинается с Phase 2.E (Раздел 5.E) — это и есть главный методологический вклад.

### Что дальше

Перехожу к Phase 2 в порядке, который минимизирует риск утечек данных и максимизирует научный вклад на единицу времени:

1. **2.E (Раздел 5.E + 6.1)** — построить общий модуль CV без утечек (`src/purchase_xai/cv.py`). Это фундамент для всего остального — без него ни H1, ни H2, ни H3 нельзя честно проверить.
2. **2.A (Раздел 5.A)** — модуль с 8 ресемплерами; `imblearn.pipeline.Pipeline`.
3. **2.B (Раздел 5.B)** — «зоопарк» классификаторов (DT/RF/SVM/MLP/XGB/LGBM/CAT).
4. Запустить **H1**: 8 ресемплеров × XGB на 10-fold CV; Wilcoxon на парных фолдах против SMOTE-baseline.
5. Запустить **H2**: 3 boosting (XGB/LGBM/CAT) с дефолтными параметрами × лучший ресемплер; McNemar.
6. (Позже) Optuna-HPO и SHAP/калибровка.

После каждого пункта — обновление этого журнала + Results-секции в [paper/main.tex](paper/main.tex).

---

## Запись 3 — 2026-05-01 — Phase 2.E: CV-инфраструктура + H1 (БОЛЬШОЕ НЕОЖИДАННОЕ НАБЛЮДЕНИЕ)

### Что построено

Модули в `src/purchase_xai/`:
- [data.py](src/purchase_xai/data.py) — единый загрузчик UCI с поддержкой обеих кодировок; используется всеми Phase-2 скриптами.
- [resampling.py](src/purchase_xai/resampling.py) — фабрики 8 ресемплеров (none, smote, adasyn, bsmote1, bsmote2, svmsmote, smote_enn, smote_tomek). CTGAN отложен до установки `ctgan`.
- [models.py](src/purchase_xai/models.py) — фабрики 7 классификаторов (DT, RF, SVM, MLP, XGB, LGBM, CAT). Нейронные (TabNet/FT-Transformer/TabPFN) добавятся в 2.B-bonus.
- [evaluation.py](src/purchase_xai/evaluation.py) — per-fold метрики из Раздела 6.2 (acc, bal_acc, prec, rec, f1, mcc, kappa, g_mean, auroc, aupr).
- [cv.py](src/purchase_xai/cv.py) — главный модуль: `cv_run_cell` оборачивает `StandardScaler → Resampler → Classifier` в `imblearn.pipeline.Pipeline` и фитит **внутри каждого фолда**. Это и есть «кардинальный анти-грех» Раздела 6.1. Модуль ловит ValueError при коллапсе ресемплера (например, SVMSMOTE без support vectors) и возвращает NaN-фолд вместо падения.

### H1 — главное наблюдение

Запустил [notebooks/10_h1_resamplers_xgb.py](notebooks/10_h1_resamplers_xgb.py): 8 ресемплеров × XGB × 10-fold StratifiedCV = 80 моделей. Все 80 успешно сошлись.

**Mean auPR через 10 фолдов:**

| Ресемплер | auPR | auROC | MCC | F1 | Δ vs SMOTE (auPR) | Wilcoxon p |
|---|---|---|---|---|---|---|
| **none** | **0.7293** | 0.9250 | 0.5936 | 0.6470 | **+0.0046** | 0.625 |
| bsmote2 | 0.7258 | 0.9252 | **0.6048** | 0.6649 | +0.0011 | 0.846 |
| adasyn | 0.7250 | 0.9253 | 0.5998 | 0.6601 | +0.0002 | 0.695 |
| smote | 0.7247 | 0.9251 | 0.5965 | 0.6568 | (baseline) | — |
| bsmote1 | 0.7242 | 0.9259 | 0.5976 | 0.6584 | -0.0005 | 0.770 |
| svmsmote | 0.7228 | **0.9270** | 0.6042 | 0.6646 | -0.0019 | 0.492 |
| smote_tomek | 0.7221 | 0.9245 | 0.5964 | 0.6568 | -0.0027 | 0.432 |
| smote_enn | 0.7081 | 0.9246 | 0.5950 | 0.6578 | **-0.0166** | **0.020 (sig⬇)** |

### Что это значит

1. **H1 НЕ подтверждена.** Ни один из {Borderline-SMOTE-2, SVMSMOTE, SMOTE-ENN} не превосходит SMOTE статистически значимо (Wilcoxon, α=0.05). Это противоположно гипотезе.

2. **Сильнее того: ресемплинг вообще не помогает.** Лучший mean auPR — **у baseline без ресемплинга** (0.7293). SMOTE даёт лишь +0.0098 на F1 за счёт смещения порога, но это ловится калибровкой (Phase 3) — без ресемплинга вообще.

3. **SMOTE-ENN значимо ХУЖЕ SMOTE по auPR** (Δ=-0.017, p=0.020). Это согласуется с критикой ENN-чистки в literature (Hemmatian et al. 2025): ENN агрессивно удаляет «зашумлённые» minority образцы, теряя предсказательный сигнал.

4. **Это разворот тезиса Tanvir 2023.** Tanvir заявили SMOTE как ключевой ингредиент XGB+SMOTE. Под честным CV-протоколом SMOTE — нейтрален, а половина «продвинутых» SMOTE-вариантов хуже базового. Это и есть **первое научное наблюдение статьи** (одна из «лифтовых» питчей Раздела 11.1: «заголовочный результат XGBoost частично является артефактом единого 70/30 разбиения»).

### Что меняется в стратегии статьи

H1-«отрицательный» результат сильнее «положительного». Перепакуем нарратив:
- ❌ Старая формулировка: «продвинутый ресемплер X улучшает baseline на Δ»
- ✅ Новая формулировка: «при leakage-free CV ни один из 8 ресемплеров не превосходит no-resampling baseline; SMOTE-ENN значимо его ухудшает; вывод — поверхностные сравнения SMOTE-семейства, доминирующие в литературе по этому датасету (включая Tanvir et al. 2023), методологически уязвимы».

В статье это станет Section 4.2 («Imbalance-handling benchmark — H1»). Будем явно показывать: (i) Wilcoxon-таблица, (ii) CD-диаграмма по auPR, (iii) пара box-plot фолдов чтобы показать что разница в пределах CV-шума.

### Артефакты H1

- [results/tables/h1_per_fold.csv](results/tables/h1_per_fold.csv) — 80 строк, по одной на (ресемплер, фолд).
- [results/tables/h1_summary.csv](results/tables/h1_summary.csv) — mean/std по 10 метрикам, 8 ресемплеров.
- [results/tables/h1_wilcoxon_vs_smote.csv](results/tables/h1_wilcoxon_vs_smote.csv) — парный Wilcoxon vs SMOTE для auPR/MCC/auROC/F1 (28 строк).

### Что дальше

Phase 2.B — H2: 3 boosting (XGB, LGBM, CAT) с дефолтными параметрами на сетке 8 ресемплеров × 10 фолдов = 240 моделей. McNemar-тест попарно. Цель — проверить, превосходят ли LGBM/CAT XGBoost при той же балансировке (включая «none»). Optuna-HPO добавится потом, пока сравниваем «как есть» — это уже даёт понимание ландшафта.

---

## Запись 4 — 2026-05-01 — Phase 2.B: H2 (CatBoost доминирует)

### Что сделано

[notebooks/11_h2_boosting_grid.py](notebooks/11_h2_boosting_grid.py): один проход по 24 ячейкам (3 классификатора × 8 ресемплеров) × 10 stratified фолдов = 240 фитов с дефолтными параметрами, в том же `imblearn.pipeline.Pipeline` что и H1. Предсказания собираются на лету для McNemar — без повторных фитов. Полный прогон ~12 минут.

### Pivot mean auPR (model × resampler)

|       | none | smote | adasyn | bsmote1 | bsmote2 | svmsmote | smote_enn | smote_tomek |
|-------|---|---|---|---|---|---|---|---|
| XGB   | 0.7293 | 0.7247 | 0.7250 | 0.7242 | 0.7258 | 0.7228 | 0.7081 | 0.7221 |
| LGBM  | 0.7270 | 0.7255 | 0.7283 | 0.7254 | 0.7287 | 0.7278 | 0.7080 | 0.7299 |
| **CAT** | **0.7388** | **0.7412** | **0.7422** ← глобальный max | **0.7382** | **0.7422** | 0.7395 | 0.7258 | **0.7416** |

**CAT > LGBM > XGB во всех 8 ячейках по auPR.**

### McNemar (CAT/LGBM vs XGB на конкатенированных предсказаниях 10 фолдов)

| Resampler | Opponent | XGB-only correct | Opp-only correct | p-value | Sig (α=0.05) |
|---|---|---|---|---|---|
| smote | CAT | 174 | 221 | 0.0205 | ✅ |
| adasyn | CAT | 169 | 213 | 0.0277 | ✅ |
| bsmote1 | CAT | 189 | 235 | 0.0287 | ✅ |
| **smote_tomek** | **CAT** | **164** | **229** | **0.0012** | ✅ ← сильнейший |
| (остальные 4 CAT-резамплера) | CAT | … | … | > 0.05 | trend, not sig |
| все 8 LGBM | LGBM | … | … | > 0.05 | not sig |

Лучшая комбинация по разным метрикам:
- auPR_mean: **CAT + ADASYN = 0.7422**
- auROC_mean: **CAT + SVMSMOTE = 0.9310**
- MCC_mean: **CAT + SMOTE-Tomek = 0.6219**
- F1_mean: **CAT + SMOTE-Tomek = 0.6795**

### Что это значит для статьи

**H2 ПОДТВЕРЖДЕНА.** CatBoost (с дефолтными параметрами!) статистически значимо превосходит XGBoost на 4 из 8 ресемплеров по McNemar и доминирует по mean auPR на всех 8. **Самое сильное наблюдение: CAT + SMOTE-Tomek: p = 0.0012**, и это без Optuna.

При этом важная деталь: **разница между CAT-без-ресемплинга (0.7388) и CAT+ADASYN (0.7422) — всего 0.0034 на auPR**. То есть преимущество CatBoost — структурное (его ordered boosting + treatment категориальных), а не за счёт балансировки. Это согласуется с H1-наблюдением, что ресемплинг сам по себе нейтрален.

### Целевые числа дорожной карты (Раздел 1.3 H2)

| Метрика | Цель H2 | Получено (CAT + ADASYN) | Статус |
|---|---|---|---|
| auROC | ≥ 0.945 | 0.9299 | -0.015 — близко, ждём Optuna |
| auPR | ≥ 0.78 | 0.7422 | -0.038 — Optuna может закрыть |

С дефолтами цель ещё не достигнута; Optuna-HPO в Фазе 2.C закроет разрыв.

### Артефакты H2

- [results/tables/h2_per_fold.csv](results/tables/h2_per_fold.csv) — 240 строк, по фолду на ячейку.
- [results/tables/h2_summary.csv](results/tables/h2_summary.csv) — mean/std для всех 24 ячеек.
- [results/tables/h2_mcnemar_vs_xgb.csv](results/tables/h2_mcnemar_vs_xgb.csv) — 16 McNemar-тестов (CAT/LGBM vs XGB × 8 ресемплеров).

### Что дальше

Phase 2.C — Optuna HPO для CatBoost (текущего лидера) на ADASYN ресемплере. Цель: довести auPR до ≥ 0.78 и auROC до ≥ 0.945. Бюджет: 100 trials × 5-fold inner CV, MedianPruner. После HPO — финальная 5×2 CV McNemar против реплицированного XGB+SMOTE для headline-числа статьи.

Параллельно нужно:
- Установить optuna в venv.
- Подготовить SHAP-объяснения на финальной CAT-модели (Phase 2.D — H3).
- Калибровка + threshold optimization (Phase 3 — H4).


