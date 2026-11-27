from sklearn.datasets import fetch_openml

adult = fetch_openml("adult", version=2, as_frame=True).frame

print("Размер (строки, столбцы):", adult.shape)
print("Столбцы:", adult.columns.tolist())
print("\nПервые 5 строк:")
print(adult.head())
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml

df = fetch_openml("adult", version=2, as_frame=True).frame
for c in df.select_dtypes("category"):
    df[c] = df[c].astype(object)

print(df.shape)
print(df.isna().sum()[lambda s: s > 0])
print("класс:", df["class"].unique())

df = df.dropna(subset=["occupation"]).copy()

occ_map = {
    "Exec-managerial": "white_collar", "Prof-specialty": "white_collar",
    "Adm-clerical": "white_collar", "Sales": "white_collar", "Tech-support": "white_collar",
    "Craft-repair": "blue_collar", "Machine-op-inspct": "blue_collar",
    "Transport-moving": "blue_collar", "Handlers-cleaners": "blue_collar",
    "Farming-fishing": "blue_collar",
    "Other-service": "service", "Protective-serv": "service", "Priv-house-serv": "service",
}

def edu_group(n):
    if n <= 8:  return "school"
    if n == 9:  return "hs_grad"
    if n <= 12: return "some_college"
    return "bachelor_plus"

def marital_group(s):
    if s.startswith("Married"): return "married"
    if s == "Never-married":    return "never"
    return "was_married"

d = pd.DataFrame({
    "Age": pd.cut(df["age"].astype(float), [0, 30, 50, 200],
                  labels=["young", "middle", "senior"], right=False),
    "Sex": df["sex"].str.lower(),
    "Education": df["education-num"].astype(float).apply(edu_group),
    "Marital": df["marital-status"].apply(marital_group),
    "Occupation": df["occupation"].map(occ_map),
    "Hours": pd.cut(df["hours-per-week"].astype(float), [0, 40, 41, 200],
                    labels=["part", "full40", "over40"], right=False),
    "Income": df["class"].str.strip().map({"<=50K": "low", ">50K": "high"}),
}).dropna().astype(str).reset_index(drop=True)

print(d.shape)
for c in d.columns:
    print(c, d[c].value_counts(normalize=True).round(3).to_dict())

d.to_csv("adult_discrete.csv", index=False)
from scipy.stats import chi2_contingency
import itertools

def cramers_v(a, b):
    t = pd.crosstab(a, b)
    chi2 = chi2_contingency(t)[0]
    return np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1)))

cols = d.columns
M = pd.DataFrame(index=cols, columns=cols, dtype=float)
for a, b in itertools.product(cols, cols):
    M.loc[a, b] = 1.0 if a == b else cramers_v(d[a], d[b])
print(M.round(2))
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

try:
    from pgmpy.models import DiscreteBayesianNetwork as BN
except ImportError:
    from pgmpy.models import BayesianNetwork as BN

d = pd.read_csv("adult_discrete.csv")

edges = [
    ("Age", "Marital"), ("Sex", "Marital"),
    ("Sex", "Occupation"), ("Education", "Occupation"),
    ("Sex", "Hours"), ("Occupation", "Hours"),
    ("Age", "Income"), ("Education", "Income"), ("Marital", "Income"),
    ("Hours", "Income"), ("Occupation", "Income"), ("Sex", "Income"),
]

model = BN(edges)          # pgmpy сам проверит, что граф ацикличен
print("Вершины:", list(model.nodes()))
print("Это DAG:", nx.is_directed_acyclic_graph(nx.DiGraph(edges)))
G = nx.DiGraph(edges)
pos = {
    "Age": (0, 3), "Sex": (0, 1.5), "Education": (0, 0),
    "Marital": (1, 3), "Occupation": (1, 0.5),
    "Hours": (2, 1.5), "Income": (3, 1.5),
}
plt.figure(figsize=(10, 6))
nx.draw(G, pos, with_labels=True, node_size=2800, node_color="#cfe3f5",
        font_size=10, arrowsize=20, connectionstyle="arc3,rad=0.1")
plt.title("Байесовская сеть: Adult Income")
plt.savefig("graph.png", dpi=150, bbox_inches="tight")
plt.show()
from pgmpy.estimators import BayesianEstimator

est = BayesianEstimator(model, d)
# тут строим таблицу вероятностей

cpds = [
    est.estimate_cpd(node, prior_type="BDeu", equivalent_sample_size=10)
    for node in model.nodes()
]

model.cpds = []            # на случай повторного запуска
model.add_cpds(*cpds)

print("Модель корректна:", model.check_model())

for node in ["Marital", "Occupation"]:
    print(model.get_cpds(node))
import itertools
# 
def show_cpt(node):
    cpd = model.get_cpds(node)
    parents = cpd.variables[1:]
    states = cpd.state_names
    cols = list(itertools.product(*[states[p] for p in parents]))
    table = pd.DataFrame(
        cpd.get_values(),
        index=states[node],
        columns=pd.MultiIndex.from_tuples(cols, names=parents),
    )
    return table.round(3)

pd.set_option("display.width", 200)
print(show_cpt("Marital"))
# полная таблица вероятностей для martial
from pgmpy.inference import VariableElimination
infer = VariableElimination(model)

# из сети
print(infer.query(["Occupation"], evidence={"Education": "bachelor_plus"}, show_progress=False))

# напрямую из данных
print(d[d["Education"] == "bachelor_plus"]["Occupation"].value_counts(normalize=True))

# проверка CPT Marital напрямую по данным (то, что мы видели выше)
sub = d[(d["Age"] == "young") & (d["Sex"] == "male")]
print(sub["Marital"].value_counts(normalize=True))
# првоерка что согласованы
from pgmpy.inference import VariableElimination
infer = VariableElimination(model)



# var -условие, evidence - услвоия 
def p(var, evidence=None):
    q = infer.query([var], evidence=evidence or {}, show_progress=False)
    return dict(zip(q.state_names[var], q.values.round(3)))

# --- Вопрос 1: P(Income=high | married, bachelor_plus) ---
# влияния браака на высоких доход
print("Q1")
print("  без evidence:                ", p("Income"))
print("  married:                     ", p("Income", {"Marital": "married"}))
print("  bachelor_plus:               ", p("Income", {"Education": "bachelor_plus"}))
print("  married + bachelor_plus:     ", p("Income", {"Marital": "married", "Education": "bachelor_plus"}))

# --- Вопрос 2: эффект пола при равных образовании и часах ---
# разрыв по доходу по половому призанку
# не зависит от пола а от факторов
print("Q2")
for sex in ["male", "female"]:
    print(f"  {sex}:                        ", p("Income", {"Sex": sex}))
    print(f"  {sex}, bachelor_plus, over40: ", p("Income", {"Sex": sex, "Education": "bachelor_plus", "Hours": "over40"}))

# --- Вопрос 3: Occupation при известном образовании ---
# как распределение професий зависит от образования
# более образованные получают больше
print("Q3")
print("  без evidence:", p("Occupation"))
for e in ["school", "hs_grad", "some_college", "bachelor_plus"]:
    print(f"  {e:14s}", p("Occupation", {"Education": e}))
import matplotlib.pyplot as plt

steps = [
    ("ничего", {}),
    ("+ Education=bachelor_plus", {"Education": "bachelor_plus"}),
    ("+ Marital=married", {"Marital": "married"}),
    ("+ Hours=over40", {"Hours": "over40"}),
    ("+ Occupation=white_collar", {"Occupation": "white_collar"}),
    ("+ Age=middle", {"Age": "middle"}),
]

ev, rows = {}, []
for name, add in steps:
    ev = {**ev, **add}
    rows.append({"evidence": name, "P(high)": p("Income", ev)["high"]})
res = pd.DataFrame(rows)
print(res)

plt.figure(figsize=(9, 4))
plt.barh(res["evidence"][::-1], res["P(high)"][::-1], color="#6fa8dc")
plt.xlabel("P(Income = high)")
plt.title("Как evidence меняет P(Income=high)")
plt.tight_layout(); plt.savefig("evidence.png", dpi=150); plt.show()

# те же шаги, но для женщин и мужчин: эффект пола при полном выравнивании
full = {"Education": "bachelor_plus", "Marital": "married", "Hours": "over40",
        "Occupation": "white_collar", "Age": "middle"}
for sex in ["male", "female"]:
    print(sex, p("Income", {**full, "Sex": sex}))
# удаляем ребро из графа

# поэтому реберо доавбляло мало полезнйо нфомрации
edges2 = [e for e in edges if e != ("Sex", "Income")]
model2 = BN(edges2)
est2 = BayesianEstimator(model2, d)
model2.add_cpds(*[est2.estimate_cpd(n, prior_type="BDeu", equivalent_sample_size=10)
                  for n in model2.nodes()])
print("Модель корректна:", model2.check_model())

infer2 = VariableElimination(model2)
def p2(var, evidence=None):
    q = infer2.query([var], evidence=evidence or {}, show_progress=False)
    return dict(zip(q.state_names[var], q.values.round(3)))

for sex in ["male", "female"]:
    print(sex, "| только пол:        ", p("Income", {"Sex": sex})["high"],
          "->", p2("Income", {"Sex": sex})["high"])
    print(sex, "| bachelor+over40:   ",
          p("Income", {"Sex": sex, "Education": "bachelor_plus", "Hours": "over40"})["high"],
          "->", p2("Income", {"Sex": sex, "Education": "bachelor_plus", "Hours": "over40"})["high"])
    print(sex, "| полное выравнивание:", p("Income", {**full, "Sex": sex})["high"],
          "->", p2("Income", {**full, "Sex": sex})["high"])
# Лабораторная работа №4: Байесовская сеть (Adult Income)

## 1. Данные

Датасет Adult Income (перепись США 1994 г.), 48 842 строки. Один объект: один взрослый человек.

| Переменная | Смысл | Состояния |
|---|---|---|
| Age | возраст | young (<30), middle (30-50), senior (>50) |
| Sex | пол | male, female |
| Education | образование | school, hs_grad, some_college, bachelor_plus |
| Marital | семейное положение | married, never, was_married |
| Occupation | профессия | white_collar, blue_collar, service |
| Hours | часов в неделю | part (<40), full40 (=40), over40 (>40) |
| Income | доход | low (<=50K), high (>50K) |

Ожидаемые зависимости: образование -> профессия и доход; возраст -> семейное положение и доход; пол -> профессия, часы, семейное положение; доход зависит от всех остальных.

## 2. Подготовка данных

- Пропуски были в `occupation` (~5.8%): строки удалены, восстановить профессию нельзя. Удалены и единичные `Armed-Forces`. Осталось **46 018 строк**.
- Дискретизация: возраст по этапам карьеры (30 и 50); часы по порогу 40 (стандартная неделя, самое частое значение); образование (16 уровней) -> 4 ступени; семейное положение (7) -> 3; профессии (14) -> 3.
- Зачем: меньше состояний, значит меньше CPT и больше данных на каждую комбинацию (у Income до 648 комбинаций родителей, в среднем ~70 строк на каждую). Состояний с долей меньше 5% нет.
- Не использованы: `fnlwgt`, `education` (дубль `education-num`), `relationship` (дублирует marital и sex), `capital-gain/loss` (почти всегда 0), `race`, `native-country` (~90% одно значение).
- Матрица V Крамера использована как подсказка, не как основание для рёбер. Максимум 0.45 (Sex-Marital), значит дублирующих переменных нет.

## 3. Вопросы к модели

1. Как изменится P(Income=high), если человек женат и имеет высшее образование?
2. Остаётся ли разрыв в доходе между мужчинами и женщинами при одинаковых образовании и часах?
3. Как распределение профессий зависит от образования?

## 4. Структура сети

![graph](graph.png)

DAG, 7 вершин, 12 рёбер. Корни: Age, Sex, Education. Сток: Income.

| Ребро | Обоснование |
|---|---|
| Age -> Marital | с возрастом растёт доля бывших в браке; возраст не следствие брака |
| Sex -> Marital | различия в семейном положении мужчин и женщин (вдовство, развод, особенности переписи) |
| Sex -> Occupation | распределение по типам профессий различается |
| Education -> Occupation | образование получают раньше, чем выбирают профессию |
| Sex -> Hours, Occupation -> Hours | график определяется профессией; мужчины чаще работают сверхурочно |
| Age, Education, Marital, Hours, Occupation -> Income | опыт, квалификация, стабильность, объём и тип работы определяют оплату |
| Sex -> Income | возможный прямой путь (спорное ребро, проверяется в разделе 8) |

Ребро Age -> Education не ставилось: V = 0.12, а объяснить его нечем (образование к взрослому возрасту завершено). Коллайдеры: Sex -> Occupation <- Education и Age -> Marital <- Sex.

## 5. Условные вероятности

Оценка: байесовская, априор BDeu (ess = 10). `check_model()` пройден.

**CPT Marital (родители Age, Sex):**

| | middle, F | middle, M | senior, F | senior, M | young, F | young, M |
|---|---|---|---|---|---|---|
| married | 0.227 | 0.713 | 0.180 | 0.824 | 0.099 | 0.277 |
| never | 0.293 | 0.156 | 0.109 | 0.047 | 0.810 | 0.682 |
| was_married | 0.480 | 0.131 | 0.711 | 0.130 | 0.091 | 0.041 |

Необычное: у женщин доля `married` с возрастом не растёт (0.10 -> 0.23 -> 0.18), а `was_married` растёт до 0.71. Причины: вдовство, разводы и особенности записи семейного положения в переписи 1994 г. Поэтому связь Sex-Marital частично артефакт сбора данных.

**Проверка по данным:** P(white_collar | bachelor_plus) 0.890 (сеть) и 0.889 (данные); P(never | young, male) 0.682 и 0.682. Расхождение только из-за сглаживания.

## 6. Вероятностный вывод

**Q1.** P(high): ничего 0.232; married 0.413; bachelor_plus 0.412; **оба 0.686**. Факторы усиливают друг друга (+0.45 вместе против +0.18 и +0.18 по отдельности). Часть эффекта married идёт через возраст (конфаундер).

**Q2.**

| Evidence | Мужчины | Женщины |
|---|---|---|
| только пол | 0.288 | 0.115 |
| + bachelor_plus, over40 | 0.582 | 0.350 |
| + married, white_collar, middle | 0.803 | 0.812 |

Разрыв при полном выравнивании исчезает: разница объясняется другими признаками, а не самим полом. Но эти признаки сами могут быть следствием пола.

**Q3.** P(white_collar | Education): school 0.194, hs_grad 0.366, some_college 0.567, bachelor_plus 0.890. Рост монотонный, самый большой скачок при переходе к колледжу.

## 7. Эксперимент с evidence

Целевая переменная Income, информация добавляется накопительно.

| Шаг | P(high) | Прирост |
|---|---|---|
| ничего | 0.232 | |
| + Education=bachelor_plus | 0.412 | +0.180 |
| + Marital=married | 0.686 | +0.274 |
| + Hours=over40 | 0.769 | +0.083 |
| + Occupation=white_collar | 0.787 | +0.018 |
| + Age=middle | 0.804 | +0.017 |

![evidence](evidence.png)

Образование и семейное положение связаны с Income напрямую и несут много новой информации. Профессия и возраст дают мало: Occupation зависит от Education, а Age частично уже отражён через Marital. Это условная независимость, заданная структурой графа.

## 8. Анализ структуры

Удалено ребро Sex -> Income.

| Запрос | Пол | С ребром | Без ребра |
|---|---|---|---|
| только пол | M / F | 0.288 / 0.115 | 0.282 / 0.131 |
| bachelor_plus + over40 | M / F | 0.582 / 0.350 | 0.567 / 0.410 |
| полное выравнивание | M / F | 0.803 / 0.812 | 0.804 / 0.804 |

Результат изменился слабо (максимум на 0.06), значит ребро почти ничего не добавляло. Без ребра влияние пола идёт только через Marital, Occupation и Hours, а при их фиксации исчезает по построению. Отсутствие ребра утверждает, что при известных остальных родителях Income не зависит от Sex.

По наблюдательным данным направление рёбер определяется только с точностью до класса Маркова-эквивалентности (Age -> Marital и Marital -> Age неразличимы). Различимы лишь коллайдеры. Поэтому направления выбраны по знаниям (время, биология), данные им лишь не противоречат.

## 9. Причинность

Сеть **не является причинной моделью**: она описывает P(Y | X=x) (наблюдение), а не P(Y | do(X=x)) (вмешательство); направления нельзя проверить по данным; есть скрытые причины (способности, отрасль, регион, семья).

Относительно обоснованы направления от Age и Sex (первичны по времени и биологии) и Education -> Occupation (образование раньше профессии), но и они включают социальные факторы и неучтённые причины. Слабее всего Marital -> Income: возможно, влияет не брак, а возраст и стабильность работы. P(high | married) = 0.41 против 0.23 не значит, что женитьба повышает доход.

## 10. Итог

- **Что узнали:** P(high) растёт с 0.23 до 0.80 по мере добавления информации о человеке.
- **Интересные зависимости:** Sex-Marital (частично артефакт переписи); разрыв по полу исчезает при выравнивании остальных признаков; образование и женатость усиливают друг друга.
- **Evidence:** сильно меняет вероятность, если переменная напрямую связана с целевой; слабо, если её информация уже содержится в известных переменных.
- **Структура:** удаление малозначимого ребра изменило результаты не более чем на 0.06. Маргинальное P(high) сети (0.232) чуть отличается от данных (0.248) из-за независимостей, которые накладывает структура.
- **Ограничения:** данные 1994 г.; дискретизация теряет информацию; структура задана вручную; скрытые факторы не учтены; модель не причинная.
