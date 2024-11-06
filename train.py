from pathlib import Path
import json
import numpy as np
import pandas as pd
out = Path('output')
out.mkdir(exist_ok=True)
scores = {}
def log(name, value):
    scores[name] = float(value)
    print(name,round(value,7))
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
target, key = 'health_ins', 'custid'
# %% Load labeled and unseen rows | Размеры таблиц
train = pd.read_csv('data/customer.csv')
test = pd.read_csv('data/customer_test_masked.csv')
print(train.shape,test.shape)
# %% Check identifiers | Проверка ключей
assert train[key].is_unique and test[key].is_unique
print('Shared keys',train[key].isin(test[key]).sum())
# %% Check masked labels and sample | Проверка скрытых меток
sample = pd.read_csv('data/sample_submission.csv',header=None)
assert test[target].isna().all()
print(len(sample),len(test),sample[0].isin(test[key]).sum())
submission = test[[key]].copy()
# %% Define the response | Целевая переменная
assert train[target].notna().all()
y = train[target].astype(int)
print(y.dtype)
# %% Separate households | Разделение по домохозяйствам
groups = train.custid.str.split('_').str[0]
def split(rows,seed):
    a,b = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(rows,groups=groups.loc[rows]))
    return rows[a],rows[b]
# %% Reserve the holdout | Отложенная выборка
dev,hold = split(train.index,91)
fit,val = split(dev,92)
assert not set(dev)&set(hold)
print(len(fit),len(val),len(hold))
assert not set(groups.loc[dev])&set(groups.loc[hold])
# %% Inspect training targets | Распределение цели
print(y.loc[fit].value_counts(normalize=True))
# %% Profile missing values | Пропуски
print(train.loc[fit].isna().mean().nlargest(8))
# %% Remove identifiers and labels | Исключение ключей и цели
raw = pd.concat([train,test],ignore_index=True).drop(columns=[key,target,'Unnamed: 0','code_column'])
future = raw.index[len(train):]
x = raw.copy()
print(x.shape)
# %% Derive unknown_age | Новый признак — неизвестный возраст
x['unknown_age'] = (x.age==0).astype(int)
print('Missing',x.loc[fit,'unknown_age'].isna().sum())
# %% Derive gas_code | Новый признак — особые коды расходов
x['gas_code'] = x.gas_usage.where(x.gas_usage<=3,0)
print('Missing',x.loc[fit,'gas_code'].isna().sum())
# %% Derive gas_bill | Новый признак — расходы на газ
x['gas_bill'] = x.gas_usage.where(x.gas_usage>3)
print('Missing',x.loc[fit,'gas_bill'].isna().sum())
# %% Derive income_room | Новый признак — доход на комнату
x['income_room'] = x.income/x.rooms.clip(lower=1)
print('Missing',x.loc[fit,'income_room'].isna().sum())
# %% Derive zero_income | Новый признак — нулевой доход
x['zero_income'] = (x.income==0).astype(int)
print('Missing',x.loc[fit,'zero_income'].isna().sum())
# %% Derive missing_work | Новый признак — нет статуса занятости
x['missing_work'] = x.is_employed.isna().astype(int)
print('Missing',x.loc[fit,'missing_work'].isna().sum())
# %% Identify discrete fields | Категориальные поля
cats = x.select_dtypes(exclude='number').columns
print(list(cats))
# %% Learn categories on fitting rows | Словарь обучающей части
def encode(rows):
    frame = x.copy()
    for c in cats:
        values = frame[c].fillna('missing').astype(str)
        counts = values.loc[rows].value_counts()
        order = counts[counts>=5].index
        frame[c] = values.map(dict(zip(order,range(len(order))))).fillna(-1)
    return frame.astype(float).fillna(-1)
X = encode(fit)
print(X.shape)
# %% Check numeric consistency | Проверка чисел
assert np.isfinite(X.to_numpy()).all()
print('Duplicate features',X.loc[fit].duplicated().sum())
# %% Define validation metric | Метрика сравнения
def metric(rows,p,t=.5):
    return f1_score(y.loc[rows],p>=t)
preds, models = {}, {}
def record(name,p):
    preds[name] = p
    log(name,metric(val,p))
# %% Fit independent candidates | Обучение моделей
def predict(recipe,frame,rows,dest):
    model,columns,mode = recipe
    labels = y.loc[rows]
    model.fit(frame.loc[rows,columns],labels)
    return model.predict_proba(frame.loc[dest,columns])[:,1]

def run(name,model,columns=X.columns,mode='raw'):
    models[name] = model, columns,mode
    record(name,predict(models[name],X,fit,val))
# %% Constant baseline | Постоянный прогноз
run('baseline',DummyClassifier())
# %% Fit the linear baseline | Линейная модель
run('linear',make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)))
# %% Account for class imbalance | Баланс классов
run('balanced',make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=400)))
# %% Build shallow probes | Проверка отдельных факторов
def probe(c):
    model = DecisionTreeClassifier(max_depth=4,min_samples_leaf=60,random_state=9)
    record('only_'+c,predict((model,[c],'raw'),X,fit,val))
# %% Test sex alone | Отдельный признак sex
probe('sex')
# %% Test is_employed alone | Отдельный признак is_employed
probe('is_employed')
# %% Test income alone | Отдельный признак income
probe('income')
# %% Test marital_status alone | Отдельный признак marital_status
probe('marital_status')
# %% Tree depth 4 | Дерево глубины 4
run('tree4',DecisionTreeClassifier(max_depth=4,min_samples_leaf=25,random_state=9))
# %% Tree depth 8 | Дерево глубины 8
run('tree8',DecisionTreeClassifier(max_depth=8,min_samples_leaf=25,random_state=9))
# %% Tree depth 14 | Дерево глубины 14
run('tree14',DecisionTreeClassifier(max_depth=14,min_samples_leaf=25,random_state=9))
# %% Average randomized trees | Случайные пороги
run('extra',ExtraTreesClassifier(n_estimators=32,min_samples_leaf=5,max_features=.8,random_state=9))
# %% Define boosting parameters | Параметры бустинга
def boost(leaves=15,steps=80,rate=.1,penalty=1):
    return HistGradientBoostingClassifier(max_leaf_nodes=leaves,max_iter=steps,learning_rate=rate,
        l2_regularization=penalty,early_stopping=False,random_state=9)
# %% Boosting small | Бустинг — малые деревья
run('small',boost(7,60))
# %% Boosting medium | Бустинг — увеличение глубины
run('medium',boost(15,90))
# %% Boosting wide | Бустинг — больше листьев
run('wide',boost(31,100))
# %% Boosting slow | Бустинг — снижение шага
run('slow',boost(31,160,.055))
# %% Blend two boosters | Смесь бустингов
mix = {'pair':['medium','slow']}
record('pair',np.mean([preds[n] for n in mix['pair']],axis=0))
# %% Diversify with Extra Trees | Добавление Extra Trees
mix['three'] = ['medium','wide','extra']
record('three',np.mean([preds[n] for n in mix['three']],axis=0))
# %% Choose by validation | Выбор модели
best = max([*models,*mix],key=scores.get)
chosen = mix.get(best,[best])
print(best,chosen)
# %% Select classification cutoff | Выбор порога
grid = np.arange(.05,.96,.01)
threshold = float(grid[np.argmax([metric(val,preds[best],t) for t in grid])])
print('Threshold',round(threshold,2))
log('tuned',metric(val,preds[best],threshold))
# %% Inspect validation errors | Ошибки валидации
def diagnose(rows,p):
    print(confusion_matrix(y.loc[rows],p>=threshold))
diagnose(val,preds[best])
# %% Refit without holdout | Обучение без отложенной части
def refit(rows,dest):
    frame = encode(rows)
    return np.mean([predict(models[n],frame,rows,dest) for n in chosen],axis=0)
p = refit(dev,hold)
# %% Measure holdout performance | Итоговая оценка
log('holdout',metric(hold,p,threshold))
diagnose(hold,p)
# %% Use all labeled rows | Обучение на всех метках
test_p = refit(train.index,future)
assert len(test_p)==len(test) and np.isfinite(test_p).all()
print(len(test_p))
# %% Save ordered predictions | Экспорт по порядку
submission[target] = np.where(test_p>=threshold,'TRUE','FALSE')
submission.to_csv(out/'submission.csv',index=False,header=False)
# %% Save the experiment log | Сохранение журнала
(out/'trials.json').write_text(json.dumps(scores,indent=2)+'\n')
print(len(scores))
