import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

REF = pd.Timestamp('2026-09-01')
# 아래 711 은 Train 의 tenure_days 중앙값(실습 5 의 med_tenure)
# 파생 열은 Pipeline 에 들어가기 전에 만들어서 이 값만 손으로 넣음 → Train 이 바뀌면 같이 바꿔야 함

def load(name):
    d = pd.read_csv(f'data/{name}.csv', parse_dates=['signup_date'])
    d['tenure_days'] = (REF - d['signup_date']).dt.days
    d['review_missing'] = d['avg_review_score'].isna().astype(int)
    d['recency_ratio'] = d['days_since_last_order'] / (d['tenure_days'].fillna(711) + 1)
    d['order_freq'] = d['n_orders'] / np.minimum(np.maximum(d['tenure_days'].fillna(711) / 30.0, 1), 12)
    d['aov'] = d['total_spend'] / np.maximum(d['n_orders'], 1)
    d['cancel_rate'] = d['cancel_count'] / np.maximum(d['n_orders'], 1)
    return d

train, valid, test = load('train'), load('valid'), load('test')

num = ['age', 'n_orders', 'total_spend', 'days_since_last_order', 'cancel_count',
       'avg_review_score', 'tenure_days', 'review_missing',
       'recency_ratio', 'order_freq', 'aov', 'cancel_rate']
cat = ['region', 'membership']

pre = ColumnTransformer([
    # strategy → 꼬리가 긴 분포라 평균이 X / handle_unknown → 새 범주가 들어와도 안 죽게
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat),
])

pipe = Pipeline([('pre', pre), ('clf', LogisticRegression(max_iter=5000))])
pipe.fit(train[num + cat], train['churn'])   # 이 한 번에 전처리와 모델이 순서대로 학습됨

for name, d in [('valid', valid), ('test', test)]:
    p = pipe.predict(d[num + cat])
    print(f'{name}  정확도 {accuracy_score(d["churn"], p):.4f}  F1 {f1_score(d["churn"], p):.4f}')

p = pipe.predict(test[num + cat])
hit = int(((p == 1) & (test['churn'] == 1)).sum())                # 이탈이라 불렀고 실제로도 이탈
print(f'Test 실제 이탈 {int(test["churn"].sum())}명 중 잡은 사람 {hit}명')
print(f'이탈로 부른 {int(p.sum())}명 중 실제 이탈 {hit}명')