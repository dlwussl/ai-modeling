import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

REF = pd.Timestamp('2026-09-01')
train = pd.read_csv('data/train.csv', parse_dates=['signup_date'])
valid = pd.read_csv('data/valid.csv', parse_dates=['signup_date'])

med_age = train['age'].mean()                       # 평균이 아니라?
med_score = train['avg_review_score'].mean()
med_tenure = (REF - train['signup_date']).dt.days.mean()
print(f'train 중앙값 → age {med_age} / tenure {med_tenure}')

q1, q3 = train['total_spend'].quantile([0.25, 0.75])
UPPER = q3 + 3.0 * (q3 - q1)        # IQR 관행값
print(f'train IQR 상한 {UPPER:,.0f}')

def preprocess(d):
    x = d.copy()
    x['tenure_days'] = (REF - x['signup_date']).dt.days
    x['age'] = x['age'].fillna(med_age)
    x['avg_review_score'] = x['avg_review_score'].fillna(med_score)
    x['tenure_days'] = x['tenure_days'].fillna(med_tenure)
    x['total_spend'] = x['total_spend'].clip(upper=UPPER)   # 버리지 않고 상한으로 눌러 담음
    x = pd.get_dummies(x, columns=['region', 'membership'])   # 범주마다 0/1 열 하나씩
    return x.drop(columns=['customer_id', 'signup_date', 'churn'])

X_train, y_train = preprocess(train), train['churn']
X_valid, y_valid = preprocess(valid), valid['churn']
X_valid = X_valid.reindex(columns=X_train.columns, fill_value=0)   # 열 순서와 개수를 Train 에 맞춤
print('열 개수 :', X_train.shape[1])

dummy = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
p0 = dummy.predict(X_valid)
print(f'[실험 0] 정확도 {accuracy_score(y_valid, p0):.4f}  F1 {f1_score(y_valid, p0):.4f}')

model = LogisticRegression(max_iter=5000).fit(X_train, y_train)
p = model.predict(X_valid)
print(f'[실험 2] 정확도 {accuracy_score(y_valid, p):.4f}  F1 {f1_score(y_valid, p):.4f}')
print('반복 횟수 :', model.n_iter_[0])
print('이탈로 부른 수 :', int(p.sum()), '/ 실제 이탈', int(y_valid.sum()))
print('맞게 잡은 이탈 :', int(((p == 1) & (y_valid == 1)).sum()), '/ 실제 이탈', int(y_valid.sum()))   # 이탈이라 불렀고 실제로도 이탈
print('잘린 Train 행 :', int((train['total_spend'] > UPPER).sum()))