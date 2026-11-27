import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

REF = pd.Timestamp('2026-09-01')
train = pd.read_csv('data/train.csv', parse_dates=['signup_date'])
valid = pd.read_csv('data/valid.csv', parse_dates=['signup_date'])
test = pd.read_csv('data/test.csv', parse_dates=['signup_date'])

med_age = train['age'].median()
med_score = train['avg_review_score'].median()
med_tenure = (REF - train['signup_date']).dt.days.median()

def preprocess(d):                                   # 05_baseline.py 와 같음
    x = d.copy()
    x['tenure_days'] = (REF - x['signup_date']).dt.days
    x['review_missing'] = x['avg_review_score'].isna().astype(int)
    x['age'] = x['age'].fillna(med_age)
    x['avg_review_score'] = x['avg_review_score'].fillna(med_score)
    x['tenure_days'] = x['tenure_days'].fillna(med_tenure)
    x = pd.get_dummies(x, columns=['region', 'membership'])
    return x.drop(columns=['customer_id', 'signup_date', 'churn'])

# dormant_yn 은 원본 11열에 X. 사고를 재현하려고 지금 지어 붙이는 것
# 365일 넘게 주문이 없으면 1 — 이탈 기준 90일과는 다른 기준임
def dormant(d, shift):
    # shift = 이 테이블을 라벨 기준일보다 며칠 뒤에 떴는가
    # 이탈한 고객은 그 사이에도 주문이 없어 무주문 일수가 계속 쌓임
    # 남아 있는 고객은 그 사이에 또 주문하므로 일수가 안 늘어남
    days = d['days_since_last_order'] + np.where(d['churn'] == 1, shift, 0)
    return (days > 365).astype(int)

y_train, y_valid = train['churn'], valid['churn']
X_train = preprocess(train)
X_valid = preprocess(valid).reindex(columns=X_train.columns, fill_value=0)

def run(name, train_X, valid_X):
    scaler = StandardScaler()
    model = LogisticRegression(max_iter=5000).fit(scaler.fit_transform(train_X), y_train)
    p = model.predict(scaler.transform(valid_X))
    print(f'{name:14s} 정확도 {accuracy_score(y_valid, p):.4f}  F1 {f1_score(y_valid, p):.4f}', end='')
    if 'dormant_yn' in train_X.columns:
        print(f'  churn 상관 {train_X["dormant_yn"].corr(y_train):.4f}')
    else:
        print('  churn 상관   —   ')

run('열 없음', X_train, X_valid)
for shift in [0, 90, 180, 270]:
    a, b = X_train.copy(), X_valid.copy()
    a['dormant_yn'] = dormant(train, shift)
    b['dormant_yn'] = dormant(valid, shift)
    run(f'{shift:3d}일 뒤 추출', a, b)

y_test = test['churn']
X_test = preprocess(test).reindex(columns=X_train.columns, fill_value=0)

a, b, c = X_train.copy(), X_valid.copy(), X_test.copy()
a['dormant_yn'] = dormant(train, 270)      # 학습 — 270일 밀린 덤프
b['dormant_yn'] = dormant(valid, 270)      # 검증 — 같은 덤프라 똑같이 오염됨
c['dormant_yn'] = dormant(test, 0)       # 운영 — 예측하는 날에는 밀린 기간이 없음

scaler = StandardScaler()
model = LogisticRegression(max_iter=5000).fit(scaler.fit_transform(a), y_train)
for name, X, y in [('검증에서 본 점수', b, y_valid), ('배포 후 진짜 점수', c, y_test)]:
    p = model.predict(scaler.transform(X))
    print(f'{name:16s} 정확도 {accuracy_score(y, p):.4f}  F1 {f1_score(y, p):.4f}'
          f'  이탈로 부른 수 {p.sum()}')

scaler = StandardScaler()
model = LogisticRegression(max_iter=5000).fit(scaler.fit_transform(X_train), y_train)
p = model.predict(scaler.transform(X_test))
print(f'{"그 열이 없었다면":16s} 정확도 {accuracy_score(y_test, p):.4f}  F1 {f1_score(y_test, p):.4f}')