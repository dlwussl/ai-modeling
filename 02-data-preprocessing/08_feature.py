import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

REF = pd.Timestamp('2026-09-01')
train = pd.read_csv('data/train.csv', parse_dates=['signup_date'])
valid = pd.read_csv('data/valid.csv', parse_dates=['signup_date'])

med_age = train['age'].mean()                       # 평균이 아니라?
med_score = train['avg_review_score'].mean()
med_tenure = (REF - train['signup_date']).dt.days.mean()

q1, q3 = train['total_spend'].quantile([0.25, 0.75])
UPPER = q3 + 3.0 * (q3 - q1)        # IQR 관행값

def preprocess(d):
    x = d.copy()
    x['tenure_days'] = (REF - x['signup_date']).dt.days
    x['age'] = x['age'].fillna(med_age)
    x['avg_review_score'] = x['avg_review_score'].fillna(med_score)
    x['tenure_days'] = x['tenure_days'].fillna(med_tenure)
    x['total_spend'] = x['total_spend'].clip(upper=UPPER)   # 버리지 않고 상한으로 눌러 담음
    x['recency_ratio'] = x['days_since_last_order'] / (x['tenure_days'] + 1)   # 가입 당일이면 0으로 나눔
    x['order_freq'] = x['n_orders'] / np.minimum(np.maximum(x['tenure_days'] / 30.0, 1), 12)
    x['aov'] = x['total_spend'] / np.maximum(x['n_orders'], 1)   # 주문 0건이면 분모를 1로
    x['cancel_rate'] = x['cancel_count'] / np.maximum(x['n_orders'], 1)   # 취소를 무엇으로 나눌지
    x = pd.get_dummies(x, columns=['region', 'membership'])   # 범주마다 0/1 열 하나씩
    return x.drop(columns=['customer_id', 'signup_date', 'churn'])

X_train, y_train = preprocess(train), train['churn']
X_valid, y_valid = preprocess(valid), valid['churn']
X_valid = X_valid.reindex(columns=X_train.columns, fill_value=0)   # 열 순서와 개수를 Train 에 맞춤

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)    # 규칙을 배우고 동시에 변환
X_valid_s = scaler.transform(X_valid)        # 배운 규칙으로 변환만

model = LogisticRegression(max_iter=5000).fit(X_train_s, y_train)   # X_train → X_train_s
p = model.predict(X_valid_s)                                        # X_valid → X_valid_s
print(f'[실험 4] 정확도 {accuracy_score(y_valid, p):.4f}  F1 {f1_score(y_valid, p):.4f}')   # 라벨도 실험 3
print('반복 횟수 :', model.n_iter_[0])
print('이탈로 부른 수 :', int(p.sum()), '/ 실제 이탈', int(y_valid.sum()))
print('맞게 잡은 이탈 :', int(((p == 1) & (y_valid == 1)).sum()), '/ 실제 이탈', int(y_valid.sum()))   # 이탈이라 불렀고 실제로도 이탈
print('\n가중치 절댓값 상위 6개')
coef = pd.Series(model.coef_[0], index=X_train.columns).sort_values(key=abs, ascending=False)
print(coef.head(6).round(3).to_string())
print('\n상관이 0.8 을 넘는 열 쌍')
num = X_train.select_dtypes('number')                     # 숫자 열만
corr = num.corr().abs()                                   # 모든 열 쌍의 상관 (부호는 버림)
high = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()   # 같은 쌍이 두 번 안 나오게 위 삼각형만
print(high[high > 0.8].sort_values(ascending=False).round(3).to_string())