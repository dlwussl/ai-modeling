import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 10000
REF = np.datetime64('2026-09-01')

region = np.array(['서울'] * 5923 + ['경기'] * 2589 + ['부산'] * 1488)
rng.shuffle(region)

age = np.round(rng.normal(43, 11, N)).clip(19, 78).astype(float)
signup = np.datetime64('2023-01-01') + rng.integers(0, 1250, N).astype('timedelta64[D]')
tenure = (REF - signup).astype('timedelta64[D]').astype(int)
months = np.maximum(tenure / 30.0, 1.0)
window = np.minimum(months, 12.0)

freq_rate = rng.gamma(1.6, 0.42, N)
n_orders = rng.poisson(freq_rate * window)
aov = np.round(rng.lognormal(10.15, 0.45, N), -2)
total_spend = (n_orders * aov).astype(int)

gap_ratio = rng.beta(0.75, 1.4 + 7.0 * freq_rate)
gap_ratio = np.where(n_orders > 0, gap_ratio, rng.beta(4.0, 1.2))
days_since_last_order = np.round(tenure * gap_ratio).clip(0, None).astype(float)

cancel_count = rng.binomial(n_orders, 0.08)

z = (np.log1p(total_spend) - np.log1p(total_spend).mean()) / np.log1p(total_spend).std()
score = 0.52 * z + 0.48 * rng.normal(0, 1, N)
cut = np.argsort(np.argsort(score))
membership = np.where(cut < 5452, 'bronze', np.where(cut < 5452 + 3094, 'silver', 'gold'))

engage = 1 / (1 + np.exp(-(1.1 * np.log1p(n_orders) - 0.15 + 0.5 * rng.normal(0, 1, N))))
wrote_review = (rng.random(N) < engage) & (n_orders > 0)
avg_review_score = np.round(rng.normal(4.1, 0.8, N), 1).clip(1.0, 5.0)
avg_review_score[~wrote_review] = np.nan

recency_ratio = days_since_last_order / (tenure + 1)
order_freq = n_orders / window
cancel_rate = cancel_count / np.maximum(n_orders, 1)
review_missing = np.isnan(avg_review_score).astype(float)
score_filled = np.where(review_missing == 1, 4.1, avg_review_score)
aov_real = np.where(n_orders > 0, total_spend / np.maximum(n_orders, 1), 25000.0)

logit = (-1.7841
         + 6.4 * recency_ratio
         - 2.2 * order_freq
         - 0.80 * (np.log1p(aov_real) - 10.1)
         + 7.0 * cancel_rate
         + 0.55 * review_missing
         - 0.30 * (score_filled - 4.1)
         + np.where(membership == 'bronze', 0.30, np.where(membership == 'silver', 0.0, -0.28))
         + np.where(region == '서울', -0.14, np.where(region == '경기', 0.05, 0.19))
         + 0.007 * (age - 43))
churn = (rng.random(N) < 1 / (1 + np.exp(-logit))).astype(int)

df = pd.DataFrame({
    'customer_id': np.arange(100001, 100001 + N),
    'signup_date': pd.Series(signup).dt.strftime('%Y-%m-%d'),
    'region': region,
    'membership': membership,
    'age': age,
    'n_orders': n_orders,
    'total_spend': total_spend,
    'days_since_last_order': days_since_last_order,
    'cancel_count': cancel_count,
    'avg_review_score': avg_review_score,
    'churn': churn,
})

miss_s = rng.choice(N, 200, replace=False)
df.loc[miss_s, 'signup_date'] = np.nan
miss_a = rng.choice(N, 150, replace=False)
df.loc[miss_a, 'age'] = np.nan

idx = rng.choice(N, 900, replace=False)
vals = df.loc[idx, 'region'].to_numpy().astype(str)
style = rng.integers(0, 2, 900)
df.loc[idx, 'region'] = np.where(style == 0, np.char.add(vals, ' '), np.char.add(' ', vals))

up = rng.choice(N, 700, replace=False)
df.loc[up[:350], 'membership'] = df.loc[up[:350], 'membership'].str.upper()
df.loc[up[350:], 'membership'] = df.loc[up[350:], 'membership'].str.capitalize() + ' '

dup = df.iloc[rng.choice(N, 120, replace=False)].copy()
df = pd.concat([df, dup], ignore_index=True)
df = df.sample(frac=1, random_state=7).reset_index(drop=True)

os.makedirs('data', exist_ok=True)
df.to_csv('data/customers_raw.csv', index=False)
print('저장', df.shape, '| 중복', df.duplicated().sum(), '| churn', round(df['churn'].mean(), 4))