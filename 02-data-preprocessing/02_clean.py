import pandas as pd

df = pd.read_csv('data/customers_raw.csv')
print('정리 전 :', df.shape)

df = df.drop_duplicates()                      # 완전히 같은 행 제거
df['region'] = df['region'].str.strip()               # 앞뒤 공백 제거
df['membership'] = df['membership'].str.strip().str.lower()   # 소문자로 통일
df['signup_date'] = pd.to_datetime(df['signup_date'])    # 문자열 → 날짜

print('정리 후 :', df.shape)
print(df['region'].value_counts().to_string())
print(df['membership'].value_counts().to_string())
print('signup_date dtype :', df['signup_date'].dtype)
print('churn :', df['churn'].sum(), round(df['churn'].mean(), 4))
df.to_csv('data/customers_clean.csv', index=False)
df.drop_duplicates(subset=['customer_id'])

big = df[df['total_spend'] > 601462]

print(len(big), round(big['churn'].mean(), 4))
print(round(df['churn'].mean(), 4))
print(df.nlargest(3, 'total_spend')[['membership', 'n_orders', 'total_spend', 'days_since_last_order', 'churn']])