import pandas as pd

df = pd.read_csv('data/customers_raw.csv')

print(df.shape)                          # 행 · 열 개수
df.info()                             # 타입과 결측을 한 번에
print(df.isnull().sum())                # 열별 결측 개수
print(df.duplicated().sum())        # 완전히 같은 행 개수
print(df['region'].value_counts())   # 값별 개수
print(df['membership'].unique())
print(df[df['region'] == '서울'].shape)
print(df['membership'].str.strip().str.lower().nunique())