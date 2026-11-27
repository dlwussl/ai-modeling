import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('data/customers_clean.csv')

train, temp = train_test_split(df, test_size=0.4, random_state=43)   # 6:4 로 자름 · 비율을 맞출 열
valid, test = train_test_split(temp, test_size=0.5, random_state=43)   # 남은 4를 반으로

for name, part in [('train', train), ('valid', valid), ('test', test)]:
    part.to_csv(f'data/{name}.csv', index=False)
    print(f'{name:6s} {len(part):5d}행  이탈 {part["churn"].sum():4d}명  {part["churn"].mean():.4f}')