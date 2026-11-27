import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

os.makedirs('figures', exist_ok=True)
df = pd.read_csv('data/customers_clean.csv')

q1 = df['total_spend'].quantile(0.25)     # 아래쪽 25% 지점
q3 = df['total_spend'].quantile(0.75)     # 위쪽 25% 지점
iqr = q3 - q1                 # 두 사분위수 사이의 거리
upper = q3 + 1.5 * iqr        # 관행값. 정규분포면 이 밖에 0.7%만 남음
print(f'상한 {upper:,.0f}')

big = df[df['total_spend'] > upper]
# 상한 밖 집단의 이탈 비율
print(len(big), round(big['churn'].mean(), 4), round(df['churn'].mean(), 4))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(np.log1p(df['total_spend']), bins=200)
ax[1].hist(df['total_spend'].clip(upper=upper), bins=60)   # 버리지 않고 상한으로 눌러 담음
ax[2].boxplot(df['total_spend'])
plt.tight_layout()
plt.savefig('figures/spend_dist.png', dpi=110)   # 파일로 저장
plt.show()                                       # 화면에 띄움