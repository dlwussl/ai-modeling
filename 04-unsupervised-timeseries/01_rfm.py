import pandas as pd

tr = pd.read_csv('../02-data-preprocessing/data/train.csv')
zero = tr[tr['n_orders'] == 0]
print('Train 고객', len(tr), '명 · 주문 0건', len(zero), '명 · 그중 이탈', round(zero['churn'].mean(), 3))

buyers = tr[tr['n_orders'] > 0]                                # 한 번이라도 산 고객만
rfm = pd.DataFrame({
    'customer_id': buyers['customer_id'],
    'R': buyers['days_since_last_order'],                        # 마지막 주문 후 지난 날 → 작을수록 최근
    'F': buyers['n_orders'],                                     # 누적 주문 수
    'M': buyers['total_spend'],                                  # 누적 결제액(원)
    'churn': buyers['churn'],                                    # 군집에는 안 넣음 · 해석할 때만 씀
})
rfm.to_csv('data/rfm.csv', index=False)
print('RFM 대상', len(rfm), '명')
print(rfm[['R', 'F', 'M']].describe().loc[['mean', '50%', 'max']].round(0).to_string())

# 사람이 규칙으로 나눠 보기 → R · F · M 을 각각 하 · 중 · 상 셋으로 자름
cut = lambda s: pd.qcut(s, 3, labels=['하', '중', '상'])
cells = rfm.groupby([cut(rfm['R']), cut(rfm['F']), cut(rfm['M'])], observed=False).size()
print('\n칸 수', len(cells), '· 50명 미만인 칸', (cells < 50).sum(), '· 가장 작은 칸', cells.min(), '명 · 가장 큰 칸', cells.max(), '명')