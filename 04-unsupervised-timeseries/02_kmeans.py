import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

rfm = pd.read_csv('data/rfm.csv')
X = rfm[['R', 'F', 'M']]


def profile(labels):
    """군집마다 인원 · R F M 중앙값 · 실제 이탈률"""
    return rfm.assign(군집=labels).groupby('군집').agg(
        인원=('R', 'size'), R=('R', 'median'), F=('F', 'median'), M=('M', 'median'),
        이탈률=('churn', 'mean')).round(3)


# ① 단위 그대로
raw = KMeans(n_clusters=4, n_init=10, random_state=42).fit(X)
print('── 단위 그대로 K=4 ──')
print(profile(raw.labels_).to_string())

# ② 로그로 꼬리를 줄인 뒤 표준화
scaler = StandardScaler()
Z = scaler.fit_transform(np.log1p(X))                  # 평균 · 표준편차를 구하고 바로 변환
np.save('data/rfm_scaled.npy', Z)

print('\n── K 후보 비교 (로그 + 표준화) ──')
rows = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    each = silhouette_samples(Z, km.labels_)                      # 점 하나하나의 실루엣
    per = [round(float(each[km.labels_ == c].mean()), 2) for c in range(k)]
    rows.append([k, km.inertia_, silhouette_score(Z, km.labels_), min(per)])
    print(f'K={k}  관성 {km.inertia_:7.0f}  실루엣 {rows[-1][2]:.4f}  군집별 {per}')

table = pd.DataFrame(rows, columns=['K', '관성', '실루엣', '가장 낮은 군집'])
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
a.plot(table['K'], table['관성'], 'o-', color='black'); a.set_xlabel('K'); a.set_ylabel('관성(Inertia)')
b.plot(table['K'], table['실루엣'], 'o-', color='black', label='전체 평균')
b.plot(table['K'], table['가장 낮은 군집'], 'o--', color='#ef4444', label='가장 낮은 군집')
b.set_xlabel('K'); b.set_ylabel('실루엣'); b.legend()
plt.tight_layout(); plt.show()

# ③ K=4 로 정하고 군집마다 행동을 읽음
km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(Z)      # 고른 K
rfm['cluster'] = km.labels_
rfm.to_csv('data/segments.csv', index=False)
print('\n── 로그 + 표준화 K=4 ──')
print(profile(km.labels_).to_string())
print('전체 이탈률', round(rfm['churn'].mean(), 3))