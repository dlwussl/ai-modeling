import numpy as np
from sklearn.datasets import make_moons
from sklearn.cluster import KMeans, DBSCAN

# 초승달 두 개 300점 + 아무 데나 흩뿌린 10점
moon, side = make_moons(n_samples=300, noise=0.05, random_state=42)
stray = np.random.default_rng(0).uniform([-1.5, -1.0], [2.5, 1.5], size=(10, 2))
P = np.vstack([moon, stray])

km = KMeans(n_clusters=2, n_init=10, random_state=42).fit(P)
wrong = min((km.labels_[:300] == side).sum(), (km.labels_[:300] != side).sum())
print('K-Means → 초승달 300점 중 다른 달에 붙은 점', wrong, '개')

for eps in [0.05, 0.15, 0.3, 0.5]:
    lab = DBSCAN(eps=eps, min_samples=5).fit_predict(P)
    n = len(set(lab)) - (1 if -1 in lab else 0)               # 잡음의 라벨은 군집 수에서 뺌
    print(f'DBSCAN eps={eps:<4}  군집 {n:2d}개  잡음 {(lab == -1).sum():3d}개  흩뿌린 10점 중 잡음으로 찍힌 것 {(lab[300:] == -1).sum()}개')