import numpy as np

X = np.array([[128, 9], [150, 8], [118, 2], [85, 3]])   # 빠르기(BPM) · 신남(0~10)
y = np.array(['운동', '운동', '공부', '공부'])

def knn(new, X, y, k):
    dist = np.sqrt(((X - new) ** 2).sum(axis=1))      # 한 곡씩 피타고라스 → (차이²)을 더해 루트
    near = dist.argsort()[:k]                       # 가까운 순서로 k곡
    names, counts = np.unique(y[near], return_counts=True)
    print('거리', dist.round(2), '→ 이웃', y[near], '→', names[counts.argmax()])

knn(np.array([125, 7]), X, y, k=3)                     # [계산] 의 노래
knn(np.array([120, 8]), X, y, k=1)                     # 앱 A · 신남 0~10

X100 = X * [1, 10]                                   # 앱 B · 신남을 0~100 으로 적음
knn(np.array([120, 80]), X100, y, k=1)

for XX, new in [(X, np.array([120, 8])), (X100, np.array([120, 80]))]:   # 더 해보기 — 두 앱 모두 표준화
    mu, sd = XX.mean(axis=0), XX.std(axis=0)
    knn((new - mu) / sd, (XX - mu) / sd, y, k=1)