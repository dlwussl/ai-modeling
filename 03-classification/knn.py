from prep import load, report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

Xtr, ytr, Xva, yva, Xte, yte = load()

raw = KNeighborsClassifier(n_neighbors=5).fit(Xtr, ytr)           # ① 스케일링 없이
print('스케일링 X  F1', round(f1_score(yva, raw.predict(Xva)), 4))

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(Xtr, ytr)   # ② 표준화만 추가 · k 는 그대로 5
print('스케일링 O  F1', round(f1_score(yva, knn.predict(Xva)), 4))

share = ((Xtr - Xva.iloc[0]) ** 2).mean()                          # ③ Valid 첫 고객과 Train 고객들 사이 제곱 거리에서 열마다 차지하는 몫
print((share / share.sum()).sort_values(ascending=False).head(2).round(4))

for k in [1, 5, 15, 51]:                                           # ④ 표준화한 채로 k 바꾸기
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(Xtr, ytr)
    print(f'k={k:<3} Train F1 {f1_score(ytr, m.predict(Xtr)):.4f}   Valid F1 {f1_score(yva, m.predict(Xva)):.4f}')

report('KNN', knn, Xva, yva)

man = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, metric='manhattan')).fit(Xtr, ytr)   # 더 해보기
print('맨해튼 거리  Valid F1', round(f1_score(yva, man.predict(Xva)), 4))