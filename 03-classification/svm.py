from prep import load, report
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

Xtr, ytr, Xva, yva, Xte, yte = load()

for C in [0.01, 1, 100]:                                # 휘는 경계(rbf)에서 실수를 얼마나 봐줄지
    m = make_pipeline(StandardScaler(), SVC(kernel='rbf', C=1)).fit(Xtr, ytr)
    print(f'rbf  C={C:<5} Train F1 {f1_score(ytr, m.predict(Xtr)):.4f}   Valid F1 {f1_score(yva, m.predict(Xva)):.4f}')
for g in [0.1, 1.0, 10.0]:                              # 더 해보기 — gamma 만 바꿔 봄
    m = make_pipeline(StandardScaler(), SVC(kernel='rbf', gamma=g)).fit(Xtr, ytr)
    print(f'rbf  gamma={g:<5} Train F1 {f1_score(ytr, m.predict(Xtr)):.4f}   Valid F1 {f1_score(yva, m.predict(Xva)):.4f}')

svm = make_pipeline(StandardScaler(), SVC(kernel='linear')).fit(Xtr, ytr)   # 직선 경계
print('서포트 벡터', svm[-1].n_support_.sum(), '명')
report('SVM (직선)', svm, Xva, yva)