from prep import load, report
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

Xtr, ytr, Xva, yva, Xte, yte = load()

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(Xtr, ytr)
proba = model.predict_proba(Xva)[:, 1]               # 두 번째 열 = 이탈(1)일 확률
pred = (proba >= 0.3).astype(int)                         # 임계값으로 자름

print('처음 5명의 이탈 확률', proba[:5].round(3))
print('F1', round(f1_score(yva, pred), 4))
print('이탈로 찍은 수', pred.sum(), '· 그중 진짜 이탈', int(((pred == 1) & (yva == 1)).sum()), '/ 실제 이탈', int(yva.sum()))

coef = dict(zip(Xtr.columns, model[-1].coef_[0]))   # 열마다 붙은 가중치
for name in sorted(coef, key=lambda n: -abs(coef[n]))[:3]:
    print(name, round(coef[name], 3))

report('로지스틱 회귀', model, Xva, yva)              # 위 계산을 순위표에 남기고 그림 두 장