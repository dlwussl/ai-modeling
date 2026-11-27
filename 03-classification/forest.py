from prep import load, report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

print(f'친구 6명 중 6번 뽑을 때 한 번도 안 뽑힐 확률 {(5 / 6) ** 6:.3f}')
print(f'고객 6,000명일 때                       {(1 - 1 / 6000) ** 6000:.3f}')

Xtr, ytr, Xva, yva, Xte, yte = load()
tree = DecisionTreeClassifier(random_state=42).fit(Xtr, ytr) # random_state 는 실행할 때마다 시작 번호 고정해주기 위해
print('트리 한 그루   Valid F1', round(f1_score(yva, tree.predict(Xva)), 4))

for n in [1, 10, 100, 300]:                             # 트리 수만 늘려 봄
    rf = RandomForestClassifier(n_estimators=n, random_state=42).fit(Xtr, ytr)
    print(f'숲 {n:3d}그루     Valid F1 {f1_score(yva, rf.predict(Xva)):.4f}')

rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42).fit(Xtr, ytr)   # 잎마다 최소 5명
report('랜덤 포레스트', rf, Xva, yva)

from sklearn.metrics import accuracy_score
oob = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, oob_score=True, random_state=42).fit(Xtr, ytr)   # 더 해보기
print('OOB 정확도', round(oob.oob_score_, 4), '  Valid 정확도', round(accuracy_score(yva, oob.predict(Xva)), 4))