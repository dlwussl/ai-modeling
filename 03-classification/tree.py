from prep import load, report
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import f1_score

def gini(y):                                            # y = 0 · 1 정답이 모인 무리
    p = y.mean()                                        # 그중 이탈 비율
    return 1 - p**2 - (1-p)**2                          # 1 - p² - (1-p)²

def gain(x, y, t):                                      # 'x <= t ?' 로 둘로 가른 이득
    left, right = y[x <= t], y[x > t]
    after = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
    return gini(y) - after

Xtr, ytr, Xva, yva, Xte, yte = load()
y = ytr.to_numpy()
print('가르기 전 Gini', round(gini(y), 4))
for col, t in [('days_since_last_order', 180), ('recency_ratio', 0.4), ('cancel_rate', 0.3)]:   # 사람 규칙에 나온 질문
    print(f'{col} <= {t}   이득 {gain(Xtr[col].to_numpy(), y, t):.4f}')

x = Xtr['recency_ratio'].to_numpy()
v = np.unique(x)                                        # 겹치지 않는 값을 작은 순서로
cands = (v[:-1] + v[1:]) / 2                            # 이웃한 두 값의 한가운데를 기준 후보로
gains = [gain(x, y, t) for t in cands]
best = int(np.argmax(gains))
print(f'recency_ratio 기준 후보 {len(cands)}개 중 1등 {cands[best]:.4f}   이득 {gains[best]:.4f}')
for depth in [1, 3, 5, 10, None]:                       # None = 끝까지 가름
    m = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(Xtr, ytr)
    print(f'depth={str(depth):<4s} 잎 {m.get_n_leaves():4d}개   Train F1 {f1_score(ytr, m.predict(Xtr)):.4f}'
          f'   Valid F1 {f1_score(yva, m.predict(Xva)):.4f}')

tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(Xtr, ytr)
plt.figure(figsize=(12, 6))
plot_tree(tree, max_depth=2, fontsize=9, feature_names=list(Xtr.columns), class_names=['잔류', '이탈'], filled=True)
plt.show()
report('결정트리', tree, Xva, yva)

leaf50 = DecisionTreeClassifier(min_samples_leaf=50, random_state=42).fit(Xtr, ytr)   # 더 해보기
print(f'잎마다 최소 50명  잎 {leaf50.get_n_leaves()}개 · 깊이 {leaf50.get_depth()}   Train F1 {f1_score(ytr, leaf50.predict(Xtr)):.4f}   Valid F1 {f1_score(yva, leaf50.predict(Xva)):.4f}')
