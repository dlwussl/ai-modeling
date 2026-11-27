from prep import load, report
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import f1_score

Xtr, ytr, Xva, yva, Xte, yte = load()

for lr in [0.3, 0.05, 0.01]:                             # 학습률을 바꾸면 멈추는 지점이 바뀜
    m = xgb.XGBClassifier(n_estimators=3000, learning_rate=lr, max_depth=4,
                          early_stopping_rounds=50, random_state=42)   # 50그루 동안 logloss 가 안 나아지면 멈춤
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)                         # 멈출 곳을 정할 때 볼 데이터
    print(f'XGBoost lr={lr:<5} 멈춘 지점 {m.best_iteration + 1:4d}그루   Valid F1 {f1_score(yva, m.predict(Xva)):.4f}')

for leaves in [7, 31, 127]:                              # LightGBM 은 잎 수로 크기를 정함
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=leaves,
                           random_state=42, verbose=-1).fit(Xtr, ytr)
    print(f'LightGBM 잎 {leaves:3d}개   Train F1 {f1_score(ytr, m.predict(Xtr)):.4f}   Valid F1 {f1_score(yva, m.predict(Xva)):.4f}')

xg = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=4,
                       early_stopping_rounds=50, random_state=42)
xg.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
report('XGBoost', xg, Xva, yva)

lg = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=7, random_state=42, verbose=-1).fit(Xtr, ytr)
report('LightGBM', lg, Xva, yva)