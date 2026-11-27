import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.base import clone
from sklearn.datasets import make_moons
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# 그림의 한글 글꼴 → 맥에 기본으로 들어 있는 AppleGothic
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

# ---------------------------------------------------------------- 데이터 불러오기
REF = pd.Timestamp('2026-09-01')
SRC = '../02-data-preprocessing/data'
NUM = ['age', 'n_orders', 'total_spend', 'days_since_last_order', 'cancel_count',
       'avg_review_score', 'tenure_days', 'review_missing',
       'recency_ratio', 'order_freq', 'aov', 'cancel_rate']
CAT = ['region', 'membership']
FILL = ['age', 'avg_review_score', 'tenure_days']


def add_basic(d):
    d = d.copy()
    d['signup_date'] = pd.to_datetime(d['signup_date'])
    d['tenure_days'] = (REF - d['signup_date']).dt.days
    d['review_missing'] = d['avg_review_score'].isna().astype(int)
    return d


def fit_state(tr):                                     # 기준값은 전부 Train 에서만
    q1, q3 = tr['total_spend'].quantile([0.25, 0.75])
    return {'med': {c: float(tr[c].median()) for c in FILL},
            'upper': float(q3 + 1.5 * (q3 - q1))}


def transform(d, state, columns=None):
    x = add_basic(d)
    for c in FILL:
        x[c] = x[c].fillna(state['med'][c])
    x['total_spend'] = x['total_spend'].clip(upper=state['upper'])
    x['recency_ratio'] = x['days_since_last_order'] / (x['tenure_days'] + 1)
    x['order_freq'] = x['n_orders'] / np.minimum(np.maximum(x['tenure_days'] / 30.0, 1), 12)
    x['aov'] = x['total_spend'] / np.maximum(x['n_orders'], 1)
    x['cancel_rate'] = x['cancel_count'] / np.maximum(x['n_orders'], 1)
    X = pd.get_dummies(x[NUM + CAT], columns=CAT).astype(float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)    # Train 에 없던 범주는 0
    return X


def load():
    tr, va, te = [pd.read_csv(f'{SRC}/{n}.csv') for n in ['train', 'valid', 'test']]
    state = fit_state(add_basic(tr))
    Xtr = transform(tr, state)
    cols = list(Xtr.columns)
    return (Xtr, tr['churn'], transform(va, state, cols), va['churn'],
            transform(te, state, cols), te['churn'])


# ---------------------------------------------------------------- 성적표 그리기
TOY_X, TOY_y = make_moons(n_samples=200, noise=0.3, random_state=42)   # 경계 모양만 보는 연습용 점 200개
BOARD = 'scoreboard.csv'
BG = ListedColormap(['#dbeafe', '#fecaca'])


def score_of(model, X):
    """확률이 있으면 이탈 확률, 없으면(SVM) 경계까지의 거리에 비례하는 점수"""
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def record(name, y, pred, score=None, save=True):
    """순위표(scoreboard.csv)에 한 줄 남김"""
    row = {'선수': name, '정확도': accuracy_score(y, pred), '정밀도': precision_score(y, pred, zero_division=0),
           '재현율': recall_score(y, pred), 'F1': f1_score(y, pred),
           'AUC': np.nan if score is None else roc_auc_score(y, score),
           '상위300 중 이탈': np.nan if score is None else int(np.asarray(y)[np.argsort(-score, kind='stable')[:300]].sum())}   # 동점이면 원래 순서 → 어느 컴퓨터에서나 같은 300명
    if save:                                               # save=False 면 출력만 하고 순위표에는 안 남김
        board = pd.read_csv(BOARD) if os.path.exists(BOARD) else pd.DataFrame(columns=['선수'])
        board = pd.concat([board[board['선수'] != name], pd.DataFrame([row])])
        board.to_csv(BOARD, index=False)
    return row


def report(name, model, X, y, save=True):
    """F1 · 상위 300명을 출력하고 순위표에 기록한 뒤 그림 두 장을 그림"""
    pred, score = model.predict(X), score_of(model, X)
    row = record(name, y, pred, score, save)
    top = row['상위300 중 이탈']
    print(f'{name}  →  F1 {row["F1"]:.4f} · 상위 300명 중 실제 이탈 {top}명')

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    toy = clone(model)
    if 'early_stopping_rounds' in toy.get_params():
        toy.set_params(early_stopping_rounds=None)
    toy.fit(TOY_X, TOY_y)                                    # 같은 설정으로 연습용 점에 다시 학습
    DecisionBoundaryDisplay.from_estimator(toy, TOY_X, response_method='predict', cmap=BG, ax=a)
    a.scatter(TOY_X[:, 0], TOY_X[:, 1], c=np.where(TOY_y == 1, '#ef4444', '#3b82f6'), s=14)
    a.set_title('경계 모양 (연습용 점 200개)')
    a.set_xticks([]); a.set_yticks([])

    grid = np.asarray(y)[np.argsort(-score, kind='stable')].reshape(20, -1)   # 확률 높은 순서로 한 줄에 100명씩
    b.imshow(grid, cmap=ListedColormap(['#dbeafe', '#ef4444']), aspect='auto')
    b.add_patch(plt.Rectangle((-0.5, -0.5), grid.shape[1], 3, fill=False, lw=3))
    b.set_title(f'쿠폰 300장 (굵은 칸) 안의 실제 이탈 {top}명 / 300명')
    b.set_xticks([]); b.set_yticks([0, 3, 19], ['1등', '301등', '2000등'])
    b.set_xlabel('한 줄에 100명 · 빨강 = 실제로 떠난 고객')
    fig.suptitle(f'{name}   F1 {row["F1"]:.4f}')
    plt.tight_layout(); plt.show()


def show_scoreboard():
    board = pd.read_csv(BOARD).sort_values('F1', ascending=False).reset_index(drop=True)
    board['상위300 중 이탈'] = board['상위300 중 이탈'].astype('Int64')
    board.index += 1
    print(board.round(4).to_string())
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, col in [(a, 'F1'), (b, '상위300 중 이탈')]:
        s = board.dropna(subset=[col]).sort_values(col)
        ax.barh(s['선수'], s[col], color=['#ef4444' if v == s[col].max() else '#9ca3af' for v in s[col]])
        ax.set_xlim(s[col].min() * 0.9, s[col].max() * 1.02)
        ax.set_title(f'{col} 1등은 {s["선수"].iloc[-1]}')
    plt.tight_layout(); plt.show()