from prep import load, record
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score

Xtr, ytr, Xva, yva, Xte, yte = load()
print('Feature', Xtr.shape[1], '개 · Valid', len(yva), '명 · 그중 이탈', yva.sum(), '명')

all0 = [0] * len(yva)                                        # 전부 잔류라고 찍음
print('전부 잔류  정확도', round(accuracy_score(yva, all0), 4), ' F1', f1_score(yva, all0, zero_division=0))

r, c, f = Xva['recency_ratio'], Xva['cancel_rate'], Xva['order_freq']
rules = {
    '① 마지막 주문 180일 넘음': Xva['days_since_last_order'] > 180,
    '② 공백 비율 0.4 넘음': r > 0.4,
    '③ ② 또는 취소율 0.3 넘음': (r > 0.4) | (c > 0.3),        # pandas 에서 '또는'을 쓰는 기호 한 글자
    '④ ③ 의 0.4 를 0.3 으로': (r > 0.3) | (c > 0.3),
    '⑤ ④ 또는 월 주문 0.5회 미만': (r > 0.3) | (c > 0.3) | (f < 0.5),
}
scores = {name: f1_score(yva, hit) for name, hit in rules.items()}
for name, hit in rules.items():
    print(name, ' 찍은 인원', hit.sum(), ' F1', round(scores[name], 4))
for t in [0.25, 0.35]:                     # 더 해보기 — 규칙 ④의 기준 하나만 바꿔 봄
    print(f'공백 비율 {t} · 취소율 0.3  F1 {f1_score(yva, (r > t) | (c > 0.3)):.4f}   '
          f'공백 비율 0.3 · 취소율 {t}  F1 {f1_score(yva, (r > 0.3) | (c > t)):.4f}')
record('사람 규칙 ④', yva, rules['④ ③ 의 0.4 를 0.3 으로'])     # 순위표 첫 줄

plt.barh(list(scores), list(scores.values()), color='#9ca3af')
plt.xlabel('Valid F1'); plt.gca().invert_yaxis(); plt.tight_layout(); plt.show()