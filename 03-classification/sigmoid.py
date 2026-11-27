import prep                                         # 그림 한글 글꼴 설정을 같이 가져옴
import numpy as np
import matplotlib.pyplot as plt

def sigmoid(z):
    return 1 / (1 + np.exp(-z))                     # 1 ÷ (1 + e의 -z 제곱)

def bce(y, p):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)) # 정답이 0 일 때 남는 항

for diff in [-5, -2, 0, 3, 5]:                       # 득점 차(롯데 - 삼성) → 점수 z = 0.8 × 득점 차
    z = 0.8 * diff
    print(f'득점 차 {diff:+d}  →  직선 {0.5 + 0.1 * diff:.2f}   Sigmoid {sigmoid(z):.3f}')

print()
for p in [0.9, 0.5, 0.1]:                           # 롯데가 실제로 이긴 경기(y=1)에서
    print(f'승리 확률 {p} 라고 말함  →  벌점 {bce(1, p):.4f}')

print(f'진 경기(y=0)에 승리 확률 0.9  →  벌점 {bce(0, 0.9):.4f}')   # 더 해보기
g = np.linspace(-8, 8, 100)
plt.plot(g, 0.5 + 0.1 * g, '--', label='직선')
plt.plot(g, sigmoid(0.8 * g), label='Sigmoid')
plt.axhspan(0, 1, color='#dbeafe', alpha=0.5)
plt.xlabel('득점 차 (롯데 - 삼성)'); plt.ylabel('롯데 승리 확률'); plt.legend(); plt.show()