import numpy as np

# 일부러 발산시켜 볼 것이므로 오버플로 경고는 숨긴다
np.seterr(over="ignore", invalid="ignore")

# Feature 1: 앱 평점         (1 ~ 5)
# Feature 2: 최근 30일 노출 수 (10,000 ~ 90,000)
# 정답 y   : 일일 다운로드 수
rng = np.random.default_rng(42)
n = 200
rating = rng.uniform(1, 5, n)
views = rng.uniform(10000, 90000, n)
y = 3 * rating + 0.0002 * views + rng.normal(0, 0.5, n)

X = np.column_stack([rating, views])

print("Feature별 크기 비교")
print(f"  평점   : 평균 {rating.mean():8.2f}   표준편차 {rating.std():8.2f}")
print(f"  노출 수 : 평균 {views.mean():8.2f}   표준편차 {views.std():8.2f}")
print(f"  -> 스케일 차이 약 {views.std() / rating.std():.0f}배")
print()


def train(X_in, learning_rate, epochs):
    """경사하강법으로 다중 선형회귀 학습. 마지막 손실을 반환"""
    w = np.zeros(X_in.shape[1])
    b = 0.0
    for _ in range(epochs):
        pred = X_in @ w + b
        error = pred - y
        if not np.isfinite(np.mean(error ** 2)):
            return None            # 발산
        w = w - learning_rate * 2 * (X_in.T @ error) / len(y)
        b = b - learning_rate * 2 * np.mean(error)
    return float(np.mean((X_in @ w + b - y) ** 2))


print("원본 데이터 그대로 학습 (1000 epoch)")
for lr in [1e-4, 1e-6, 1e-8, 1e-9, 1e-10]:
    result = train(X, lr, 1000)
    text = "발산" if result is None else f"손실 {result:.4f}"
    print(f"   학습률 {lr:<7} -> {text}")
print()

# 표준화
mean = X.mean(axis=0)
std = X.std(axis=0)
X_scaled = (X - mean) / std

print("표준화한 뒤 학습 (1000 epoch)")
for lr in [0.1, 0.01, 0.001]:
    result = train(X_scaled, lr, 1000)
    text = "발산" if result is None else f"손실 {result:.6f}"
    print(f"   학습률 {lr:<7} -> {text}")