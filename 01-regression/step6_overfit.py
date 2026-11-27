import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error
from sklearn.dummy import DummyRegressor

# x: 하루 중 시각 (0 = 자정, 1 = 다음 자정)
# y: 평균 응답시간의 편차 (하루 주기로 오르내림 + 측정 노이즈)
rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 1, 30))
y = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, 30)

X = x.reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)
print(f"전체 {len(X)}개 -> Train {len(X_train)}개 / Test {len(X_test)}개")
print()

# Baseline: 그냥 평균으로 예측
dummy = DummyRegressor(strategy="mean")
dummy.fit(X_train, y_train)
base = mean_squared_error(y_test, dummy.predict(X_test))
print(f"[Baseline] 무조건 학습데이터의 평균으로 예측  ->  Test MSE = {base:.4f}")
print()

print(f"{'차수':>4} | {'Train MSE':>10} | {'Test MSE':>10} | {'Test/Train':>10} | Baseline 대비")
print("-" * 66)
for deg in [1, 3, 9, 15]:
    model = make_pipeline(PolynomialFeatures(deg), LinearRegression())
    model.fit(X_train, y_train)

    tr = mean_squared_error(y_train, model.predict(X_train))
    te = mean_squared_error(y_test, model.predict(X_test))

    ratio = te / tr
    gain = (1 - te / base) * 100   # 양수면 Baseline보다 좋다
    print(f"{deg:>4} | {tr:>10.4f} | {te:>10.4f} | {ratio:>9.1f}배 | {gain:>+8.1f}%")