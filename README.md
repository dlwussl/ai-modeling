# ai-modeling

머신러닝 기초를 단계별로 따라가며 실습한 저장소입니다.

| 디렉토리 | 내용 |
|---|---|
| `01-regression` | MSE 손실 · 경사하강법 · 학습률 · 과적합 · Feature 스케일링 |
| `02-data-preprocessing` | 합성 고객 데이터 생성부터 탐색 · 정제 · 분할 · 누수 점검 · Pipeline 통합까지 |
| `03-classification` | 이탈 예측: 로지스틱 · KNN · SVM · 트리 · 랜덤포레스트 · 부스팅 비교 |
| `04-unsupervised-timeseries` | RFM 집계 · KMeans · DBSCAN |

## 설치

Python 3.12 기준입니다.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`test_pytorch.ipynb` 를 실행하려면 추가로 설치합니다 (torch 는 용량이 큽니다).

```bash
.venv/bin/pip install -r requirements-notebook.txt
```

## 실행

스크립트가 데이터를 상대 경로로 읽으므로 **해당 디렉토리로 이동한 뒤** 실행합니다.

```bash
cd 02-data-preprocessing && ../.venv/bin/python 01_look.py
cd 03-classification     && ../.venv/bin/python boosting.py
```

`02-data-preprocessing/data/` 의 CSV 는 `make_data.py` 로 생성된 합성 데이터이며,
재현을 위해 저장소에 포함되어 있습니다.
