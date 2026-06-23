# End-to-End MLOps Project

This project demonstrates a complete MLOps workflow using:

- Data Ingestion
- Data Preprocessing
- Model Training
- Model Evaluation
- MLflow Tracking
- Flask API
- Docker
- GitHub Actions CI/CD
- Pytest Testing

---

## Project Structure

```text
mlops-project/
│
├── .github/
│   └── workflows/
│       └── train.yml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│   └── experimentation.ipynb
│
├── src/
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── tests/
│   └── test_training.py
│
├── app.py
├── requirements.txt
├── Dockerfile
├── params.yaml
├── setup.py
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

## Run Pipeline

```bash
python src/data_ingestion.py

python src/preprocessing.py

python src/train.py

python src/evaluate.py
```

## Start API

```bash
python app.py
```

---

## API Test

```bash
curl -X POST http://127.0.0.1:5000/predict \
-H "Content-Type: application/json" \
-d "{\"features\":[5.1,3.5,1.4,0.2]}"
```

---

## Run Tests

```bash
pytest
```

---

## Run MLflow

```bash
mlflow ui
```

Open:

http://127.0.0.1:5000

---

## Docker

Build:

```bash
docker build -t iris-mlops .
```

Run:

```bash
docker run -p 5000:5000 iris-mlops
```