# Assignment 2: Serve a Machine Learning Model Using FastAPI

## Project Overview
This project deploys the best-performing diabetes classification model from Assignment 1 as a REST API using FastAPI. The selected model is **Random Forest**, which achieved Accuracy 1.000, Precision 1.000 and Recall 1.000 on the untouched Assignment 1 test set.

## Model and Preprocessing
- Model: Random Forest (`artifacts/random_forest.joblib`)
- Preprocessing: Min-Max scaler (`artifacts/minmax_scaler.joblib`) fitted on the Assignment 1 training data
- Input: 15 patient features
- Output: model name, predicted class, prediction label and diabetes probability

## Project Structure
```text
.
├── app/
│   ├── main.py
│   ├── model_service.py
│   └── schemas.py
├── artifacts/
│   ├── minmax_scaler.joblib
│   └── random_forest.joblib
├── reports/
│   ├── curl_evidence.txt
│   └── curl_terminal_screenshot.png
├── tests/test_api.py
├── train_model.py
├── README.md
└── requirements.txt
```

## Installation
```bash
pip install -r requirements.txt
```

## Run the API
```bash
uvicorn app.main:app --reload
```

## API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | API health status |
| GET | `/model` | Deployed model information |
| POST | `/predict` | Diabetes prediction for patient data |

## Example curl Commands
```bash
curl http://127.0.0.1:8000/
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"age":45,"sex":1,"bmi":28.4,"systolic_bp":130,"diastolic_bp":85,"fasting_glucose":140,"hba1c":6.9,"fasting_insulin":18.5,"total_cholesterol":190,"hdl":45,"ldl":110,"triglycerides":170,"smoker":0,"physically_active":1,"family_history_diabetes":1}'
```

## Validation and Error Handling
Pydantic schemas validate required fields, data types and realistic ranges. Invalid values and missing fields return HTTP 422 with a detailed JSON error response.

## Testing Evidence
Curl testing evidence is available in `reports/curl_evidence.txt` and `reports/curl_terminal_screenshot.png`. Automated tests are in `tests/test_api.py` and can be run with:

```bash
pytest tests -q
```

![Curl testing evidence](reports/curl_terminal_screenshot.png)
