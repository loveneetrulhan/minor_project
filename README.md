# AI-Powered Cloud Intrusion Detection System (IDS)

## Project Overview

This project aims to build an AI-Powered Cloud Intrusion Detection System (IDS) capable of ingesting network/cloud traffic data, preprocessing it, running it through a trained ML model to classify normal vs. attack traffic, triggering alerts on anomalies, and displaying results on a real-time web dashboard.

**Key Features:**
- Real-time data ingestion (packets, API logs, user activity)
- Automated data preprocessing and feature engineering
- Machine learning-based attack detection (NORMAL vs. ATTACK)
- Rule-based alert management with severity classification
- Real-time web dashboard for monitoring traffic, predictions, and alerts
- Scalable and maintainable architecture

**Technology Stack:**
- Python 3.11
- Machine Learning: scikit-learn, XGBoost, pandas, numpy
- Web Framework: Streamlit (for dashboard), Flask (for API)
- Containerization: Docker, docker-compose

## Folder Structure

```
ids_system/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_ingestion/
│   │   ├── __init__.py
│   │   ├── packet_generator.py
│   │   └── log_reader.py
│   │   └── traffic_ingestor.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── pipeline.py
│   ├── training/
│   │   ├── __init__.py
│   │   └── train_model.py
│   ├── inference/
│   │   ├── __init__.py
│   │   └── predict_engine.py
│   ├── alert_manager/
│   │   ├── __init__.py
│   │   └── manager.py
│   ├── dashboard/
│   │   ├── __init__.py
│   │   └── app.py
│   └── utils/
│       ├── __init__.py
│       └── common.py
├── configs/
│   ├── config.yaml
│   └── model_config.yaml
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── performance/
├── scripts/
│   └── download_dataset.py
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── README.md
├── requirements.txt
```

## Module Specifications

| Module / File              | Responsibilities                                                                                                        | Key Functions/Classes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Imports                                                                       |
| :------------------------- | :---------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------- |
| `src/config.py`            | Manages application-wide configurations (e.g., database connections, API keys, model paths) loaded from `configs/*.yaml`. | `ConfigManager` class: loads YAML, provides access to settings, handles environment-specific overrides.                                                                                                                                                                                                                                                                                                                                                                                                                        | `yaml`, `os`, `logging`                                                       |
| `src/data_ingestion/packet_generator.py` | Generates mock network packet data for testing and simulation purposes.                                                 | `MockPacketGenerator` class: `generate_packet(type='random')`, `start_streaming(interval)`                                                                                                                                                                                                                                                                                                                                                                                                                                 | `random`, `time`, `datetime`, `faker` (for realistic IPs)                     |
| `src/data_ingestion/log_reader.py`       | Reads and parses various log formats (e.g., CSV, JSON, Syslog) from files or streams.                             | `LogReader` class: `read_csv(filepath)`, `read_json(filepath)`, `stream_logs(filepath)`                                                                                                                                                                                                                                                                                                                                                                                                                                  | `pandas`, `json`, `csv`, `logging`                                            |
| `src/data_ingestion/traffic_ingestor.py` | Orchestrates data ingestion from various sources and routes it to the preprocessing pipeline.                     | `TrafficIngestor` class: `ingest_from_generator(generator_instance)`, `ingest_from_file(reader_instance)`, `start_realtime_ingestion()`                                                                                                                                                                                                                                                                                                                                                                                    | `packet_generator`, `log_reader`, `src.preprocessing.pipeline`                |
| `src/preprocessing/pipeline.py`  | Defines the data preprocessing pipeline (feature extraction, normalization, encoding) using `sklearn.Pipeline`.       | `PreprocessingPipeline` class: `__init__(features, target)`, `fit(X, y)`, `transform(X)`, `fit_transform(X, y)`, `save(filepath)`, `load(filepath)`. Uses `sklearn.ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `SimpleImputer`.                                                                                                                                                                                                                                                                    | `sklearn.pipeline`, `sklearn.compose`, `sklearn.preprocessing`, `sklearn.impute`, `joblib`, `pandas`, `numpy` |
| `src/training/train_model.py`      | Manages the ML model training process: data loading, preprocessing, model selection, hyperparameter tuning, evaluation, and saving. | `train_model(dataset_path, model_name, output_dir, config_path)`, `evaluate_model(model, X_test, y_test)`, `save_model(model, filepath)`, `load_model(filepath)`. Uses `RandomForestClassifier`, `XGBClassifier`, `MLPClassifier`, `StratifiedKFold`, `RandomizedSearchCV`.                                                                                                                                                                                                                                | `argparse`, `os`, `joblib`, `sklearn.model_selection`, `sklearn.metrics`, `sklearn.ensemble`, `xgboost`, `sklearn.neural_network`, `src.preprocessing.pipeline`, `src.utils.common`, `src.config` |
| `src/inference/predict_engine.py`  | Loads a trained ML model and preprocessing pipeline, providing real-time inference capabilities via a REST API.     | `InferenceEngine` class (singleton): `__init__(model_path, pipeline_path)`, `predict(record)`, `predict_batch(records)`. Flask app (`app`): `/api/predict` (POST), `/api/predict/batch` (POST). Includes Pydantic for input validation.                                                                                                                                                                                                                                                                         | `flask`, `pydantic`, `joblib`, `src.config`, `src.preprocessing.pipeline`, `src.utils.common`, `time`, `logging` |
| `src/alert_manager/manager.py` | Manages and processes security alerts based on model predictions and predefined rules.                              | `AlertManager` class: `__init__(config)`, `process_prediction(prediction_result)`, `get_alerts(status='open')`, `deduplicate_alert(alert)`, `_calculate_severity(confidence, source_ip)`. `Alert` dataclass/Pydantic model. In-memory `collections.deque` and optional SQLite.                                                                                                                                                                                                                                 | `collections`, `datetime`, `threading`, `sqlite3` (optional), `pydantic`, `src.config`, `logging` |
| `src/dashboard/app.py`           | Streamlit web application for real-time monitoring of traffic, predictions, and alerts.                           | Streamlit functions (`st.title`, `st.sidebar`, `st.dataframe`, `st.line_chart`, etc.). Functions to fetch data from `/api/predict` and `/api/alerts` endpoints. Auto-refresh logic.                                                                                                                                                                                                                                                                                                                      | `streamlit`, `pandas`, `requests`, `time`, `json`, `src.config`             |
| `src/utils/common.py`            | Contains common utility functions and helper classes used across the project (e.g., logging setup, data structures). | `setup_logging()`, `Singleton` decorator/metaclass. Custom exceptions.                                                                                                                                                                                                                                                                                                                                                                                                                                         | `logging`, `functools`                                                        |
| `configs/config.yaml`      | Main application configuration, including paths, database settings, alert thresholds, etc.                                      | N/A (parsed by `ConfigManager`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | N/A                                                                           |
| `configs/model_config.yaml`| Configuration specific to ML models, hyperparameter ranges, feature lists, etc.                                                 | N/A (parsed by `ConfigManager`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | N/A                                                                           |
| `scripts/download_dataset.py`    | Script to download and prepare public IDS datasets.                                                                     | `main()` function with argparse for dataset selection (`--dataset`).                                                                                                                                                                                                                                                                                                                                                                                                                                           | `requests`, `os`, `zipfile`, `pandas`, `argparse`, `logging`                  |
| `README.md`                | Project documentation, architecture, setup instructions.                                                                | N/A                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | N/A                                                                           |
| `requirements.txt`         | Lists all Python dependencies for the project.                                                                          | N/A                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | N/A                                                                           |
| `Dockerfile`               | Defines the Docker image for the inference server and potentially the dashboard.                                          | N/A                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | N/A                                                                           |
| `docker-compose.yml`       | Orchestrates multi-container Docker applications (e.g., inference server, dashboard, Nginx).                            | N/A                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | N/A                                                                           |
| `.gitignore`               | Specifies intentionally untracked files to ignore.                                                                      | N/A                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | N/A                                                                           |

## Security Hardening (Top 5 Critical Steps)

Before exposing this IDS dashboard and API to the open internet, you must implement these 5 critical hardening steps:

1. **Authentication & Authorization**: Never expose the Streamlit dashboard or the Flask inference API publicly without authentication. Implement OAuth2, OIDC, or a strong reverse proxy authentication (e.g., Cloudflare Access, Authelia, or Nginx basic auth combined with VPN access).
2. **TLS/SSL Encryption**: Wrap the entire application in HTTPS using a reverse proxy (like Nginx with Let's Encrypt certificates) or an API Gateway. Traffic between the client and dashboard, and dashboard and API, must be encrypted.
3. **Network Segmentation & Firewalling**: The inference API and model storage should not be directly accessible from the internet. Only the Nginx reverse proxy should be exposed on port 443. Use VPC security groups or firewalls to restrict access to internal services.
4. **Input Validation & Rate Limiting**: Ensure strict Pydantic validation on the `/api/predict` endpoint to prevent injection attacks or malformed data crashes. Implement rate limiting (e.g., using Nginx `limit_req` or Flask-Limiter) to prevent Denial of Service (DoS) attacks on the inference engine.
5. **Least Privilege & Container Security**: Run the Docker containers as non-root users (update the Dockerfile to create and use a dedicated user). Ensure the containers have read-only filesystems where possible, and drop unnecessary Linux capabilities.

## Model Retraining & Zero-Downtime Deployment (Blue-Green Swap)

To retrain the ML model on new data and deploy it without causing downtime to the real-time inference engine, use the **Blue-Green Model Swap** pattern:

1. **Offline Retraining**: Run `src/training/train_model.py` in a separate environment or pipeline (e.g., a scheduled Airflow job or a manual trigger) on the latest curated dataset.
2. **Model Validation**: The training script evaluates the new model. If the new model's metrics (F1-score, ROC-AUC) meet or exceed the current production model's performance, save the new `model.pkl` and `preprocessing_pipeline.pkl` with a versioned name (e.g., `model_v2.pkl`).
3. **Blue-Green Deployment**:
   - **Blue** is your current running inference container.
   - **Green** is a newly spun-up inference container that loads `model_v2.pkl`.
   - Start the Green container alongside the Blue container. Both are registered with the Nginx reverse proxy or load balancer.
4. **Traffic Cutover**: Once the Green container reports healthy (via a `/health` or `/status` endpoint), configure Nginx to route all new prediction requests to the Green container.
5. **Decommission Blue**: After draining active connections from the Blue container, shut it down.

*Alternative (In-Place Reload)*: If running a single container, you can implement an endpoint (e.g., `POST /api/model/reload`) that triggers the `InferenceEngine._load_models()` method to safely load the new `.pkl` files into memory while temporarily queueing or holding requests. This requires thread locks to ensure a safe swap in memory.
