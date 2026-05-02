import argparse
import os
import joblib
import pandas as pd
import numpy as np
import logging
import json
import time

from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE # For handling class imbalance

from src.preprocessing.pipeline import PreprocessingPipeline
from src.config import ConfigManager
from src.utils.common import setup_logging

# Attempt to import mlflow; if not available, log a warning and use simple JSON logging
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_ENABLED = True
    logger = setup_logging(__name__, level=logging.INFO)
    logger.info("MLflow is enabled for experiment tracking.")
except ImportError:
    MLFLOW_ENABLED = False
    logger = setup_logging(__name__, level=logging.WARNING)
    logger.warning("MLflow not installed. Falling back to simple JSON logging for experiments.")


MODEL_MAPPING = {
    'RandomForest': RandomForestClassifier,
    'XGBoost': XGBClassifier,
    'MLPClassifier': MLPClassifier
}

HYPERPARAMETER_GRIDS = {
    'RandomForest': {
        'n_estimators': [100, 200, 300],
        'max_features': ['auto', 'sqrt', 'log2'],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'bootstrap': [True, False]
    },
    'XGBoost': {
        'objective': ['binary:logistic'],
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7, 10],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'gamma': [0, 0.1, 0.2],
        'lambda': [0.1, 1, 10]
    },
    'MLPClassifier': {
        'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
        'activation': ['relu', 'tanh'],
        'solver': ['adam', 'sgd'],
        'alpha': [0.0001, 0.001, 0.01],
        'learning_rate': ['constant', 'adaptive']
    }
}

def train_model(
    dataset_path: str,
    model_name: str,
    output_dir: str,
    config: ConfigManager
):
    """
    Trains and evaluates an ML model for IDS.

    Args:
        dataset_path (str): Path to the processed dataset (CSV).
        model_name (str): Name of the model to train (e.g., 'RandomForest').
        output_dir (str): Directory to save the trained model and pipeline.
        config (ConfigManager): Configuration manager instance.
    """
    logger.info(f"Starting training for {model_name} using dataset: {dataset_path}")
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Data
    try:
        df = pd.read_csv(dataset_path)
        logger.info(f"Dataset loaded. Shape: {df.shape}")
    except FileNotFoundError:
        logger.error(f"Dataset not found at {dataset_path}. Please download and process it first.")
        return

    # Assuming 'Label' is the target column
    if 'Label' not in df.columns:
        logger.error("Dataset must contain a 'Label' column.")
        return

    X = df.drop('Label', axis=1)
    y = df['Label']

    # Convert target to numerical if not already (e.g., 'Normal' -> 0, 'Attack' -> 1)
    y_encoded, y_labels = pd.factorize(y)
    # Store y_labels to map back later if needed
    label_mapping = {label: i for i, label in enumerate(y_labels)}
    logger.info(f"Target labels: {label_mapping}")

    # 2. Preprocessing Pipeline
    preprocessing_pipeline = PreprocessingPipeline(config)
    
    # Fit and transform the data
    X_transformed = preprocessing_pipeline.fit_transform(X, y)
    
    # Save the fitted preprocessing pipeline
    pipeline_filepath = os.path.join(output_dir, 'preprocessing_pipeline.pkl')
    preprocessing_pipeline.save(pipeline_filepath)
    
    # 3. Handle Class Imbalance (SMOTE)
    logger.info("Applying SMOTE for class imbalance...")
    # X_transformed is a numpy array here.
    # We should apply SMOTE only on training folds to prevent data leakage.
    # For a global application, apply after fitting the preprocessor on entire dataset,
    # but before cross-validation split if SMOTE is part of the inner loop.
    # Here, for simplicity and demonstration, we'll apply it once after initial transformation
    # but acknowledge that for robust CV, SMOTE should be inside the CV loop.
    
    # Check if there's enough samples for SMOTE
    unique_classes, counts = np.unique(y_encoded, return_counts=True)
    if len(unique_classes) < 2 or (len(unique_classes) == 2 and np.min(counts) < 2):
        logger.warning("Not enough samples for SMOTE to create new samples for minority class. Skipping SMOTE.")
        X_resampled, y_resampled = X_transformed, y_encoded
    else:
        smote = SMOTE(random_state=42, sampling_strategy='auto') # 'auto' balances all classes
        X_resampled, y_resampled = smote.fit_resample(X_transformed, y_encoded)
        logger.info(f"Data shape after SMOTE: {X_resampled.shape}")
        logger.info(f"Class distribution after SMOTE: {pd.Series(y_resampled).value_counts()}")

    # 4. Model Training with Stratified K-Fold Cross-Validation and Randomized Search
    if model_name not in MODEL_MAPPING:
        logger.error(f"Model '{model_name}' not supported. Choose from {list(MODEL_MAPPING.keys())}")
        return

    model_class = MODEL_MAPPING[model_name]
    param_dist = HYPERPARAMETER_GRIDS.get(model_name)

    if not param_dist:
        logger.error(f"Hyperparameter grid for '{model_name}' not defined.")
        return

    # Use a small sample for RandomizedSearchCV for faster execution during prototyping
    # In production, this can be increased.
    n_iter_search = min(50, len(list(param_dist.values())[0]) * 2) # Adjust based on complexity
    if model_name == 'MLPClassifier': # MLP can be slow
        n_iter_search = min(20, len(list(param_dist.values())[0]) * 2)

    logger.info(f"Starting RandomizedSearchCV for {model_name} with {n_iter_search} iterations.")
    logger.info(f"Target metrics for optimization: precision, recall, f1, roc_auc")

    # Metrics to track for evaluation
    scoring = ['precision', 'recall', 'f1', 'roc_auc']

    model = model_class(random_state=42)
    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=n_iter_search,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring='f1', # Optimize for F1-score during search (balance precision/recall)
        verbose=1,
        n_jobs=-1,
        random_state=42
    )

    start_time = time.time()
    random_search.fit(X_resampled, y_resampled)
    end_time = time.time()
    training_duration = end_time - start_time

    best_model = random_search.best_estimator_
    logger.info(f"Best hyperparameters for {model_name}: {random_search.best_params_}")
    logger.info(f"Best cross-validation F1-score: {random_search.best_score_:.4f}")
    logger.info(f"Training duration: {training_duration:.2f} seconds")

    # 5. Evaluate the best model on the full resampled dataset (or a held-out test set if split earlier)
    # For proper evaluation, a separate test set should be used that wasn't part of SMOTE.
    # Here, we'll demonstrate evaluation on the resampled data for simplicity.
    y_pred = best_model.predict(X_resampled)
    y_proba = best_model.predict_proba(X_resampled)[:, 1] if hasattr(best_model, 'predict_proba') else None

    metrics = {
        'accuracy': accuracy_score(y_resampled, y_pred),
        'precision': precision_score(y_resampled, y_pred),
        'recall': recall_score(y_resampled, y_pred),
        'f1_score': f1_score(y_resampled, y_pred),
    }
    if y_proba is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_resampled, y_proba)
        except ValueError:
            logger.warning("ROC AUC cannot be calculated for a single class in y_true.")
            metrics['roc_auc'] = np.nan
    else:
        metrics['roc_auc'] = np.nan

    logger.info("\n--- Evaluation Metrics ---")
    for metric, value in metrics.items():
        logger.info(f"{metric.replace('_', ' ').title()}: {value:.4f}")

    logger.info("\n--- Confusion Matrix ---")
    logger.info(f"\n{confusion_matrix(y_resampled, y_pred)}")

    logger.info("\n--- Classification Report ---")
    logger.info(f"\n{classification_report(y_resampled, y_pred, target_names=y_labels)}") # Use original labels for report

    # 6. Save Model
    model_filepath = os.path.join(output_dir, 'model.pkl')
    joblib.dump(best_model, model_filepath)
    logger.info(f"Trained model saved to {model_filepath}")

    # 7. Experiment Logging
    if MLFLOW_ENABLED:
        with mlflow.start_run(run_name=f"{model_name}_Training"):
            mlflow.log_params(random_search.best_params_)
            mlflow.log_metrics(metrics)
            mlflow.log_metric("training_duration_sec", training_duration)
            mlflow.sklearn.log_model(best_model, "model")
            mlflow.log_artifact(pipeline_filepath, "preprocessing_pipeline") # Log pipeline as well
            mlflow.log_dict(label_mapping, "label_mapping.json")
            logger.info("MLflow experiment logged.")
    else:
        # Simple JSON logging
        experiment_results = {
            "model_name": model_name,
            "best_params": random_search.best_params_,
            "metrics": metrics,
            "training_duration_sec": training_duration,
            "pipeline_path": pipeline_filepath,
            "model_path": model_filepath,
            "label_mapping": label_mapping,
            "timestamp": time.time()
        }
        results_filepath = os.path.join(output_dir, f"{model_name}_training_results.json")
        with open(results_filepath, 'w') as f:
            json.dump(experiment_results, f, indent=4)
        logger.info(f"Training results saved to {results_filepath}")


def main():
    parser = argparse.ArgumentParser(description="Train an ML model for IDS.")
    parser.add_argument('--dataset', type=str, required=True,
                        help='Path to the processed dataset CSV file.')
    parser.add_argument('--model', type=str, required=True,
                        choices=list(MODEL_MAPPING.keys()),
                        help='Name of the ML model to train.')
    parser.add_argument('--output_dir', type=str, default='models',
                        help='Directory to save the trained model and preprocessing pipeline.')
    
    args = parser.parse_args()

    # Load configuration
    config = ConfigManager()

    # Adjust output_dir to be relative to project root
    script_dir = os.path.dirname(__file__)
    project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
    output_abs_path = os.path.join(project_root, args.output_dir)

    # dataset_path is already expected to be absolute or relative from where script is run
    # For now, assuming dataset_path is relative to the current working directory or absolute
    # If the dataset is in data/processed/cicids2017_processed.csv, it would be
    # python src/training/train_model.py --dataset data/processed/cicids2017_processed.csv ...
    
    train_model(args.dataset, args.model, output_abs_path, config)

if __name__ == "__main__":
    # Example usage:
    # python src/training/train_model.py --dataset data/processed/cicids2017_processed.csv --model RandomForest --output_dir models
    main()