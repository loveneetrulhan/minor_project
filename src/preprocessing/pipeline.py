import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import joblib
import logging
import os

from src.utils.common import setup_logging
from src.config import ConfigManager

logger = setup_logging(__name__)

class PreprocessingPipeline:
    """
    Defines the data preprocessing pipeline (feature extraction, normalization, encoding)
    using sklearn.Pipeline and ColumnTransformer.
    """
    def __init__(self, config: ConfigManager = None):
        self.config = config if config else ConfigManager()
        self.pipeline = None
        self.numerical_features = []
        self.categorical_features = []
        self.features_to_drop = self.config.get('preprocessing.features_to_drop', [])

    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        """
        Fits the preprocessing pipeline to the training data.
        Identifies numerical and categorical features.
        """
        logger.info("Fitting preprocessing pipeline...")

        # Drop specified features
        X_processed = X.drop(columns=self.features_to_drop, errors='ignore')

        # Identify numerical and categorical features dynamically
        self.numerical_features = X_processed.select_dtypes(include=['int64', 'float64']).columns.tolist()
        self.categorical_features = X_processed.select_dtypes(include=['object', 'category']).columns.tolist()

        if 'Timestamp' in self.categorical_features: # Remove timestamp if present as object
            self.categorical_features.remove('Timestamp')
        if 'Src IP' in self.categorical_features: # Remove Src IP as it's typically dropped
            self.categorical_features.remove('Src IP')
        if 'Dst IP' in self.categorical_features: # Remove Dst IP as it's typically dropped
            self.categorical_features.remove('Dst IP')


        # Define preprocessing steps for numerical features
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])

        # Define preprocessing steps for categorical features
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])

        # Create a column transformer to apply different transformations to different columns
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features)
            ],
            remainder='passthrough' # Keep other columns (if any)
        )

        self.pipeline = Pipeline(steps=[('preprocessor', preprocessor)])
        self.pipeline.fit(X_processed)
        logger.info("Preprocessing pipeline fitted successfully.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms the input data using the fitted preprocessing pipeline.
        """
        if self.pipeline is None:
            raise ValueError("Pipeline not fitted. Call fit() first.")
        
        logger.debug("Transforming data...")
        
        # Drop specified features
        X_processed = X.drop(columns=self.features_to_drop, errors='ignore')
        if 'Src IP' in X_processed.columns: # Remove Src IP as it's typically dropped
            X_processed = X_processed.drop(columns=['Src IP'])
        if 'Dst IP' in X_processed.columns: # Remove Dst IP as it's typically dropped
            X_processed = X_processed.drop(columns=['Dst IP'])


        transformed_data = self.pipeline.transform(X_processed)
        
        # ColumnTransformer returns a numpy array, convert back to DataFrame if needed
        # This requires knowing the column names after one-hot encoding, which is tricky
        # For simplicity, we'll return numpy array, which is typical for ML models.
        logger.debug("Data transformed successfully.")
        return transformed_data

    def fit_transform(self, X: pd.DataFrame, y: pd.Series = None) -> pd.DataFrame:
        """
        Fits the pipeline and then transforms the data.
        """
        return self.fit(X, y).transform(X)

    def save(self, filepath: str):
        """
        Saves the fitted preprocessing pipeline using joblib.
        """
        if self.pipeline is None:
            raise ValueError("Cannot save an unfitted pipeline.")
        joblib.dump(self.pipeline, filepath)
        logger.info(f"Preprocessing pipeline saved to {filepath}")

    def load(self, filepath: str):
        """
        Loads a preprocessing pipeline from a file.
        """
        if not os.path.exists(filepath):
            logger.error(f"Preprocessing pipeline file not found: {filepath}")
            raise FileNotFoundError(f"Preprocessing pipeline file not found: {filepath}")
        self.pipeline = joblib.load(filepath)
        # Re-extract feature names if possible (OneHotEncoder might lose them)
        # For inference, just loading the pipeline is enough, feature names are implicitly handled.
        logger.info(f"Preprocessing pipeline loaded from {filepath}")
        return self

# Example Usage (assuming you have a sample DataFrame `df`)
if __name__ == "__main__":
    # Create a dummy DataFrame resembling network traffic data
    data = {
        'Timestamp': [f'2023-01-01T{i:02}:00:00' for i in range(10)],
        'Flow Duration': [100, 200, 50, 150, 300, 70, 120, 250, 80, 180],
        'Src IP': [f'192.168.1.{i}' for i in range(10)],
        'Dst IP': [f'10.0.0.{i}' for i in range(10)], # Added Dst IP
        'Dst Port': [80, 443, 22, 8080, 53, 21, 23, 80, 110, 25],
        'Protocol': ['TCP', 'UDP', 'TCP', 'TCP', 'UDP', 'TCP', 'TCP', 'TCP', 'UDP', 'TCP'],
        'Service': ['http', 'https', 'ssh', 'http_alt', 'dns', 'ftp', 'telnet', 'http', 'pop3', 'smtp'],
        'Flag': ['SYN', 'ACK', 'FIN', 'SYN', 'ACK', 'FIN', 'SYN', 'ACK', 'FIN', 'SYN'],
        'Tot Fwd Pkts': [10, 5, 12, 8, 15, 6, 11, 9, 14, 7],
        'Label': ['Normal', 'Normal', 'Attack', 'Normal', 'Attack', 'Normal', 'Attack', 'Normal', 'Normal', 'Attack']
    }
    df_sample = pd.DataFrame(data)

    logger.info("Original DataFrame head:")
    logger.info(df_sample.head())

    # Initialize and fit the pipeline
    preprocessor = PreprocessingPipeline()
    X = df_sample.drop(columns=['Label']) # Label is target
    y = df_sample['Label']

    preprocessor.fit(X, y)
    X_transformed = preprocessor.transform(X)

    logger.info("Transformed data shape:")
    logger.info(X_transformed.shape)
    logger.info("First 5 rows of transformed data:\n")
    logger.info(X_transformed[:5])

    # Save and load example
    pipeline_filepath = "test_pipeline.pkl"
    preprocessor.save(pipeline_filepath)

    loaded_preprocessor = PreprocessingPipeline()
    loaded_preprocessor.load(pipeline_filepath)
    
    logger.info("Pipeline loaded successfully for inference.")
    
    # Clean up
    os.remove(pipeline_filepath)
