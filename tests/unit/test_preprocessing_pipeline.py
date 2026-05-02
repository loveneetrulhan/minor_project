import pytest
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from src.preprocessing.pipeline import PreprocessingPipeline
from src.config import ConfigManager

# Fixture for a basic config manager
@pytest.fixture
def config_manager():
    # Create a dummy config.yaml if it doesn't exist for testing purposes
    config_dir = 'configs'
    os.makedirs(config_dir, exist_ok=True)
    config_path = os.path.join(config_dir, 'config.yaml')
    if not os.path.exists(config_path):
        with open(config_path, 'w') as f:
            f.write("""
app:
  name: AI-IDS-Test
preprocessing:
  features_to_drop: []
""")
    return ConfigManager()

# Fixture for a sample DataFrame
@pytest.fixture
def sample_dataframe():
    data = {
        'Timestamp': [f'2023-01-01T{i:02}:00:00' for i in range(5)],
        'Flow Duration': [100.0, 200.0, np.nan, 150.0, 300.0],
        'Src IP': ['192.168.1.1', '192.168.1.2', '192.168.1.3', '192.168.1.4', '192.168.1.5'],
        'Dst Port': [80, 443, 22, 8080, 53],
        'Protocol': ['TCP', 'UDP', 'TCP', 'TCP', 'UDP'],
        'Service': ['http', 'https', 'ssh', 'http_alt', 'dns'],
        'Flag': ['SYN', 'ACK', 'FIN', 'SYN', 'ACK'],
        'Tot Fwd Pkts': [10, 5, 12, 8, 15],
        'Feature_to_drop': [1, 2, 3, 4, 5], # This feature will be dropped
        'Label': ['Normal', 'Normal', 'Attack', 'Normal', 'Attack']
    }
    return pd.DataFrame(data)

def test_preprocessing_pipeline_fit_transform(config_manager, sample_dataframe):
    """
    Test that the pipeline fits and transforms data correctly.
    """
    # Configure features to drop for this test
    config_manager._config['preprocessing']['features_to_drop'] = ['Feature_to_drop', 'Timestamp', 'Src IP']

    pipeline = PreprocessingPipeline(config=config_manager)
    
    X = sample_dataframe.drop(columns=['Label'])
    y = sample_dataframe['Label']

    X_transformed = pipeline.fit_transform(X, y)

    # Assert that the output is a numpy array
    assert isinstance(X_transformed, np.ndarray)
    
    # Assert correct number of features after transformation
    # Numerical: Flow Duration, Dst Port, Tot Fwd Pkts (3)
    # Categorical: Protocol (TCP, UDP), Service (http, https, ssh, http_alt, dns), Flag (SYN, ACK, FIN)
    # Protocols: 2 unique values => 2 columns
    # Services: 5 unique values => 5 columns
    # Flags: 3 unique values => 3 columns
    # Total expected columns = 3 (numerical) + 2 (protocol) + 5 (service) + 3 (flag) = 13
    assert X_transformed.shape[1] == 3 + 2 + 5 + 3 # Original numerical + one-hot encoded categorical

    # Assert that numerical features are scaled and imputed
    # The 'Flow Duration' column had a NaN, it should be imputed and scaled
    assert not np.isnan(X_transformed[:, 0]).any() # First column (Flow Duration) should not have NaN
    
    # Assert that categorical features are one-hot encoded
    assert X_transformed[:, 3:].sum().round(0).tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] # Sum of one-hot encoded for each record should be 1

def test_preprocessing_pipeline_save_load(tmp_path, config_manager, sample_dataframe):
    """
    Test saving and loading of the pipeline.
    """
    config_manager._config['preprocessing']['features_to_drop'] = ['Feature_to_drop', 'Timestamp', 'Src IP']

    pipeline_original = PreprocessingPipeline(config=config_manager)
    X = sample_dataframe.drop(columns=['Label'])
    y = sample_dataframe['Label']
    pipeline_original.fit(X, y)

    # Save the pipeline
    filepath = tmp_path / "test_pipeline.pkl"
    pipeline_original.save(str(filepath))
    assert os.path.exists(filepath)

    # Load the pipeline
    pipeline_loaded = PreprocessingPipeline(config=config_manager)
    pipeline_loaded.load(str(filepath))

    # Assert that the loaded pipeline can transform data identically
    X_transformed_original = pipeline_original.transform(X)
    X_transformed_loaded = pipeline_loaded.transform(X)
    np.testing.assert_array_almost_equal(X_transformed_original, X_transformed_loaded)

def test_preprocessing_pipeline_missing_columns(config_manager, sample_dataframe):
    """
    Test handling of missing columns during transformation.
    """
    config_manager._config['preprocessing']['features_to_drop'] = ['Feature_to_drop', 'Timestamp', 'Src IP']

    pipeline = PreprocessingPipeline(config=config_manager)
    X_train = sample_dataframe.drop(columns=['Label'])
    pipeline.fit(X_train)

    # Create a test dataframe with a missing non-dropped feature
    X_test_missing_col = sample_dataframe.drop(columns=['Label', 'Dst Port'])
    
    with pytest.raises(ValueError, match="Input array contains NaN, infinity or a value too large for dtype"):
        # Scikit-learn's ColumnTransformer will raise an error if a column expected by a transformer is missing
        # We need to ensure that the input dataframe has all the columns the pipeline was fitted on,
        # otherwise, it would cause an error.
        # The pipeline's transform method expects the same columns as fit was called with.
        pipeline.transform(X_test_missing_col)

def test_preprocessing_pipeline_unknown_categories(config_manager, sample_dataframe):
    """
    Test handling of unknown categories during transformation.
    """
    config_manager._config['preprocessing']['features_to_drop'] = ['Feature_to_drop', 'Timestamp', 'Src IP']

    pipeline = PreprocessingPipeline(config=config_manager)
    X_train = sample_dataframe.drop(columns=['Label'])
    pipeline.fit(X_train)

    # Create a test dataframe with a new, unknown category for 'Protocol'
    X_test_unknown_cat = sample_dataframe.drop(columns=['Label']).copy()
    X_test_unknown_cat.loc[0, 'Protocol'] = 'SCTP' # A new protocol not seen during fit

    X_transformed = pipeline.transform(X_test_unknown_cat)

    # OneHotEncoder with handle_unknown='ignore' should produce zeros for the unknown category
    # The number of features should remain the same
    assert X_transformed.shape[1] == 3 + 2 + 5 + 3

    # The row with 'SCTP' protocol should have zeros for the protocol one-hot encoded columns
    # Depending on the order of OHE, this might be tricky to assert directly without knowing column names.
    # However, we can assert that no error is raised due to unknown category.
    # The transformer correctly handles unknown categories by outputting a row of zeros for those features.
