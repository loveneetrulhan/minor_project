import pytest
import pandas as pd
import numpy as np
import os
import time
import json
from datetime import datetime, timedelta

# Import modules from the src directory
from src.data_ingestion.packet_generator import MockPacketGenerator
from src.preprocessing.pipeline import PreprocessingPipeline
from src.inference.predict_engine import InferenceEngine
from src.alert_manager.manager import AlertManager
from src.config import ConfigManager
from src.utils.common import setup_logging

logger = setup_logging(__name__)

@pytest.fixture(scope="module")
def setup_full_pipeline(tmp_path_factory):
    """
    Sets up a complete (mock) pipeline for integration testing,
    including config, dummy model, and preprocessor.
    """
    # Use tmp_path_factory for module-scoped temporary directory
    temp_dir = tmp_path_factory.mktemp("integration_test_env")
    
    # Setup dummy config.yaml
    config_dir = temp_dir / 'configs'
    os.makedirs(config_dir, exist_ok=True)
    config_path = config_dir / 'config.yaml'
    with open(config_path, 'w') as f:
        f.write(f"""
app:
  name: AI-IDS-Integration-Test
preprocessing:
  features_to_drop: ['Timestamp', 'Src IP', 'Dst IP']
inference_engine:
  model_path: {temp_dir}/models/model.pkl
  pipeline_path: {temp_dir}/models/preprocessing_pipeline.pkl
alert_manager:
  max_alerts_in_memory: 100
  deduplication_window_sec: 1
  medium_alert_threshold_count: 3
  medium_alert_time_window_sec: 10
  high_alert_threshold_count: 5
  high_alert_time_window_sec: 10
  webhook_url: null
""")
    # Force ConfigManager to reload with test config
    ConfigManager._instances = {} # Clear singleton instance
    config = ConfigManager(config_dir=str(config_dir), default_config='config.yaml')
    
    # Ensure models directory exists
    model_dir = temp_dir / 'models'
    os.makedirs(model_dir, exist_ok=True)
    
    # Generate dummy model and pipeline for testing
    logger.info("Generating dummy model and pipeline for integration test...")
    mock_gen = MockPacketGenerator()
    sample_records = []
    # Generate a mix of normal and attack packets
    for _ in range(50):
        packet = mock_gen._generate_single_packet(packet_type='normal')
        packet['attack_label'] = 'Normal'
        sample_records.append(packet)
    for _ in range(20): # Simulate some attacks
        packet = mock_gen._generate_single_packet(packet_type='attack')
        packet['attack_label'] = 'Attack'
        sample_records.append(packet)

    sample_df = pd.DataFrame(sample_records)
    
    X_dummy = sample_df.drop(columns=['Label', 'attack_label', 'timestamp', 'src_ip', 'dst_ip'], errors='ignore')
    y_dummy = sample_df['attack_label'] # Use attack_label as target for training

    # Dummy Preprocessing Pipeline
    dummy_preprocessor = PreprocessingPipeline(config=config)
    dummy_preprocessor.fit(X_dummy, y_dummy)
    dummy_preprocessor.save(config.get('inference_engine.pipeline_path'))

    # Dummy Model (e.g., a simple RandomForest)
    from sklearn.ensemble import RandomForestClassifier
    dummy_model = RandomForestClassifier(random_state=42)
    X_processed_dummy = dummy_preprocessor.transform(X_dummy)
    
    # Encode y_dummy to numerical for model training
    y_encoded_dummy, y_labels_dummy = pd.factorize(y_dummy)
    
    dummy_model.fit(X_processed_dummy, y_encoded_dummy)
    joblib.dump(dummy_model, config.get('inference_engine.model_path'))

    # Save dummy label mapping
    dummy_label_mapping = {i: label for i, label in enumerate(y_labels_dummy)}
    label_map_path = os.path.join(os.path.dirname(config.get('inference_engine.model_path')), 'label_mapping.json')
    with open(label_map_path, 'w') as f:
        json.dump(dummy_label_mapping, f, indent=4)
    
    logger.info("Dummy model and pipeline generated for integration test.")

    # Reset InferenceEngine singleton to load new config/models
    InferenceEngine._instances = {}
    AlertManager._instances = {}
    inference_engine = InferenceEngine(config)
    alert_manager = inference_engine.alert_manager # Get the alert manager instance from the engine

    yield {
        "inference_engine": inference_engine,
        "alert_manager": alert_manager,
        "config": config,
        "mock_packet_generator": MockPacketGenerator()
    }

    # Clean up singleton instances after tests
    InferenceEngine._instances = {}
    AlertManager._instances = {}


def test_full_pipeline_flow(setup_full_pipeline):
    """
    Tests the full data flow from mock ingestion to prediction and alert generation.
    """
    inference_engine = setup_full_pipeline["inference_engine"]
    alert_manager = setup_full_pipeline["alert_manager"]
    mock_packet_generator = setup_full_pipeline["mock_packet_generator"]

    num_records_to_test = 100
    attack_count = 0
    alert_count = 0
    processed_count = 0
    
    # Simulate a stream of records
    for i, raw_record in enumerate(mock_packet_generator.generate_packet_stream(num_records=num_records_to_test)):
        # Make a copy as prediction process might modify
        current_raw_record = raw_record.copy()
        
        # Manually ensure some are marked as attack for the generator to simulate for the ML model
        # Note: The MockPacketGenerator has internal logic for 10% attack simulation.
        # This is primarily to test the *flow* and *integration*.
        
        prediction_output = inference_engine.predict(current_raw_record)
        
        assert "prediction" in prediction_output
        assert "confidence" in prediction_output
        assert "latency_ms" in prediction_output
        
        if prediction_output['prediction'] == 'Attack':
            attack_count += 1
            # AlertManager is automatically called within inference_engine.predict now
            # So we just need to check the alert_manager's state
            # No need to call alert_manager.process_prediction separately here

        processed_count += 1
        # Add a small delay to allow for time-based alert logic to function if needed
        time.sleep(0.01) 
    
    final_alerts = alert_manager.get_alerts()
    alert_count = len(final_alerts)

    logger.info(f"Integration Test Results:")
    logger.info(f"Total records processed: {processed_count}")
    logger.info(f"Total 'Attack' predictions: {attack_count}")
    logger.info(f"Total alerts generated: {alert_count}")

    # Assertions
    assert processed_count == num_records_to_test
    # We expect some attacks and thus some alerts, but the exact number depends on random generation and model.
    # A simple check: at least some attacks detected, and alerts generated for them.
    # The MockPacketGenerator has a 10% chance of generating 'attack' type packets.
    # So we expect attack_count to be roughly 10% of total records, and alert_count <= attack_count.
    assert attack_count > (num_records_to_test * 0.05) # At least 5% attacks to pass
    assert alert_count <= attack_count # Alerts should not exceed attack predictions
    assert alert_count > 0 # At least one alert should be generated
