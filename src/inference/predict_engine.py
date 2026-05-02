import os
import time
import joblib
import logging
import pandas as pd
import json
import numpy as np
from typing import Dict, Any, List, Union
from flask import Flask, request, jsonify
from pydantic import BaseModel, ValidationError, Field
from sklearn.ensemble import RandomForestClassifier

from src.config import ConfigManager
from src.utils.common import setup_logging, Singleton
from src.preprocessing.pipeline import PreprocessingPipeline
from src.data_ingestion.packet_generator import MockPacketGenerator # Re-using for mock data
from src.alert_manager.manager import AlertManager # Import AlertManager

logger = setup_logging(__name__)

# Pydantic model for input validation
class TrafficRecord(BaseModel):
    timestamp: str = Field(..., description="ISO formatted timestamp of the traffic record")
    duration: float = Field(..., ge=0, description="Duration of the flow in seconds")
    protocol: str = Field(..., description="Protocol (e.g., TCP, UDP, ICMP)")
    service: str = Field(..., description="Service (e.g., http, dns, ssh)")
    src_bytes: int = Field(..., ge=0, description="Number of bytes in source to destination")
    dst_bytes: int = Field(..., ge=0, description="Number of bytes in destination to source")
    flag: str = Field(..., description="TCP flags (e.g., S for SYN, A for ACK)")
    land: int = Field(..., ge=0, le=1, description="1 if connection is from/to same host/port, 0 otherwise")
    wrong_fragment: int = Field(..., ge=0, description="Number of wrong fragments")
    urgent: int = Field(..., ge=0, description="Number of urgent packets")
    hot: int = Field(..., ge=0, description="Number of 'hot' indicators")
    num_failed_logins: int = Field(..., ge=0, description="Number of failed login attempts")
    logged_in: int = Field(..., ge=0, le=1, description="1 if successfully logged in, 0 otherwise")
    num_compromised: int = Field(..., ge=0, description="Number of compromised conditions")
    root_shell: int = Field(..., ge=0, le=1, description="1 if root shell is obtained, 0 otherwise")
    su_attempted: int = Field(..., ge=0, le=1, description="1 if 'su' command is attempted, 0 otherwise")
    num_root: int = Field(..., ge=0, description="Number of root accesses")
    num_file_creations: int = Field(..., ge=0, description="Number of file creation operations")
    num_access_files: int = Field(..., ge=0, description="Number of access control files")
    num_outbound_cmds: int = Field(..., ge=0, description="Number of outbound commands")
    is_host_login: int = Field(..., ge=0, le=1, description="1 if host login, 0 otherwise")
    is_guest_login: int = Field(..., ge=0, le=1, description="1 if guest login, 0 otherwise")
    count: int = Field(..., ge=0, description="Number of connections to the same host as the current connection in the past two seconds")
    srv_count: int = Field(..., ge=0, description="Number of connections to the same service as the current connection in the past two seconds")
    serror_rate: float = Field(..., ge=0, le=1, description="Rate of SYN errors")
    srv_serror_rate: float = Field(..., ge=0, le=1, description="Rate of SYN errors to the same service")
    rerror_rate: float = Field(..., ge=0, le=1, description="Rate of REJ errors")
    srv_rerror_rate: float = Field(..., ge=0, le=1, description="Rate of REJ errors to the same service")
    same_srv_rate: float = Field(..., ge=0, le=1, description="Rate of connections to the same service")
    diff_srv_rate: float = Field(..., ge=0, le=1, description="Rate of connections to different services")
    srv_diff_host_rate: float = Field(..., ge=0, le=1, description="Rate of connections to different hosts on the same service")
    dst_host_count: int = Field(..., ge=0, description="Count of connections to the destination host")
    dst_host_srv_count: int = Field(..., ge=0, description="Count of connections to the destination host service")
    dst_host_same_srv_rate: float = Field(..., ge=0, le=1, description="Rate of connections to the same service on the destination host")
    dst_host_diff_srv_rate: float = Field(..., ge=0, le=1, description="Rate of connections to different services on the destination host")
    dst_host_same_src_port_rate: float = Field(..., ge=0, le=1, description="Rate of connections from the same source port to the destination host")
    dst_host_srv_diff_host_rate: float = Field(..., ge=0, le=1, description="Rate of connections to different hosts on the same service of the destination host")
    dst_host_serror_rate: float = Field(..., ge=0, le=1, description="Rate of SYN errors on the destination host")
    dst_host_srv_serror_rate: float = Field(..., ge=0, le=1, description="Rate of SYN errors to the same service on the destination host")
    dst_host_rerror_rate: float = Field(..., ge=0, le=1, description="Rate of REJ errors on the destination host")
    dst_host_srv_rerror_rate: float = Field(..., ge=0, le=1, description="Rate of REJ errors to the same service on the destination host")
    src_ip: str = Field(..., description="Source IP address")
    dst_ip: str = Field(..., description="Destination IP address")
    src_port: int = Field(..., ge=0, description="Source port number")
    dst_port: int = Field(..., ge=0, description="Destination port number")
    # 'attack_label' is for mock generation, not for inference input

class InferenceEngine(metaclass=Singleton):
    """
    Loads a trained ML model and preprocessing pipeline, providing real-time inference capabilities.
    Uses Singleton pattern to ensure models are loaded only once.
    """
    def __init__(self, config: ConfigManager = None):
        self.config = config if config else ConfigManager()
        self.model = None
        self.preprocessing_pipeline_obj = None # This will hold the PreprocessingPipeline instance
        self.model_path = self.config.get('inference_engine.model_path')
        self.pipeline_path = self.config.get('inference_engine.pipeline_path')
        self._load_models()
        self.label_mapping = {0: 'Normal', 1: 'Attack'} # Default binary mapping

        # Try to load label mapping if available (from training)
        label_map_path = os.path.join(os.path.dirname(self.model_path), 'label_mapping.json')
        if os.path.exists(label_map_path):
            with open(label_map_path, 'r') as f:
                self.label_mapping = {int(k): v for k, v in json.load(f).items()}
            logger.info(f"Loaded label mapping: {self.label_mapping}")
        else:
            logger.warning(f"Label mapping not found at {label_map_path}. Using default: {self.label_mapping}")

        self.alert_manager = AlertManager(self.config) # Initialize AlertManager here


    def _load_models(self):
        """
        Loads the trained model and preprocessing pipeline from disk.
        If they don't exist, it generates dummy ones for testing.
        """
        if not os.path.exists(self.model_path) or not os.path.exists(self.pipeline_path):
            logger.warning("Model or pipeline not found. Generating dummy ones for testing.")
            self._generate_dummy_models()

        try:
            # Load Preprocessing Pipeline
            self.preprocessing_pipeline_obj = PreprocessingPipeline(self.config)
            self.preprocessing_pipeline_obj.load(self.pipeline_path)
            logger.info(f"Preprocessing pipeline loaded from {self.pipeline_path}")

            # Load ML Model
            self.model = joblib.load(self.model_path)
            logger.info(f"ML model loaded from {self.model_path}")
        except Exception as e:
            logger.error(f"Error loading model/pipeline: {e}. Ensure training has been run or dummy generation worked.")
            self.model = None
            self.preprocessing_pipeline_obj = None

    def _generate_dummy_models(self):
        """
        Generates a dummy model and pipeline for testing purposes.
        """
        # Ensure models directory exists
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        
        # Use MockPacketGenerator to get some sample data for a dummy pipeline/model
        mock_gen = MockPacketGenerator()
        sample_records = []
        for _ in range(50): # 50 normal packets
            packet = mock_gen._generate_single_packet(packet_type='normal')
            packet['attack_label'] = 'Normal'
            sample_records.append(packet)
        for _ in range(10): # 10 attack packets
            packet = mock_gen._generate_single_packet(packet_type='attack')
            packet['attack_label'] = 'Attack'
            sample_records.append(packet)

        sample_df = pd.DataFrame(sample_records)
        
        if 'attack_label' in sample_df.columns:
            sample_df['Label'] = sample_df['attack_label']
        else:
            sample_df['Label'] = ['Normal'] * len(sample_df)
        
        X_dummy = sample_df.drop(columns=['Label', 'attack_label', 'timestamp', 'src_ip', 'dst_ip'], errors='ignore')
        y_dummy = sample_df['Label']
        
        # Dummy Preprocessing Pipeline
        dummy_preprocessor = PreprocessingPipeline(self.config)
        dummy_preprocessor.fit(X_dummy, y_dummy)
        dummy_preprocessor.save(self.pipeline_path)

        # Dummy Model
        dummy_model = RandomForestClassifier(random_state=42)
        X_processed_dummy = dummy_preprocessor.transform(X_dummy)
        
        y_encoded_dummy, y_labels_dummy = pd.factorize(y_dummy)
        
        dummy_model.fit(X_processed_dummy, y_encoded_dummy)
        joblib.dump(dummy_model, self.model_path)

        # Save dummy label mapping
        dummy_label_mapping = {i: str(label) for i, label in enumerate(y_labels_dummy)}
        label_map_path = os.path.join(os.path.dirname(self.model_path), 'label_mapping.json')
        with open(label_map_path, 'w') as f:
            json.dump(dummy_label_mapping, f, indent=4)

        logger.info("Dummy model and pipeline generated.")

    def predict(self, record: Union[Dict[str, Any], pd.Series]) -> Dict[str, Any]:
        """
        Processes a single traffic record and returns prediction, confidence, and latency.
        """
        start_time = time.perf_counter()

        if self.model is None or self.preprocessing_pipeline_obj is None:
            logger.error("Model or preprocessing pipeline not loaded.")
            return {
                "prediction": "Error",
                "confidence": 0.0,
                "attack_type": "N/A",
                "latency_ms": (time.perf_counter() - start_time) * 1000,
                "error": "Model or pipeline not loaded"
            }
        
        # Ensure input is a pandas DataFrame for preprocessing
        if isinstance(record, dict):
            input_df = pd.DataFrame([record])
        elif isinstance(record, pd.Series):
            input_df = pd.DataFrame([record.to_dict()])
        else:
            raise ValueError("Input record must be a dictionary or pandas Series.")

        try:
            # Preprocess the record
            # Column order and presence must match training data after preprocessing
            processed_record = self.preprocessing_pipeline_obj.transform(input_df)
            
            # Predict
            prediction_idx = self.model.predict(processed_record)[0]
            prediction_proba = self.model.predict_proba(processed_record)[0]
            
            confidence = float(np.max(prediction_proba))
            
            # Map numerical prediction back to label
            prediction_label = self.label_mapping.get(prediction_idx, 'Unknown')
            attack_type = prediction_label # For binary, attack_type is the prediction label itself
                                          # For multi-class, this would be more nuanced.

            latency_ms = (time.perf_counter() - start_time) * 1000

            prediction_result = {
                "prediction": prediction_label,
                "confidence": confidence,
                "attack_type": attack_type,
                "latency_ms": latency_ms,
                # Add original relevant fields for alert manager
                "src_ip": record.get('src_ip'),
                "timestamp": record.get('timestamp')
            }

            # Process with AlertManager
            self.alert_manager.process_prediction(prediction_result)

            return prediction_result
        except Exception as e:
            logger.error(f"Error during prediction: {e}", exc_info=True)
            return {
                "prediction": "Error",
                "confidence": 0.0,
                "attack_type": "N/A",
                "latency_ms": (time.perf_counter() - start_time) * 1000,
                "error": str(e)
            }


# Flask app setup
app = Flask(__name__)
config = ConfigManager()
inference_engine = InferenceEngine(config) # Initialize the singleton engine

@app.route('/api/predict', methods=['POST'])
def predict_single():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Invalid JSON input"}), 400
        
        # Validate input using Pydantic
        record = TrafficRecord(**data)
        
        # Perform prediction
        result = inference_engine.predict(record.dict())
        return jsonify(result), 200
    except ValidationError as e:
        logger.warning(f"Input validation error: {e.errors()}")
        return jsonify({"error": "Invalid input data", "details": e.errors()}), 400
    except Exception as e:
        logger.error(f"API Error in /api/predict: {e}", exc_info=True)
        return jsonify({"error": "Internal server error", "details": str(e)}), 500

@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    try:
        data = request.get_json()
        if not isinstance(data, list):
            return jsonify({"error": "Batch prediction expects a list of records"}), 400

        results = []
        for item in data:
            try:
                record = TrafficRecord(**item)
                results.append(inference_engine.predict(record.dict()))
            except ValidationError as e:
                results.append({"error": "Invalid record in batch", "details": e.errors()})
            except Exception as e:
                results.append({"error": "Error processing record in batch", "details": str(e)})

        return jsonify(results), 200
    except Exception as e:
        logger.error(f"API Error in /api/predict/batch: {e}", exc_info=True)
        return jsonify({"error": "Internal server error", "details": str(e)}), 500

@app.route('/api/alerts', methods=['GET'])
def get_alerts():
    """
    Returns all current alerts from the AlertManager.
    """
    alerts = inference_engine.alert_manager.get_alerts()
    # Convert Pydantic models to dictionaries for JSON serialization
    return jsonify([alert.dict() for alert in alerts]), 200

@app.route('/api/alerts/<alert_id>/acknowledge', methods=['POST'])
def acknowledge_alert(alert_id):
    """
    Acknowledges an alert by ID.
    """
    success = inference_engine.alert_manager.acknowledge_alert(alert_id)
    if success:
        return jsonify({"message": f"Alert {alert_id} acknowledged."}), 200
    return jsonify({"error": f"Alert {alert_id} not found."}), 404

@app.route('/api/alerts/<alert_id>/resolve', methods=['POST'])
def resolve_alert(alert_id):
    """
    Resolves an alert by ID.
    """
    success = inference_engine.alert_manager.resolve_alert(alert_id)
    if success:
        return jsonify({"message": f"Alert {alert_id} resolved."}), 200
    return jsonify({"error": f"Alert {alert_id} not found."}), 404


@app.route('/api/status', methods=['GET'])
def get_status():
    status = {
        "model_loaded": inference_engine.model is not None,
        "pipeline_loaded": inference_engine.preprocessing_pipeline_obj is not None,
        "model_path": inference_engine.model_path,
        "pipeline_path": inference_engine.pipeline_path,
        "active_alerts_count": len(inference_engine.alert_manager.get_alerts()),
        "max_alerts_in_memory": inference_engine.alert_manager.max_alerts_in_memory
    }
    return jsonify(status), 200


def run_inference_server():
    host = config.get('inference_engine.flask_host', '0.0.0.0')
    port = config.get('inference_engine.flask_port', 5000)
    logger.info(f"Starting Flask inference server on http://{host}:{port}")
    app.run(host=host, port=port, debug=False) # debug should be False in production

if __name__ == "__main__":
    # Ensure models directory exists
    os.makedirs(config.get('model_training.models_dir', 'models'), exist_ok=True)
    run_inference_server()
