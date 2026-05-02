import pytest
import time
from datetime import datetime, timedelta
from collections import deque
import uuid
import os

from src.alert_manager.manager import Alert, AlertManager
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
alert_manager:
  max_alerts_in_memory: 100
  deduplication_window_sec: 30
  medium_alert_threshold_count: 3
  medium_alert_time_window_sec: 60
  high_alert_threshold_count: 10
  high_alert_time_window_sec: 60
  webhook_url: null
""")
    return ConfigManager()

@pytest.fixture
def alert_manager(config_manager):
    # Ensure a fresh AlertManager instance for each test
    if AlertManager._instances.get(AlertManager):
        del AlertManager._instances[AlertManager]
    return AlertManager(config_manager)

def create_mock_prediction(confidence, attack_type, src_ip, timestamp_offset_sec=0, prediction='Attack'):
    """Helper to create a mock prediction result."""
    timestamp = (datetime.now() + timedelta(seconds=timestamp_offset_sec)).isoformat()
    return {
        'prediction': prediction,
        'confidence': confidence,
        'attack_type': attack_type,
        'src_ip': src_ip,
        'timestamp': timestamp,
        'details': {'some_detail': 'value'}
    }

def test_alert_creation_and_storage(alert_manager):
    """Test that alerts are created and stored."""
    prediction_result = create_mock_prediction(0.85, 'PortScan', '192.168.1.1')
    alert = alert_manager.process_prediction(prediction_result)
    assert alert is not None
    assert len(alert_manager.alerts) == 1
    assert alert.severity == 'MEDIUM' # Default based on confidence 0.85

def test_alert_severity_low(alert_manager):
    """Test LOW severity threshold."""
    prediction_result = create_mock_prediction(0.6, 'Probe', '192.168.1.2')
    alert = alert_manager.process_prediction(prediction_result)
    assert alert is not None
    assert alert.severity == 'LOW'

def test_alert_severity_medium(alert_manager):
    """Test MEDIUM severity threshold."""
    prediction_result = create_mock_prediction(0.8, 'DoS', '192.168.1.3')
    alert = alert_manager.process_prediction(prediction_result)
    assert alert is not None
    assert alert.severity == 'MEDIUM'

def test_alert_severity_high(alert_manager):
    """Test HIGH severity threshold."""
    prediction_result = create_mock_prediction(0.95, 'BruteForce', '192.168.1.4')
    alert = alert_manager.process_prediction(prediction_result)
    assert alert is not None
    assert alert.severity == 'HIGH'

def test_alert_deduplication(alert_manager):
    """Test that duplicate alerts within the window are suppressed."""
    src_ip = '192.168.1.5'
    attack_type = 'XSS'
    
    pred1 = create_mock_prediction(0.75, attack_type, src_ip, timestamp_offset_sec=-10) # 10 seconds ago
    alert1 = alert_manager.process_prediction(pred1)
    assert alert1 is not None
    assert len(alert_manager.alerts) == 1

    # Duplicate within 30 seconds
    pred2 = create_mock_prediction(0.78, attack_type, src_ip, timestamp_offset_sec=-5) # 5 seconds ago
    alert2 = alert_manager.process_prediction(pred2)
    assert alert2 is None # Should be deduplicated
    assert len(alert_manager.alerts) == 1 # No new alert added

    # Not a duplicate (different IP)
    pred3 = create_mock_prediction(0.70, attack_type, '192.168.1.6', timestamp_offset_sec=-5)
    alert3 = alert_manager.process_prediction(pred3)
    assert alert3 is not None
    assert len(alert_manager.alerts) == 2

    # Not a duplicate (after deduplication window)
    time.sleep(alert_manager.deduplication_window_sec + 1) # Wait for window to pass
    pred4 = create_mock_prediction(0.72, attack_type, src_ip)
    alert4 = alert_manager.process_prediction(pred4)
    assert alert4 is not None
    assert len(alert_manager.alerts) == 3

def test_rate_based_escalation_medium(alert_manager):
    """Test escalation to MEDIUM severity based on rate."""
    src_ip = '10.0.0.1'
    attack_type = 'PortScan'
    
    # 2 low confidence alerts within 60 seconds
    alert_manager.process_prediction(create_mock_prediction(0.6, attack_type, src_ip, timestamp_offset_sec=-50))
    alert_manager.process_prediction(create_mock_prediction(0.6, attack_type, src_ip, timestamp_offset_sec=-40))
    
    # Third alert, low confidence, should escalate to MEDIUM
    alert = alert_manager.process_prediction(create_mock_prediction(0.6, attack_type, src_ip, timestamp_offset_sec=-30))
    assert alert is not None
    assert alert.severity == 'MEDIUM'

def test_rate_based_escalation_high(alert_manager):
    """Test escalation to HIGH severity based on rate."""
    src_ip = '10.0.0.2'
    attack_type = 'DDoS'
    
    # 9 low confidence alerts within 60 seconds
    for i in range(9):
        alert_manager.process_prediction(create_mock_prediction(0.65, attack_type, src_ip, timestamp_offset_sec=-(50 - i*5)))
    
    # 10th alert, low confidence, should escalate to HIGH
    alert = alert_manager.process_prediction(create_mock_prediction(0.65, attack_type, src_ip, timestamp_offset_sec=0))
    assert alert is not None
    assert alert.severity == 'HIGH'

def test_normal_prediction_no_alert(alert_manager):
    """Test that 'Normal' predictions do not generate alerts."""
    prediction_result = create_mock_prediction(0.99, 'Normal', '192.168.1.10', prediction='Normal')
    alert = alert_manager.process_prediction(prediction_result)
    assert alert is None
    assert len(alert_manager.alerts) == 0

def test_acknowledge_and_resolve_alert(alert_manager):
    """Test acknowledging and resolving alerts."""
    prediction_result = create_mock_prediction(0.8, 'Phishing', '192.168.1.11')
    alert = alert_manager.process_prediction(prediction_result)
    assert alert is not None
    assert alert.status == 'open'

    # Acknowledge
    assert alert_manager.acknowledge_alert(alert.id) is True
    retrieved_alert = next((a for a in alert_manager.alerts if a.id == alert.id), None)
    assert retrieved_alert is not None
    assert retrieved_alert.status == 'acknowledged'

    # Resolve
    assert alert_manager.resolve_alert(alert.id) is True
    retrieved_alert = next((a for a in alert_manager.alerts if a.id == alert.id), None)
    assert retrieved_alert is not None
    assert retrieved_alert.status == 'resolved'

    # Try to acknowledge/resolve non-existent alert
    assert alert_manager.acknowledge_alert(str(uuid.uuid4())) is False
    assert alert_manager.resolve_alert(str(uuid.uuid4())) is False

def test_max_alerts_in_memory(alert_manager):
    """Test that the deque respects maxlen."""
    # Fill beyond maxlen
    for i in range(alert_manager.max_alerts_in_memory + 5):
        prediction_result = create_mock_prediction(0.51, 'TestAttack', f'10.0.0.{i}', timestamp_offset_sec=i)
        alert_manager.process_prediction(prediction_result)
    
    assert len(alert_manager.alerts) == alert_manager.max_alerts_in_memory
    assert alert_manager.alerts[0].source_ip == '10.0.0.5' # The first few should have been popped
