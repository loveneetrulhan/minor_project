import uuid
import time
import logging
from collections import deque
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field
import requests # For webhook support

from src.utils.common import setup_logging, Singleton
from src.config import ConfigManager

logger = setup_logging(__name__)

class Alert(BaseModel):
    """
    Schema for a security alert.
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.now)
    source_ip: Optional[str] = Field(None, description="Source IP address of the potential attack")
    attack_type: str
    severity: str = Field(..., pattern="^(LOW|MEDIUM|HIGH)$")
    confidence: float = Field(..., ge=0.0, le=1.0)
    status: str = Field("open", pattern="^(open|acknowledged|resolved)$")
    details: Dict[str, Any] = Field(default_factory=dict)

class AlertManager(metaclass=Singleton):
    """
    Manages and processes security alerts based on model predictions and predefined rules.
    """
    def __init__(self, config: ConfigManager = None):
        self.config = config if config else ConfigManager()
        self.max_alerts_in_memory = self.config.get('alert_manager.max_alerts_in_memory', 1000)
        self.deduplication_window_sec = self.config.get('alert_manager.deduplication_window_sec', 30)
        self.medium_alert_threshold_count = self.config.get('alert_manager.medium_alert_threshold_count', 3)
        self.medium_alert_time_window_sec = self.config.get('alert_manager.medium_alert_time_window_sec', 60)
        self.high_alert_threshold_count = self.config.get('alert_manager.high_alert_threshold_count', 10)
        self.high_alert_time_window_sec = self.config.get('alert_manager.high_alert_time_window_sec', 60)
        self.webhook_url = self.config.get('alert_manager.webhook_url')

        self.alerts: deque[Alert] = deque(maxlen=self.max_alerts_in_memory)
        # Stores recent attack timestamps per source IP for rate-based severity calculation
        self._recent_attacks: Dict[str, deque[datetime]] = {}
        logger.info(f"AlertManager initialized. Max in-memory alerts: {self.max_alerts_in_memory}")

    def _calculate_severity(self, confidence: float, source_ip: Optional[str]) -> str:
        """
        Determines alert severity based on confidence and historical attack rates from source_ip.
        """
        severity = "LOW"
        if confidence > 0.9:
            severity = "HIGH"
        elif confidence > 0.7:
            severity = "MEDIUM"
        
        # Check for rate-based escalation if source_ip is provided and not 'Normal'
        if source_ip and severity != "LOW": # Only escalate if it's already considered an attack
            current_time = datetime.now()
            if source_ip not in self._recent_attacks:
                self._recent_attacks[source_ip] = deque(maxlen=self.high_alert_threshold_count) # Maxlen to prevent infinite growth

            # Remove old entries
            while self._recent_attacks[source_ip] and \
                  self._recent_attacks[source_ip][0] < current_time - timedelta(seconds=self.high_alert_time_window_sec):
                self._recent_attacks[source_ip].popleft()
            
            self._recent_attacks[source_ip].append(current_time)
            
            num_recent_attacks = len(self._recent_attacks[source_ip])
            
            if num_recent_attacks >= self.high_alert_threshold_count and \
               (self._recent_attacks[source_ip][-1] - self._recent_attacks[source_ip][0]).total_seconds() <= self.high_alert_time_window_sec:
                severity = "HIGH"
                logger.warning(f"Escalated to HIGH severity for {source_ip} due to {num_recent_attacks} attacks in {self.high_alert_time_window_sec}s.")
            elif num_recent_attacks >= self.medium_alert_threshold_count and \
                 (self._recent_attacks[source_ip][-1] - self._recent_attacks[source_ip][0]).total_seconds() <= self.medium_alert_time_window_sec and \
                 severity == "LOW": # Only upgrade from LOW to MEDIUM based on count
                severity = "MEDIUM"
                logger.warning(f"Escalated to MEDIUM severity for {source_ip} due to {num_recent_attacks} attacks in {self.medium_alert_time_window_sec}s.")

        return severity

    def _is_duplicate(self, new_alert: Alert) -> bool:
        """
        Checks if a similar alert from the same source IP has been registered
        within the deduplication window.
        """
        for existing_alert in reversed(self.alerts): # Check most recent first
            if existing_alert.source_ip == new_alert.source_ip and \
               existing_alert.attack_type == new_alert.attack_type and \
               existing_alert.timestamp >= new_alert.timestamp - timedelta(seconds=self.deduplication_window_sec) and \
               existing_alert.status == "open":
                logger.info(f"Deduplicated alert from {new_alert.source_ip} (attack type: {new_alert.attack_type})")
                return True
        return False
    
    def _send_webhook(self, alert: Alert):
        """
        Sends the alert payload to a configured webhook URL.
        """
        if self.webhook_url:
            try:
                response = requests.post(self.webhook_url, json=alert.dict(), timeout=5)
                response.raise_for_status()
                logger.info(f"Webhook sent for alert {alert.id} to {self.webhook_url}. Status: {response.status_code}")
            except requests.exceptions.RequestException as e:
                logger.error(f"Failed to send webhook for alert {alert.id}: {e}")
        else:
            logger.debug("No webhook URL configured.")

    def process_prediction(self, prediction_result: Dict[str, Any]) -> Optional[Alert]:
        """
        Receives a prediction result from the inference engine, classifies its severity,
        deduplicates, stores, and triggers actions (e.g., webhooks).
        Returns the created alert if not deduplicated, otherwise None.
        """
        prediction = prediction_result.get('prediction')
        confidence = prediction_result.get('confidence')
        attack_type = prediction_result.get('attack_type', 'Unknown')
        source_ip = prediction_result.get('src_ip') # Assuming src_ip is passed in the prediction_result
        timestamp = prediction_result.get('timestamp') # Assuming timestamp is in ISO format

        if prediction == "Normal":
            logger.debug("Received 'Normal' prediction. No alert generated.")
            return None

        # Convert timestamp to datetime object
        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp)
            except ValueError:
                logger.warning(f"Invalid timestamp format: {timestamp}. Using current time.")
                timestamp = datetime.now()
        elif not isinstance(timestamp, datetime):
            timestamp = datetime.now() # Fallback

        severity = self._calculate_severity(confidence, source_ip)

        new_alert = Alert(
            timestamp=timestamp,
            source_ip=source_ip,
            attack_type=attack_type,
            severity=severity,
            confidence=confidence,
            details=prediction_result # Store full prediction details
        )

        if not self._is_duplicate(new_alert):
            self.alerts.append(new_alert)
            logger.info(f"New alert generated: {new_alert.severity} - {new_alert.attack_type} from {new_alert.source_ip} (Confidence: {new_alert.confidence:.2f})")
            self._send_webhook(new_alert) # Trigger webhook
            return new_alert
        return None

    def get_alerts(self, status: str = "open") -> List[Alert]:
        """
        Retrieves alerts from the in-memory store, optionally filtered by status.
        """
        if status == "all":
            return list(self.alerts)
        return [alert for alert in self.alerts if alert.status == status]

    def acknowledge_alert(self, alert_id: str) -> bool:
        """
        Marks an alert as acknowledged.
        """
        for alert in self.alerts:
            if alert.id == alert_id:
                alert.status = "acknowledged"
                logger.info(f"Alert {alert_id} acknowledged.")
                return True
        logger.warning(f"Alert {alert_id} not found for acknowledgment.")
        return False

    def resolve_alert(self, alert_id: str) -> bool:
        """
        Marks an alert as resolved.
        """
        for alert in self.alerts:
            if alert.id == alert_id:
                alert.status = "resolved"
                logger.info(f"Alert {alert_id} resolved.")
                return True
        logger.warning(f"Alert {alert_id} not found for resolution.")
        return False

# Example Usage
if __name__ == "__main__":
    # Mock some config values for testing
    temp_config = ConfigManager()
    # temp_config._config['alert_manager']['webhook_url'] = "http://localhost:5001/mock_webhook"
    
    alert_manager = AlertManager(temp_config)

    logger.info("--- Testing alert generation and severity ---")

    # Low confidence normal-ish attack
    pred1 = {'prediction': 'Attack', 'confidence': 0.6, 'attack_type': 'PortScan', 'src_ip': '192.168.1.1', 'timestamp': (datetime.now() - timedelta(seconds=10)).isoformat()}
    alert1 = alert_manager.process_prediction(pred1)
    if alert1: logger.info(f"Alert 1 severity: {alert1.severity}")

    # Medium confidence attack
    pred2 = {'prediction': 'Attack', 'confidence': 0.8, 'attack_type': 'DoS', 'src_ip': '192.168.1.2', 'timestamp': datetime.now().isoformat()}
    alert2 = alert_manager.process_prediction(pred2)
    if alert2: logger.info(f"Alert 2 severity: {alert2.severity}")

    # High confidence attack
    pred3 = {'prediction': 'Attack', 'confidence': 0.95, 'attack_type': 'BruteForce', 'src_ip': '192.168.1.3', 'timestamp': datetime.now().isoformat()}
    alert3 = alert_manager.process_prediction(pred3)
    if alert3: logger.info(f"Alert 3 severity: {alert3.severity}")

    logger.info("--- Testing deduplication ---")
    pred_dup = {'prediction': 'Attack', 'confidence': 0.65, 'attack_type': 'PortScan', 'src_ip': '192.168.1.1', 'timestamp': (datetime.now() - timedelta(seconds=5)).isoformat()}
    alert_dup = alert_manager.process_prediction(pred_dup) # Should be deduplicated
    if not alert_dup: logger.info("Duplicate alert was suppressed as expected.")

    logger.info("--- Testing rate-based escalation ---")
    # Simulate multiple attacks from same IP to trigger escalation
    source_ip_ddos = '10.0.0.100'
    for i in range(12): # More than high_alert_threshold_count
        pred_ddos = {'prediction': 'Attack', 'confidence': 0.6, 'attack_type': 'DDoS', 'src_ip': source_ip_ddos, 'timestamp': (datetime.now() - timedelta(seconds=50) + timedelta(seconds=i*4)).isoformat()}
        alert_ddos = alert_manager.process_prediction(pred_ddos)
        if alert_ddos:
            logger.info(f"DDoS Alert {i+1} severity: {alert_ddos.severity}")
        time.sleep(0.1) # Small delay to simulate real-time

    logger.info("--- Current alerts in system ---")
    for alert in alert_manager.get_alerts():
        logger.info(f"ID: {alert.id}, Type: {alert.attack_type}, Severity: {alert.severity}, Status: {alert.status}, IP: {alert.source_ip}")
    
    if alert1:
        logger.info(f"\n--- Acknowledging alert {alert1.id} ---")
        alert_manager.acknowledge_alert(alert1.id)
    
    logger.info("\n--- Alerts after acknowledgment ---")
    for alert in alert_manager.get_alerts():
        logger.info(f"ID: {alert.id}, Type: {alert.attack_type}, Severity: {alert.severity}, Status: {alert.status}, IP: {alert.source_ip}")
    
    # Test SQLite persistence (not yet implemented fully, placeholder)
    # This would involve adding a separate SQLiteManager class and integrating it.
    logger.info("\nNote: SQLite persistence is a planned future enhancement.")
