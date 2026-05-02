import streamlit as st
import os
import pandas as pd
import requests
import time
import json
from datetime import datetime, timedelta
import altair as alt
import logging
from collections import deque

from src.utils.common import setup_logging
from src.config import ConfigManager
from src.data_ingestion.packet_generator import MockPacketGenerator
# from src.alert_manager.manager import AlertManager # If alerts were managed client-side

logger = setup_logging(__name__, level=logging.INFO)
config = ConfigManager()

# Configuration from config.yaml or environment variables
DASHBOARD_REFRESH_INTERVAL_SEC = config.get('dashboard.refresh_interval_sec', 5)
FLASK_API_BASE_URL = os.getenv('FLASK_API_BASE_URL')
if not FLASK_API_BASE_URL:
    FLASK_API_HOST = config.get('inference_engine.flask_host', '0.0.0.0')
    FLASK_API_PORT = config.get('inference_engine.flask_port', 5000)
    FLASK_API_BASE_URL = f"http://{FLASK_API_HOST}:{FLASK_API_PORT}/api"

# --- Streamlit Page Configuration ---
st.set_page_config(layout="wide", page_title="AI-Powered Cloud IDS Dashboard")

st.title("AI-Powered Cloud Intrusion Detection System")

# --- Initialize Session State for Data Storage ---
if 'live_traffic_data' not in st.session_state:
    st.session_state.live_traffic_data = deque(maxlen=50) # Last 50 records
if 'threat_timeline_data' not in st.session_state:
    st.session_state.threat_timeline_data = deque(maxlen=120) # 10 minutes (600s) / 5s refresh = 120 points
if 'attack_counts' not in st.session_state:
    st.session_state.attack_counts = {}
# No longer storing alerts in session state, fetching directly from API
# if 'alerts' not in st.session_state:
#     st.session_state.alerts = []
if 'total_packets' not in st.session_state:
    st.session_state.total_packets = 0
if 'attack_packets' not in st.session_state:
    st.session_state.attack_packets = 0
if 'last_inference_latency' not in st.session_state:
    st.session_state.last_inference_latency = 0.0
if 'model_accuracy' not in st.session_state:
    # This would ideally come from a training metadata store like MLflow
    st.session_state.model_accuracy = "N/A" 

def post_to_api(endpoint, data=None):
    """Helper to post data to the Flask API."""
    try:
        response = requests.post(f"{FLASK_API_BASE_URL}/{endpoint}", json=data)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        logger.error(f"Error posting to {endpoint}: {e}")
        st.error(f"Error communicating with backend: {e}")
        return None

# --- Helper Functions to Fetch Data from Flask API ---
def fetch_prediction_data():
    """Fetches mock prediction data for live feed (simulating ingestion)."""
    # This function will directly call the packet generator for now
    # In a real scenario, the data would come from the ingestion layer
    # and then passed to the inference engine.
    # For a live dashboard, we simulate a constant stream of new data points.
    try:
        # Instead of calling /api/predict which expects a full record,
        # we'll simulate an ingestion and immediate prediction for dashboard display.
        # This part assumes a separate ingestion process is feeding data to the Flask app,
        # and the Flask app itself might have an internal queue/stream.
        # For this dashboard, we'll hit the /api/predict endpoint with mock data from our generator.

        mock_gen = MockPacketGenerator()
        packet = next(mock_gen.generate_packet_stream(num_packets=1)) # Get one mock packet
        
        # Make a POST request to the inference API
        response = requests.post(f"{FLASK_API_BASE_URL}/predict", json=packet)
        response.raise_for_status()
        prediction_result = response.json()
        
        # Add original packet details (esp. src_ip) to prediction result for display
        prediction_result['timestamp_ingested'] = packet.get('timestamp')
        prediction_result['src_ip'] = packet.get('src_ip')
        prediction_result['protocol'] = packet.get('protocol')
        
        return prediction_result
    except requests.exceptions.ConnectionError:
        st.error(f"Could not connect to Flask API at {FLASK_API_BASE_URL}. Is the inference engine running?")
        logger.error(f"Connection error to Flask API: {FLASK_API_BASE_URL}")
        return None
    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching prediction data: {e}")
        return None

def fetch_alerts():
    """Fetches active alerts from the alert manager API."""
    try:
        response = requests.get(f"{FLASK_API_BASE_URL}/alerts")
        response.raise_for_status()
        # The API returns a list of dictionaries, which can directly be used.
        return response.json()
    except requests.exceptions.ConnectionError:
        logger.error(f"Could not connect to Flask API for alerts: {FLASK_API_BASE_URL}")
        return []
    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching alerts: {e}")
        return []

def fetch_system_status():
    """Fetches system status (model loaded, latency etc.)"""
    try:
        response = requests.get(f"{FLASK_API_BASE_URL}/status")
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        logger.error(f"Could not connect to Flask API for status: {FLASK_API_BASE_URL}")
        return {"model_loaded": False, "pipeline_loaded": False}
    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching system status: {e}")
        return {"model_loaded": False, "pipeline_loaded": False}

# --- Dashboard Layout ---
col1, col2, col3, col4 = st.columns(4)

# Placeholders for dynamic content
live_traffic_placeholder = st.empty()
threat_summary_placeholder = st.empty()
attack_dist_chart_placeholder = st.empty()
alerts_panel_placeholder = st.empty()
traffic_timeline_chart_placeholder = st.empty()
system_health_placeholder = st.empty()

# --- Auto-refresh Logic ---
if st.button("Stop Auto-Refresh"):
    st.session_state.auto_refresh = False
if st.button("Start Auto-Refresh"):
    st.session_state.auto_refresh = True

if 'auto_refresh' not in st.session_state:
    st.session_state.auto_refresh = True

while st.session_state.auto_refresh:
    # 1. Fetch new data
    new_prediction_data = fetch_prediction_data()
    system_status = fetch_system_status()
    # alerts_from_api = fetch_alerts() # Will be uncommented when alert endpoint is ready

    if new_prediction_data:
        st.session_state.total_packets += 1
        st.session_state.live_traffic_data.appendleft({
            "Timestamp": new_prediction_data.get('timestamp_ingested', datetime.now().isoformat()),
            "Source IP": new_prediction_data.get('src_ip', 'N/A'),
            "Protocol": new_prediction_data.get('protocol', 'N/A'),
            "Prediction": new_prediction_data['prediction'],
            "Confidence": f"{new_prediction_data['confidence']:.2f}",
            "Latency (ms)": f"{new_prediction_data['latency_ms']:.2f}"
        })
        st.session_state.last_inference_latency = new_prediction_data['latency_ms']

        # Update threat summary and attack distribution
        if new_prediction_data['prediction'] == 'Attack':
            st.session_state.attack_packets += 1
            attack_type = new_prediction_data.get('attack_type', 'Unknown Attack')
            st.session_state.attack_counts[attack_type] = st.session_state.attack_counts.get(attack_type, 0) + 1
            


        # Update threat timeline
        current_time_bucket = datetime.now().strftime("%H:%M:%S")
        if not st.session_state.threat_timeline_data or st.session_state.threat_timeline_data[-1]['Time'] != current_time_bucket:
            # If current bucket is new or deque is empty, add a new entry
            st.session_state.threat_timeline_data.append({
                "Time": current_time_bucket,
                "Normal": 0,
                "Attack": 0
            })
        
        # Update counts for the current time bucket
        if new_prediction_data['prediction'] == 'Attack':
            st.session_state.threat_timeline_data[-1]['Attack'] += 1
        else:
            st.session_state.threat_timeline_data[-1]['Normal'] += 1

        # Remove old data from threat_timeline_data (beyond 10 minutes)
        if st.session_state.threat_timeline_data:
            cutoff_time = datetime.now() - timedelta(minutes=10)
            while st.session_state.threat_timeline_data and \
                  datetime.strptime(st.session_state.threat_timeline_data[0]['Time'], "%H:%M:%S").time() < cutoff_time.time(): # Simplified time check
                st.session_state.threat_timeline_data.popleft()
    
    # alerts_from_api = fetch_alerts() # Already fetched within the alerts panel
    
    # 2. Update Dashboard Elements
    with col1:
        st.metric(label="Total Packets Today", value=st.session_state.total_packets)
    with col2:
        st.metric(label="Attack Count Today", value=st.session_state.attack_packets)
    with col3:
        # Use the length of the alerts fetched by the alerts panel
        st.metric(label="Total Alerts", value=len(alerts_from_api) if 'alerts_from_api' in locals() else 0)
    with col4:
        st.metric(label="Model Accuracy", value=st.session_state.model_accuracy)

    with live_traffic_placeholder.container():
        st.subheader("Live Traffic Feed (Last 50 Records)")
        if st.session_state.live_traffic_data:
            df_live_traffic = pd.DataFrame(list(st.session_state.live_traffic_data))
            st.dataframe(df_live_traffic, use_container_width=True, hide_index=True)
        else:
            st.info("Waiting for traffic data...")

    with attack_dist_chart_placeholder.container():
        st.subheader("Attack Type Distribution")
        if st.session_state.attack_counts:
            df_attack_dist = pd.DataFrame(list(st.session_state.attack_counts.items()), columns=['Attack Type', 'Count'])
            chart = alt.Chart(df_attack_dist).mark_bar().encode(
                x=alt.X('Attack Type', sort='-y'),
                y='Count'
            ).properties(height=300)
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("No attacks detected yet.")

    with traffic_timeline_chart_placeholder.container():
        st.subheader("Traffic Timeline (Last 10 Minutes)")
        if st.session_state.threat_timeline_data:
            df_timeline = pd.DataFrame(list(st.session_state.threat_timeline_data))
            df_timeline_melted = df_timeline.melt('Time', var_name='Traffic Type', value_name='Count')
            
            chart_timeline = alt.Chart(df_timeline_melted).mark_area(opacity=0.7).encode(
                x=alt.X('Time:T', axis=alt.Axis(format='%H:%M:%S')), # Explicitly treat as temporal
                y=alt.Y('Count:Q'),
                color=alt.Color('Traffic Type', scale=alt.Scale(range=['#4CAF50', '#FF5733'])) # Green for Normal, Red for Attack
            ).properties(height=300)
            st.altair_chart(chart_timeline, use_container_width=True)
        else:
            st.info("Waiting for enough traffic data to build timeline.")


    with alerts_panel_placeholder.container():
        st.subheader("Active Alerts")
        alerts_from_api = fetch_alerts()
        if alerts_from_api:
            df_alerts = pd.DataFrame(alerts_from_api)
            
            # Sort alerts by severity (High, Medium, Low) and timestamp
            severity_order = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
            df_alerts['severity_rank'] = df_alerts['severity'].map(severity_order)
            df_alerts_sorted = df_alerts.sort_values(by=['severity_rank', 'timestamp'], ascending=[False, False])
            
            # Display alerts with actions
            for index, alert in df_alerts_sorted.iterrows():
                alert_id = alert['id']
                
                col_alert_left, col_alert_right = st.columns([3, 1])
                with col_alert_left:
                    st.markdown(f"**{alert['severity']}** - {alert['attack_type']} from `{alert['source_ip']}` at `{alert['timestamp']}`")
                    st.markdown(f"Confidence: `{alert['confidence']:.2f}` | Status: `{alert['status']}`")
                with col_alert_right:
                    if alert['status'] == 'open':
                        if st.button(f"Acknowledge {alert_id[:4]}...", key=f"ack_{alert_id}"):
                            post_to_api(f"alerts/{alert_id}/acknowledge")
                            st.experimental_rerun()
                        if st.button(f"Resolve {alert_id[:4]}...", key=f"res_{alert_id}"):
                            post_to_api(f"alerts/{alert_id}/resolve")
                            st.experimental_rerun()
                    else:
                        st.info(f"Alert {alert['status']}")
                st.markdown("---")
        else:
            st.info("No active alerts.")

    with system_health_placeholder.container():
        st.subheader("System Health")
        col_status1, col_status2, col_status3 = st.columns(3)
        with col_status1:
            st.metric(label="Inference Engine", value="Running" if system_status['model_loaded'] and system_status['pipeline_loaded'] else "Offline",
                      delta="Model/Pipeline loaded" if system_status['model_loaded'] and system_status['pipeline_loaded'] else "Error Loading")
        with col_status2:
            st.metric(label="Last Inf. Latency", value=f"{st.session_state.last_inference_latency:.2f} ms")
        with col_status3:
            st.metric(label="Data Ingestion Rate", value=f"{st.session_state.total_packets / (time.time() - st.session_state.start_time):.2f} pkts/s" if 'start_time' in st.session_state else "N/A")
            if 'start_time' not in st.session_state:
                st.session_state.start_time = time.time() # Initialize start time

    time.sleep(DASHBOARD_REFRESH_INTERVAL_SEC)
    st.rerun() # Rerun the script to update the dashboard

# --- Instructions to run ---
st.sidebar.markdown("""
### How to Run
1.  **Start Inference Engine (Flask API):**
    ```bash
    python src/inference/predict_engine.py
    ```
2.  **Start Streamlit Dashboard:**
    ```bash
    streamlit run src/dashboard/app.py
    ```
Make sure your Python environment has all packages from `requirements.txt` installed.
""")
