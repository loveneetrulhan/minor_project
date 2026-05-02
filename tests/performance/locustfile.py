from locust import HttpUser, task, between
import random
import json
from datetime import datetime
from src.data_ingestion.packet_generator import MockPacketGenerator

# Initialize a mock packet generator outside the HttpUser class
# to generate diverse data once and then reuse.
mock_generator = MockPacketGenerator()

# Generate a pool of 100 mock traffic records to use as request bodies
# This avoids generating a new complex mock packet for every request, which would
# skew performance results (locust measures network/server, not client-side generation).
mock_traffic_records = [mock_generator._generate_single_packet() for _ in range(100)]

class InferenceUser(HttpUser):
    wait_time = between(0.01, 0.1) # Simulate think time between requests

    @task
    def predict_single_record(self):
        # Select a random mock record from our pre-generated pool
        record = random.choice(mock_traffic_records)
        
        # Update timestamp to be current, to simulate real-time data
        record['timestamp'] = datetime.now().isoformat()
        
        headers = {'content-type': 'application/json'}
        self.client.post("/api/predict", json=record, headers=headers)

    # Optional: Task for batch prediction if the endpoint was heavily used
    # @task(3) # 3 times more likely to run than the single record task
    # def predict_batch_records(self):
    #     batch_size = random.randint(5, 20)
    #     records = []
    #     for _ in range(batch_size):
    #         record = random.choice(mock_traffic_records).copy() # Use .copy() to avoid modifying shared dict
    #         record['timestamp'] = datetime.now().isoformat()
    #         records.append(record)
    #
    #     headers = {'content-type': 'application/json'}
    #     self.client.post("/api/predict/batch", json=records, headers=headers)

# How to run Locust:
# 1. Ensure your Flask inference server is running: `python src/inference/predict_engine.py`
# 2. Open a new terminal in the project root and navigate to `tests/performance`.
# 3. Run: `locust -f locustfile.py --host http://localhost:5000` (adjust host if different)
# 4. Open your browser to http://localhost:8089 (Locust UI)
# 5. Enter the number of users, spawn rate, and target host, then start swarming.
