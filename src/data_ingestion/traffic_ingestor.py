import time
import logging
import pandas as pd
from typing import Dict, Any, Generator

from src.utils.common import setup_logging
from src.config import ConfigManager
from src.data_ingestion.packet_generator import MockPacketGenerator
from src.data_ingestion.log_reader import LogReader
# from src.preprocessing.pipeline import PreprocessingPipeline # Will be imported later

logger = setup_logging(__name__)

class TrafficIngestor:
    """
    Orchestrates data ingestion from various sources (mock generator, log files)
    and prepares it for the preprocessing pipeline.
    """
    def __init__(self, config: ConfigManager = None):
        self.config = config if config else ConfigManager()
        self.mock_generator = MockPacketGenerator(self.config)
        self.log_reader = LogReader()
        self.source_type = self.config.get('data_ingestion.source_type', 'mock')
        logger.info(f"TrafficIngestor initialized with source type: {self.source_type}")

        # Placeholder for the preprocessing pipeline instance
        self.preprocessing_pipeline = None

    def set_preprocessing_pipeline(self, pipeline):
        """
        Sets the preprocessing pipeline instance.
        """
        self.preprocessing_pipeline = pipeline
        logger.info("Preprocessing pipeline set for Ingestor.")

    def _send_to_preprocessing(self, record: Dict[str, Any]):
        """
        Placeholder function to simulate sending a record to the preprocessing pipeline.
        In a real scenario, this would involve calling the pipeline's transform method
        or pushing to a message queue.
        """
        if self.preprocessing_pipeline:
            # Assuming the pipeline expects a pandas DataFrame for now
            # In real-time, it might transform a single record/dict
            processed_record = self.preprocessing_pipeline.transform(pd.DataFrame([record]))
            logger.debug(f"Record sent to preprocessing and transformed: {processed_record}")
            return processed_record
        else:
            logger.warning("Preprocessing pipeline not set. Raw record would be processed here.")
            return record

    def ingest_from_generator(self, num_records: int = None) -> Generator[Dict[str, Any], None, None]:
        """
        Ingests traffic records from the mock packet generator.
        Yields raw records.
        """
        logger.info(f"Starting ingestion from mock generator. Will generate {num_records if num_records else 'continuous'} records.")
        for record in self.mock_generator.generate_packet_stream(num_packets=num_records):
            yield record

    def ingest_from_file(self, filepath: str, format: str = 'csv') -> Generator[Dict[str, Any], None, None]:
        """
        Ingests traffic records from a log file.
        Yields raw records.
        """
        logger.info(f"Starting ingestion from file: {filepath} (format: {format})")
        for record in self.log_reader.stream_logs(filepath, format):
            yield record

    def start_realtime_ingestion(self, source_path: str = None, source_format: str = 'csv'):
        """
        Starts real-time ingestion based on the configured source_type.
        If source_type is 'mock', it uses the internal mock generator.
        If source_type is 'file', it uses the log reader to stream from the given source_path.
        """
        logger.info(f"Initiating real-time ingestion from configured source: {self.source_type}")
        if self.source_type == 'mock':
            for record in self.ingest_from_generator():
                processed = self._send_to_preprocessing(record)
                # Further processing (e.g., sending to inference engine) would happen here
                # For now, just logging
                logger.info(f"Ingested and (mock) processed record: {processed.get('timestamp')} - {processed.get('attack_label')}")
        elif self.source_type == 'file' and source_path:
            for record in self.ingest_from_file(source_path, source_format):
                processed = self._send_to_preprocessing(record)
                logger.info(f"Ingested and (mock) processed record from file: {processed.get('timestamp')} - {processed.get('attack_label')}")
        else:
            logger.error(f"Invalid ingestion source type '{self.source_type}' or missing source_path for file type.")
            raise ValueError("Invalid ingestion source configuration.")

# Example Usage
if __name__ == "__main__":
    # To run this example, create a dummy_traffic.csv or similar
    # For now, we'll demonstrate mock ingestion
    ingestor = TrafficIngestor()
    logger.info("Starting real-time mock ingestion for 10 records...")
    
    # Simulate a run with a limited number of records for demonstration
    # In a real application, start_realtime_ingestion might run indefinitely
    count = 0
    for record in ingestor.ingest_from_generator(num_records=10):
        # In a full system, 'record' would be passed to the preprocessing pipeline
        # For this example, we'll just log it.
        # processed_record = ingestor._send_to_preprocessing(record)
        logger.info(f"Ingested (raw) record: {record.get('timestamp')} - {record.get('attack_label')}")
        count += 1
        if count >= 10:
            break
    logger.info("Mock ingestion finished.")

    # Example of ingesting from a file (requires a dummy file)
    # with open("dummy_traffic.csv", "w") as f:
    #     f.write("timestamp,src_ip,dst_ip,protocol,attack_label\n")
    #     f.write("2023-01-01T10:00:00,192.168.1.1,10.0.0.1,TCP,Normal\n")
    #     f.write("2023-01-01T10:00:01,192.168.1.2,10.0.0.2,UDP,Attack\n")
    #
    # config_file_ingestion = ConfigManager()
    # config_file_ingestion._config['data_ingestion']['source_type'] = 'file' # Temporarily override config
    # file_ingestor = TrafficIngestor(config_file_ingestion)
    #
    # logger.info("Starting file ingestion...")
    # for record in file_ingestor.ingest_from_file("dummy_traffic.csv"):
    #     logger.info(f"Ingested from file: {record}")
    # os.remove("dummy_traffic.csv")
