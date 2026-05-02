import pandas as pd
import json
import csv
import logging
import os

from src.utils.common import setup_logging

logger = setup_logging(__name__)

class LogReader:
    """
    Reads and parses various log formats (e.g., CSV, JSON) from files or streams.
    """
    def read_csv(self, filepath: str) -> pd.DataFrame:
        """
        Reads a CSV file into a pandas DataFrame.
        """
        if not os.path.exists(filepath):
            logger.error(f"CSV file not found: {filepath}")
            raise FileNotFoundError(f"CSV file not found: {filepath}")
        try:
            df = pd.read_csv(filepath)
            logger.info(f"Successfully read CSV from {filepath}. Shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error reading CSV file {filepath}: {e}")
            raise

    def read_json(self, filepath: str) -> pd.DataFrame:
        """
        Reads a JSON file (or a file with one JSON object per line) into a pandas DataFrame.
        """
        if not os.path.exists(filepath):
            logger.error(f"JSON file not found: {filepath}")
            raise FileNotFoundError(f"JSON file not found: {filepath}")
        try:
            # Try to read as a single JSON array or object
            with open(filepath, 'r') as f:
                data = json.load(f)
            df = pd.DataFrame(data)
            logger.info(f"Successfully read JSON from {filepath}. Shape: {df.shape}")
            return df
        except json.JSONDecodeError:
            # If it's not a single JSON array/object, try line-by-line (JSONL format)
            logger.info(f"Attempting to read {filepath} as JSONL.")
            records = []
            with open(filepath, 'r') as f:
                for line in f:
                    try:
                        records.append(json.loads(line.strip()))
                    except json.JSONDecodeError as e:
                        logger.warning(f"Skipping malformed JSON line in {filepath}: {line.strip()} - Error: {e}")
            df = pd.DataFrame(records)
            logger.info(f"Successfully read JSONL from {filepath}. Shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error reading JSON file {filepath}: {e}")
            raise

    def stream_logs(self, filepath: str, format: str = 'csv'):
        """
        Streams logs from a file, yielding one record at a time.
        Useful for large files that don't fit into memory or for real-time processing of growing log files.
        """
        if not os.path.exists(filepath):
            logger.error(f"Log file not found for streaming: {filepath}")
            raise FileNotFoundError(f"Log file not found for streaming: {filepath}")

        if format == 'csv':
            with open(filepath, 'r', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    yield row
        elif format == 'json':
            with open(filepath, 'r') as f:
                for line in f:
                    try:
                        yield json.loads(line.strip())
                    except json.JSONDecodeError as e:
                        logger.warning(f"Skipping malformed JSON line during streaming in {filepath}: {line.strip()} - Error: {e}")
        else:
            logger.error(f"Unsupported log format for streaming: {format}")
            raise ValueError(f"Unsupported log format for streaming: {format}")

# Example Usage
if __name__ == "__main__":
    reader = LogReader()

    # Create dummy CSV and JSON files for testing
    dummy_csv_content = """col1,col2,col3
1,a,true
2,b,false
3,c,true
"""
    with open("dummy.csv", "w") as f:
        f.write(dummy_csv_content)

    dummy_json_content = """
[
    {"col1": 1, "col2": "x", "col3": "hello"},
    {"col1": 2, "col2": "y", "col3": "world"}
]
"""
    with open("dummy.json", "w") as f:
        f.write(dummy_json_content)

    dummy_jsonl_content = """
{"col1": 10, "col2": "xx", "col3": "line1"}
{"col1": 11, "col2": "yy", "col3": "line2"}
"""
    with open("dummy.jsonl", "w") as f:
        f.write(dummy_jsonl_content)

    logger.info("Testing CSV read:")
    try:
        csv_df = reader.read_csv("dummy.csv")
        logger.info(csv_df)
    except Exception as e:
        logger.error(f"CSV read test failed: {e}")

    logger.info("Testing JSON read:")
    try:
        json_df = reader.read_json("dummy.json")
        logger.info(json_df)
    except Exception as e:
        logger.error(f"JSON read test failed: {e}")

    logger.info("Testing JSONL read:")
    try:
        jsonl_df = reader.read_json("dummy.jsonl")
        logger.info(jsonl_df)
    except Exception as e:
        logger.error(f"JSONL read test failed: {e}")

    logger.info("Testing CSV stream:")
    try:
        for i, record in enumerate(reader.stream_logs("dummy.csv", format='csv')):
            logger.info(f"Streamed CSV record {i+1}: {record}")
    except Exception as e:
        logger.error(f"CSV stream test failed: {e}")

    logger.info("Testing JSONL stream:")
    try:
        for i, record in enumerate(reader.stream_logs("dummy.jsonl", format='json')):
            logger.info(f"Streamed JSONL record {i+1}: {record}")
    except Exception as e:
        logger.error(f"JSONL stream test failed: {e}")

    # Clean up dummy files
    os.remove("dummy.csv")
    os.remove("dummy.json")
    os.remove("dummy.jsonl")