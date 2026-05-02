import os
import requests
import zipfile
import pandas as pd
import argparse
import logging
from tqdm import tqdm

from src.utils.common import setup_logging

logger = setup_logging(__name__)

CICIDS2017_URLS = {
    "Monday-WorkingHours.pcap_ISCX.csv": "https://www.unb.ca/cic/datasets/ids-2017/Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "https://www.unb.ca/cic/datasets/ids-2017/Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-WorkingHours.pcap_ISCX.csv": "https://www.unb.ca/cic/datasets/ids-2017/Wednesday-WorkingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "https://www.unb.ca/cic/datasets/ids-2017/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "https://www.unb.ca/cic/datasets/ids-2017/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "https://www.unb.ca/cic/datasets/ids-2017/Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "https://www.unb.ca/cic/datasets/ids-2017/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "https://www.unb.ca/cic/datasets/ids-2017/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}

# Due to CICIDS2017's direct download links sometimes being unreliable or requiring manual steps,
# it's often more robust to instruct the user to download manually or find mirrored datasets.
# For demonstration, we'll use a direct download if available.

def download_file(url, destination_folder):
    """Downloads a file from a URL to a specified folder."""
    os.makedirs(destination_folder, exist_ok=True)
    local_filename = os.path.join(destination_folder, url.split('/')[-1])
    
    if os.path.exists(local_filename):
        logger.info(f"File already exists: {local_filename}. Skipping download.")
        return local_filename

    try:
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            total_size = int(r.headers.get('content-length', 0))
            logger.info(f"Downloading {url} to {local_filename} (Size: {total_size / (1024*1024):.2f} MB)")
            with open(local_filename, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, desc=url.split('/')[-1]) as pbar:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))
        logger.info(f"Successfully downloaded {local_filename}")
        return local_filename
    except requests.exceptions.RequestException as e:
        logger.error(f"Error downloading {url}: {e}")
        return None

def download_cicids2017(raw_data_path):
    """
    Downloads and extracts the CICIDS2017 dataset.
    Note: Direct download links can be unstable. Manual download might be required.
    """
    logger.info("Attempting to download CICIDS2017 dataset...")
    downloaded_files = []
    for filename, url in CICIDS2017_URLS.items():
        filepath = download_file(url, os.path.join(raw_data_path, 'CICIDS2017_CSV'))
        if filepath:
            downloaded_files.append(filepath)
    
    if len(downloaded_files) == len(CICIDS2017_URLS):
        logger.info("All CICIDS2017 files downloaded successfully.")
        return os.path.join(raw_data_path, 'CICIDS2017_CSV')
    else:
        logger.warning("Failed to download all CICIDS2017 files automatically.")
        logger.warning("Please consider downloading the dataset manually from https://www.unb.ca/cic/datasets/ids-2017.html")
        logger.warning(f"And place the CSV files into: {os.path.join(raw_data_path, 'CICIDS2017_CSV')}")
        return None

def process_cicids2017(raw_data_path, processed_data_path):
    """
    Combines and cleans CICIDS2017 CSV files into a single processed file.
    """
    cicids_folder = os.path.join(raw_data_path, 'CICIDS2017_CSV')
    if not os.path.exists(cicids_folder) or not os.listdir(cicids_folder):
        logger.error(f"CICIDS2017 raw data not found in {cicids_folder}. Please download it first.")
        return None

    all_files = [os.path.join(cicids_folder, f) for f in os.listdir(cicids_folder) if f.endswith('.csv')]
    if not all_files:
        logger.error(f"No CSV files found in {cicids_folder}.")
        return None

    logger.info(f"Found {len(all_files)} CSV files for CICIDS2017. Combining...")
    
    list_df = []
    for f in tqdm(all_files, desc="Reading and combining CSVs"):
        try:
            df = pd.read_csv(f)
            list_df.append(df)
        except Exception as e:
            logger.error(f"Error reading {f}: {e}")
            continue

    if not list_df:
        logger.error("No dataframes were successfully loaded. Aborting processing.")
        return None

    combined_df = pd.concat(list_df, ignore_index=True)
    
    # Clean column names (remove leading/trailing spaces)
    combined_df.columns = combined_df.columns.str.strip()
    
    # Handle potential infinity values (replace with NaN, then impute later in preprocessing)
    combined_df.replace([float('inf'), -float('inf')], pd.NA, inplace=True)

    # Convert 'Label' column to a consistent format (binary: Normal vs Attack)
    # The original dataset has "BENIGN" and various attack types.
    combined_df['Label'] = combined_df['Label'].apply(lambda x: 'Normal' if x == 'BENIGN' else 'Attack')
    
    os.makedirs(processed_data_path, exist_ok=True)
    output_filepath = os.path.join(processed_data_path, 'cicids2017_processed.csv')
    combined_df.to_csv(output_filepath, index=False)
    logger.info(f"Combined and processed CICIDS2017 dataset saved to {output_filepath}. Shape: {combined_df.shape}")
    return output_filepath

def main():
    parser = argparse.ArgumentParser(description="Download and preprocess IDS datasets.")
    parser.add_argument('--dataset', type=str, default='cicids2017', 
                        help='Name of the dataset to download and process (e.g., cicids2017).')
    parser.add_argument('--raw_data_dir', type=str, default='data/raw',
                        help='Directory to store raw downloaded data.')
    parser.add_argument('--processed_data_dir', type=str, default='data/processed',
                        help='Directory to store processed data.')
    
    args = parser.parse_args()

    # Ensure paths are relative to the project root, not script location
    script_dir = os.path.dirname(__file__)
    project_root = os.path.join(script_dir, '..', '..') # Go up two levels from scripts/download_dataset.py
    
    raw_data_path = os.path.join(project_root, args.raw_data_dir)
    processed_data_path = os.path.join(project_root, args.processed_data_dir)

    if args.dataset == 'cicids2017':
        download_cicids2017(raw_data_path)
        process_cicids2017(raw_data_path, processed_data_path)
    else:
        logger.error(f"Dataset '{args.dataset}' not supported for download and processing.")

if __name__ == "__main__":
    main()
