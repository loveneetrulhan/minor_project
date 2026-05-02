import time
import random
from datetime import datetime, timedelta
from faker import Faker
import logging

from src.utils.common import setup_logging
from src.config import ConfigManager

logger = setup_logging(__name__)
fake = Faker()

class MockPacketGenerator:
    """
    Generates mock network packet data for testing and simulation purposes.
    """
    def __init__(self, config: ConfigManager = None):
        self.config = config if config else ConfigManager()
        self.packet_interval_sec = self.config.get('data_ingestion.mock_packet_interval_sec', 1)
        logger.info(f"MockPacketGenerator initialized with interval: {self.packet_interval_sec}s")

    def _generate_single_packet(self, packet_type='random'):
        """
        Generates a single mock packet record.
        """
        timestamp = datetime.now().isoformat()
        src_ip = fake.ipv4_public()
        dst_ip = fake.ipv4_public()
        src_port = random.randint(1024, 65535)
        dst_port = random.randint(1, 65535)
        protocol = random.choice(['TCP', 'UDP', 'ICMP'])
        
        # Simulate different attack types or normal traffic
        if packet_type == 'attack':
            # Example: Simulate a SYN flood or port scan
            flags = 'S' if protocol == 'TCP' else '' # SYN flag
            packet_size = random.randint(40, 60) # Small packets for SYN flood
            duration = random.uniform(0.001, 0.1)
            service = random.choice(['http', 'dns', 'ssh'])
            num_failed_logins = random.randint(5, 20) if service == 'ssh' else 0
            attack_label = random.choice(['DoS', 'PortScan', 'BruteForce'])
        else: # 'normal' or 'random'
            flags = random.choice(['', 'A', 'S', 'F', 'P', 'R', 'U']) if protocol == 'TCP' else ''
            packet_size = random.randint(64, 1500)
            duration = random.uniform(0.1, 5.0)
            service = random.choice(['http', 'https', 'dns', 'smtp', 'ftp', 'ssh', 'other'])
            num_failed_logins = 0
            attack_label = 'Normal'

        return {
            "timestamp": timestamp,
            "duration": duration,
            "protocol": protocol,
            "service": service,
            "src_bytes": packet_size,
            "dst_bytes": int(packet_size * random.uniform(0.5, 2.0)),
            "flag": flags,
            "land": 1 if src_ip == dst_ip else 0, # very rare
            "wrong_fragment": random.randint(0, 1),
            "urgent": random.randint(0, 1),
            "hot": random.randint(0, 5),
            "num_failed_logins": num_failed_logins,
            "logged_in": random.randint(0, 1),
            "num_compromised": random.randint(0, 2),
            "root_shell": random.randint(0, 1),
            "su_attempted": random.randint(0, 1),
            "num_root": random.randint(0, 5),
            "num_file_creations": random.randint(0, 2),
            "num_access_files": random.randint(0, 4),
            "num_outbound_cmds": 0, # typically 0 in most datasets
            "is_host_login": random.randint(0, 1),
            "is_guest_login": random.randint(0, 1),
            "count": random.randint(1, 100), # connections to the same host as the current connection in the past two seconds
            "srv_count": random.randint(1, 100), # connections to the same service as the current connection in the past two seconds
            "serror_rate": random.uniform(0.0, 1.0),
            "srv_serror_rate": random.uniform(0.0, 1.0),
            "rerror_rate": random.uniform(0.0, 1.0),
            "srv_rerror_rate": random.uniform(0.0, 1.0),
            "same_srv_rate": random.uniform(0.0, 1.0),
            "diff_srv_rate": random.uniform(0.0, 1.0),
            "srv_diff_host_rate": random.uniform(0.0, 1.0),
            "dst_host_count": random.randint(1, 255),
            "dst_host_srv_count": random.randint(1, 255),
            "dst_host_same_srv_rate": random.uniform(0.0, 1.0),
            "dst_host_diff_srv_rate": random.uniform(0.0, 1.0),
            "dst_host_same_src_port_rate": random.uniform(0.0, 1.0),
            "dst_host_srv_diff_host_rate": random.uniform(0.0, 1.0),
            "dst_host_serror_rate": random.uniform(0.0, 1.0),
            "dst_host_srv_serror_rate": random.uniform(0.0, 1.0),
            "dst_host_rerror_rate": random.uniform(0.0, 1.0),
            "dst_host_srv_rerror_rate": random.uniform(0.0, 1.0),
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": src_port,
            "dst_port": dst_port,
            "attack_label": attack_label # For simulation purposes, to mark what 'type' of packet it is
        }

    def generate_packet_stream(self, num_packets=None):
        """
        Generates a continuous stream of mock packets.
        If num_packets is specified, generates that many packets and stops.
        """
        count = 0
        while True:
            packet_type = 'attack' if random.random() < 0.1 else 'normal' # 10% attack simulation
            packet = self._generate_single_packet(packet_type)
            yield packet
            count += 1
            if num_packets and count >= num_packets:
                break
            time.sleep(self.packet_interval_sec)

if __name__ == "__main__":
    # Example usage:
    generator = MockPacketGenerator()
    logger.info("Starting mock packet stream (generating 5 packets)...")
    for i, packet in enumerate(generator.generate_packet_stream(num_packets=5)):
        logger.info(f"Generated Packet {i+1}: {packet['timestamp']} - {packet['src_ip']}:{packet['src_port']} -> {packet['dst_ip']}:{packet['dst_port']} ({packet['protocol']}) - Label: {packet['attack_label']}")

