import logging
import os
from functools import wraps

def setup_logging(name='ids_system', level=logging.INFO):
    """
    Sets up basic logging for the application.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Prevent adding multiple handlers if function is called multiple times
    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

        # Console handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        # Optional: File handler
        # log_file = os.getenv('LOG_FILE', 'ids_system.log')
        # fh = logging.FileHandler(log_file)
        # fh.setFormatter(formatter)
        # logger.addHandler(fh)
    return logger

class Singleton(type):
    """
    Singleton metaclass for ensuring only one instance of a class exists.
    """
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]

# Example usage for a class:
# class MyClass(metaclass=Singleton):
#     pass
