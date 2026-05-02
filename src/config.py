import yaml
import os
import logging

from src.utils.common import setup_logging, Singleton

logger = setup_logging(__name__)

class ConfigManager(metaclass=Singleton):
    """
    Manages application configurations loaded from YAML files.
    Supports environment-specific overrides.
    """
    def __init__(self, config_dir='configs', default_config='config.yaml'):
        self._config = {}
        self.config_dir = config_dir
        self.default_config = default_config
        self._load_config()

    def _load_config(self):
        """
        Loads the default configuration and applies environment-specific overrides.
        """
        base_path = os.path.join(os.path.dirname(__file__), '..', self.config_dir)
        default_config_path = os.path.join(base_path, self.default_config)

        if not os.path.exists(default_config_path):
            logger.error(f"Default config file not found: {default_config_path}")
            return

        with open(default_config_path, 'r') as f:
            self._config = yaml.safe_load(f)

        env = os.getenv('APP_ENV', 'development').lower()
        env_config_file = f"{env}_config.yaml"
        env_config_path = os.path.join(base_path, env_config_file)

        if os.path.exists(env_config_path):
            logger.info(f"Loading environment-specific configuration from: {env_config_path}")
            with open(env_config_path, 'r') as f:
                env_config = yaml.safe_load(f)
                self._config.update(env_config)
        else:
            logger.info(f"No environment-specific config found for APP_ENV='{env}' at {env_config_path}")

        logger.info("Configuration loaded successfully.")

    def get(self, key, default=None):
        """
        Retrieves a configuration value by key. Supports nested keys using dot notation.
        E.g., get('database.host')
        """
        keys = key.split('.')
        val = self._config
        try:
            for k in keys:
                val = val[k]
            return val
        except KeyError:
            if default is not None:
                return default
            logger.warning(f"Configuration key '{key}' not found, returning default value.")
            return default

    def reload(self):
        """
        Reloads the configuration from files.
        """
        self._load_config()

# Ensure a default config file exists for initial load
# This will be created in the `configs` directory in the next step.
