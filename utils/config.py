import os
import json
from typing import Dict, Any

def load_config(config_path: str = "config.json") -> Dict[str, Any]:
    """
    Loads a JSON configuration file.
    Returns an empty dictionary if the file does not exist.
    """
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return json.load(f)
    return {}
