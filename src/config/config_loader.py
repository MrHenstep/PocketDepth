import yaml
from pathlib import Path
from typing import Any, Dict, Optional

class Config:
    """
    Simple config object that loads YAML and exposes dict-like access.
    """
    def __init__(self, config_path: str):
        self._config_path = Path(config_path)
        with open(self._config_path, 'r') as f:
            self._data = yaml.safe_load(f)

    def get(self, key: str, default: Optional[Any] = None) -> Any:
        return self._data.get(key, default)

    def __getitem__(self, key):
        return self._data[key]

    def __contains__(self, key):
        return key in self._data

    def as_dict(self) -> Dict[str, Any]:
        return dict(self._data)

    def __repr__(self):
        return f"Config({self._config_path})"
