import os
from pathlib import Path
from typing import Dict, Any

import yaml
from dotenv import load_dotenv


def load_yaml_config(config_path: str = "src/configs/config.yaml") -> Dict[str, Any]:
    load_dotenv(override=False)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}
    return cfg


def get_env_or_cfg(cfg: Dict[str, Any], key_path: str, env_key: str, default: Any = None):
    env_val = os.getenv(env_key)
    if env_val is not None and env_val != "":
        return env_val
    cur: Any = cfg
    for key in key_path.split("."):
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return default
    return cur if cur is not None else default


def ensure_directories(*paths: str) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)

