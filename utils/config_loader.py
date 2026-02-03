import yaml
import os
from easydict import EasyDict as edict

def load_config(config_path):
    """
    Load YAML config file and return an EasyDict object.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
        
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    return edict(config)

def get_abs_path(rel_path, base_dir):
    """
    Convert relative path to absolute path based on base_dir.
    """
    if os.path.isabs(rel_path):
        return rel_path
    return os.path.join(base_dir, rel_path)

def resolve_all_paths(cfg, config_dir):
    """
    Recursively look for keys containing 'path', 'root', 'file', 'dir' 
    and resolve them relative to config_dir.
    """
    for key, val in cfg.items():
        if isinstance(val, dict):
            resolve_all_paths(val, config_dir)
        elif isinstance(val, str) and any(k in key.lower() for k in ['path', 'root', 'file', 'dir', 'checkpoint']):
            # It looks like a path
            if not val.startswith("http") and not val.startswith("torch hub"):
                 cfg[key] = get_abs_path(val, config_dir)
    return cfg
