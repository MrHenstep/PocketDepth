import numpy as np
from PIL import Image
from pathlib import Path
from typing import Union

def save_depth_png(depth: np.ndarray, path: Union[str, Path]):
    """Save a depth map as 16-bit PNG (expects depth in meters, float32)."""
    arr = np.clip(depth, 0, np.iinfo(np.uint16).max)
    arr = (arr * 1000).astype(np.uint16)  # e.g. 1.23m -> 1230
    Image.fromarray(arr).save(str(path))

def load_depth_png(path: Union[str, Path]) -> np.ndarray:
    """Load a 16-bit PNG depth map and return as float32 meters."""
    arr = np.array(Image.open(str(path)))
    return arr.astype(np.float32) / 1000.0

def save_npy(arr: np.ndarray, path: Union[str, Path]):
    np.save(str(path), arr)

def load_npy(path: Union[str, Path]) -> np.ndarray:
    return np.load(str(path))
