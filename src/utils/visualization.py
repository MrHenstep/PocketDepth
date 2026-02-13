import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

def save_depth_viz(depth: np.ndarray, path: str, vmin: Optional[float]=None, vmax: Optional[float]=None, cmap: str='plasma'):
    """Save a colormapped visualization of a depth map."""
    plt.figure(figsize=(6, 4))
    plt.axis('off')
    plt.imshow(depth, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(fraction=0.03, pad=0.04)
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight', pad_inches=0)
    plt.close()

def show_depth_viz(depth: np.ndarray, vmin: Optional[float]=None, vmax: Optional[float]=None, cmap: str='plasma'):
    """Display a colormapped visualization of a depth map (for interactive use)."""
    plt.figure(figsize=(6, 4))
    plt.axis('off')
    plt.imshow(depth, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(fraction=0.03, pad=0.04)
    plt.tight_layout()
    plt.show()
