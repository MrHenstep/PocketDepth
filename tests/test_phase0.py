import numpy as np
import tempfile
import os
from src.config.config_loader import Config
from src.utils import io, visualization

def test_config_loader():
    cfg = Config('configs/example_config.yaml')
    assert cfg['experiment_name'] == 'test_run'
    assert cfg['model']['name'] == 'dummy_model'
    assert cfg.get('nonexistent', 123) == 123

def test_depth_io_and_viz():
    arr = np.linspace(0, 10, 100).reshape(10, 10).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmpdir:
        png_path = os.path.join(tmpdir, 'depth.png')
        npy_path = os.path.join(tmpdir, 'depth.npy')
        viz_path = os.path.join(tmpdir, 'depth_viz.png')
        # Save/load PNG
        io.save_depth_png(arr, png_path)
        arr2 = io.load_depth_png(png_path)
        assert np.allclose(arr, arr2, atol=0.001)
        # Save/load npy
        io.save_npy(arr, npy_path)
        arr3 = io.load_npy(npy_path)
        assert np.allclose(arr, arr3)
        # Save visualization
        visualization.save_depth_viz(arr, viz_path)
        assert os.path.exists(viz_path)
