"""Portable, non-pickled trajectory storage."""
from pathlib import Path
import json
import numpy as np


def save_trajectory(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix != '.npz':
        raise ValueError('Use a .npz trajectory filename.')
    arrays = {k: np.asarray(v) for k, v in data.items() if k != 'params'}
    arrays['metadata_json'] = np.array(json.dumps(data['params'], allow_nan=False))
    np.savez_compressed(path, **arrays)
    return path


def load_trajectory(path, *, trusted_legacy=False):
    """Legacy .npy dictionaries require an explicit trust opt-in."""
    path = Path(path)
    if path.suffix == '.npy':
        if not trusted_legacy:
            raise ValueError('Pickled legacy trajectories require trusted_legacy=True.')
        return np.load(path, allow_pickle=True).item()
    with np.load(path, allow_pickle=False) as archive:
        result = {k: archive[k].copy() for k in archive.files if k != 'metadata_json'}
        result['params'] = json.loads(str(archive['metadata_json']))
    return result
