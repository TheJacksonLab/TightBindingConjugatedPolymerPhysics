from pathlib import Path

import numpy as np

from tbmd.datasets import load_grid


ROOT = Path(__file__).resolve().parents[2]


def test_dataset_portable_and_matched():
    grid = load_grid(ROOT)
    csv_grid = load_grid(ROOT, format="csv")
    for kind in grid:
        np.testing.assert_allclose(grid[kind].to_numpy(float), csv_grid[kind].to_numpy(float),
                                   atol=1e-13, rtol=1e-14)
    neutral, charged = grid["neutral"], grid["charged"]
    assert len(neutral) == 2000 and len(charged) == 8000
    assert charged.groupby("surface_id").fold.nunique().max() == 1
    np.testing.assert_allclose(neutral.Ree**2, neutral.mean_Ree2)
    lookup = neutral.set_index("grid_row_id")
    np.testing.assert_allclose(charged.neutral_Ree, lookup.loc[charged.neutral_row_id, "Ree"])
