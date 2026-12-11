"""Numerical cross-checks from raw DFT jobs through the simulation inputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tbmd.parameterization import (ANGLE_COLUMNS, K_COLUMNS, fit_scans, load_scans,
                                   read_scan_point, structural_parameters, validate_random)


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "01_dft_parameterization/data"


def test_raw_scan_files_match_the_scan_dataset():
    scans = load_scans(ROOT).set_index(["polymer", "state", "scan_index"])
    columns = ["energy_hartree", *ANGLE_COLUMNS]
    for state in ["neutral", "charge"]:
        folder = DATA / "raw_scans/PT" / state
        for i in range(36):
            point = read_scan_point(folder/f"{i}.out", folder/f"{i}.xyz", state)
            np.testing.assert_allclose([point[c] for c in columns],
                                       scans.loc[("PT", state, i), columns], rtol=0, atol=1e-11)
    with pytest.raises(ValueError, match="energy does not match"):
        read_scan_point(folder/"0.out", folder/"1.xyz", "charge")
    folder = DATA / "raw_scans/P34DMOT/charge"
    point = read_scan_point(folder/"11.out", folder/"11.xyz", "charge")
    np.testing.assert_allclose([point[c] for c in columns],
                               scans.loc[("P34DMOT", "charge", 11), columns], rtol=0, atol=1e-11)


def test_fits_and_structure_reproduce_the_production_inputs():
    scans = load_scans(ROOT)
    counts = scans.groupby(["polymer", "state"]).size()
    assert len(counts) == 12 and (counts == 36).all()
    fits, _ = fit_scans(scans)
    structure = structural_parameters(ROOT, include_comparison=True).set_index("polymer")
    fits = fits.set_index("polymer")
    production = json.loads((ROOT/"02_tbmd_simulation/polymer_parameters.json").read_text())["polymers"]
    for polymer, config in production.items():
        np.testing.assert_allclose(fits.loc[polymer, K_COLUMNS].to_numpy(float), config["K"],
                                   rtol=0, atol=5e-6)
        assert fits.loc[polymer, "t0"] == pytest.approx(config["t0"], rel=0, abs=5e-6)
        assert structure.loc[polymer, "inertia"] == config["inertia"]
        assert structure.loc[polymer, "Theta_d"] == pytest.approx(config["Theta_d"], rel=0, abs=1e-7)
    assert structure.loc[["P34DMT", "P34DMOT"], "inertia"].isna().all()

    _, metrics = validate_random(ROOT, scans, fits.reset_index())
    pt = metrics[metrics.polymer == "PT"].set_index("model")
    np.testing.assert_allclose(pt.loc["OPLS0+TB+", ["slope", "r2"]].to_numpy(float),
                               [0.9285318644, 0.9250699429], rtol=0, atol=1e-5)


def test_all_six_polymers_match_the_fitted_parameter_table():
    fits, _ = fit_scans(load_scans(ROOT))
    fitted = fits.set_index("polymer").sort_index()
    expected = pd.read_csv(DATA / "fit_results.csv").set_index("polymer").sort_index()
    pd.testing.assert_series_equal(fitted["usage"], expected["usage"])
    columns = fitted.columns.drop("usage")
    np.testing.assert_allclose(fitted[columns], expected[columns], atol=5e-6, rtol=0)
