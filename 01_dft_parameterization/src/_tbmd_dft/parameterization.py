"""Extract six-site ORCA scans and fit the neutral OPLS and charged TB models."""
from pathlib import Path
import re

import numpy as np
import pandas as pd
from numpy.polynomial import Chebyshev
from scipy.optimize import curve_fit

from .potentials import opls_energy


HARTREE_TO_KCAL_MOL = 627.503
ANGLE_COLUMNS = [f"phi_{i}_deg" for i in range(1, 6)]
K_COLUMNS = [f"K{i}" for i in range(1, 5)]
K_PLUS_COLUMNS = [f"K{i}_plus" for i in range(1, 5)]
TBMD_POLYMERS = ("PT", "P3MT", "P3ET", "P3MOT")
COMPARISON_POLYMERS = ("P34DMT", "P34DMOT")
# Four backbone carbons per ring, zero-based indices in each ORCA atom order.
_INNER_RINGS = [(0, 1, 2, 3), (5, 6, 7, 8), (10, 11, 12, 13), (15, 16, 17, 18)]
RINGS = {
    "neutral": [(31, 30, 29, 28), *_INNER_RINGS, (41, 38, 36, 39)],
    "charge": [(40, 38, 39, 41), *_INNER_RINGS, (30, 32, 31, 29)],
}


def read_xyz(path):
    """Return element symbols and Cartesian coordinates in Å for one XYZ frame."""
    lines = Path(path).read_text(encoding="utf-8-sig").strip().splitlines()
    count = int(lines[0])
    atoms = [line.split() for line in lines[2:]]
    if count < 1 or len(atoms) != count or any(len(row) < 4 for row in atoms):
        raise ValueError(f"Expected a single {count}-atom XYZ frame in {path}")
    coordinates = np.array([row[1:4] for row in atoms], dtype=float)
    if not np.isfinite(coordinates).all():
        raise ValueError(f"Nonfinite XYZ coordinates in {path}")
    return np.array([row[0] for row in atoms]), coordinates


def _unit_rows(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(lengths < 1e-12):
        raise ValueError("Cannot define the direction of a zero-length vector")
    return vectors / lengths


def read_scan_point(out_path, xyz_path, state):
    """Read the final converged ORCA energy and five signed ring-to-ring angles.

    The final XYZ and output must belong to the same job. The supplied
    atom numbering applies to the six studied oligomers in the stated state.
    """
    output = Path(out_path).read_bytes()
    if b"ORCA TERMINATED NORMALLY" not in output or b"THE OPTIMIZATION HAS CONVERGED" not in output:
        raise ValueError(f"Geometry optimization did not finish successfully in {out_path}")
    energies = re.findall(rb"^\s*FINAL SINGLE POINT ENERGY\s+([-+\d.eE]+)", output, re.MULTILINE)
    if not energies:
        raise ValueError(f"No final single-point energy in {out_path}")
    energy = float(energies[-1])
    if not np.isfinite(energy):
        raise ValueError(f"Nonfinite energy in {out_path}")
    with Path(xyz_path).open(encoding="utf-8-sig") as handle:
        handle.readline()
        comment = handle.readline()
    xyz_energy = re.search(r"Coordinates from ORCA-job .*?\sE\s+([-+\d.eE]+)", comment)
    if xyz_energy and not np.isclose(float(xyz_energy[1]), energy, rtol=0, atol=1e-8):
        raise ValueError(f"Final XYZ energy does not match the ORCA output for {xyz_path}")
    angles = ring_dihedrals(xyz_path, state)
    return {"energy_hartree": energy, **dict(zip(ANGLE_COLUMNS, angles))}


def ring_dihedrals(xyz_path, state):
    """Five signed angles between neighboring ring normals in the final XYZ."""
    elements, xyz = read_xyz(xyz_path)
    rings = np.asarray(RINGS[state])
    if not np.all(elements[rings] == "C"):
        raise ValueError(f"Backbone carbon atom order does not match {state} in {xyz_path}")
    a, b, c, d = xyz[rings].transpose(1, 0, 2)
    bonds = a[1:] - d[:-1]
    # Wrong neutral/charged atom order can still point to carbons at both ends.
    lengths = np.linalg.norm(bonds, axis=1)
    if np.any((lengths < 1.0) | (lengths > 2.0)):
        raise ValueError(f"Unexpected inter-ring C-C bond length in {xyz_path}")
    normals = _unit_rows(np.cross(a - b, d - c))
    cosines = np.sum(normals[:-1] * normals[1:], axis=1)
    sines = np.sum(np.cross(normals[:-1], normals[1:]) * _unit_rows(bonds), axis=1)
    return np.degrees(np.arctan2(sines, cosines))


def load_scans(repo_root):
    """Load the six neutral and six +1 scans, in the archived scan-point order."""
    return pd.read_csv(Path(repo_root) / "01_dft_parameterization/data/scans/torsional_scans.csv",
                       float_precision="round_trip")


def _opls_design(angles):
    # Each column is the hexamer energy for a unit coefficient of that harmonic.
    radians = np.deg2rad(angles)
    return np.column_stack([opls_energy(radians, k).sum(axis=1) for k in np.eye(4)])


def _fit_neutral(angles, energy, reference):
    # Preserve the bounded optimizer and its parameter layout used to obtain
    # the published coefficients. The fifth slot is an inactive legacy phase
    # parameter. The physical phase is fixed at zero for every evaluation.
    def relative_opls(bond_angles, k1, k2, k3, k4, inactive_phase):
        k = (k1, k2, k3, k4)
        radians = bond_angles / 180 * np.pi
        relative = sum(opls_energy(row, k) for row in radians)
        for ref_angle in radians[:, reference]:
            relative -= opls_energy(ref_angle, k)
        return relative

    parameters, _ = curve_fit(relative_opls, angles.T, energy, p0=(0, 0, 0, 0, 15),
                              bounds=([-100]*4 + [0], [100]*4 + [30]))
    return parameters[:4]


def _highest_orbital(angles):
    """Largest eigenvalue at unit hopping magnitude for each six-site geometry."""
    off_diagonals = np.abs(np.cos(np.deg2rad(angles)))
    n_rows, n_bonds = off_diagonals.shape
    hamiltonians = np.zeros((n_rows, n_bonds + 1, n_bonds + 1))
    i = np.arange(n_bonds)
    hamiltonians[:, i, i + 1] = hamiltonians[:, i + 1, i] = off_diagonals
    return np.linalg.eigvalsh(hamiltonians)[:, -1]


def _descriptors(k):
    """Classify stationary points on [0, pi] of U(phi) as a polynomial in cos(phi)."""
    polynomial = Chebyshev([sum(k) / 2, k[0] / 2, -k[1] / 2, k[2] / 2, -k[3] / 2])
    roots = polynomial.deriv().roots()
    interior = sorted(np.arccos(root.real) for root in roots
                      if abs(root.imag) < 1e-10 and -1 < root.real < 1)
    points = np.array([0., *interior, np.pi])
    energy = opls_energy(points, k)
    minima = np.flatnonzero((energy < np.r_[np.inf, energy[:-1]])
                            & (energy < np.r_[energy[1:], np.inf]))
    result = dict(Phi_1=np.nan, Phi_2=np.nan, Ed=np.nan, Eb=np.nan, Epi=k[0]+k[2])
    if len(minima) == 2:
        left, right = minima
        result.update(Phi_1=np.degrees(points[right]), Phi_2=np.degrees(points[left]),
                      Ed=energy[left]-energy[right], Eb=energy[left:right+1].max()-energy[right])
    return result


def fit_scans(scans):
    """Fit each polymer on its two scans and return coefficients and fitted profiles.

    Energies in each state are relative to its lowest DFT scan point. The
    neutral fit sums four OPLS harmonics over all five inter-ring angles.
    Fit the +1 residual independently to TB (negative t0 convention) and OPLS+.
    Energies and coefficients are in kcal/mol, torsions in degrees.
    """
    if scans.duplicated(["polymer", "state", "scan_index"]).any():
        raise ValueError("Scan indices must be unique for each polymer and state")
    results, profiles = [], []
    for polymer, rows in scans.groupby("polymer", sort=False):
        summary = {"polymer": polymer, "usage": "TBMD" if polymer in TBMD_POLYMERS else "comparison only"}
        for state in ("neutral", "charge"):
            frame = rows.loc[rows["state"] == state].sort_values("scan_index").copy()
            if frame.empty:
                raise ValueError(f"Missing {polymer} {state} scan")
            angles = frame[ANGLE_COLUMNS].to_numpy()
            energy = frame.energy_hartree.to_numpy() * HARTREE_TO_KCAL_MOL
            ref = energy.argmin()
            y = energy - energy[ref]
            basis = _opls_design(angles)
            design = basis - basis[ref]
            if np.linalg.matrix_rank(design) < 4:
                raise ValueError(f"Cannot identify four harmonics in {polymer} {state}")
            frame["dft_relative"] = y
            if state == "neutral":
                neutral_k = _fit_neutral(angles, y, ref)
                frame["opls0_relative"] = design @ neutral_k
                summary.update(zip(K_COLUMNS, neutral_k))
                summary.update(_descriptors(neutral_k))
                summary["neutral_rmse"] = np.sqrt(np.mean((frame.opls0_relative - y) ** 2))
            else:
                frame["opls0_relative"] = design @ neutral_k
                residual = y - frame.opls0_relative.to_numpy()
                k = np.linalg.lstsq(design, residual, rcond=None)[0]
                orbital = _highest_orbital(angles)
                hopping_design = orbital - orbital[ref]
                denominator = hopping_design @ hopping_design
                if denominator < 1e-15:
                    raise ValueError(f"Cannot identify an electronic coupling for {polymer}")
                t0 = min(0., (hopping_design @ residual) / denominator)
                frame["tb_total"] = frame.opls0_relative + t0 * hopping_design
                frame["opls_total"] = frame.opls0_relative + design @ k
                summary.update(zip(K_PLUS_COLUMNS, k))
                summary["t0"] = t0
                summary["charge_tb_rmse"] = np.sqrt(np.mean((frame.tb_total - y) ** 2))
                summary["charge_opls_rmse"] = np.sqrt(np.mean((frame.opls_total - y) ** 2))
            profiles.append(frame)
        results.append(summary)
    return pd.DataFrame(results), pd.concat(profiles, ignore_index=True)


def structural_parameters(repo_root, include_comparison=False):
    """Use neutral fragments for I and the central +1 rings for Theta_d.

    'inertia' is the value used by a production simulation. For the optional
    comparison-only polymers only the calculated and rounded values are given.
    """
    structures = Path(repo_root) / "01_dft_parameterization/data/structures"
    masses = {"H": 1.008, "C": 12.011, "O": 15.999, "S": 32.06}
    rows = []
    polymers = TBMD_POLYMERS + COMPARISON_POLYMERS if include_comparison else TBMD_POLYMERS
    for polymer in polymers:
        elements, xyz = read_xyz(structures / polymer / "neutral_inertia_fragment.xyz")
        # The original axis passes through fragment atom 0 and is parallel to
        # the line between the midpoints of atom pairs (0,1) and (6,4).
        direction = _unit_rows((xyz[6] + xyz[4]) - (xyz[0] + xyz[1]))
        perpendicular = np.cross(xyz - xyz[0], direction)
        inertia = 2390.1 * np.dot([masses[s] for s in elements], (perpendicular ** 2).sum(axis=1))
        _, xyz = read_xyz(structures / polymer / "charged_hexamer.xyz")
        a, b, c, d = xyz[[[3, 5, 8, 10], [8, 10, 13, 15]]].transpose(1, 0, 2)
        cos_theta = (_unit_rows(a-b) * _unit_rows(d-c)).sum(axis=1)
        angles = np.degrees(np.arccos(np.clip(cos_theta, -1., 1.)))
        rounded = int(round(inertia, -3))
        rows.append(dict(polymer=polymer, inertia_unrounded=inertia, inertia_rounded=rounded,
                         inertia=rounded if polymer in TBMD_POLYMERS else np.nan,
                         Theta_d=np.mean(np.round(angles, 6))))
    return pd.DataFrame(rows)


def validate_random(repo_root, scans, summary):
    """Apply scan-fitted coefficients to separate random +1 geometries.

    DFT and model energies use the reference geometry from the charged scan.
    Slope, intercept, R² and MAE describe the line relating model to DFT
    energies. Direct model errors in kcal/mol are reported separately.
    """
    path = Path(repo_root) / "01_dft_parameterization/data/validation/random_conformers.csv"
    random = pd.read_csv(path, float_precision="round_trip")
    selected = summary.set_index("polymer")
    groups, metrics = [], []
    for polymer, frame in random.groupby("polymer", sort=False):
        if polymer not in selected.index:
            continue
        k = selected.loc[polymer]
        charged = scans.loc[(scans.polymer == polymer) & (scans.state == "charge")]
        ref = charged.loc[charged.energy_hartree.idxmin()]
        angles = np.vstack([ref[ANGLE_COLUMNS].to_numpy(float), frame[ANGLE_COLUMNS].to_numpy()])
        design = _opls_design(angles)
        design = design[1:] - design[0]
        orbital = _highest_orbital(angles)
        frame = frame.copy()
        frame["dft_relative"] = (frame.energy_hartree - ref.energy_hartree) * HARTREE_TO_KCAL_MOL
        base = design @ k[K_COLUMNS].to_numpy(float)
        frame["opls_total"] = base + design @ k[K_PLUS_COLUMNS].to_numpy(float)
        frame["tb_total"] = base + k.t0 * (orbital[1:] - orbital[0])
        groups.append(frame)
        x = frame.dft_relative.to_numpy()
        for model, col in [("OPLS0+TB+", "tb_total"), ("OPLS0+OPLS+", "opls_total")]:
            y = frame[col].to_numpy()
            slope, intercept = np.polyfit(x, y, 1)
            error = y - (slope*x + intercept)
            metrics.append(dict(polymer=polymer, model=model, slope=slope, intercept=intercept,
                                r2=1 - (error @ error) / np.sum((y - y.mean())**2),
                                mae=np.mean(np.abs(error)), direct_mae=np.mean(np.abs(y-x))))
    return (pd.concat(groups, ignore_index=True) if groups else random.iloc[:0].copy(),
            pd.DataFrame(metrics))
