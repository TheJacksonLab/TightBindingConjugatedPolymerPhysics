"""Prepare ORCA jobs for the neutral and singly charged PT hexamer.

From the repository root, run

    python 01_dft_parameterization/prepare_pt_jobs.py neutral optimization
    python 01_dft_parameterization/prepare_pt_jobs.py neutral scan

Use --geometry to generate scan inputs from a new optimization with the same
atom order. Jobs are written to 01_dft_parameterization/outputs/dft_example.
"""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

SECTION = Path(__file__).resolve().parent
ROOT = SECTION.parent
sys.path[:0] = [str(path) for path in sorted(ROOT.glob("0[1-3]_*/src"))]
from tbmd.parameterization import read_xyz

PT_EXAMPLES = SECTION / "data/orca_examples/PT"
SCAN_ANGLES = range(-180, 180, 10)
CENTRAL_TORSION = (9, 8, 10, 14)  # zero-based S-C-C-S atom indices

# Atom indices on the atom-9 side of the central bond in the archived PT
# inputs. The two states have different atom orderings in the terminal ring.
# The pivot carbon (8) lies on the axis and can keep its original position.
MOVING_ATOMS = {
    "neutral": [0, 1, 2, 3, 4, 5, 6, 7, 9, 20, 21, 22, 23, 28, 29, 30, 31, 32, 33, 34, 35],
    "charge": [0, 1, 2, 3, 4, 5, 6, 7, 9, 20, 21, 22, 23, 36, 37, 38, 39, 40, 41, 42, 43],
}


def central_torsion_deg(coordinates):
    """Signed S-C-C-S angle in the convention used to prepare the scan."""
    a, b, c, d = coordinates[list(CENTRAL_TORSION)]
    axis = (c - b) / np.linalg.norm(c - b)
    first = np.cross(b - a, axis)
    second = np.cross(axis, d - c)
    return np.degrees(np.arctan2(np.dot(np.cross(first, second), axis),
                                 np.dot(first, second)))


def rotated_coordinates(coordinates, state, target_deg):
    """Rotate the appropriate half-chain rigidly about the central C-C bond."""
    _, j, k, _ = CENTRAL_TORSION
    axis = coordinates[k] - coordinates[j]
    axis /= np.linalg.norm(axis)
    delta = np.deg2rad(target_deg - central_torsion_deg(coordinates))
    moving = MOVING_ATOMS[state]
    rotated = coordinates.copy()
    rotated[moving] = (Rotation.from_rotvec(-delta * axis)
                       .apply(coordinates[moving] - coordinates[j]) + coordinates[j])
    return rotated


def write_job_files(folder, files):
    """Allow an identical repeat and preserve previously prepared inputs."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        target = folder / name
        if target.exists() and target.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Different input exists at {target}. Choose a new --output directory.")
    for name, text in files.items():
        target = folder / name
        if not target.exists():
            target.write_text(text, encoding="utf-8", newline="\n")


def prepare_jobs(state, stage, output, geometry=None):
    """Stage one optimization or 36 constrained optimizations for a PT state."""
    template_dir = PT_EXAMPLES / state / stage
    destination = Path(output) / state / stage
    if stage == "optimization":
        if geometry is not None:
            raise ValueError("--geometry applies to the scan stage.")
        xyz_name = "02.xyz" if state == "neutral" else "6p.xyz"
        files = {name: (template_dir / name).read_text(encoding="utf-8")
                 for name in ("geoopt.in", xyz_name)}
        write_job_files(destination, files)
        return destination

    reference = PT_EXAMPLES / state / "optimization/geo_opt.xyz"
    labels, coordinates = read_xyz(geometry or reference)
    if geometry is not None and not np.array_equal(labels, read_xyz(reference)[0]):
        raise ValueError("The replacement geometry must use the example's atom ordering.")
    template = (template_dir / "scan.in").read_text(encoding="utf-8")
    for index, angle in enumerate(SCAN_ANGLES):
        rotated = rotated_coordinates(coordinates, state, angle)
        atom_lines = [f"{atom:2s} {x: .10f} {y: .10f} {z: .10f}"
                      for atom, (x, y, z) in zip(labels, rotated, strict=True)]
        xyz_name = f"{index}.xyz"
        xyz = "\n".join([str(len(labels)), f"PT {state} S-C-C-S {angle} degrees", *atom_lines]) + "\n"
        write_job_files(destination / str(index), {
            "scan.in": template.replace(" 0.xyz", f" {xyz_name}"),
            xyz_name: xyz,
        })
    return destination


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("state", choices=("neutral", "charge"))
    parser.add_argument("stage", choices=("optimization", "scan"))
    parser.add_argument("--geometry", type=Path, help="Optimized XYZ in the selected state's atom order")
    parser.add_argument("--output", type=Path, default=SECTION / "outputs/dft_example")
    args = parser.parse_args()
    print(prepare_jobs(args.state, args.stage, args.output, args.geometry))
