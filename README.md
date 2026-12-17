# Molecular Controls of Doping-Induced Chain Stiffness in Conjugated Polymers

This repository provides the code and data supporting the manuscript *Molecular Controls of Doping-Induced Chain Stiffness in Conjugated Polymers*. It contains density functional theory (DFT) torsional scans and fitting scripts, a tight-binding molecular dynamics (TBMD) driver with trajectory analysis, and the parameter-grid dataset and notebook for partial least squares (PLS) regression.

Manuscript DOI: [10.1021/acs.jpclett.6c03812](https://doi.org/10.1021/acs.jpclett.6c03812).

## Study workflow

| Section | Notebook | Files |
|---|---|---|
| [1. DFT parameterization](01_dft_parameterization/) | [Fit torsional scans](01_dft_parameterization/01_dft_based_parameterization.ipynb) | [ORCA files, scans, and fitted parameters](01_dft_parameterization/data/) for the PT example and six-polymer comparison. Includes [job preparation](01_dft_parameterization/prepare_pt_jobs.py) and [parameter fitting](01_dft_parameterization/src/_tbmd_dft/parameterization.py). |
| [2. TBMD simulation and trajectory analysis](02_tbmd_simulation/) | [Run MD or MD+MC and analyze trajectories](02_tbmd_simulation/02_tbmd_simulation_driver.ipynb) | The [simulation code](02_tbmd_simulation/src/tbmd/simulation.py) accepts the [four polymer parameter sets](02_tbmd_simulation/polymer_parameters.json) or grid descriptors. The trajectories yield [six chain properties](02_tbmd_simulation/src/tbmd/analysis.py) and the [dihedral autocorrelation function C₁](02_tbmd_simulation/src/tbmd/relaxation.py). |
| [3. PLS analysis of the parameter grid](03_grid_pls/) | [Fit and validate the 18 PLS models](03_grid_pls/03_pls_analysis_in_parameter_grid.ipynb) | The [grid](03_grid_pls/grid/) includes neutral, charged, and matched response data in CSV and NumPy formats. The [PLS code](03_grid_pls/src/_tbmd_pls/), [settings](03_grid_pls/final_pls_settings.json), [robustness results](03_grid_pls/robustness/), and [final fits](03_grid_pls/final_analysis/) accompany the notebook. |

## Getting started

Run the following commands from the repository root, then open a notebook in JupyterLab.

```bash
conda env create -f environment.yml
conda activate tbmd-polymer-pls
python -m pip install --no-deps -e .
jupyter lab
```

Notebook 1 uses the supplied DFT outputs. Running new quantum calculations
requires ORCA. Notebook 2 starts with a short demonstration and includes
editable production settings. Notebook 3 reads the supplied grid directly.

## Recomputing results

```bash
python 03_grid_pls/run_analysis.py robustness
python 03_grid_pls/run_analysis.py final
python 03_grid_pls/tools/verify_study.py
python -m pytest
```

Each section contains its source code and tests. New calculations write to
that section’s local `outputs/` directory. The verification command checks
the supplied DFT data, fitted models, and notebooks.
