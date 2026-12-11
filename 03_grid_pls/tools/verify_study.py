"""Verify the archived DFT inputs, PLS results, and three executed notebooks."""
from pathlib import Path
import os
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
SECTION = ROOT / '03_grid_pls'
os.environ.setdefault('MPLCONFIGDIR',str(SECTION / 'outputs/mplconfig'))
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[key]='1'
for section in ('01_dft_parameterization', '02_tbmd_simulation', '03_grid_pls'):
    sys.path.insert(0, str(ROOT / section / 'src'))


def verify_parameterization():
    import numpy as np
    from tbmd.datasets import sha256
    from tbmd.parameterization import ANGLE_COLUMNS, load_scans, read_scan_point

    folder = ROOT / '01_dft_parameterization/data'
    metadata = json.loads((folder / 'source_files.json').read_text())
    entries = metadata['files']
    recorded = {row['path'] for row in entries}
    if not entries or len(recorded) != len(entries):
        raise AssertionError('Missing or duplicate entries in the ORCA source manifest')
    for row in entries:
        source = folder / row['path']
        if source.stat().st_size != row['bytes'] or sha256(source) != row['sha256']:
            raise AssertionError(f'ORCA file does not match its checksum: {source}')

    scans = load_scans(ROOT).set_index(['polymer', 'state', 'scan_index']).sort_index()
    families = {'PT', 'P3MT', 'P3ET', 'P3MOT', 'P34DMT', 'P34DMOT'}
    expected = {(p, s, i) for p in families for s in ['neutral', 'charge'] for i in range(36)}
    if scans.index.has_duplicates or set(scans.index) != expected:
        raise AssertionError('Expected 36 neutral and 36 charged scan points for each of six polymers')
    for state in ['neutral', 'charge']:
        raw = folder / 'raw_scans/PT' / state
        for i in range(36):
            result = read_scan_point(raw / f'{i}.out', raw / f'{i}.xyz', state)
            row = scans.loc[('PT', state, i)]
            for key in ['energy_hartree', *ANGLE_COLUMNS]:
                np.testing.assert_allclose(result[key], row[key], atol=1e-9, rtol=0)
    print(f'PARAMETERIZATION: verified {len(entries)} archived files and 72 raw PT scan points.')


def main():
    verify_parameterization()
    from tbmd.verification import verify_final,verify_robustness
    reports = SECTION / 'outputs/verification'
    print(json.dumps(verify_final(ROOT, SECTION/'final_analysis', report_dir=reports/'final_analysis'),indent=2))
    print(json.dumps(verify_robustness(ROOT, SECTION/'robustness', report_dir=reports/'robustness'),indent=2))
    from tbmd.sensitivity import verify_coefficient_sensitivity
    print(json.dumps(verify_coefficient_sensitivity(ROOT, SECTION/'robustness', report_dir=reports/'robustness'),indent=2))
    import nbformat
    notebooks = sorted(ROOT.glob('[0-9][0-9]_*/*.ipynb'))
    expected = ['01_dft_parameterization/01_dft_based_parameterization.ipynb',
                '02_tbmd_simulation/02_tbmd_simulation_driver.ipynb',
                '03_grid_pls/03_pls_analysis_in_parameter_grid.ipynb']
    if [p.relative_to(ROOT).as_posix() for p in notebooks] != expected:
        raise AssertionError(f'Expected these three notebook entry points: {expected}')
    for p in notebooks:
        nb=nbformat.read(p,as_version=4);nbformat.validate(nb)
        if any(c.execution_count is None for c in nb.cells if c.cell_type == 'code' and c.source.strip()):
            raise AssertionError(f'Notebook has unexecuted cells: {p.name}')
        if any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.get('outputs',[])):
            raise AssertionError(f'Notebook contains errors: {p.name}')
        print('NOTEBOOK',p.name,'valid')


if __name__=='__main__': main()
