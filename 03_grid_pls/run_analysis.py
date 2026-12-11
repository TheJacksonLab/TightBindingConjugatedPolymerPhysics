"""Run final PLS or unified robustness tests from any working directory."""
from pathlib import Path
import os
import sys
import argparse

SECTION = Path(__file__).resolve().parent
ROOT = SECTION.parent
os.environ.setdefault('MPLCONFIGDIR',str(SECTION/'outputs/mplconfig'))
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
sys.path[:0] = [str(path) for path in sorted(ROOT.glob("0[1-3]_*/src"))]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['final','robustness'])
    parser.add_argument('--destination',type=Path,default=None)
    parser.add_argument('--force',action='store_true',help='Recompute robustness case checkpoints.')
    args=parser.parse_args()
    if args.mode=='final':
        from tbmd.workflows import run_final_analysis
        run_final_analysis(ROOT,args.destination)
    else:
        from tbmd.robustness import run_robustness
        run_robustness(ROOT,args.destination,args.force)
        from tbmd.sensitivity import run_coefficient_sensitivity
        run_coefficient_sensitivity(ROOT,args.destination or SECTION/'outputs/robustness')


if __name__=='__main__': main()
