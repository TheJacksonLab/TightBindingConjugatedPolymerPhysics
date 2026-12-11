"""TBMD simulation and polymer parameter-grid analysis.

Imports have no simulation or file-writing side effects.
"""
from importlib.util import find_spec

# The DFT and PLS modules share the tbmd import namespace with the simulator.
for _section in ("_tbmd_dft", "_tbmd_pls"):
    _spec = find_spec(_section)
    if _spec is not None:
        __path__.extend(_spec.submodule_search_locations)

__version__ = "0.1.0"
