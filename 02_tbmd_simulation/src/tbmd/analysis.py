"""Six manuscript properties from a trajectory of unit orientations.

Distances use the unit repeat-to-repeat bond length unless scaled explicitly.
Spatial fits and segment counting follow the legacy ReadOut implementation.
"""
from dataclasses import dataclass
import warnings
import numpy as np
from scipy.optimize import curve_fit, OptimizeWarning

PROPERTIES = ['lambda_c', 'l', 'm', 'lambda_p', 'Ree', 'Rg']


@dataclass(frozen=True)
class AnalysisSettings:
    discard_frames: int = 1000
    theta_d_deg: float = 151.319999
    segment_cutoff_deg: float = 30.0
    lambda_c_fit_points: int = 24
    lambda_p_fit_points: int = 12
    bond_length: float = 1.0


def build_positions(theta, theta_d_deg, bond_length=1.0):
    """Legacy chain reconstruction, vectorized over all retained frames."""
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    nf, n = theta.shape
    a = np.deg2rad((180-theta_d_deg)/2)
    pos = np.zeros((nf, n, 3))
    bonds = np.zeros((n-1, 3))
    bonds[:, 0] = np.cos(a)*bond_length
    bonds[:, 1] = (-1.)**np.arange(1, n)*np.sin(a)*bond_length
    pos[:, 1:] = np.cumsum(bonds, axis=0)
    for i in range(1, n):
        axis = pos[:, i]-pos[:, i-1]
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        v = pos[:, i:]-pos[:, i-1:i]
        angle = -(theta[:, i]-theta[:, i-1]-np.pi)
        c, s = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
        rotated = v*c + np.cross(axis[:, None], v)*s
        rotated += axis[:, None]*np.sum(axis[:, None]*v, axis=2)[:, :, None]*(1-c)
        pos[:, i:] = rotated+pos[:, i-1:i]
    return pos


def _fit_length(x, values, kind):
    fun = (lambda s, L: .5*np.exp(-s/L)+.5) if kind == 'lambda_c' else (lambda s, L: np.exp(-s/L))
    # Keep the manuscript fitting conventions: bounded lambda_c, unconstrained lambda_p.
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter('always', OptimizeWarning)
        kw = {'bounds': ([1e-8], [np.inf])} if kind == 'lambda_c' else {}
        try:
            p, covariance = curve_fit(fun, x, values, **kw)
            length = float(p[0])
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            return np.nan, {'status': 'failed', 'message': str(exc)}
    residual = values-fun(x, length)
    return length, {'status': 'ok' if np.isfinite(length) and length > 0 else 'invalid_length',
                    'fit_rmse': float(np.sqrt(np.mean(residual**2))),
                    'warnings': [str(w.message) for w in records],
                    'fit_points': len(x)}


def analyze_trajectory(data, settings=None):
    cfg = settings or AnalysisSettings()
    theta = np.asarray(data['theta'], dtype=float)
    if theta.ndim != 2 or theta.shape[1] < 4 or not np.isfinite(theta).all():
        raise ValueError('Require finite theta with at least four repeat units.')
    if not isinstance(cfg.discard_frames, (int, np.integer)) or not 0 <= cfg.discard_frames < len(theta):
        raise ValueError('discard_frames must leave at least one frame.')
    if not (0 < cfg.theta_d_deg <= 180 and 0 < cfg.segment_cutoff_deg < 90 and cfg.bond_length > 0):
        raise ValueError('Invalid geometry or segment cutoff.')
    if min(cfg.lambda_c_fit_points, cfg.lambda_p_fit_points) < 2:
        raise ValueError('Each correlation fit needs at least two separation points.')
    theta = theta[cfg.discard_frames:]
    nf, n = theta.shape
    spatial = np.array([np.mean(np.cos(theta[:, s:]-theta[:, :n-s])**2) for s in range(n)])
    nc = min(cfg.lambda_c_fit_points, n)
    lc, dc = _fit_length(np.arange(nc), spatial[:nc], 'lambda_c')
    phi = (np.diff(theta, axis=1)+np.pi)%(2*np.pi)-np.pi
    cut = np.deg2rad(cfg.segment_cutoff_deg)
    broken = ~((np.abs(phi) < cut) | (np.pi-np.abs(phi) < cut))
    m = float(broken.sum(axis=1).mean())
    # Pooled segment mean, not mean of per-frame segment means.
    ell = float(n*nf/(nf+broken.sum()))
    pos = build_positions(theta, cfg.theta_d_deg, cfg.bond_length)
    tangents = np.diff(pos, axis=1)/cfg.bond_length
    nt = n-1
    tangent_acf = np.array([np.mean(np.sum(tangents[:, s:]*tangents[:, :nt-s], axis=2)) for s in range(nt)])
    npfit = min(cfg.lambda_p_fit_points, nt)
    lp_units, dp = _fit_length(np.arange(npfit), tangent_acf[:npfit], 'lambda_p')
    rg2 = np.sum((pos-pos.mean(axis=1, keepdims=True))**2, axis=2).mean(axis=1)
    ree2 = np.sum((pos[:, -1]-pos[:, 0])**2, axis=1)
    result = dict(lambda_c=lc, l=ell, m=m, lambda_p=lp_units*cfg.bond_length,
                  Ree=float(np.sqrt(ree2.mean())), Rg=float(np.sqrt(rg2.mean())),
                  mean_Ree2=float(ree2.mean()), mean_Rg2=float(rg2.mean()),
                  retained_frames=nf, spatial_correlation=spatial, tangent_correlation=tangent_acf,
                  diagnostics={'lambda_c': dc, 'lambda_p': dp})
    for name in ['Ne', 'mu']:
        if name in data:
            result['mean_'+name] = float(np.asarray(data[name])[cfg.discard_frames:].mean())
    return result


def summarize_replicates(results):
    """Match the stored grid convention: sqrt(mean replicate Ree2).

    Rg is the arithmetic mean of replicate RMS Rg values, as in the legacy
    collected dataset; equal weighting applies to all replicates. Preserve
    replicate values rather than presenting their scatter as a confidence interval.
    """
    import pandas as pd
    rows = pd.DataFrame([{k: r[k] for k in PROPERTIES+['mean_Ree2', 'mean_Rg2']} for r in results])
    if rows.empty or not np.isfinite(rows.to_numpy()).all() or (rows[PROPERTIES] < 0).any().any():
        raise ValueError('Replicate properties must be finite and physically valid.')
    mean = rows[PROPERTIES].mean()
    mean['Ree'] = np.sqrt(rows.mean_Ree2.mean())
    return rows, pd.DataFrame({'value': mean, 'replicate_sd': rows[PROPERTIES].std(ddof=1)})
