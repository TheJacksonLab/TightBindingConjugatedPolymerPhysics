"""Dihedral C1 time ACF, averaged over units or paired from both chain ends."""
import numpy as np
from scipy.fft import fft, ifft, next_fast_len


def dihedral_c1(theta, *, discard_frames=0, max_lag=None, frame_interval=1.0):
    """Uncentered <cos(phi(t+lag)-phi(t))>; no C2 or automatic relaxation fit.

    max_lag is the largest INCLUDED lag. Both ends of each lag are divided
    by their actual number of time origins. FFT evaluates the same definition
    as the direct legacy loop, without wrapping the time axis.
    """
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 2 or theta.shape[1] < 2 or not np.isfinite(theta).all():
        raise ValueError('theta must be finite, with shape (frames, units>=2).')
    if not isinstance(discard_frames, (int, np.integer)) or not 0 <= discard_frames < len(theta):
        raise ValueError('discard_frames must leave at least one frame.')
    phi = np.diff(theta[discard_frames:], axis=1)
    n, nbond = phi.shape
    if max_lag is None:
        max_lag = n - 1
    if not isinstance(max_lag, (int, np.integer)) or not 0 <= max_lag < n:
        raise ValueError('max_lag must be between 0 and retained_frames-1.')
    if not np.isfinite(frame_interval) or frame_interval <= 0:
        raise ValueError('frame_interval must be positive.')
    z = np.exp(1j * phi)
    f = fft(z, n=next_fast_len(2*n-1), axis=0)
    corr = ifft(f.conj()*f, axis=0).real[:max_lag+1]
    corr /= (n - np.arange(max_lag+1))[:, None]
    groups = [(i, nbond-1-i) for i in range((nbond+1)//2)]
    position = np.array([corr[:, sorted(set(pair))].mean(axis=1) for pair in groups])
    return {'lag': np.arange(max_lag+1),
            'time': np.arange(max_lag+1)*frame_interval,
            'c1': corr.mean(axis=1), 'position_c1': position,
            'position_pairs': np.asarray(groups), 'time_origin_count': n-np.arange(max_lag+1)}
