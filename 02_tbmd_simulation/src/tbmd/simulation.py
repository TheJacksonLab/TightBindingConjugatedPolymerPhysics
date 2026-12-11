"""Configurable legacy TBMD: fixed-Ne pre-run, then fixed-mu production."""
from dataclasses import dataclass, asdict
from collections import namedtuple
from pathlib import Path
import json
import numpy as np
from numba import njit
from . import _kernels as kernels
from .trajectory import save_trajectory

KernelParameters = namedtuple('KernelParameters', 'n t0 epsilon inertia dt gamma alpha K shift')


@dataclass(frozen=True)
class SimulationSettings:
    n_units: int = 24
    temperature_K: float = 300.0
    t0: float = -30.32904597
    K: tuple = (.74216070, 1.63574731, .14126543, -.84644792)
    inertia: float = 245000.0
    dt: float = 1.0
    gamma: float = .001
    epsilon: float = 0.0
    initial_mode: int = 2
    input_mu: float = 80.0
    target_Ne: float | None = None
    ne_steps: int = 500000
    ne_avg_start: int = 100000
    ne_avg_step: int = 1000
    production_steps: int = 10000000
    record_step: int = 1000
    record_start: int = 0
    mc_attempts: int = 0
    seed: int = 20261004
    descriptor_inputs: dict | None = None

    def validate(self):
        integer_positive = ['n_units', 'production_steps', 'record_step', 'ne_avg_step']
        integer_nonnegative = ['ne_steps', 'ne_avg_start', 'record_start', 'mc_attempts', 'seed']
        for name in integer_positive+integer_nonnegative:
            v = getattr(self, name)
            if not isinstance(v, (int, np.integer)) or v < (1 if name in integer_positive else 0):
                raise ValueError(f'Invalid integer setting {name}: {v}')
        if self.n_units < 4 or self.seed >= 2**32:
            raise ValueError('Require n_units>=4 and a uint32 seed.')
        if not 0 <= self.record_start < self.production_steps:
            raise ValueError('record_start is a production STEP index, and must leave saved frames.')
        if not np.isfinite([self.temperature_K, self.inertia, self.dt, self.gamma, self.t0,
                            self.epsilon, self.input_mu]).all():
            raise ValueError('Simulation parameters must be finite.')
        if min(self.temperature_K, self.inertia, self.dt, self.gamma) <= 0:
            raise ValueError('Require positive temperature, inertia, dt and gamma.')
        if len(self.K) != 4 or not np.isfinite(self.K).all():
            raise ValueError('K must contain four finite OPLS coefficients.')
        if self.initial_mode not in [0, 1, 2]:
            raise ValueError('initial_mode must be 0, 1 or 2.')
        if self.target_Ne is not None:
            if not 0 <= self.target_Ne <= self.n_units or self.ne_steps < 1:
                raise ValueError('A target_Ne requires a positive pre-run and 0<=Ne<=n_units.')
            if not 0 <= self.ne_avg_start < self.ne_steps:
                raise ValueError('ne_avg_start must be inside the pre-run.')


def load_polymer_parameters(root):
    return json.loads((Path(root)/'02_tbmd_simulation/polymer_parameters.json').read_text(encoding='utf-8'))['polymers']


def polymer_settings(root, family='PT', **overrides):
    p = load_polymer_parameters(root)[family]
    settings = {'t0': p['t0'], 'K': tuple(p['K']), 'inertia': p['inertia']}
    settings.update(overrides)
    return SimulationSettings(**settings)


def descriptor_settings(Phi_1, Phi_2, Ed, Eb, *, expected_Epi=None, **settings):
    """Build an MD/MD+MC input from independent OPLS surface descriptors.

    Phi_1/Phi_2 use manuscript order; the legacy solver's angle order is
    reversed internally. Epi is derived, and optionally checked against a
    known grid value. t0, inertia and all dynamics settings are independent.
    """
    from .potentials import coefficients_from_descriptors
    if 'K' in settings or 'descriptor_inputs' in settings:
        raise ValueError('descriptor_settings solves K and records its own descriptor inputs.')
    K=coefficients_from_descriptors(Phi_1,Phi_2,Ed,Eb,expected_Epi=expected_Epi)
    return SimulationSettings(K=tuple(K),descriptor_inputs={
        'Phi_1':float(Phi_1),'Phi_2':float(Phi_2),'Ed':float(Ed),'Eb':float(Eb),
        'Epi_derived':float(K[0]+K[2]),'solver':'solve_k'},**settings)


@njit(cache=True)
def _seed_kernel(seed):
    np.random.seed(seed)


def run_simulation(settings=None, output=None):
    cfg = settings or SimulationSettings()
    cfg.validate()
    p = KernelParameters(cfg.n_units, cfg.t0, cfg.epsilon, cfg.inertia, cfg.dt,
                         cfg.gamma, np.exp(-cfg.gamma*cfg.dt), np.asarray(cfg.K), 0.0)
    # Seed NumPy and Numba's separate RNG explicitly. Parameter arrays are passed
    # into compiled kernels; no mutable globals capture the first selected polymer.
    np.random.seed(cfg.seed)
    _seed_kernel(cfg.seed)
    theta, omega = kernels.initialize_state(cfg.initial_mode, cfg.temperature_K, p)
    mu, pre_ne = cfg.input_mu, None
    if cfg.target_Ne is not None:
        theta, omega, mu, pre_ne = kernels.run_fixed_ne_mu_estimation(
            cfg.ne_steps, theta, omega, cfg.target_Ne, mu, cfg.temperature_K,
            cfg.ne_avg_start, cfg.ne_avg_step, p)
    values = kernels.run_fixed_mu(cfg.production_steps, theta, omega, mu,
                                  cfg.temperature_K, cfg.record_step, cfg.mc_attempts, p)
    names = ['theta', 'phi', 'omega', 'energy', 'kinetic', 'electron', 'steric',
             'Ne', 'mu', 'dist', 'MC_accept', 'MC_ratio', 'MC_dE']
    keep = np.arange(0, cfg.production_steps, cfg.record_step) >= cfg.record_start
    result = {name: array[keep] for name, array in zip(names, values)}
    if not keep.any():
        raise ValueError('record_start and record_step leave no saved frame.')
    result['step'] = np.arange(0, cfg.production_steps, cfg.record_step)[keep]
    result['time'] = result['step']*cfg.dt
    result['params'] = dict(asdict(cfg), production_mode='fixed_mu',
                           production_mu=float(mu), estimated_prerun_Ne=pre_ne,
                           frame_interval=cfg.dt*cfg.record_step,
                           energy_unit='kcal/mol', time_unit='fs', angles_unit='radian',
                           electronic_energy_definition='grand potential Omega at fixed mu',
                           mc_timing='after saved production frames except frame zero')
    if output is not None:
        save_trajectory(result, output)
    return result
