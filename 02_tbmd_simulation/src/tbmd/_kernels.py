"""Parameterized numerical kernels adapted from the supplied TBMD implementation.

Each call receives all polymer and integrator parameters explicitly.
The original Langevin update, pre-run, and post-record MC schedule are preserved.
"""
import numpy as np
from numba import njit
Cons_tiny = 1e-12
Cons_exp = 100
Cons_k = 0.001987204259


@njit(cache=True)
def Dih_E(x, p):
    x = x + p.shift / 180.0 * np.pi
    return 0.5 * p.K[0] * (1.0 + np.cos(x)) + 0.5 * p.K[1] * (1.0 - np.cos(2.0 * x)) + 0.5 * p.K[2] * (1.0 + np.cos(3.0 * x)) + 0.5 * p.K[3] * (1.0 - np.cos(4.0 * x))

@njit(cache=True)
def Dih_F(x, p):
    x = x + p.shift / 180.0 * np.pi
    return -0.5 * p.K[0] * np.sin(x) + 1.0 * p.K[1] * np.sin(2.0 * x) - 1.5 * p.K[2] * np.sin(3.0 * x) + 2.0 * p.K[3] * np.sin(4.0 * x)

@njit(cache=True)
def zero_tiny(x, threshold, p):
    return x if np.abs(x) > threshold else 0.0

@njit(cache=True)
def calculate_Ne(temp_E, mu, T, p):
    temp_Omega = 0.0
    temp_fn = np.zeros(p.n)
    if T == 0.0:
        for i in range(p.n):
            tempdelta = temp_E[i] - mu
            if tempdelta < 0.0:
                temp_Omega += tempdelta
                temp_fn[i] = 1.0
    else:
        for i in range(p.n):
            tempexp = -(temp_E[i] - mu) / (Cons_k * T)
            if tempexp > Cons_exp:
                temp_Omega += temp_E[i] - mu
                temp_fn[i] = 1.0
            elif tempexp < -Cons_exp:
                pass
            else:
                temp_Omega += -Cons_k * T * np.log(1.0 + np.exp(tempexp))
                temp_fn[i] = 1.0 / (1.0 + np.exp(-tempexp))
    return (temp_Omega, temp_fn, np.sum(temp_fn))

@njit(cache=True)
def choose_mu_bisect(temp_E, target_Ne, T, mu_guess, p):
    width = 2.0
    lo = mu_guess - width
    hi = mu_guess + width
    _, _, ne_lo = calculate_Ne(temp_E, lo, T, p)
    _, _, ne_hi = calculate_Ne(temp_E, hi, T, p)
    expand_count = 0
    while ne_lo > target_Ne and expand_count < 100:
        hi = lo
        ne_hi = ne_lo
        width *= 2.0
        lo = hi - width
        _, _, ne_lo = calculate_Ne(temp_E, lo, T, p)
        expand_count += 1
    expand_count = 0
    while ne_hi < target_Ne and expand_count < 100:
        lo = hi
        ne_lo = ne_hi
        width *= 2.0
        hi = lo + width
        _, _, ne_hi = calculate_Ne(temp_E, hi, T, p)
        expand_count += 1
    if not ne_lo <= target_Ne <= ne_hi:
        if abs(ne_lo - target_Ne) <= abs(ne_hi - target_Ne):
            temp_Omega, temp_fn, temp_Ne = calculate_Ne(temp_E, lo, T, p)
            return (temp_Omega, lo, temp_Ne, temp_fn)
        else:
            temp_Omega, temp_fn, temp_Ne = calculate_Ne(temp_E, hi, T, p)
            return (temp_Omega, hi, temp_Ne, temp_fn)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        temp_Omega, temp_fn, temp_Ne = calculate_Ne(temp_E, mid, T, p)
        if abs(temp_Ne - target_Ne) < 1e-08:
            break
        if temp_Ne < target_Ne:
            lo = mid
            ne_lo = temp_Ne
        else:
            hi = mid
            ne_hi = temp_Ne
    return (temp_Omega, mid, temp_Ne, temp_fn)

@njit(cache=True)
def solve_a(theta, target_Ne, mu, T, fixed_ne_mode, p):
    temp_H = p.epsilon * np.identity(p.n)
    temp_phi = np.empty(p.n - 1)
    for i in range(p.n - 1):
        temp_phi[i] = (theta[i + 1] - theta[i] + np.pi) % (2.0 * np.pi) - np.pi
        temp_H[i][i + 1] = p.t0 * zero_tiny(np.abs(np.cos(temp_phi[i])), Cons_tiny, p)
        temp_H[i + 1][i] = temp_H[i][i + 1]
    temp_E, temp_Psi = np.linalg.eigh(temp_H)
    temp_Psi = temp_Psi.T
    if fixed_ne_mode == 1:
        temp_Omega, temp_mu, temp_Ne, temp_fn = choose_mu_bisect(temp_E, target_Ne, T, mu, p)
    else:
        temp_Omega, temp_fn, temp_Ne = calculate_Ne(temp_E, mu, T, p)
        temp_mu = mu
    temp_rho = np.zeros((p.n, p.n))
    for i in range(p.n):
        temp_rho += temp_fn[i] * np.outer(temp_Psi[i], temp_Psi[i])
    temp_F = np.zeros(p.n - 1)
    for i in range(p.n - 1):
        temp_F[i] = 2.0 * p.t0 * np.sin(temp_phi[i]) * temp_rho[i][i + 1]
    temp_a = np.zeros(p.n)
    for i in range(p.n - 1):
        temp_deltatheta = theta[i + 1] - theta[i]
        c = np.cos(temp_deltatheta)
        if c >= 0.0:
            sign_1 = -1.0
            sign_2 = 1.0
        else:
            sign_1 = 1.0
            sign_2 = -1.0
        temp_a[i] += sign_1 * temp_F[i] / p.inertia
        temp_a[i + 1] += sign_2 * temp_F[i] / p.inertia
    for i in range(p.n - 1):
        temp_a[i] -= Dih_F(theta[i] - theta[i + 1], p) / p.inertia
        temp_a[i + 1] -= Dih_F(theta[i + 1] - theta[i], p) / p.inertia
    temp_dist = np.sum(temp_fn[:, None] * temp_Psi ** 2, axis=0)
    return (temp_a, temp_phi, temp_Omega, temp_Ne, temp_mu, temp_dist)

@njit(cache=True)
def local_steric_E(theta, p):
    temp_E = 0.0
    for i in range(p.n - 1):
        temp_E += Dih_E(theta[i + 1] - theta[i], p)
    return temp_E

@njit(cache=True)
def MC_flip(theta, T, Para_MC, p):
    n_accept = 0
    if Para_MC <= 0:
        return (theta, n_accept, 0.0)
    E_before = local_steric_E(theta, p)
    for _ in range(Para_MC):
        k = np.random.randint(0, p.n)
        old_E = 0.0
        new_E = 0.0
        theta_k_old = theta[k]
        theta_k_new = theta_k_old + np.pi
        if k > 0:
            old_E += Dih_E(theta_k_old - theta[k - 1], p)
            new_E += Dih_E(theta_k_new - theta[k - 1], p)
        if k < p.n - 1:
            old_E += Dih_E(theta[k + 1] - theta_k_old, p)
            new_E += Dih_E(theta[k + 1] - theta_k_new, p)
        dE = new_E - old_E
        accept = False
        if dE <= 0.0:
            accept = True
        elif T > 0.0:
            if np.random.random() < np.exp(-dE / (Cons_k * T)):
                accept = True
        if accept:
            theta[k] = theta_k_new % (2.0 * np.pi)
            n_accept += 1
    E_after = local_steric_E(theta, p)
    dE_MC = E_after - E_before
    return (theta, n_accept, dE_MC)

@njit(cache=True)
def run_fixed_ne_mu_estimation(ne_steps, theta, omega, target_Ne, mu_guess, T, avg_start, avg_step, p):
    temp_a, temp_phi, temp_Omega, temp_Ne, temp_mu, temp_dist = solve_a(theta, target_Ne, mu_guess, T, 1, p)
    mid_omega = omega
    mu_sum = 0.0
    mu_count = 0
    ne_sum = 0.0
    if avg_start <= 0:
        mu_sum += temp_mu
        ne_sum += temp_Ne
        mu_count += 1
    for i in range(1, ne_steps):
        new_mid_omega = mid_omega * p.alpha + temp_a * (1.0 - p.alpha) / p.gamma + np.sqrt(Cons_k * T * (1.0 - p.alpha ** 2) / p.inertia) * np.random.normal(0.0, 1.0, p.n)
        theta = theta + new_mid_omega * p.dt
        temp_a, temp_phi, temp_Omega, temp_Ne, temp_mu, temp_dist = solve_a(theta, target_Ne, temp_mu, T, 1, p)
        omega = 0.5 * (mid_omega + new_mid_omega)
        mid_omega = new_mid_omega
        for j in range(p.n):
            theta[j] = theta[j] % (2.0 * np.pi)
        if i >= avg_start and (i - avg_start) % avg_step == 0:
            mu_sum += temp_mu
            ne_sum += temp_Ne
            mu_count += 1
        if i % 100000 == 0:
            omega -= np.sum(omega) / p.n
            mid_omega -= np.sum(mid_omega) / p.n
    if ne_steps <= 1:
        omega = mid_omega
    else:
        new_mid_omega = mid_omega * p.alpha + temp_a * (1.0 - p.alpha) / p.gamma + np.sqrt(Cons_k * T * (1.0 - p.alpha ** 2) / p.inertia) * np.random.normal(0.0, 1.0, p.n)
        omega = 0.5 * (mid_omega + new_mid_omega)
    if mu_count == 0:
        avg_mu = temp_mu
        avg_Ne = temp_Ne
    else:
        avg_mu = mu_sum / mu_count
        avg_Ne = ne_sum / mu_count
    return (theta, omega, avg_mu, avg_Ne)

@njit(cache=True)
def run_fixed_mu(total_step, theta, omega, mu, T, dump_freq, Para_MC, p):
    n_record = (total_step - 1) // dump_freq + 1
    data_theta = np.zeros((n_record, p.n))
    data_phi = np.zeros((n_record, p.n - 1))
    data_omega = np.zeros((n_record, p.n))
    data_energy = np.zeros(n_record)
    data_kinetic = np.zeros(n_record)
    data_electron = np.zeros(n_record)
    data_steric = np.zeros(n_record)
    data_Ne = np.zeros(n_record)
    data_mu = np.zeros(n_record)
    data_dist = np.zeros((n_record, p.n))
    data_MC_accept = np.zeros(n_record)
    data_MC_ratio = np.zeros(n_record)
    data_MC_dE = np.zeros(n_record)
    temp_a, temp_phi, temp_Omega, temp_Ne, temp_mu, temp_dist = solve_a(theta, -1.0, mu, T, 0, p)
    data_theta[0] = theta
    data_phi[0] = temp_phi
    data_omega[0] = omega
    data_kinetic[0] = 0.5 * p.inertia * np.sum(omega ** 2)
    data_electron[0] = temp_Omega
    data_steric[0] = np.sum(Dih_E(theta[1:] - theta[:-1], p))
    data_energy[0] = data_kinetic[0] + data_electron[0] + data_steric[0]
    data_Ne[0] = temp_Ne
    data_mu[0] = temp_mu
    data_dist[0] = temp_dist
    data_MC_accept[0] = 0.0
    data_MC_ratio[0] = 0.0
    data_MC_dE[0] = 0.0
    mid_omega = omega
    for i in range(1, total_step):
        new_mid_omega = mid_omega * p.alpha + temp_a * (1.0 - p.alpha) / p.gamma + np.sqrt(Cons_k * T * (1.0 - p.alpha ** 2) / p.inertia) * np.random.normal(0.0, 1.0, p.n)
        theta = theta + new_mid_omega * p.dt
        for j in range(p.n):
            theta[j] = theta[j] % (2.0 * np.pi)
        temp_a, temp_phi, temp_Omega, temp_Ne, temp_mu, temp_dist = solve_a(theta, -1.0, mu, T, 0, p)
        omega = 0.5 * (mid_omega + new_mid_omega)
        mid_omega = new_mid_omega
        if i % dump_freq == 0:
            rec = i // dump_freq
            data_theta[rec] = theta
            data_phi[rec] = temp_phi
            data_omega[rec] = omega
            data_kinetic[rec] = 0.5 * p.inertia * np.sum(omega ** 2)
            data_electron[rec] = temp_Omega
            data_steric[rec] = np.sum(Dih_E(theta[1:] - theta[:-1], p))
            data_energy[rec] = data_kinetic[rec] + data_electron[rec] + data_steric[rec]
            data_Ne[rec] = temp_Ne
            data_mu[rec] = temp_mu
            data_dist[rec] = temp_dist
            theta, n_accept, dE_MC = MC_flip(theta, T, Para_MC, p)
            data_MC_accept[rec] = n_accept
            if Para_MC > 0:
                data_MC_ratio[rec] = n_accept / Para_MC
            else:
                data_MC_ratio[rec] = 0.0
            data_MC_dE[rec] = dE_MC
            temp_a, temp_phi, temp_Omega, temp_Ne, temp_mu, temp_dist = solve_a(theta, -1.0, mu, T, 0, p)
    return (data_theta, data_phi, data_omega, data_energy, data_kinetic, data_electron, data_steric, data_Ne, data_mu, data_dist, data_MC_accept, data_MC_ratio, data_MC_dE)

def initialize_state(initial_mode, T, p):
    if initial_mode == 0:
        theta = np.random.uniform(0.0, 2.0 * np.pi, p.n)
    elif initial_mode == 1:
        theta = np.random.uniform(0.0, np.pi / 6.0, p.n)
    elif initial_mode == 2:
        temp_x = np.linspace(0.0, 2.0 * np.pi, 200000, endpoint=False)
        temp_p = np.exp(-Dih_E(temp_x, p) / Cons_k / T)
        temp_p = temp_p / np.trapezoid(temp_p, temp_x)
        temp_cdf = np.cumsum(temp_p) * 2.0 * np.pi / len(temp_x)
        temp_cdf -= temp_cdf[0]
        temp_cdf /= temp_cdf[-1]
        temp_cdf = np.maximum.accumulate(temp_cdf + 1e-15 * np.arange(len(temp_cdf)))
        theta = np.zeros(p.n)
        for i in range(1, p.n):
            theta[i] = theta[i - 1] + np.interp(np.random.random(), temp_cdf, temp_x)
            if theta[i] > 2.0 * np.pi:
                theta[i] -= 2.0 * np.pi
    else:
        raise ValueError('Para_initial must be 0, 1, or 2')
    omega = np.random.uniform(0.0, 1.0, p.n)
    omega -= np.sum(omega) / p.n
    omega = omega * np.sqrt(p.n * Cons_k * T / p.inertia / np.sum(omega ** 2))
    return (theta, omega)
