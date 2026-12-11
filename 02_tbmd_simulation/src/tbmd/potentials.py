"""OPLS energy, derivative, and descriptor-to-coefficient reconstruction."""
import numpy as np
from scipy.optimize import root

def solve_k(theta1_deg, theta2_deg, Ed, Eb):
    def wrap_to_180(angle_deg):
        angle_deg = angle_deg % 360.0
        if angle_deg > 180.0:
            angle_deg = 360.0 - angle_deg
        return angle_deg

    def E(phi, K):
        K1, K2, K3, K4 = K
        return 0.5 * K1 * (1 + np.cos(phi)) + \
               0.5 * K2 * (1 - np.cos(2 * phi)) + \
               0.5 * K3 * (1 + np.cos(3 * phi)) + \
               0.5 * K4 * (1 - np.cos(4 * phi))

    def dE(phi, K):
        K1, K2, K3, K4 = K
        return -0.5 * K1 * np.sin(phi) + \
                1.0 * K2 * np.sin(2 * phi) - \
                1.5 * K3 * np.sin(3 * phi) + \
                2.0 * K4 * np.sin(4 * phi)

    def d2E(phi, K):
        K1, K2, K3, K4 = K
        return -0.5 * K1 * np.cos(phi) + \
                2.0 * K2 * np.cos(2 * phi) - \
                4.5 * K3 * np.cos(3 * phi) + \
                8.0 * K4 * np.cos(4 * phi)

    def classify_case(theta1_deg, theta2_deg):
        left_endpoint = np.isclose(theta1_deg, 0.0)
        right_endpoint = np.isclose(theta2_deg, 180.0)
        if (not left_endpoint) and (not right_endpoint):
            return "general"
        elif left_endpoint and right_endpoint:
            return "two_endpoints"
        else:
            return "one_endpoint"

    def build_full_K(case, x):
        if case == "general":
            K1, K2, K3, K4 = x[:4]
        elif case == "one_endpoint":
            K1, K2, K3 = x[:3]
            K4 = 0.0
        else:  # two_endpoints
            K1, K2 = x[:2]
            K3 = 0.0
            K4 = 0.0
        return np.array([K1, K2, K3, K4], dtype=float)

    def find_stationary_points(K, ngrid=4001):
        phis = np.linspace(0.0, np.pi, ngrid)
        vals = np.array([dE(phi, K) for phi in phis])

        pts = [0.0, np.pi]

        for i in range(1, ngrid - 1):
            if abs(vals[i]) < 1e-10:
                pts.append(phis[i])

        for i in range(ngrid - 1):
            if vals[i] == 0 or vals[i + 1] == 0:
                continue
            if vals[i] * vals[i + 1] < 0:
                a, b = phis[i], phis[i + 1]
                fa, fb = vals[i], vals[i + 1]
                for _ in range(60):
                    m = 0.5 * (a + b)
                    fm = dE(m, K)
                    if abs(fm) < 1e-14:
                        a = b = m
                        break
                    if fa * fm <= 0:
                        b, fb = m, fm
                    else:
                        a, fa = m, fm
                pts.append(0.5 * (a + b))

        pts = np.array(sorted(pts))
        dedup = []
        for p in pts:
            if not dedup or abs(p - dedup[-1]) > 1e-4:
                dedup.append(p)
        return np.array(dedup)

    def only_two_minima(theta1_deg, theta2_deg, K, ang_tol=0.5):
        pts = find_stationary_points(K)
        mins = []
        for p in pts:
            if d2E(p, K) > 1e-6:
                mins.append(np.rad2deg(p))
        if len(mins) != 2:
            return False
        mins = sorted(mins)
        targets = sorted([theta1_deg, theta2_deg])
        return abs(mins[0] - targets[0]) < ang_tol and abs(mins[1] - targets[1]) < ang_tol

    def is_valid_solution(case, K, tb_deg):
        t1 = np.deg2rad(theta1_deg)
        t2 = np.deg2rad(theta2_deg)
        tb = np.deg2rad(tb_deg)

        ok = True
        ok = ok and abs(E(t1, K) - E(t2, K) - Ed) < 1e-5
        ok = ok and abs(E(tb, K) - E(t2, K) - Eb) < 1e-5
        ok = ok and abs(dE(tb, K)) < 1e-5
        ok = ok and (theta1_deg < tb_deg < theta2_deg)
        ok = ok and (d2E(t1, K) > 0)
        ok = ok and (d2E(t2, K) > 0)
        ok = ok and (d2E(tb, K) < 0)

        if case == "general":
            ok = ok and abs(dE(t1, K)) < 1e-5
            ok = ok and abs(dE(t2, K)) < 1e-5
        elif case == "one_endpoint":
            if not np.isclose(theta1_deg, 0.0):
                ok = ok and abs(dE(t1, K)) < 1e-5
            if not np.isclose(theta2_deg, 180.0):
                ok = ok and abs(dE(t2, K)) < 1e-5
            ok = ok and only_two_minima(theta1_deg, theta2_deg, K)
        else:
            ok = ok and only_two_minima(theta1_deg, theta2_deg, K)

        return ok

    if not (0.0 <= theta1_deg < theta2_deg <= 180.0):
        return False
    if Eb < Ed:
        return False

    case = classify_case(theta1_deg, theta2_deg)

    # 多个 theta_b 初值
    if theta2_deg - theta1_deg < 2:
        tb_guess_list = [0.5 * (theta1_deg + theta2_deg)]
    else:
        tb_guess_list = np.linspace(theta1_deg + 1, theta2_deg - 1, 9)

    # 多个 K 初值
    if case == "general":
        base = Ed if Ed != 0 else 1.0
        K_guess_list = [
            np.array([0.0, base, 0.0, 0.0]),
            np.array([base, 0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, base, 0.0]),
            np.array([0.0, 0.0, 0.0, base]),
            np.array([base, base, 0.0, 0.0]),
            np.array([base, 0.0, base, 0.0]),
            np.array([base, 0.0, 0.0, base]),
            np.array([0.0, base, base, 0.0]),
            np.array([0.0, base, 0.0, base]),
            np.array([0.0, 0.0, base, base]),
            np.array([base, base, base, base]),
        ]
    elif case == "one_endpoint":
        base = Ed if Ed != 0 else 1.0
        K_guess_list = [
            np.array([0.0, base, 0.0]),
            np.array([base, 0.0, 0.0]),
            np.array([0.0, 0.0, base]),
            np.array([base, base, 0.0]),
            np.array([base, 0.0, base]),
            np.array([0.0, base, base]),
            np.array([base, base, base]),
        ]
    else:
        base = Ed if Ed != 0 else 1.0
        K_guess_list = [
            np.array([base, 1.0]),
            np.array([1.0, base]),
            np.array([base, base]),
            np.array([1.0, 1.0]),
            np.array([0.5 * base if base != 0 else 0.5, 2.0]),
            np.array([2.0, 0.5 * base if base != 0 else 0.5]),
        ]

    for tb_guess in tb_guess_list:
        for K_guess in K_guess_list:
            try:
                t1 = np.deg2rad(theta1_deg)
                t2 = np.deg2rad(theta2_deg)

                if case == "general":
                    x0 = np.concatenate([K_guess, [tb_guess]])

                    def residual(x):
                        K = build_full_K(case, x)
                        tb = np.deg2rad(wrap_to_180(x[4]))
                        return np.array([
                            dE(t1, K),
                            dE(t2, K),
                            E(t1, K) - E(t2, K) - Ed,
                            dE(tb, K),
                            E(tb, K) - E(t2, K) - Eb
                        ], dtype=float)

                    sol = root(residual, x0)
                    if not sol.success:
                        continue
                    K = build_full_K(case, sol.x)
                    tb_deg = wrap_to_180(sol.x[4])

                elif case == "one_endpoint":
                    x0 = np.concatenate([K_guess, [tb_guess]])
                    use_t1_eq = not np.isclose(theta1_deg, 0.0)
                    use_t2_eq = not np.isclose(theta2_deg, 180.0)

                    def residual(x):
                        K = build_full_K(case, x)
                        tb = np.deg2rad(wrap_to_180(x[3]))
                        res = []
                        if use_t1_eq:
                            res.append(dE(t1, K))
                        if use_t2_eq:
                            res.append(dE(t2, K))
                        res.append(E(t1, K) - E(t2, K) - Ed)
                        res.append(dE(tb, K))
                        res.append(E(tb, K) - E(t2, K) - Eb)
                        return np.array(res, dtype=float)

                    sol = root(residual, x0)
                    if not sol.success:
                        continue
                    K = build_full_K(case, sol.x)
                    tb_deg = wrap_to_180(sol.x[3])

                else:
                    x0 = np.concatenate([K_guess, [tb_guess]])

                    def residual(x):
                        K = build_full_K(case, x)
                        tb = np.deg2rad(wrap_to_180(x[2]))
                        return np.array([
                            E(t1, K) - E(t2, K) - Ed,
                            dE(tb, K),
                            E(tb, K) - E(t2, K) - Eb
                        ], dtype=float)

                    sol = root(residual, x0)
                    if not sol.success:
                        continue
                    K = build_full_K(case, sol.x)
                    tb_deg = wrap_to_180(sol.x[2])

                if is_valid_solution(case, K, tb_deg):
                    return K

            except Exception:
                continue

    return False

def opls_energy(phi, K):
    phi = np.asarray(phi)
    K1,K2,K3,K4 = K
    return .5*K1*(1+np.cos(phi))+.5*K2*(1-np.cos(2*phi))+.5*K3*(1+np.cos(3*phi))+.5*K4*(1-np.cos(4*phi))

def opls_derivative(phi, K):
    K1,K2,K3,K4 = K
    return -.5*K1*np.sin(phi)+K2*np.sin(2*phi)-1.5*K3*np.sin(3*phi)+2*K4*np.sin(4*phi)

def coefficients_from_descriptors(Phi_1, Phi_2, Ed, Eb, *, expected_Epi=None):
    if not np.isfinite([Phi_1, Phi_2, Ed, Eb]).all():
        raise ValueError('OPLS descriptors must be finite.')
    if not 0 <= Phi_2 < Phi_1 <= 180:
        raise ValueError('Require 0 <= Phi_2 < Phi_1 <= 180 degrees in manuscript order.')
    if Eb <= max(0., Ed):
        raise ValueError('The barrier must lie above both minima: Eb > max(0, Ed).')
    # Legacy solver expects the near-zero minimum first, near-180 minimum second.
    K = solve_k(Phi_2, Phi_1, Ed, Eb)
    if K is False:
        raise ValueError('No validated OPLS potential for the supplied descriptors.')
    K = np.asarray(K)
    if expected_Epi is not None:
        if not np.isfinite(expected_Epi) or not np.isclose(K[0]+K[2], expected_Epi, atol=1e-5, rtol=0):
            raise ValueError('Derived Epi disagrees with the supplied consistency check.')
    return K
