import argparse
import os
import numpy as np
from itertools import product

# ===== Instances of the SSG with mixed QR attackers (Section 6 of the paper) =====
#   defender penalty l_d ~ U[1, 400], reward r_d ~ U[600, 1000]
#   attacker term r_a[t][j] ~ U[-5, 5]
#   k capacity constraints, each over a random half of the targets, with C_k ~ U[0.2m, 0.5m]
# Not given in the paper, set here (command-line options):
#   attacker sensitivity delta_a[j] ~ U[1, 5] (identical for all types), pi ~ Dirichlet(1, ..., 1), U0[t] = 1
#
# Config "same_b" (written to data_homo/): one attacker sensitivity for all targets (the first draw of the range above)
# and pairwise coverage constraints x_i - x_j <= r[i][j], i != j, with r[i][j] ~ U[0.5, 1] and r[i][i] = 0.
# The other data are those of the instance without config.
#
# Target data (l_d, r_d, delta_a, capacities, r) depend on (m, k, id) only, so the instances with
# different numbers of types t differ only in the attacker types.
#
# File format (read by Data.read_data in BB_SSG.py):
#   m / t / k / r_a (t lines) / delta_a / pi / U0 / l_d / r_d / k pairs of lines (A_k, C_k) / r (m lines, same_b only)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_instance(m, t, k, id_val, delta_a_range=(1.0, 5.0), U0_val=1.0, config="", r_range=(0.5, 1.0)):
    rng_target = np.random.default_rng([m, k, id_val])
    rng_type = np.random.default_rng([m, k, id_val, t])

    l_d = rng_target.uniform(1, 400, m)
    r_d = rng_target.uniform(600, 1000, m)
    delta_a = rng_target.uniform(delta_a_range[0], delta_a_range[1], m)

    A = np.zeros((k, m))
    C = np.zeros(k)
    for c in range(k):
        A[c, rng_target.choice(m, m // 2, replace=False)] = 1
        C[c] = rng_target.uniform(0.2 * m, 0.5 * m)

    r = None
    if config == "same_b":
        delta_a = np.full(m, delta_a[0])
        r = rng_target.uniform(r_range[0], r_range[1], (m, m))
        np.fill_diagonal(r, 0.0)

    r_a = rng_type.uniform(-5, 5, (t, m))
    pi = rng_type.dirichlet(np.ones(t))
    U0 = np.full(t, U0_val)
    return r_a, delta_a, pi, U0, l_d, r_d, A, C, r


def write_instance(path, r_a, delta_a, pi, U0, l_d, r_d, A, C, r=None):
    t, m = r_a.shape
    k = A.shape[0]
    with open(path, "w") as f:
        f.write(f"{m}\n")
        f.write(f"{t}\n")
        f.write(f"{k}\n")
        for c in range(t):
            f.write(" ".join(map(str, r_a[c])) + "\n")
        f.write(" ".join(map(str, delta_a)) + "\n")
        f.write(" ".join(map(str, pi)) + "\n")
        f.write(" ".join(map(str, U0)) + "\n")
        f.write(" ".join(map(str, l_d)) + "\n")
        f.write(" ".join(map(str, r_d)) + "\n")
        for c in range(k):
            f.write(" ".join(map(str, A[c].astype(int))) + "\n")
            f.write(f"{C[c]}\n")
        if r is not None:
            for i in range(m):
                f.write(" ".join(map(str, r[i])) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--t", type=int, nargs="+", default=[1, 2, 3, 4], help="List of t values (number of attacker types)")
    parser.add_argument("--m", type=int, nargs="+", default=[20, 50, 100, 200], help="List of m values (number of targets)")
    parser.add_argument("--k", type=int, nargs="+", default=[5], help="List of k values (number of capacity constraints)")
    parser.add_argument("--id", type=int, nargs="+", default=list(range(1, 11)), help="List of instance ids")
    parser.add_argument("--delta_a", type=float, nargs=2, default=[1.0, 5.0], help="Range of the attacker sensitivity")
    parser.add_argument("--U0", type=float, default=1.0, help="Outside-option term of every type")
    parser.add_argument("--config", type=str, choices=["", "same_b"], default="",
                        help="Use 'same_b' (same attacker sensitivity for all targets + pairwise coverage constraints) or leave empty")
    parser.add_argument("--r", type=float, nargs=2, default=[0.5, 1.0], help="Range of r[i][j] in x_i - x_j <= r[i][j] (same_b)")
    parser.add_argument("--out_dir", type=str, default=None, help="Default: data/ (data_homo/ with --config same_b)")
    args = parser.parse_args()

    if args.out_dir is None:
        args.out_dir = os.path.join(BASE_DIR, "data_homo" if args.config == "same_b" else "data")

    os.makedirs(args.out_dir, exist_ok=True)
    for t_val, m_val, k_val, id_val in product(args.t, args.m, args.k, args.id):
        name = f"{m_val}_{t_val}_{k_val}_{id_val}"
        instance = generate_instance(m_val, t_val, k_val, id_val, tuple(args.delta_a), args.U0, args.config, tuple(args.r))
        write_instance(os.path.join(args.out_dir, f"{name}.txt"), *instance)
        print(f"Generated {name}")
