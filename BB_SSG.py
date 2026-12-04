import argparse
from tqdm import tqdm
from itertools import product
from mosek.fusion import *
import numpy as np
import time, gc
import heapq
import os
from scipy.optimize import minimize

import mosek.fusion
version_string = mosek.fusion.Model.getVersion()
print(f"MOSEK Fusion API Version: {version_string}")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# --- Data Class ---
# SSG with mixed QR attackers (notation of the paper):
#   m targets, t attacker types, k capacity constraints
#   r_a[t][j]      : type-specific attacker term r^a_{jt},  u^a_{jt}(x_j) = -delta_a[j] * x_j + r_a[t][j]
#   delta_a[j]     : attacker sensitivity to coverage (identical for all types)
#   pi[t]          : type probabilities,  U0[t] : outside-option term of type t
#   l_d[j], r_d[j] : defender penalty / reward,  u^d_j(x_j) = delta_d[j] * x_j + l_d[j],  delta_d = r_d - l_d
#   A[k], C[k]     : capacity constraints sum_j A[k][j] * x_j <= C[k]  (A >= 0)
#   r[i][j]        : pairwise coverage constraints x_i - x_j <= r[i][j], i != j  (config "same_b" used in the main paper: the file ends
#                    with the m x m matrix r and delta_a is the same for every target, which makes them linear in w)
class Data:
    def __init__(self):
        self.t = self.m = self.k = 0
        self.r_a = self.delta_a = None
        self.pi = self.U0 = None
        self.l_d = self.r_d = self.delta_d = None
        self.A = self.C = None
        self.r = None

    def read_data(self, path, config=""):
        with open(path) as f:
            lines = [ln.split() for ln in f if ln.strip()]

        header = [l[0] for l in lines[:3]]
        self.m, self.t, self.k = map(int, header[:3])
        idx = 3

        self.r_a = np.array([list(map(float, lines[idx + i])) for i in range(self.t)])
        idx += self.t

        def vec():
            nonlocal idx
            v = np.array(list(map(float, lines[idx])))
            idx += 1
            return v

        self.delta_a, self.pi, self.U0, self.l_d, self.r_d = vec(), vec(), vec(), vec(), vec()
        self.delta_d = self.r_d - self.l_d

        def pairs():
            nonlocal idx
            mat = np.zeros((self.k, self.m))
            vec1 = np.zeros(self.k)
            for i in range(self.k):
                mat[i] = list(map(float, lines[idx])); idx += 1
                vec1[i] = float(lines[idx][0]);        idx += 1
            return mat, vec1

        self.A, self.C = pairs()

        if idx < len(lines):
            self.r = np.array([list(map(float, lines[idx + i])) for i in range(self.m)])
        elif config == "same_b":
            print(f"Warning: 'same_b' config requested for {path} but no 'r' matrix found in file.")

        if config == "same_b" and not np.allclose(self.delta_a, self.delta_a[0]):
            print(f"Warning: 'same_b' config requested for {path} but delta_a differs across targets.")

    def transform_data_to_single(self):
        # Single-type QR surrogate: the attacker parameters are aggregated by their mean over the types
        single = Data()
        single.m, single.t, single.k = self.m, 1, self.k
        single.r_a = self.r_a.mean(axis=0, keepdims=True)
        single.delta_a = self.delta_a.copy()
        single.pi = np.ones(1)
        single.U0 = np.array([self.U0.mean()])
        single.l_d, single.r_d, single.delta_d = self.l_d.copy(), self.r_d.copy(), self.delta_d.copy()
        single.A, single.C = self.A.copy(), self.C.copy()
        single.r = None if self.r is None else self.r.copy()
        return single


def calculate_objective(data, x):
    # f(x) = sum_t pi_t * sum_j exp(u^a_jt(x_j)) * u^d_j(x_j) / (U0_t + sum_j exp(u^a_jt(x_j)))
    exp_terms = np.exp(data.r_a - data.delta_a * x.reshape(1, -1))
    num = exp_terms @ (data.delta_d * x + data.l_d)
    den = data.U0 + np.sum(exp_terms, axis=1)
    return np.sum(data.pi * num / den)


def read_objective(path):
    # First line of a solution file written by save_solution
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return float(f.readline())


def pairwise_terms(data, config):
    # Ordered pairs (i, j), i != j, of the pairwise coverage constraints x_i - x_j <= r[i][j], or None if not used
    if config == "same_b" or config == "single_same_b":
        if data.r is not None:
            I, J = np.nonzero(~np.eye(data.m, dtype=bool))
            return I, J, data.r[I, J]
    return None


class PersistentSolver:
    def __init__(self, data, w_lb_global, w_ub_global, config):
        self.data = data
        self.M = Model('persistent_relax')
        m, T = self.data.m, self.data.t

        # --- Variables ---
        # w_j = exp(-delta_a_j * x_j), so x_j in [0, 1] gives w_j in [exp(-delta_a_j), 1]
        self.w = self.M.variable('w', m, Domain.inRange(w_lb_global, w_ub_global))
        # v_j <= ln w_j, so -v_j / delta_a_j >= x_j  (-delta_a_j <= v_j <= 0)
        self.v = self.M.variable('v', m, Domain.inRange((-self.data.delta_a).tolist(), [0.0] * m))
        # s_j >= w_j * ln w_j
        self.s = self.M.variable('s', m, Domain.unbounded())

        # y, z, theta are vectors of size T, with the bilinear terms y_t = theta_t * z_t
        self.y = self.M.variable('y', T, Domain.unbounded())
        self.z = self.M.variable('z', T, Domain.unbounded())
        self.theta = self.M.variable('theta', T, Domain.unbounded())

        # --- Parameters for Branching (Vectorized size T) ---
        self.par_z_lb = self.M.parameter("par_z_lb", T)
        self.par_z_ub = self.M.parameter("par_z_ub", T)
        self.par_theta_lb = self.M.parameter("par_theta_lb", T)
        self.par_theta_ub = self.M.parameter("par_theta_ub", T)

        # --- Parameters for McCormick RHS (Vectorized size T) ---
        self.par_mc1_rhs = self.M.parameter("mc1_rhs", T)
        self.par_mc2_rhs = self.M.parameter("mc2_rhs", T)
        self.par_mc3_rhs = self.M.parameter("mc3_rhs", T)
        self.par_mc4_rhs = self.M.parameter("mc4_rhs", T)

        # --- 1. Dynamic Bound Constraints ---
        self.M.constraint("z_dynamic_lb", Expr.sub(self.z, self.par_z_lb), Domain.greaterThan(0.0))
        self.M.constraint("z_dynamic_ub", Expr.sub(self.z, self.par_z_ub), Domain.lessThan(0.0))
        self.M.constraint("theta_dynamic_lb", Expr.sub(self.theta, self.par_theta_lb), Domain.greaterThan(0.0))
        self.M.constraint("theta_dynamic_ub", Expr.sub(self.theta, self.par_theta_ub), Domain.lessThan(0.0))

        # --- 2. McCormick Envelopes for y = z * theta ---
        # mc1: y >= z_lb * theta + theta_lb * z - z_lb * theta_lb
        term_mc1 = Expr.add(Expr.mulElm(self.par_z_lb, self.theta), Expr.mulElm(self.par_theta_lb, self.z))
        self.M.constraint("mc1", Expr.sub(Expr.sub(self.y, term_mc1), self.par_mc1_rhs), Domain.greaterThan(0.0))

        # mc2: y >= z_ub * theta + theta_ub * z - z_ub * theta_ub
        term_mc2 = Expr.add(Expr.mulElm(self.par_z_ub, self.theta), Expr.mulElm(self.par_theta_ub, self.z))
        self.M.constraint("mc2", Expr.sub(Expr.sub(self.y, term_mc2), self.par_mc2_rhs), Domain.greaterThan(0.0))

        # mc3: y <= z_ub * theta + theta_lb * z - z_ub * theta_lb
        term_mc3 = Expr.add(Expr.mulElm(self.par_z_ub, self.theta), Expr.mulElm(self.par_theta_lb, self.z))
        self.M.constraint("mc3", Expr.sub(Expr.sub(self.y, term_mc3), self.par_mc3_rhs), Domain.lessThan(0.0))

        # mc4: y <= z_lb * theta + theta_ub * z - z_lb * theta_ub
        term_mc4 = Expr.add(Expr.mulElm(self.par_z_lb, self.theta), Expr.mulElm(self.par_theta_ub, self.z))
        self.M.constraint("mc4", Expr.sub(Expr.sub(self.y, term_mc4), self.par_mc4_rhs), Domain.lessThan(0.0))

        # --- 3. Static Constraints ---
        # Pairwise coverage constraints x_i - x_j <= r[i][j]  <=>  w_j <= exp(delta_a * r[i][j]) * w_i  (same delta_a)
        pairs = pairwise_terms(self.data, config)
        if pairs is not None:
            I, J, r_ij = pairs
            self.M.constraint("pairwise",
                Expr.sub(self.w.pick(J.tolist()),
                         Expr.mulElm(np.exp(self.data.delta_a[J] * r_ij).tolist(), self.w.pick(I.tolist()))),
                Domain.lessThan(0.0))

        # Exponential cones (MOSEK PExpCone: x1 >= x2 * exp(x3 / x2)), one row per target
        # (v_j, 1, w_j) in K_exp  <=>  w_j >= exp(v_j)  <=>  v_j <= ln w_j
        self.M.constraint("exp_v", Expr.hstack(self.w, Expr.constTerm(m, 1.0), self.v), Domain.inPExpCone())
        # (-s_j, w_j, 1) in K_exp  <=>  1 >= w_j * exp(-s_j / w_j)  <=>  s_j >= w_j * ln w_j
        self.M.constraint("exp_s", Expr.hstack(Expr.constTerm(m, 1.0), self.w, Expr.neg(self.s)), Domain.inPExpCone())

        exp_r = np.exp(self.data.r_a)

        # y[t] <= sum_j exp(r_a[t][j]) * ( -(delta_d[j] / delta_a[j]) * s[j] + l_d[j] * w[j] )
        coeff_s = -exp_r * (self.data.delta_d / self.data.delta_a)
        coeff_w = exp_r * self.data.l_d
        self.M.constraint("y_s_cut",
                          Expr.sub(self.y, Expr.add(Expr.mul(Matrix.dense(coeff_s), self.s),
                                                    Expr.mul(Matrix.dense(coeff_w), self.w))),
                          Domain.lessThan(0.0))

        # z[t] >= U0[t] + sum_j exp(r_a[t][j]) * w[j]
        # (tight at the optimum because the defender utilities are positive; use Domain.equalsTo(0.0) if l_d can be negative)
        self.M.constraint("z_w_cut",
                          Expr.sub(self.z, Expr.add(Expr.constTerm(self.data.U0.tolist()),
                                                    Expr.mul(Matrix.dense(exp_r), self.w))),
                          Domain.greaterThan(0.0))

        # Capacity: sum_j A[k][j] * x_j <= C[k], written as sum_j (A[k][j] / delta_a[j]) * (-v_j) <= C[k]
        for k in range(self.data.k):
            self.M.constraint(f"capacity_{k}",
                Expr.dot(list(-self.data.A[k] / self.data.delta_a), self.v),
                Domain.lessThan(float(self.data.C[k])))

        self.M.objective("obj", ObjectiveSense.Maximize, Expr.dot(self.data.pi, self.theta))
        self.M.setSolverParam("numThreads", 8)

    def solve_node(self, z_lb_n, z_ub_n, theta_lb_n, theta_ub_n, time_remaining):
        # Update Z and Theta Parameters
        self.par_z_lb.setValue(z_lb_n)
        self.par_z_ub.setValue(z_ub_n)
        self.par_theta_lb.setValue(theta_lb_n)
        self.par_theta_ub.setValue(theta_ub_n)

        # Update RHS Parameters (for Theta*Z McCormick)
        self.par_mc1_rhs.setValue(-z_lb_n * theta_lb_n)
        self.par_mc2_rhs.setValue(-z_ub_n * theta_ub_n)
        self.par_mc3_rhs.setValue(-z_ub_n * theta_lb_n)
        self.par_mc4_rhs.setValue(-z_lb_n * theta_ub_n)

        start = time.time()
        status = self._solve(time_remaining)

        # Children with a raised theta lower bound are often infeasible by a small margin, and the default
        # (primal) form can stall on them with status Unknown / IllPosed. Solving the dual form with a
        # tighter infeasibility tolerance certifies them; the default form is kept for every other node
        # because it gives more accurate primal solutions.
        if status not in (ProblemStatus.PrimalAndDualFeasible, ProblemStatus.PrimalInfeasible):
            self.M.setSolverParam("intpntSolveForm", "dual")
            self.M.setSolverParam("intpntCoTolInfeas", 1e-10)
            status = self._solve(time_remaining - (time.time() - start))
            self.M.setSolverParam("intpntSolveForm", "free")
            self.M.setSolverParam("intpntCoTolInfeas", 1e-12)
        return status

    def _solve(self, time_remaining):
        if time_remaining <= 0:
            return ProblemStatus.Unknown
        self.M.setSolverParam("optimizerMaxTime", time_remaining)
        try:
            self.M.solve()
        except OptimizeError as e:
            print(f"Warning: node relaxation failed - {e}")
            return ProblemStatus.Unknown
        return self.M.getProblemStatus()


# --- Branch-and-Bound Solver ---
class BB_EXP:
    def __init__(self):
        self.data = None
        self.time_limit = 3600
        self.time_to_solve = 0
        self.time_to_best = 0
        self.best_found_obj = -1e99
        self.best_found_sol = None
        self.gap = 1e-3
        self.nodes_explored = 0
        self.global_ub = float("inf")
        self.final_gap = float("inf")

    def calculate_objective(self, x):
        return calculate_objective(self.data, x)

    def find_bound_s(self, w_lb, w_ub):
        # Range of s_j = w_j * ln w_j on [w_lb_j, w_ub_j] (convex, minimum -1/e at w_j = 1/e)
        cand_y = np.array([w_lb * np.log(w_lb), w_ub * np.log(w_ub)])
        w_crit = np.exp(-1)
        mask = (w_lb <= w_crit) & (w_crit <= w_ub)
        min_vals = np.where(mask, -w_crit, np.min(cand_y, axis=0))
        max_vals = np.max(cand_y, axis=0)
        return min_vals, max_vals

    def find_bound_theta(self, w_lb, w_ub, z_lb, z_ub):
        # (i) theta_t = y_t / z_t with y_t bounded term by term from the bounds of s and w
        lb_s, ub_s = self.find_bound_s(w_lb, w_ub)
        exp_r = np.exp(self.data.r_a)
        coeff_s = -exp_r * (self.data.delta_d / self.data.delta_a)
        coeff_w = exp_r * self.data.l_d
        lb_y = coeff_s @ ub_s + np.sum(np.minimum(coeff_w * w_lb, coeff_w * w_ub), axis=1)
        ub_y = coeff_s @ lb_s + np.sum(np.maximum(coeff_w * w_lb, coeff_w * w_ub), axis=1)
        lb_theta = np.minimum(lb_y / z_lb, lb_y / z_ub)
        ub_theta = np.maximum(ub_y / z_lb, ub_y / z_ub)

        # (ii) theta_t is a convex combination of the defender utilities u^d_j(x_j) in [l_d_j, r_d_j]
        #      and of the outside-option payoff 0, the targets having total weight 1 - U0_t / z_t
        share_lb = 1.0 - self.data.U0 / z_lb
        share_ub = 1.0 - self.data.U0 / z_ub
        u_min, u_max = np.min(self.data.l_d), np.max(self.data.r_d)
        lb_theta = np.maximum(lb_theta, np.minimum(u_min * share_lb, u_min * share_ub))
        ub_theta = np.minimum(ub_theta, np.maximum(u_max * share_lb, u_max * share_ub))
        return lb_theta, ub_theta

    def global_bounds(self):
        w_lb = np.exp(-self.data.delta_a)   # x_j = 1
        w_ub = np.ones(self.data.m)         # x_j = 0
        exp_r = np.exp(self.data.r_a)
        z_lb = self.data.U0 + exp_r @ w_lb
        z_ub = self.data.U0 + exp_r @ w_ub
        theta_lb, theta_ub = self.find_bound_theta(w_lb, w_ub, z_lb, z_ub)
        return w_lb, w_ub, z_lb, z_ub, theta_lb, theta_ub

    def save_solution(self, fname):
        os.makedirs(os.path.dirname(fname), exist_ok=True)
        with open(fname, "w") as f:
            f.write(f"{self.best_found_obj}\n")
            f.write(f"{self.time_to_solve}\n")
            f.write(f"{self.nodes_explored}\n")
            f.write(f"{self.final_gap}\n")
            if self.best_found_sol is not None:
                for j in range(self.data.m):
                    f.write(f"x[{j}] = {self.best_found_sol[j]}\n")

    def push_children(self, node_queue, counter, node, i_branch, upper_bound):
        # --- BRANCHING --- bisect theta or z of type i_branch, whichever interval is wider
        z_lb_n, z_ub_n, theta_lb_n, theta_ub_n, _ = node
        gap_theta = theta_ub_n[i_branch] - theta_lb_n[i_branch]
        gap_z = z_ub_n[i_branch] - z_lb_n[i_branch]

        if gap_theta >= gap_z:
            mid = 0.5 * (theta_lb_n[i_branch] + theta_ub_n[i_branch])

            # Child 1
            t_ub1 = theta_ub_n.copy(); t_ub1[i_branch] = mid
            counter += 1
            child1 = (z_lb_n, z_ub_n, theta_lb_n, t_ub1, upper_bound)
            heapq.heappush(node_queue, (-upper_bound, counter, child1))

            # Child 2
            t_lb2 = theta_lb_n.copy(); t_lb2[i_branch] = mid
            counter += 1
            child2 = (z_lb_n, z_ub_n, t_lb2, theta_ub_n, upper_bound)
            heapq.heappush(node_queue, (-upper_bound, counter, child2))

        else:
            mid = 0.5 * (z_lb_n[i_branch] + z_ub_n[i_branch])

            # Child 1
            z_ub1 = z_ub_n.copy(); z_ub1[i_branch] = mid
            counter += 1
            child1 = (z_lb_n, z_ub1, theta_lb_n, theta_ub_n, upper_bound)
            heapq.heappush(node_queue, (-upper_bound, counter, child1))

            # Child 2
            z_lb2 = z_lb_n.copy(); z_lb2[i_branch] = mid
            counter += 1
            child2 = (z_lb2, z_ub_n, theta_lb_n, theta_ub_n, upper_bound)
            heapq.heappush(node_queue, (-upper_bound, counter, child2))

        return counter

    def branch_and_bound(self, w_lb_g, w_ub_g, z_lb_g, z_ub_g, theta_lb_g, theta_ub_g, start_time, config):
        node_queue = []
        counter = 0
        lost_ub = -float("inf")   # bound of nodes whose relaxation was not solved (time limit, numerical trouble)
        stop_ub = -float("inf")   # bound of the node that stopped the search on bilinear feasibility

        p_solver = PersistentSolver(self.data, w_lb_g.tolist(), w_ub_g.tolist(), config)

        # Node = (z_lb, z_ub, theta_lb, theta_ub, upper bound of its parent)
        root = (z_lb_g, z_ub_g, theta_lb_g, theta_ub_g, float("inf"))
        heapq.heappush(node_queue, (-float("inf"), counter, root))

        while node_queue and (time.time() - start_time) < self.time_limit:
            _, node_id, node = heapq.heappop(node_queue)
            z_lb_n, z_ub_n, theta_lb_n, theta_ub_n, node_ub = node

            # Best-first: node_ub is the largest bound left in the tree, so no open node can improve
            # the incumbent by more than gap
            if node_ub <= self.best_found_obj + self.gap:
                heapq.heappush(node_queue, (-node_ub, node_id, node))
                break

            self.nodes_explored += 1

            remaining = self.time_limit - (time.time() - start_time)

            status = p_solver.solve_node(z_lb_n, z_ub_n, theta_lb_n, theta_ub_n, remaining)

            if status == ProblemStatus.PrimalInfeasible:
                continue
            if status != ProblemStatus.PrimalAndDualFeasible:
                # Relaxation not solved (time limit or numerical trouble): split the node with the bound it already
                # has, so that its region stays in the search, unless its McCormick gap is within the tolerance
                node_bound = min(node_ub, np.sum(self.data.pi * theta_ub_n))
                mc_gap = (z_ub_n - z_lb_n) * (theta_ub_n - theta_lb_n) / (4 * z_lb_n)
                if np.max(mc_gap) > self.gap:
                    counter = self.push_children(node_queue, counter, node, int(np.argmax(mc_gap)), node_bound)
                else:
                    lost_ub = max(lost_ub, node_bound)
                continue

            w_val = np.array(p_solver.w.level())
            y_val = np.array(p_solver.y.level())
            z_val = np.array(p_solver.z.level())
            theta_val = np.array(p_solver.theta.level())

            upper_bound = p_solver.M.primalObjValue()
            tight_ub = np.sum(self.data.pi * theta_ub_n)
            upper_bound = min(upper_bound, tight_ub, node_ub)

            # Recover the coverage x from w and evaluate the true objective
            x_sol = np.clip(-np.log(np.maximum(w_val, 1e-300)) / self.data.delta_a, 0.0, 1.0)
            obj = self.calculate_objective(x_sol)

            if obj > self.best_found_obj:
                self.best_found_obj = obj
                self.best_found_sol = x_sol.copy()
                self.time_to_best = time.time() - start_time
                queue_max_ub = -node_queue[0][0] if node_queue else upper_bound
                current_ub = max(upper_bound, queue_max_ub, lost_ub)
                current_gap = max(0.0, current_ub - self.best_found_obj) / max(1.0, abs(self.best_found_obj)) * 100
                print(f"Node {node_id}, Obj = {self.best_found_obj:.6f}, Time = {self.time_to_best:.4f}, Explored = {self.nodes_explored} nodes, Gap = {current_gap:.6f} %")

            # Prune by bound
            if upper_bound <= self.best_found_obj + self.gap:
                continue

            violations = np.abs(y_val - theta_val * z_val)

            # Bilinear terms satisfied at the node holding the largest bound: the incumbent is optimal
            # (children are queued with their parent's bound, so the node must also dominate the queue).
            # The violation is measured on theta, |y_t / z_t - theta_t|, the scale of the objective tolerance.
            queue_max_ub = -node_queue[0][0] if node_queue else -float("inf")
            if np.max(violations / np.maximum(z_val, 1e-12)) <= self.gap and upper_bound >= queue_max_ub:
                stop_ub = upper_bound
                break

            score = violations * (z_ub_n - z_lb_n) * (theta_ub_n - theta_lb_n)
            i_branch = int(np.argmax(score))

            counter = self.push_children(node_queue, counter, node, i_branch, upper_bound)

        # --- GLOBAL UPPER BOUND ---
        open_ub = max((node[-1] for _, _, node in node_queue), default=-float("inf"))
        self.global_ub = max(self.best_found_obj, open_ub, lost_ub, stop_ub)

        # --- FINAL GAP ---
        if self.best_found_obj > -1e98:
            self.final_gap = max(0.0, self.global_ub - self.best_found_obj) / max(1.0, abs(self.best_found_obj)) * 100
        else:
            self.final_gap = float("inf")

        print(f"Final Gap = {self.final_gap:.6f} %")

        p_solver.M.dispose()

    def solve(self, data, config="", name="test", result_dir=None):
        self.data = data
        start_time = time.time()
        self.best_found_obj = -1e99
        self.best_found_sol = None
        self.time_to_best = 0
        self.nodes_explored = 0
        self.global_ub = float("inf")
        self.final_gap = float("inf")

        w_lb, w_ub, z_lb, z_ub, theta_lb, theta_ub = self.global_bounds()

        self.branch_and_bound(w_lb, w_ub, z_lb, z_ub, theta_lb, theta_ub, start_time=start_time, config=config)

        self.time_to_solve = time.time() - start_time
        print(f"Final Obj = {self.best_found_obj:.4f}, Time = {self.time_to_solve:.4f}, Explored = {self.nodes_explored} nodes")

        if result_dir is not None:
            self.save_solution(os.path.join(result_dir, f"{name}.txt"))


class TimeLimitReached(Exception):
    pass


# --- Gradient-based baseline (SciPy) ---
class GD_SSG:
    def __init__(self):
        self.data = None
        self.time_limit = 3600
        self.method = "SLSQP"
        self.n_starts = 1
        self.time_to_solve = 0
        self.best_found_obj = -1e99
        self.best_found_sol = None
        self.starts_done = 0
        self.pairs = None

    def objective_and_gradient(self, x):
        # df/dx_j = sum_t pi_t * q_jt * (delta_d_j - delta_a_j * (u^d_j(x_j) - theta_t))
        exp_terms = np.exp(self.data.r_a - self.data.delta_a * x)
        u_d = self.data.delta_d * x + self.data.l_d
        q = exp_terms / (self.data.U0 + np.sum(exp_terms, axis=1))[:, None]
        theta = q @ u_d
        grad = self.data.pi @ (q * (self.data.delta_d - self.data.delta_a * (u_d - theta[:, None])))
        return self.data.pi @ theta, grad

    def is_feasible(self, x, tol=1e-6):
        if np.any(self.data.A @ x > self.data.C + tol):
            return False
        if self.pairs is not None:
            I, J, r_ij = self.pairs
            if np.any(x[I] - x[J] > r_ij + tol):
                return False
        return True

    def starting_point(self, rng, i):
        # First start: the same coverage on every target, as large as the capacities allow; then random points,
        # shrunk towards their mean until they satisfy the pairwise constraints (scaling down keeps them satisfied)
        if i == 0:
            x = np.ones(self.data.m)
        else:
            x = rng.uniform(0.0, 1.0, self.data.m)
            if self.pairs is not None:
                I, J, r_ij = self.pairs
                diff = x[I] - x[J]
                pos = diff > 0
                if np.any(pos):
                    lam = min(1.0, np.min(r_ij[pos] / diff[pos]))
                    x = x.mean() + lam * (x - x.mean())
        load = np.max(self.data.A @ x / self.data.C)
        return x / max(1.0, load)

    def save_solution(self, fname):
        os.makedirs(os.path.dirname(fname), exist_ok=True)
        with open(fname, "w") as f:
            f.write(f"{self.best_found_obj}\n")
            f.write(f"{self.time_to_solve}\n")
            f.write(f"{self.starts_done}\n")
            if self.best_found_sol is not None:
                for j in range(self.data.m):
                    f.write(f"x[{j}] = {self.best_found_sol[j]}\n")

    def solve(self, data, config="", name="test", result_dir=None, seed=0):
        self.data = data
        start_time = time.time()
        self.best_found_obj = -1e99
        self.best_found_sol = None
        self.starts_done = 0
        self.pairs = pairwise_terms(data, config)
        rng = np.random.default_rng(seed)

        bounds = [(0.0, 1.0)] * data.m
        constraints = [{"type": "ineq", "fun": lambda x: data.C - data.A @ x, "jac": lambda x: -data.A}]

        if self.pairs is not None:
            # r[i][j] - x_i + x_j >= 0 for every ordered pair i != j
            I, J, r_ij = self.pairs
            jac_pair = np.zeros((len(I), data.m))
            jac_pair[np.arange(len(I)), I] = -1.0
            jac_pair[np.arange(len(I)), J] = 1.0
            constraints.append({"type": "ineq", "fun": lambda x: r_ij - x[I] + x[J], "jac": lambda x: jac_pair})

        def neg_objective(x):
            obj, grad = self.objective_and_gradient(x)
            return -obj, -grad

        # The time limit is checked after every iteration. On time out the last iterate is kept: it is feasible,
        # because all the constraints are linear and the starting points are feasible.
        last = {}

        def check_time(xk, *args):
            last["x"] = np.array(xk, copy=True)
            if time.time() - start_time >= self.time_limit:
                raise TimeLimitReached

        while self.starts_done < self.n_starts and (time.time() - start_time) < self.time_limit:
            x0 = self.starting_point(rng, self.starts_done)
            last["x"] = x0
            try:
                res = minimize(neg_objective, x0, jac=True, method=self.method, bounds=bounds,
                               constraints=constraints, options={"maxiter": 1000}, callback=check_time)
                x_sol = res.x
            except TimeLimitReached:
                x_sol = last["x"]
            self.starts_done += 1

            x_sol = np.clip(x_sol, 0.0, 1.0)
            if not self.is_feasible(x_sol):
                continue
            obj = calculate_objective(data, x_sol)
            if obj > self.best_found_obj:
                self.best_found_obj = obj
                self.best_found_sol = x_sol.copy()

        self.time_to_solve = time.time() - start_time
        print(f"{self.method}: Obj = {self.best_found_obj:.4f}, Time = {self.time_to_solve:.4f}, Starts = {self.starts_done}")

        if result_dir is not None:
            self.save_solution(os.path.join(result_dir, f"{name}.txt"))


# --- Main ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--t", type=int, nargs="+", required=True, help="List of t values (number of attacker types)")
    parser.add_argument("--m", type=int, nargs="+", default=[20, 50, 100, 200], help="List of m values (number of targets)")
    parser.add_argument("--k", type=int, nargs="+", default=[5], help="List of k values (number of capacity constraints)")
    parser.add_argument("--id", type=int, nargs="+", default=list(range(1, 11)), help="List of instance ids")
    parser.add_argument("--mode", type=str, choices=["BB", "single", "GD"], default="BB",
                        help="BB = B&B on the mixed QR model, "
                             "single = B&B on the single-type QR surrogate, evaluated on the mixed QR model, "
                             "GD = gradient-based baseline")
    parser.add_argument("--time_limit", type=float, default=3600, help="Time limit per instance (s)")
    parser.add_argument("--gap", type=float, default=1e-3, help="Optimality tolerance of the B&B")
    parser.add_argument("--gd_method", type=str, choices=["SLSQP", "trust-constr"], default="SLSQP", help="SciPy solver of the GD mode")
    parser.add_argument("--n_starts", type=int, default=1, help="Number of starting points of the GD mode")
    parser.add_argument("--config", type=str, choices=["", "same_b"], default="",
                        help="Use 'same_b' (same attacker sensitivity for all targets + pairwise coverage constraints) or leave empty")
    parser.add_argument("--data_dir", type=str, default=None, help="Default: data/ (data_homo/ with --config same_b)")
    parser.add_argument("--result_dir", type=str, default=None, help="Default: results/ (results_homo/ with --config same_b)")
    args = parser.parse_args()

    config = args.config
    if args.data_dir is None:
        args.data_dir = os.path.join(BASE_DIR, "data_homo" if config == "same_b" else "data")
    if args.result_dir is None:
        args.result_dir = os.path.join(BASE_DIR, "results_homo" if config == "same_b" else "results")

    tag = f"GD_{args.gd_method}" if args.mode == "GD" else args.mode
    os.makedirs(args.result_dir, exist_ok=True)

    for t_val, m_val, k_val, id_val in tqdm(list(product(args.t, args.m, args.k, args.id))):
        output_path = os.path.join(args.result_dir, f"{tag}_{t_val}.csv")

        if not os.path.exists(output_path):
            with open(output_path, "w") as f:
                if args.mode == "BB":
                    f.write("m, t, k, id, opt_obj, runtime, nodes, gap\n")
                elif args.mode == "single":
                    f.write("m, t, k, id, single_obj, opt_obj, loss_pct, runtime, nodes\n")
                else:
                    f.write("m, t, k, id, gd_obj, runtime, starts, bb_obj, improve_pct\n")

        name = f"{m_val}_{t_val}_{k_val}_{id_val}"
        print(f"\nProcessing Instance: {name}")

        path = os.path.join(args.data_dir, f"{name}.txt")
        if not os.path.exists(path):
            print(f"Skipping {name} - File not found.")
            continue

        data = Data()
        data.read_data(path, config=config)

        # Mixed QR optimum from an earlier BB run, used by the single and GD modes
        bb_obj = read_objective(os.path.join(args.result_dir, "BB", f"{name}.txt"))

        if args.mode == "BB":
            solver = BB_EXP()
            solver.time_limit, solver.gap = args.time_limit, args.gap
            solver.solve(data, config=config, name=name, result_dir=os.path.join(args.result_dir, tag))

            with open(output_path, "a") as f:
                f.write(f"{m_val}, {t_val}, {k_val}, {id_val}, "
                f"{solver.best_found_obj}, {solver.time_to_solve}, "
                f"{solver.nodes_explored}, {solver.final_gap}\n")

        elif args.mode == "single":
            solver = BB_EXP()
            solver.time_limit, solver.gap = args.time_limit, args.gap
            solver.solve(data.transform_data_to_single(), config=config, name=name)

            single_obj = calculate_objective(data, solver.best_found_sol) if solver.best_found_sol is not None else float("nan")
            loss = (bb_obj - single_obj) / abs(bb_obj) * 100 if bb_obj is not None else float("nan")
            print(f"Single QR solution on the mixed QR model: Obj = {single_obj:.4f}, Loss = {loss:.4f} %")

            with open(output_path, "a") as f:
                f.write(f"{m_val}, {t_val}, {k_val}, {id_val}, "
                f"{single_obj}, {bb_obj}, {loss}, "
                f"{solver.time_to_solve}, {solver.nodes_explored}\n")

        else:
            solver = GD_SSG()
            solver.time_limit, solver.method, solver.n_starts = args.time_limit, args.gd_method, args.n_starts
            solver.solve(data, config=config, name=name, result_dir=os.path.join(args.result_dir, tag))

            found = bb_obj is not None and solver.best_found_sol is not None
            improve = (bb_obj - solver.best_found_obj) / abs(solver.best_found_obj) * 100 if found else float("nan")

            with open(output_path, "a") as f:
                f.write(f"{m_val}, {t_val}, {k_val}, {id_val}, "
                f"{solver.best_found_obj}, {solver.time_to_solve}, "
                f"{solver.starts_done}, {bb_obj}, {improve}\n")

        gc.collect()
