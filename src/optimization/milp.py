"""Strategy D: constrained integer optimisation (OR-Tools MPSolver / SCIP).

Formulation (see README for the full write-up). For SKU i and eligible location j let x_ij be integer units pushed at t0,
D_ij ~ NB(mu_ij, alpha) the demand over the allocation horizon H. Cell cost
    C_ij(x) = cu_i E[(D-x)^+] + co_i E[(x-D)^+]          (convex on the integers)
is represented exactly by tangent cuts c_ij >= C_ij(k) + m_ij(k) (x_ij - k), k = 0..K, m = C(k+1)-C(k).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from ortools.linear_solver import pywraplp
from scipy.stats import nbinom

from src.config import ONLINE
from src.optimization.problem import AllocationProblem, InfeasibleAllocationError, check_feasibility, validate_plan


@dataclass
class SolveResult:
    X: np.ndarray | None
    status: str  # OPTIMAL | FEASIBLE | INFEASIBLE | NOT_SOLVED | PRECHECK_INFEASIBLE
    objective: float = np.nan
    best_bound: float = np.nan
    gap: float = np.nan
    runtime_s: float = np.nan
    n_vars: int = 0
    n_int: int = 0
    n_cons: int = 0
    proven_optimal: bool = False
    expected_cost_breakdown: dict = field(default_factory=dict)
    note: str = ""


def _over(mu, alpha, K):
    """E[(x-D)^+] for x = 0..K and F(x) = P(D <= x), D ~ NB(mean mu, alpha)."""
    ks = np.arange(0, K + 1)
    if mu <= 1e-9:
        F = np.ones(K + 1)
    else:
        n = 1.0 / alpha
        F = nbinom.cdf(ks, n, n / (n + mu))
    return np.concatenate([[0.0], np.cumsum(F)[:-1]]), F  # over(x+1) = over(x) + F(x)


def cell_cost_tables(mu_early, mu_season, alpha, cu, co, K, phi=0.0):
    """C(k) = cu E[(D_early-k)^+] + phi cu E[(D_season-k)^+] + co E[(k-D_season)^+], k = 0..K; m(k) = C(k+1)-C(k)."""
    K = int(K)
    ks = np.arange(0, K + 1)
    over_e, F_e = _over(mu_early, alpha, K)
    over_s, F_s = _over(mu_season, alpha, K)
    under_e = mu_early - ks + over_e  # E[(D-x)+] = E[(x-D)+] + mu - x
    under_s = mu_season - ks + over_s
    C = cu * under_e + phi * cu * under_s + co * over_s
    m = co * F_s - cu * (1 - F_e) - phi * cu * (1 - F_s)
    return C, m


def expected_cell_cost(mu_early, mu_season, alpha, cu, co, x, phi=0.0):
    C, _ = cell_cost_tables(mu_early, mu_season, alpha, cu, co, max(int(x), 1), phi)
    return float(C[int(x)])


def solve_allocation(
    p: AllocationProblem, time_limit_s=None, rel_gap=None, hint: np.ndarray | None = None, force_full_push: bool | None = None
) -> SolveResult:
    o = p.cfg.opt
    time_limit_s = o.milp_time_limit_s if time_limit_s is None else time_limit_s
    rel_gap = o.milp_rel_gap if rel_gap is None else rel_gap
    full = o.force_full_push if force_full_push is None else force_full_push
    t0 = time.perf_counter()
    reasons = check_feasibility(p)
    if reasons:
        return SolveResult(None, "PRECHECK_INFEASIBLE", runtime_s=time.perf_counter() - t0, note="; ".join(reasons))
    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        raise RuntimeError("SCIP backend unavailable in this OR-Tools build")
    S, L, alpha = p.S, p.L, p.fc.alpha
    inf = solver.infinity()
    x, cvar, y = {}, {}, {}
    n_cons = 0
    for i in range(S):
        for j in range(L):
            if not p.elig[i, j]:
                continue
            M = int(min(p.U[i], p.cap[j]))
            x[i, j] = solver.IntVar(0, M, f"x_{i}_{j}")
            cvar[i, j] = solver.NumVar(0, inf, f"c_{i}_{j}")
            q = nbinom.ppf(0.9995, 1 / alpha, 1 / (1 + alpha * max(p.mu_H[i, j], 1e-9))) if p.mu_H[i, j] > 0 else 0
            K = int(min(M, max(q + 2, 2)))
            C, m = cell_cost_tables(p.mu_early[i, j], p.mu_H[i, j], alpha, p.cu[i], p.co[i], K, o.late_underage_share)
            for k in range(K + 1):
                ct = solver.Constraint(C[k] - m[k] * k, inf)
                ct.SetCoefficient(cvar[i, j], 1.0)
                ct.SetCoefficient(x[i, j], -float(m[k]))
                n_cons += 1
    # SKU stock
    for i in range(S):
        cells = [x[i, j] for j in range(L) if (i, j) in x]
        if not cells:
            continue
        ct = solver.Constraint(float(p.U[i]) if full else 0.0, float(p.U[i]))
        for v in cells:
            ct.SetCoefficient(v, 1.0)
        n_cons += 1
    # capacity
    for j in range(L):
        ct = solver.Constraint(0, float(p.cap[j]))
        for i in range(S):
            if (i, j) in x:
                ct.SetCoefficient(x[i, j], 1.0)
        n_cons += 1
    # display rules (stores): carry binary z; if carried: >= display_min_units and >= display_min_sizes sizes with >=1 unit
    n_bin = 0
    for sc, j, ids in p.groups():
        z = solver.BoolVar(f"z_{sc}_{j}")
        if p.is_mandatory(j, ids):
            z.SetBounds(1, 1)
        n_bin += 1
        ct = solver.Constraint(0, inf)  # sum_sizes x >= D_min z
        cy = solver.Constraint(0, inf)  # sum_sizes y >= m z
        for i in ids:
            ct.SetCoefficient(x[i, j], 1.0)
            y[i, j] = solver.BoolVar(f"y_{i}_{j}")
            n_bin += 1
            cy.SetCoefficient(y[i, j], 1.0)
            a_ = solver.Constraint(-inf, 0)  # y <= x
            a_.SetCoefficient(y[i, j], 1.0)
            a_.SetCoefficient(x[i, j], -1.0)
            Mx = float(min(p.U[i], p.cap[j]))
            b_ = solver.Constraint(-inf, 0)  # x <= M y
            b_.SetCoefficient(x[i, j], 1.0)
            b_.SetCoefficient(y[i, j], -Mx)
            c_ = solver.Constraint(-inf, 0)  # y <= z
            c_.SetCoefficient(y[i, j], 1.0)
            c_.SetCoefficient(z, -1.0)
            n_cons += 5
        ct.SetCoefficient(z, -float(o.display_min_units))
        cy.SetCoefficient(z, -float(o.display_min_sizes))
    # online minimum share: sum x_online >= theta * sum x
    ct = solver.Constraint(0, inf)
    for (i, j), v in x.items():
        ct.SetCoefficient(v, (1.0 - o.online_min_share) if j == ONLINE else -o.online_min_share)
    n_cons += 1
    # imbalance |sum_i x_ij - share_j * T|
    share = p.mu_H.sum(0) / max(p.mu_H.sum(), 1e-9)
    dvars = []
    for j in range(L):
        d = solver.NumVar(0, inf, f"d_{j}")
        dvars.append(d)
        for sgn in (1, -1):
            ct = solver.Constraint(0, inf)  # d >= sgn*(sum_i x_ij - share_j * T)
            ct.SetCoefficient(d, 1.0)
            for (i, jj), v in x.items():
                coef = (1.0 if jj == j else 0.0) - share[j]
                ct.SetCoefficient(v, -sgn * coef)
            n_cons += 1
    obj = solver.Objective()
    for v in cvar.values():
        obj.SetCoefficient(v, 1.0)
    for d in dvars:
        obj.SetCoefficient(d, o.imbalance_lambda)
    obj.SetMinimization()
    if hint is not None and validate_plan(p, hint) == []:
        solver.SetHint([x[k] for k in x], [float(hint[k]) for k in x])
    solver.SetTimeLimit(int(time_limit_s * 1000))
    solver.SetNumThreads(int(o.milp_threads))
    solver.SetSolverSpecificParametersAsString(f"limits/gap = {rel_gap}\nrandomization/randomseedshift = 1\n")
    st = solver.Solve()
    rt = time.perf_counter() - t0
    n_int = len(x) + n_bin
    n_vars = solver.NumVariables()
    if st in (pywraplp.Solver.INFEASIBLE,):
        return SolveResult(
            None, "INFEASIBLE", runtime_s=rt, n_vars=n_vars, n_int=n_int, n_cons=n_cons, note="solver proved the model infeasible"
        )
    if st not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return SolveResult(
            None, "NOT_SOLVED", runtime_s=rt, n_vars=n_vars, n_int=n_int, n_cons=n_cons, note=f"solver status code {st}"
        )
    X = np.zeros((S, L), int)
    for (i, j), v in x.items():
        X[i, j] = int(round(v.solution_value()))
    bad = validate_plan(p, X)
    if bad:
        raise RuntimeError("MILP returned a plan violating constraints: " + "; ".join(bad[:3]))
    objv, bound = obj.Value(), obj.BestBound()
    gap = abs(objv - bound) / max(abs(objv), 1e-9)
    proven = (st == pywraplp.Solver.OPTIMAL) and gap <= 1e-6
    status = "OPTIMAL" if proven else "FEASIBLE"
    note = "" if proven else f"gap {gap:.4%} (limit {rel_gap:.2%}); NOT proven optimal"
    return SolveResult(
        X,
        status,
        objv,
        bound,
        gap,
        rt,
        n_vars,
        n_int,
        n_cons,
        proven,
        {"imbalance_term": float(sum(d.solution_value() for d in dvars) * o.imbalance_lambda)},
        note,
    )


def strategy_optimized(p: AllocationProblem, hint=None, force_full_push=None) -> tuple[np.ndarray, SolveResult]:
    res = solve_allocation(p, hint=hint, force_full_push=force_full_push)
    if res.X is None:
        if res.status in ("INFEASIBLE", "PRECHECK_INFEASIBLE"):
            raise InfeasibleAllocationError([res.note])
        raise RuntimeError(f"MILP produced no feasible solution ({res.status}): {res.note}")
    return res.X, res
