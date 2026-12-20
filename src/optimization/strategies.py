"""Strategies A-C: heuristic allocation under the same restrictions, repaired to integer feasibility."""

from __future__ import annotations

import numpy as np

from src.config import ONLINE
from src.data.generator import largest_remainder
from src.optimization.problem import AllocationProblem, InfeasibleAllocationError, check_feasibility, validate_plan


def _carry_mask(p: AllocationProblem, W: np.ndarray) -> np.ndarray:
    """Boolean [S, L]: cells that may receive stock. Optional store x style-colour groups whose proportional share
    would not even cover the display minimum are not carried; mandatory groups and online are always carried."""
    o = p.cfg.opt
    carry = p.elig.copy()
    share = W / np.maximum(W.sum(1, keepdims=True), 1e-12)
    for sc, j, ids in p.groups():
        if not p.is_mandatory(j, ids) and (p.U[ids] * share[ids, j]).sum() < o.display_min_units:
            carry[ids, j] = False
    return carry


def _display_kit(p: AllocationProblem, W: np.ndarray, carry: np.ndarray) -> np.ndarray:
    """Give every carried store x style-colour its display kit (min sizes x 1 unit, then extras by weight)."""
    o = p.cfg.opt
    kit = np.zeros((p.S, p.L), int)
    supply = p.U.copy()
    by_sc: dict[int, list] = {}
    for sc, j, ids in p.groups():
        if carry[ids[0], j]:
            by_sc.setdefault(sc, []).append((j, ids))
    for sc, lst in by_sc.items():
        lst.sort(key=lambda t: (not p.is_mandatory(t[0], t[1]), -W[t[1], t[0]].sum()))  # mandatory first, then by demand
        dropped = []
        for j, ids in lst:
            order = [i for i in ids[np.argsort(-W[ids, j], kind="stable")] if supply[i] > 0]
            if len(order) < o.display_min_sizes or supply[ids].sum() < o.display_min_units:
                if p.is_mandatory(j, ids):
                    raise InfeasibleAllocationError(
                        [f"cannot build mandatory display kit for {p.public.catalog.product_id[ids[0]]}"]
                    )
                dropped.append((j, ids))  # optional group cannot be supplied -> not carried
                continue
            for i in order[: o.display_min_sizes]:
                kit[i, j] += 1
                supply[i] -= 1
            extra = o.display_min_units - kit[ids, j].sum()
            while extra > 0:
                cand = [i for i in order if supply[i] > 0]
                if not cand:
                    raise InfeasibleAllocationError([f"display units unavailable for {p.public.catalog.product_id[ids[0]]}"])
                i = max(cand, key=lambda i: W[i, j] / (kit[i, j] + 1))
                kit[i, j] += 1
                supply[i] -= 1
                extra -= 1
        for j, ids in dropped:
            carry[ids, j] = False
    return kit


def allocate_by_weights(p: AllocationProblem, W: np.ndarray) -> np.ndarray:
    """Integer allocation proportional to weights W[S, L], pushing all pushable stock U (maximum push), honouring
    eligibility, display kits, store capacity and the online minimum share. Raises InfeasibleAllocationError."""
    reasons = check_feasibility(p)
    if reasons:
        raise InfeasibleAllocationError(reasons)
    o = p.cfg.opt
    W = np.where(p.elig, np.maximum(W, 0.0), 0.0)
    dead = W.sum(1) <= 0
    W[dead] = p.elig[dead].astype(float)  # no signal at all -> equal weights over eligible cells
    carry = _carry_mask(p, W)
    kit = _display_kit(p, W, carry)
    W = np.where(carry, W + 1e-9, 0.0)  # deterministic tie-break; dropped groups stay at zero
    X = kit.copy()
    f = np.ones(p.L)
    for _ in range(80):  # capacity / online-share scaling of weights
        Wf = W * f[None, :]
        share = Wf / np.maximum(Wf.sum(1, keepdims=True), 1e-12)
        ideal = p.U[:, None] * share
        load = np.maximum(ideal, kit).sum(0)
        over = load > p.cap
        on_share = ideal[:, ONLINE].sum() / max(ideal.sum(), 1e-9)
        if not over.any() and on_share >= o.online_min_share:
            break
        f[over] *= (p.cap[over] / load[over]) * 0.995
        if on_share < o.online_min_share:
            f[ONLINE] *= 1.05
    Wf = W * f[None, :]
    share = Wf / np.maximum(Wf.sum(1, keepdims=True), 1e-12)
    ideal = p.U[:, None] * share
    for i in range(p.S):
        rem = int(p.U[i] - X[i].sum())
        if rem <= 0 or share[i].sum() <= 0:
            continue
        deficit = np.maximum(ideal[i] - X[i], 0.0)
        X[i] += largest_remainder(rem, deficit if deficit.sum() > 0 else share[i])
    # capacity repair: trim removable units (above the kit) from overloaded locations, re-home when possible
    for j in range(p.L):
        guard = 0
        while X[:, j].sum() > p.cap[j] and guard < 200000:
            guard += 1
            removable = (X[:, j] - kit[:, j]) > 0
            if not removable.any():
                raise InfeasibleAllocationError([f"capacity of location {j} is below its display kits"])
            score = np.where(removable, W[:, j] / np.maximum(X[:, j], 1), np.inf)
            i = int(np.argmin(score))
            X[i, j] -= 1
            room = (X.sum(0) < p.cap) & carry[i]
            room[j] = False
            if room.any() and X[i].sum() < p.U[i]:
                X[i, int(np.argmax(np.where(room, W[i], -1)))] += 1
    # online minimum-share repair
    guard = 0
    while X[:, ONLINE].sum() < o.online_min_share * X.sum() and guard < 200000:
        guard += 1
        if X[:, ONLINE].sum() >= p.cap[ONLINE]:
            break
        cand = np.argwhere((X[:, :ONLINE] - kit[:, :ONLINE] > 0) & carry[:, ONLINE][:, None])
        if len(cand) == 0:
            break
        i, j = max(map(tuple, cand), key=lambda t: W[t[0], ONLINE] / max(W[t[0], t[1]], 1e-9))
        X[i, j] -= 1
        X[i, ONLINE] += 1
    bad = validate_plan(p, X)
    if bad:
        raise InfeasibleAllocationError(["repair failed: " + "; ".join(bad[:3])])
    return X


def strategy_equal(p: AllocationProblem) -> np.ndarray:
    """A: equal allocation across all eligible selling locations (stores + online)."""
    return allocate_by_weights(p, p.elig.astype(float))


def strategy_history(p: AllocationProblem) -> np.ndarray:
    """B: proportional to last season's OBSERVED sales of the analogous SKU at each location."""
    h = p.public.history
    last = h[h.season == h.season.max()]
    W = np.zeros((p.S, p.L))
    np.add.at(W, (last.sku_idx.to_numpy(), last.loc_idx.to_numpy()), last.units_sold.to_numpy())
    return allocate_by_weights(p, W)


def strategy_forecast(p: AllocationProblem) -> np.ndarray:
    """C: proportional to the forecast season demand per SKU x location."""
    return allocate_by_weights(p, p.fc.mu.sum(2))
