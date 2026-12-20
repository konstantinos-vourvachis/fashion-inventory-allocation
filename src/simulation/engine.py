"""12-week weekly-review simulation with lead times, in-transit stock, outstanding orders and a full movement ledger.

Timeline of week t (0-indexed):  receipts arriving at t -> weekly review & decisions (information up to t-1 sales only)
-> demand realised -> sales / lost sales -> end-of-week stock snapshot.
Decisions never receive the demand tensor: `decide()` only sees stock, pipelines and PAST observed sales via `Posterior`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import nbinom

from src.analytics.forecast import Forecast
from src.config import ONLINE, Config
from src.data.generator import largest_remainder
from src.data.schema import PublicData


def nb_quantile(m, alpha, q):
    """Vectorised NB(mean m, var m + alpha m^2) quantile; m can be any shape."""
    m = np.asarray(m, float)
    q = np.broadcast_to(q, m.shape)
    n = 1.0 / alpha
    out = nbinom.ppf(q, n, n / (n + np.maximum(m, 1e-12)))
    return np.where(m <= 1e-9, 0.0, np.nan_to_num(out, nan=0.0))


@dataclass
class Posterior:
    """Gamma-Poisson level correction rho per style-colour x location (pooled over sizes), from OBSERVED sales."""

    a: float
    A: np.ndarray  # [n_sc, L] accumulated effective sales
    B: np.ndarray  # [n_sc, L] accumulated prior-forecast exposure

    @classmethod
    def new(cls, n_sc, L, a):
        return cls(a, np.zeros((n_sc, L)), np.zeros((n_sc, L)))

    @property
    def rho(self):
        return (self.a + self.A) / (self.a + self.B)

    def update(self, sales, stock_before, mu0_t, Z=5):
        """sales/stock_before/mu0_t: [S, L]. Censored cells (all stock sold) never reduce the estimate."""
        rho_c = np.repeat(self.rho, Z, axis=0)
        censored = (sales >= stock_before) & (stock_before > 0)
        y_eff = np.where(censored, np.maximum(sales, mu0_t * rho_c), sales)
        n_sc = self.A.shape[0]
        self.A += y_eff.reshape(n_sc, Z, -1).sum(1)
        self.B += mu0_t.reshape(n_sc, Z, -1).sum(1)


@dataclass
class Decisions:
    ship: np.ndarray  # [S, L] DC -> location
    order: np.ndarray  # [S] supplier order units
    transfers: list  # (s, from_loc, to_loc, qty)
    detail: dict = field(default_factory=dict)


def _lr_rows(total, weights):
    """Integer split of total over weights per row via largest remainder; rows independent."""
    out = np.zeros_like(weights, dtype=int)
    for i in range(weights.shape[0]):
        if total[i] > 0 and weights[i].sum() > 0:
            out[i] = largest_remainder(int(total[i]), weights[i])
    return out


def decide(
    t, W, onhand, dc, inbound, sup_pipe, budget, sup_left, fc: Forecast, rho_sc, public: PublicData, cfg: Config
) -> Decisions:
    rp, ec = cfg.rep, cfg.econ
    S, L = onhand.shape
    alpha = fc.alpha
    ship_lead = np.array([rp.ship_lead_store] * ONLINE + [rp.ship_lead_online])
    rem = W - t
    rho = np.repeat(rho_sc, 5, axis=0)  # [S, L]
    mu_rem = fc.mu[:, :, t:] * rho[:, :, None]
    cum = np.concatenate([np.zeros((S, L, 1)), np.cumsum(mu_rem, 2)], 2)  # [S, L, rem+1]
    ip = onhand + inbound
    pnet = public.price * (1 - public.disc[t][public.style_of])
    margin = pnet - public.cost
    cu = margin + ec.goodwill_rate * pnet
    pi_t = rp.strand_prob_end * (t + 1) / W
    need = np.zeros((S, L), int)
    s_lvls, S_lvls = np.zeros((S, L)), np.zeros((S, L))
    for l in range(L):
        lead = ship_lead[l]
        if t + lead > W - 1:
            continue
        co = ec.holding_rate_weekly * public.cost * (lead + 1) + public.cost * (1 - ec.salvage_rate_of_cost) * pi_t
        q = np.clip(cu / (cu + co), rp.cr_lo, rp.cr_hi)
        n1, n2 = min(lead, rem), min(lead + 1, rem)
        s_lvl = np.ceil(nb_quantile(cum[:, l, n1], alpha, q))
        S_lvl = np.minimum(np.ceil(nb_quantile(cum[:, l, n2], alpha, q)), np.ceil(nb_quantile(cum[:, l, rem], alpha, q)))
        s_lvl = np.minimum(s_lvl, S_lvl)
        s_lvls[:, l], S_lvls[:, l] = s_lvl, S_lvl
        trig = (ip[:, l] <= s_lvl) & public.elig[:, l]
        need[:, l] = np.where(trig, np.maximum(S_lvl - ip[:, l], 0), 0).astype(int)
    # location capacity (on hand + inbound)
    room = np.maximum(public.capacity - ip.sum(0), 0)
    for l in range(L):
        tot = need[:, l].sum()
        if tot > room[l]:
            need[:, l] = np.floor(need[:, l] * room[l] / tot).astype(int)
    # DC availability
    ship = need.copy()
    tot_need = need.sum(1)
    short = tot_need > dc
    if short.any():
        ship[short] = _lr_rows(dc[short], need[short].astype(float))
    ship = np.minimum(ship, need)
    # stock transfers (store/online -> location) where justified and DC cannot serve
    transfers = []
    room_left = np.maximum(public.capacity - (ip + ship).sum(0), 0)
    if rp.enable_transfers and rem > rp.transfer_lead + 1:
        deficit = need - ship
        for s in np.where(deficit.sum(1) > 0)[0]:
            if margin[s] < 3 * ec.transfer_cost:
                continue  # not justified economically
            surplus = np.maximum(onhand[s] - S_lvls[s] - 1, 0).astype(int)
            for r in np.argsort(-deficit[s]):
                if deficit[s, r] <= 0:
                    continue
                for dnr in np.argsort(-surplus):
                    if dnr == r or surplus[dnr] <= 0:
                        continue
                    q = int(min(deficit[s, r], surplus[dnr], room_left[r]))
                    if q > 0:
                        room_left[r] -= q
                        transfers.append((int(s), int(dnr), int(r), q))
                        surplus[dnr] -= q
                        deficit[s, r] -= q
                    if deficit[s, r] <= 0:
                        break
    # supplier order (echelon inventory position)
    order = np.zeros(S, int)
    L_sup = rp.supplier_lead_weeks
    if t + L_sup + 1 <= W - 1:
        nip = (dc - ship.sum(1)) + (ip + ship).sum(1) + sup_pipe
        ns_ = min(L_sup + 2, rem)
        nS_ = min(L_sup + 3, rem)
        net_pos = (nip,)
        mw = lambda n: cum[:, :, n].sum(1)  # noqa: E731
        v = lambda n: (cum[:, :, n] + alpha * cum[:, :, n] ** 2).sum(1)  # noqa: E731
        q_sup = np.clip(
            cu / (cu + ec.holding_rate_weekly * public.cost * (L_sup + 3) + public.cost * (1 - ec.salvage_rate_of_cost) * pi_t),
            rp.cr_lo,
            rp.cr_hi,
        )

        def qn(n):
            m, var = mw(n), v(n)
            a_eff = np.where(m > 0, np.maximum(var - m, 1e-6) / np.maximum(m, 1e-9) ** 2, alpha)
            nn = 1.0 / a_eff
            out = nbinom.ppf(q_sup, nn, nn / (nn + np.maximum(m, 1e-12)))
            return np.where(m <= 1e-9, 0, np.nan_to_num(out))

        s_sup = np.ceil(qn(ns_))
        S_sup = np.minimum(np.ceil(qn(nS_)), np.ceil(qn(rem)))
        want = np.where(net_pos[0] <= s_sup, np.maximum(S_sup - net_pos[0], 0), 0).astype(int)
        want = np.minimum(want, sup_left)
        left = budget
        for s in np.argsort(-(public.price - public.cost) / public.cost, kind="stable"):
            if want[s] <= 0:
                continue
            q = int(min(want[s], np.floor(left / public.cost[s])))
            if q > 0:
                order[s] = q
                left -= q * public.cost[s]
    return Decisions(ship, order, transfers)


@dataclass
class SimResult:
    demand: np.ndarray
    sales: np.ndarray
    lost: np.ndarray
    onhand_end: np.ndarray  # [S, L, W]
    dc_end: np.ndarray  # [S, W]
    X0: np.ndarray
    ledger: list  # movement rows (week, sku, loc, type, qty)
    ships: list
    orders: list
    transfers: list
    ordered_units: np.ndarray  # [S]
    received_sup: np.ndarray  # [S] units received from supplier by season end
    transit_end: int
    leftover_units_s: np.ndarray  # [S] physical + in-transit leftover per SKU
    public: PublicData = None
    replen_shipped_units: np.ndarray = None  # [S, L]
    transfer_units: int = 0


def simulate(
    public: PublicData,
    fc: Forecast,
    X0: np.ndarray,
    demand: np.ndarray,
    delays: np.ndarray,
    cfg: Config,
    lead_shift: int = 0,
    record_ledger: bool = True,
) -> SimResult:
    S, L, W = demand.shape
    rp = cfg.rep
    ship_lead = np.array([rp.ship_lead_store] * ONLINE + [rp.ship_lead_online])
    onhand = X0.astype(int).copy()
    dc = (public.initial_supply - public.wholesale_res - X0.sum(1)).astype(int)
    assert (dc >= 0).all(), "allocation exceeds available stock"
    arr_loc = np.zeros((W + 8, S, L), int)
    arr_sup = np.zeros((W + 14, S), int)
    sup_left = public.supplier_avail.astype(int).copy()
    budget = float(public.replen_budget)
    post = Posterior.new(S // 5, L, rp.posterior_prior_units)
    sales = np.zeros((S, L, W), int)
    lost = np.zeros((S, L, W), int)
    oh_end = np.zeros((S, L, W), int)
    dc_end = np.zeros((S, W), int)
    ledger, ships, orders, trans = [], [], [], []
    ordered = np.zeros(S, int)
    recv_sup = np.zeros(S, int)
    rep_ship = np.zeros((S, L), int)
    n_tr = 0

    def log(week, kind, arr_s, loc, qty):
        for s, q in zip(arr_s, qty):
            if q:
                ledger.append((week, int(s), loc, kind, int(q)))

    if record_ledger:
        for l in range(L):
            idx = np.nonzero(X0[:, l])[0]
            log(0, "initial_allocation", idx, l, X0[idx, l])
        idx = np.nonzero(public.wholesale_res)[0]
        log(0, "wholesale_shipment", idx, -2, public.wholesale_res[idx])
        idx = np.nonzero(dc)[0]
        log(0, "dc_opening", idx, -1, dc[idx])

    for t in range(W):
        # 1. receipts
        onhand += arr_loc[t]
        dc += arr_sup[t]
        recv_sup += arr_sup[t]
        if record_ledger:
            for l in range(L):
                idx = np.nonzero(arr_loc[t, :, l])[0]
                log(t + 1, "receipt_location", idx, l, arr_loc[t, idx, l])
            idx = np.nonzero(arr_sup[t])[0]
            log(t + 1, "receipt_supplier", idx, -1, arr_sup[t, idx])
        # 2. weekly review (no access to demand)
        inbound = arr_loc[t + 1 :].sum(0)
        sup_pipe = arr_sup[t + 1 :].sum(0)
        mu0_t = fc.mu[:, :, t]
        dec = decide(t, W, onhand.copy(), dc.copy(), inbound, sup_pipe, budget, sup_left, fc, post.rho, public, cfg)
        # 3. execute decisions
        dc -= dec.ship.sum(1)
        for l in range(L):
            arr_loc[t + ship_lead[l], :, l] += dec.ship[:, l]
            if record_ledger:
                idx = np.nonzero(dec.ship[:, l])[0]
                log(t + 1, "ship_dc_to_location", idx, l, dec.ship[idx, l])
                for s in idx:
                    ships.append((t + 1, int(s), l, int(dec.ship[s, l]), int(t + ship_lead[l] + 1)))
        rep_ship += dec.ship
        for s, a, b, q in dec.transfers:
            onhand[s, a] -= q
            arr_loc[t + rp.transfer_lead, s, b] += q
            n_tr += q
            trans.append((t + 1, s, a, b, q, t + rp.transfer_lead + 1))
            if record_ledger:
                ledger.append((t + 1, s, a, "transfer_out", q))
        for s in np.nonzero(dec.order)[0]:
            q = int(dec.order[s])
            lead = rp.supplier_lead_weeks + lead_shift + int(delays[t, s])
            arr_sup[t + lead, s] += q
            sup_left[s] -= q
            budget -= q * public.cost[s]
            ordered[s] += q
            orders.append((t + 1, int(s), q, t + rp.supplier_lead_weeks + 1, t + lead + 1, float(q * public.cost[s])))
            if record_ledger:
                ledger.append((t + 1, int(s), -1, "supplier_order", q))
        # 4. demand
        before = onhand.copy()
        sold = np.minimum(onhand, demand[:, :, t])
        lost[:, :, t] = demand[:, :, t] - sold
        sales[:, :, t] = sold
        onhand -= sold
        post.update(sold, before, mu0_t)
        oh_end[:, :, t] = onhand
        dc_end[:, t] = dc
        if record_ledger:
            for l in range(L):
                idx = np.nonzero(sold[:, l])[0]
                log(t + 1, "sale", idx, l, sold[idx, l])
    transit = int(arr_loc[W:].sum() + arr_sup[W:].sum())
    left_s = onhand.sum(1) + dc + arr_loc[W:].sum((0, 2)) + arr_sup[W:].sum(0)
    return SimResult(
        demand,
        sales,
        lost,
        oh_end,
        dc_end,
        X0,
        ledger,
        ships,
        orders,
        trans,
        ordered,
        recv_sup,
        transit,
        left_s,
        public,
        rep_ship,
        n_tr,
    )
