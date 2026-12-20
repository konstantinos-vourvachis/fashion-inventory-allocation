"""Configurable, seeded SYNTHETIC retail simulator.

All data produced here is simulated. Latent demand (`Truth`) is kept apart from observed sales
(`PublicData.history`). Random streams are derived from `numpy.random.SeedSequence([seed, k])`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CATEGORIES, LOC_IDS, LOC_NAMES, SIZES, Config
from src.data.schema import PublicData, Truth, World

CORE_COLOURS = ["Black", "Navy", "Camel", "Grey", "Ecru"]
SEASONAL_COLOURS = ["Burgundy", "Olive", "Rust", "Forest", "Lilac"]
BASE_PRICE = np.array([190.0, 95.0, 120.0, 48.0, 88.0])  # per category, EUR ex VAT
CAT_LEVEL = np.array([0.6, 1.0, 0.9, 1.8, 1.1])  # relative unit volume per style
GLOBAL_SIZE = np.array([0.10, 0.24, 0.32, 0.22, 0.12])
STORE_SIZE_TILT = np.array([0.0, -0.5, 0.6, -0.4, 0.7, 0.0])  # + => larger sizes sell more
CAT_SIZE_TILT = np.array([0.20, 0.05, -0.10, 0.0, 0.10])
STORE_CORE_PREF = np.array([0.3, -0.3, 0.4, -0.2, 0.0, -0.1])  # logit shift toward core colours
# climate factor store x category (north colder => outerwear/knitwear up)
CLIMATE = np.array(
    [
        [1.00, 1.00, 1.00, 1.00, 1.00],
        [0.95, 1.00, 1.10, 1.05, 1.00],
        [1.30, 1.20, 0.90, 0.95, 1.00],
        [0.75, 0.80, 1.20, 1.10, 1.00],
        [1.25, 1.15, 0.95, 1.00, 1.05],
        [1.00, 1.00, 1.00, 1.00, 1.00],
    ]
)


def seed_seq(seed: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), *[int(k) for k in keys]]))


def weekly_profile(W: int) -> np.ndarray:
    w = np.arange(1, W + 1, dtype=float)
    p = np.vstack(
        [
            0.3 + 1.6 * (w / W) ** 1.5,  # Outerwear: ramps up with the cold
            np.exp(-(((w - 6.5) / 3.5) ** 2)) + 0.3,  # Knitwear: bell
            np.exp(-(w - 1) / 6) + 0.2,  # Dresses: front-loaded
            np.exp(-(w - 1) / 9) + 0.5,  # Tops: slow decay
            1 + 0.2 * np.sin(w / 2),  # Trousers: flat
        ]
    )
    return p / p.mean(1, keepdims=True)


def largest_remainder(total: int, weights: np.ndarray) -> np.ndarray:
    weights = np.maximum(np.asarray(weights, float), 0)
    if weights.sum() <= 0:
        weights = np.ones_like(weights)
    raw = total * weights / weights.sum()
    out = np.floor(raw).astype(int)
    rem = int(total - out.sum())
    if rem > 0:
        out[np.argsort(-(raw - out), kind="stable")[:rem]] += 1
    return out


def _draw_latents(rng, prev, rho, ns, L):
    def ar(shape, key):
        z = rng.standard_normal(shape)
        return z if prev is None else rho * prev[key] + np.sqrt(1 - rho**2) * z

    return {
        "style": ar((ns,), "style"),
        "ss": ar((ns, L), "ss"),
        "cs": ar((L, 5), "cs"),
        "tn": ar((L, 5), "tn"),
        "core": ar((ns, L), "core"),
        "colz": ar((ns,), "colz"),
    }


def _season_structure(lat, static, cfg, kappa):
    d = cfg.data
    ns, L = d.n_styles, len(LOC_IDS)
    cat_style = static["cat_style"]
    pop = np.exp(d.style_sigma * lat["style"]) * CAT_LEVEL[cat_style]  # [ns]
    traffic = np.array(d.traffic_share)
    sf = (
        traffic[None, :]
        * CLIMATE[:, cat_style].T
        * np.exp(0.25 * lat["cs"][:, cat_style].T)
        * np.exp(d.store_style_sigma * lat["ss"])
        * static["elig_style"]
    )  # [ns, L]
    sf = sf / sf.sum(1, keepdims=True)
    logit = static["core_base"][:, None] + 0.3 * lat["colz"][:, None] + STORE_CORE_PREF[None, :] + 0.35 * lat["core"]
    core = 1 / (1 + np.exp(-logit))  # [ns, L]
    mu = np.zeros((ns, 2, L))
    mu[:, 0, :] = pop[:, None] * sf * core
    mu[:, 1, :] = pop[:, None] * sf * (1 - core)
    tilt = STORE_SIZE_TILT[:, None] + CAT_SIZE_TILT[None, :] + 0.12 * lat["tn"]  # [L, 5]
    return mu * kappa, tilt


def _lift(disc_ws, cat_of_style, elasticity):
    """[W, ns] demand multiplier from a discount calendar."""
    return (1.0 - disc_ws) ** (-elasticity[cat_of_style][None, :])


def _nb(rng, mean, alpha):
    mean = np.maximum(mean, 0)
    lam = rng.gamma(shape=1.0 / alpha, scale=alpha * np.maximum(mean, 1e-12))
    lam = np.where(mean <= 0, 0.0, lam)
    return rng.poisson(lam)


def realize_demand(
    truth: Truth, public: PublicData, rng, demand_mult=1.0, size_tilt=0.0, unplanned_disc=None, week_mult=None
) -> np.ndarray:
    """Draw latent weekly demand [S, L, W] (NB) for the planning season."""
    mu = truth.mu_week(public, size_tilt)
    disc = public.disc.copy()
    if unplanned_disc is not None:
        disc = np.maximum(disc, unplanned_disc)
    cat_style = np.arange(disc.shape[1]) * len(CATEGORIES) // disc.shape[1]
    lift = _lift(disc, cat_style, truth.elasticity)
    mu = mu * lift.T[public.style_of][:, None, :] * demand_mult
    if week_mult is not None:
        mu = mu * week_mult[None, None, :]
    return _nb(rng, mu, truth.alpha)


def generate_world(seed: int, cfg: Config) -> World:
    d, e = cfg.data, cfg.econ
    ns, L, W, H = d.n_styles, len(LOC_IDS), d.n_weeks, d.n_history_seasons
    Z = len(SIZES)
    S = ns * 2 * Z
    rng_static = seed_seq(seed, 0)
    cat_style = np.arange(ns) * len(CATEGORIES) // ns  # 4 styles per category
    # ---- static catalogue structure
    elig_style = (rng_static.random((ns, L)) < d.store_carry_prob).astype(float)
    elig_style[:, 0] = 1.0  # flagship carries everything
    elig_style[:, 5] = 1.0  # online carries everything
    for c in range(len(CATEGORIES)):  # every store carries >=2 styles of each category
        idx = np.where(cat_style == c)[0]
        for j in range(5):
            if elig_style[idx, j].sum() < 2:
                elig_style[idx[:2], j] = 1.0
    core_base = rng_static.normal(0.5, 0.5, ns)
    static = {"cat_style": cat_style, "elig_style": elig_style, "core_base": core_base}
    price_style = BASE_PRICE[cat_style] * rng_static.uniform(0.85, 1.20, ns)
    cost_ratio = rng_static.uniform(d.cost_ratio_lo, d.cost_ratio_hi, ns)
    core_col = rng_static.integers(0, 5, ns)
    seas_col = rng_static.integers(0, 5, ns)
    promo_styles = rng_static.choice(ns, d.n_promo_styles, replace=False)
    prof = weekly_profile(W)
    elas = np.array(d.elasticity_true)

    # ---- catalogue (one row per SKU), sku = (style*2 + colour)*Z + size
    sku = np.arange(S)
    style_of, colour_of, size_of = sku // (2 * Z), (sku // Z) % 2, sku % Z
    cat_of = cat_style[style_of]
    price = np.round(price_style[style_of], 0) - 0.01
    cost = np.round(price * cost_ratio[style_of], 2)
    wprice = np.round(price * d.wholesale_price_ratio, 2)
    colour_name = np.where(
        colour_of == 0, np.array(CORE_COLOURS)[core_col[style_of]], np.array(SEASONAL_COLOURS)[seas_col[style_of]]
    )
    catalog = pd.DataFrame(
        {
            "sku_id": [f"ST{s:02d}-{c[:3].upper()}-{SIZES[z]}" for s, c, z in zip(style_of, colour_name, size_of)],
            "product_id": [f"ST{s:02d}-{c[:3].upper()}" for s, c in zip(style_of, colour_name)],
            "style_id": [f"ST{s:02d}" for s in style_of],
            "colour": colour_name,
            "colour_type": np.where(colour_of == 0, "core", "seasonal"),
            "size": [SIZES[z] for z in size_of],
            "category": np.array(CATEGORIES)[cat_of],
            "retail_price": price,
            "purchase_cost": cost,
            "wholesale_price": wprice,
            "style_idx": style_of,
            "colour_idx": colour_of,
            "size_idx": size_of,
            "cat_idx": cat_of,
            "data_origin": "SIMULATED",
        }
    )
    elig = elig_style[style_of] > 0  # [S, L]

    # ---- latent seasons: history (h = -H..-1) then planning season (0)
    lat_rng = seed_seq(seed, 1)
    lats, prev = [], None
    for _ in range(H + 1):
        lat = _draw_latents(lat_rng, prev, d.persistence_rho, ns, L)
        lats.append(lat)
        prev = lat

    # calibration constant kappa: expected DTC demand in the planning season = ratio * DTC supply
    wsh = rng_static.uniform(d.wholesale_share_lo, d.wholesale_share_hi, (ns, 2))
    mu0_unit, tilt0 = _season_structure(lats[-1], static, cfg, 1.0)
    # buy plan (merchants): noisy view of true season demand incl. wholesale; sizes by GLOBAL curve
    buy_noise = np.exp(rng_static.normal(0, d.buy_noise_sigma, (ns, 2)))
    sc_exp = mu0_unit.sum(2) * buy_noise * (1 + wsh)  # [ns, 2]
    sc_units = largest_remainder(d.total_units, sc_exp.reshape(-1)).reshape(ns, 2)
    wholesale_total = (sc_units * wsh / (1 + wsh)).sum()
    dtc_supply = d.total_units - wholesale_total
    disc_known = np.maximum(_promo_calendar(promo_styles, ns, W, d), _md_calendar(W, e)[:, None])
    lift0 = _lift(disc_known, cat_style, elas)  # [W, ns]
    prof_sty = prof[cat_style]  # [ns, W]
    base_tot0 = mu0_unit.sum(1)[:, :] * 1.0  # [ns, L] before size split
    exp_lift = (base_tot0.sum(1) * ((prof_sty * lift0.T).mean(1))).sum()
    kappa = d.demand_supply_ratio * dtc_supply / exp_lift

    mu_sc_loc, tilt = _season_structure(lats[-1], static, cfg, kappa)
    size_logit_base = np.broadcast_to(np.log(GLOBAL_SIZE)[None, None, :], (L, len(CATEGORIES), Z)).copy()
    truth = Truth(
        mu_sc_loc=mu_sc_loc,
        size_logit_base=size_logit_base,
        size_tilt=tilt,
        profile=prof,
        elasticity=elas,
        alpha=d.alpha_true,
        hist_latent_demand=np.zeros((H, W, S, L)),
    )

    # ---- buy plan: sizes by the global (volume-weighted) curve of the true size shares
    share_now = truth.size_share()  # [L, C, Z]
    vol = mu_sc_loc.sum(1)  # [ns, L]
    initial = np.zeros(S, int)
    for sidx in range(ns):
        c = cat_style[sidx]
        gcurve = (vol[sidx][:, None] * share_now[:, c, :]).sum(0)
        for col in range(2):
            ids = (sidx * 2 + col) * Z + np.arange(Z)
            initial[ids] = largest_remainder(int(sc_units[sidx, col]), gcurve)
    wres = np.minimum(initial, np.round(initial * wsh[style_of, colour_of]).astype(int))
    sup_rng = seed_seq(seed, 4)
    sup = np.where(
        sup_rng.random(S) < d.supplier_zero_prob,
        0,
        np.round(initial * sup_rng.uniform(d.supplier_avail_lo, d.supplier_avail_hi, S)),
    ).astype(int)
    capacity = np.array(d.store_capacity, float) * d.total_units / 10_000.0
    budget = float(e_budget(initial, cost, cfg))

    # ---- history seasons: latent demand -> censored observed sales
    hist_rows, hist_lat = [], np.zeros((H, W, S, L))
    for h in range(H):
        rng_h = seed_seq(seed, 2, h)
        mu_h, tilt_h = _season_structure(lats[h], static, cfg, kappa)
        th = Truth(mu_h, size_logit_base, tilt_h, prof, elas, d.alpha_true, hist_lat)
        pub_stub = _stub_public(S, L, W, style_of, colour_of, size_of, cat_of, elig)
        mu_w = th.mu_week(pub_stub)
        promo_h = _promo_calendar(seed_seq(seed, 5, h).choice(ns, d.n_promo_styles, replace=False), ns, W, d)
        disc_h = np.maximum(promo_h, _md_calendar(W, e)[:, None])
        lift_h = _lift(disc_h, cat_style, elas)  # [W, ns]
        mu_w = mu_w * lift_h.T[style_of][:, None, :]
        dem = _nb(rng_h, mu_w, d.alpha_true)  # [S, L, W]
        hist_lat[h] = dem.transpose(2, 0, 1)
        season_mean = mu_w.sum(2)
        tot = np.round(season_mean * np.exp(rng_h.normal(0, 0.35, season_mean.shape)) * 1.05).astype(int) * elig
        rec = np.zeros((S, L, W), int)
        first, second = np.round(0.6 * tot).astype(int), np.round(0.2 * tot).astype(int)
        rec[:, :, 0], rec[:, :, 3], rec[:, :, 7] = first, second, tot - first - second
        oh = np.zeros((S, L), int)
        netp = price[None, :] * (1 - disc_h[:, style_of])  # [W, S]
        for w in range(W):
            oh = oh + rec[:, :, w]
            sold = np.minimum(oh, dem[:, :, w])
            ss, ll = np.nonzero(elig)
            hist_rows.append(
                pd.DataFrame(
                    {
                        "season": h - H,
                        "week": w + 1,
                        "sku_idx": ss,
                        "loc_idx": ll,
                        "units_sold": sold[ss, ll],
                        "on_hand_start": oh[ss, ll],
                        "receipts": rec[ss, ll, w],
                        "net_price": netp[w, ss],
                    }
                )
            )
            oh = oh - sold
    history = pd.concat(hist_rows, ignore_index=True)
    history["sku_id"] = catalog["sku_id"].to_numpy()[history["sku_idx"]]
    history["loc_id"] = np.array(LOC_IDS)[history["loc_idx"]]
    history["data_origin"] = "SIMULATED"
    truth.hist_latent_demand = hist_lat

    locations = pd.DataFrame(
        {
            "loc_id": LOC_IDS,
            "name": LOC_NAMES,
            "channel": ["store"] * 5 + ["online"],
            "capacity_units": capacity.astype(int),
            "ship_lead_weeks": [cfg.rep.ship_lead_store] * 5 + [cfg.rep.ship_lead_online],
            "data_origin": "SIMULATED",
        }
    )
    public = PublicData(
        seed=seed,
        n_weeks=W,
        catalog=catalog,
        locations=locations,
        history=history,
        elig=elig,
        initial_supply=initial,
        wholesale_res=wres,
        supplier_avail=sup,
        price=price,
        cost=cost,
        wholesale_price=wprice,
        capacity=capacity,
        promo_disc=_promo_calendar(promo_styles, ns, W, d),
        md_disc=_md_calendar(W, e),
        replen_budget=budget,
        style_of=style_of,
        colour_of=colour_of,
        size_of=size_of,
        cat_of=cat_of,
    )
    return World(public, truth)


def e_budget(initial, cost, cfg) -> float:
    return cfg.rep.budget_frac * float((initial * cost).sum())


def _promo_calendar(promo_styles, ns, W, d):
    pc = np.zeros((W, ns))
    pc[d.promo_week_start - 1 : d.promo_week_end, promo_styles] = d.promo_pct
    return pc


def _md_calendar(W, e):
    md = np.zeros(W)
    md[e.markdown_start_week - 1 :] = e.markdown_pct
    return md


def _stub_public(S, L, W, style_of, colour_of, size_of, cat_of, elig):
    z = np.zeros(S)
    return PublicData(
        0,
        W,
        None,
        None,
        None,
        elig,
        z.astype(int),
        z.astype(int),
        z.astype(int),
        z,
        z,
        z,
        np.zeros(L),
        np.zeros((W, 1)),
        np.zeros(W),
        0.0,
        style_of,
        colour_of,
        size_of,
        cat_of,
    )
