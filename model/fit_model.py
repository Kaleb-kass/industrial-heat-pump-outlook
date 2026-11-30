"""
Industrial Heat Pump Outlook - model fitting
=============================================

Downloads open Eurostat data, builds the EU-27 industrial heat-pump output series,
fits a logistic diffusion model with a price-ratio effect, runs a hold-out test and
a pairs bootstrap, and writes everything the dashboard needs to ``docs/model.json``.

Model
-----
    H[t+1] = H[t] + r[t] * H[t] * (1 - H[t] / K)
    r[t]   = m * (r0 + beta * (R[t] - R_mean)) + eps[t]

H     industrial heat-pump heat output (TWh/yr)
K     market ceiling (722 TWh = all EU industrial heat below 200 degC)
R     industrial electricity-to-gas price ratio (Eurostat, excl. VAT)
m     scenario multiplier for removal of non-price barriers (not estimated; m = 1 here)

Usage
-----
    python model/fit_model.py            # fetch fresh data from the Eurostat API
    python model/fit_model.py --offline  # reuse the snapshot in data/raw/
"""
import argparse
import csv
import itertools
import json
import os
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"

QUERIES = {
    # Final energy consumption in industry, EU-27, GWh: ambient heat (heat pumps) and totals
    "bal_eu.json": "nrg_bal_c?format=JSON&geo=EU27_2020&unit=GWH&nrg_bal=FC_IND_E"
                   "&siec=RA600&siec=TOTAL&siec=G3000&siec=E7000&sinceTimePeriod=1990",
    # Same indicator by country, 2023
    "bal_ctry.json": "nrg_bal_c?format=JSON&unit=GWH&nrg_bal=FC_IND_E&siec=RA600&siec=TOTAL&time=2023",
    # Non-household electricity price, band ID (2-20 GWh), excl. VAT and recoverable taxes
    "pel.json": "nrg_pc_205?format=JSON&geo=EU27_2020&currency=EUR&tax=I_TAX&unit=KWH&nrg_cons=MWH2000-19999",
    # Non-household gas price, band I3 (10 000-100 000 GJ), excl. VAT and recoverable taxes
    "pgas.json": "nrg_pc_203?format=JSON&geo=EU27_2020&currency=EUR&tax=I_TAX&unit=KWH&nrg_cons=GJ10000-99999",
}

COP = 3.0                  # assumed average COP to convert ambient heat into heat output
K = 722.0                  # ceiling, TWh (EHPA 2025: 37% of EU process heat is below 200 degC)
FIT_YEARS = range(2014, 2024)   # growth from year t to t+1, consistent series starts 2014
HOLDOUT_TRAIN = range(2014, 2020)
N_BOOT, SEED = 400, 42
COUNTRY_NAMES = {"ES": "Spain", "NO": "Norway", "CZ": "Czechia", "HU": "Hungary", "DE": "Germany",
                 "AT": "Austria", "DK": "Denmark", "IT": "Italy", "SK": "Slovakia", "LT": "Lithuania",
                 "BE": "Belgium"}


def fetch(offline: bool) -> None:
    os.makedirs(RAW, exist_ok=True)
    for name, query in QUERIES.items():
        path = os.path.join(RAW, name)
        if offline and os.path.exists(path):
            continue
        with urllib.request.urlopen(f"{API}/{query}", timeout=60) as resp:
            open(path, "wb").write(resp.read())


def load(name: str):
    """Flatten a Eurostat JSON-stat file into {(dim values...): value}."""
    d = json.load(open(os.path.join(RAW, name), encoding="utf-8"))
    dims, size = d["id"], d["size"]
    cats = {k: d["dimension"][k]["category"]["index"] for k in dims}
    out = {}
    for combo in itertools.product(*[list(cats[k]) for k in dims]):
        idx = 0
        for k, sz, c in zip(dims, size, combo):
            idx = idx * sz + cats[k][c]
        v = d["value"].get(str(idx))
        if v is not None:
            out[combo] = v
    return dims, out


def annual_mean(name: str) -> dict:
    dims, o = load(name)
    t = dims.index("time")
    acc = {}
    for k, v in o.items():
        acc.setdefault(int(k[t][:4]), []).append(v)
    return {y: float(np.mean(v)) for y, v in acc.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use data/raw snapshot if present")
    args = ap.parse_args()
    fetch(args.offline)

    # ---- heat-pump output series -------------------------------------------------
    dims, o = load("bal_eu.json")
    s, t = dims.index("siec"), dims.index("time")
    ambient = {int(k[t]): v for k, v in o.items() if k[s] == "RA600"}       # GWh
    factor = COP / (COP - 1)
    H = {y: ambient[y] * factor / 1000 for y in ambient}                   # TWh heat

    # ---- prices -------------------------------------------------------------------
    pel, pgas = annual_mean("pel.json"), annual_mean("pgas.json")
    ratio = {y: pel[y] / pgas[y] for y in pel if y in pgas}
    r_mean = float(np.mean([ratio[y] for y in FIT_YEARS]))

    # ---- regression of logistic growth rate on the price ratio --------------------
    def design(years):
        X = np.array([[1.0, ratio[y] - r_mean] for y in years])
        Y = np.array([(H[y + 1] - H[y]) / (H[y] * (1 - H[y] / K)) for y in years])
        return X, Y

    X, Y = design(FIT_YEARS)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ coef
    resid_sd = float(resid.std(ddof=2))

    # ---- hold-out test: train 2014-2019, simulate 2021-2024 with observed prices ---
    Xh, Yh = design(HOLDOUT_TRAIN)
    ch, *_ = np.linalg.lstsq(Xh, Yh, rcond=None)
    h, pred = H[2020], {}
    for y in range(2020, 2024):
        r = ch[0] + ch[1] * (ratio[y] - r_mean)
        h = h + r * h * (1 - h / K)
        pred[y + 1] = h
    mape = float(np.mean([abs(pred[y] - H[y]) / H[y] for y in pred]) * 100)

    # ---- pairs bootstrap ---------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(X), len(X))
        b, *_ = np.linalg.lstsq(X[idx], Y[idx], rcond=None)
        draws.append([round(float(b[0]), 5), round(float(b[1]), 5)])
    B = np.array(draws)

    # ---- countries -----------------------------------------------------------------------
    dc, oc = load("bal_ctry.json")
    g, sc = dc.index("geo"), dc.index("siec")
    countries = sorted([(COUNTRY_NAMES[k[g]], round(v * factor / 1000, 3)) for k, v in oc.items()
                        if k[sc] == "RA600" and k[g] in COUNTRY_NAMES and v > 1], key=lambda x: -x[1])

    out = {
        "cop": COP, "K": {"bottomup": 178, "sub200": int(K)}, "ref_ratio": round(r_mean, 4),
        "history": {y: round(H[y], 3) for y in sorted(H) if y >= 2005},
        "ratio": {y: round(r, 3) for y, r in sorted(ratio.items())},
        "pel": {y: round(v, 4) for y, v in pel.items()},
        "pgas": {y: round(v, 4) for y, v in pgas.items()},
        "fit": {"r0": round(float(coef[0]), 5), "beta": round(float(coef[1]), 5), "resid_sd": round(resid_sd, 5),
                "r0_ci": [round(x, 4) for x in np.percentile(B[:, 0], [5, 95])],
                "beta_ci": [round(x, 4) for x in np.percentile(B[:, 1], [5, 95])]},
        "holdout": {"pred": {y: round(v, 3) for y, v in pred.items()}, "mape": round(mape, 1)},
        "draws": draws, "countries2023": countries,
    }
    json.dump(out, open(os.path.join(ROOT, "docs", "model.json"), "w"))

    with open(os.path.join(ROOT, "data", "eu27_industrial_heat_pumps.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["year", "ambient_heat_GWh", "heat_output_TWh_COP3", "elec_to_gas_price_ratio"])
        for y in sorted(ambient):
            w.writerow([y, round(ambient[y], 1), round(H[y], 3), round(ratio[y], 3) if y in ratio else ""])

    f = out["fit"]
    print(f"r0 = {f['r0']:.4f}/yr  (90% CI {f['r0_ci']})")
    print(f"beta = {f['beta']:.4f}  (90% CI {f['beta_ci']})")
    print(f"residual sd = {f['resid_sd']:.4f}")
    print(f"hold-out MAPE 2021-2024 = {mape:.1f}%")
    print(f"H(2024) = {H[2024]:.2f} TWh")


if __name__ == "__main__":
    main()
