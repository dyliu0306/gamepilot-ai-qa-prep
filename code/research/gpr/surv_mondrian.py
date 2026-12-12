"""29A：時數區間依玩家投入程度分群的條件涵蓋率，以及 Mondrian 乘數（只用 calib、val）。
先跑 surv_mondrian_gen 產生 results/surv_mondrian_{A,B}.pkl。輸出 results/surv_calib_mondrian.json、results/surv_mondrian_report.json。"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from .surv_coverage_lib import cover, fit_mult
ROOT = Path(__file__).resolve().parent.parent
G = json.loads((ROOT.parent / "data" / "cache" / "surv_calib.json").read_text(encoding="utf-8"))
rng = np.random.default_rng(0)

def glob_mult(df):                      # 目前上線的 seen/cold 兩群乘數
    return np.where(df.seen, G["seen"]["c_lo"], G["cold"]["c_lo"]), np.where(df.seen, G["seen"]["c_med"], G["cold"]["c_med"])

def cov2(d, mlo=None, mmed=None, B=500):
    """回傳 lo、med 涵蓋率與區間（玩家等權、玩家 bootstrap）。mlo/mmed 是逐題乘數。"""
    d = d.copy()
    d["lo_m"] = d.lo * (1 if mlo is None else mlo); d["med_m"] = d.med * (1 if mmed is None else mmed)
    r = {}
    for k in ("lo", "med"):
        x = d.assign(c=(d.actual >= d[k + "_m"]).astype(float)).groupby("pid").c.mean().to_numpy()
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
        r[k] = (float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    r["np"] = int(d.pid.nunique()); r["n"] = len(d)
    return r

def fmt(r): return f"lo {r['lo'][0]:.3f}({r['lo'][1]:.3f}-{r['lo'][2]:.3f}) med {r['med'][0]:.3f}({r['med'][1]:.3f}-{r['med'][2]:.3f}) 玩家{r['np']} 題{r['n']}"

def edges(cal, feat, qs):
    p = cal.groupby("pid")[feat].first()
    return [float(x) for x in p.quantile(qs)]

def binf(df, feat, cuts):
    return np.digitize(df[feat].to_numpy(), cuts)

if __name__ == "__main__":
    ver = sys.argv[1] if len(sys.argv) > 1 else "A"
    df = pd.read_pickle(ROOT / "results" / f"surv_mondrian_{ver}.pkl")
    cal, val = df[df.split == "calib"].copy(), df[df.split == "val"].copy()
    out = {"ver": ver, "n_calib_players": int(cal.pid.nunique()), "n_val_players": int(val.pid.nunique())}
    glo, gmed = glob_mult(val)
    out["val_overall_raw"] = cov2(val); out["val_overall_global2"] = cov2(val, glo, gmed)
    print("整體 原始", fmt(out["val_overall_raw"])); print("整體 現行兩群乘數", fmt(out["val_overall_global2"]))
    # 步驟 1：val 依投入程度分群的條件涵蓋率（切點用 calib 玩家分位數，避免偷看 val）
    out["cond"] = {}
    for feat, qs in (("med_h", [.2, .4, .6, .8]), ("lt1", [.2, .4, .6, .8]), ("nl", [1/3, 2/3])):
        cuts = edges(cal, feat, qs); b = binf(val, feat, cuts)
        out["cond"][feat] = {"cuts": cuts, "bins": []}
        print(f"--- 特徵 {feat} 切點 {[round(c,3) for c in cuts]}")
        for k in range(len(cuts) + 1):
            m = b == k; d = val[m]
            r0 = cov2(d); r1 = cov2(d, glo[m], gmed[m])
            out["cond"][feat]["bins"].append({"bin": k, "raw": r0, "global2": r1})
            print(f" 群{k}  原始 {fmt(r0)}\n     現行 {fmt(r1)}")
    (ROOT / "results" / f"surv_mondrian_report_{ver}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
