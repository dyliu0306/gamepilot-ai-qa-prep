"""品味維度：把「深度投入」矩陣用 NMF 拆成 k 個非負維度，每個維度＝一群常被同一批人深玩的遊戲。

輸出 results/taste_dims.json：每個維度的前 30 款 appid、權重、標籤提升度（該維度前 50 款的標籤比例 ÷ 全體比例）。
命名與核對在 assistant/bench/dims_name.py（要用 LLM 與遊戲名稱）。
只用 train 玩家。用法：python -m gpr.taste_dims
"""
from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np
from sklearn.decomposition import NMF

from . import config
from .taste_cf import build, load, matrix

GENERIC = {"Indie", "Singleplayer", "Action", "Adventure", "Casual", "Multiplayer", "Great Soundtrack", "Atmospheric",
           "2D", "3D", "Colorful", "Cute", "Funny", "Story Rich", "Simulation", "Strategy", "RPG", "Early Access",
           "Free to Play", "Family Friendly", "Fantasy", "Exploration", "Difficult", "Replay Value", "Sandbox"}


def main(k=24):
    t0 = time.time()
    L, meta = load()
    L, items, idx = build(L)
    X, _ = matrix(L, "train", idx)
    print(f"矩陣 {X.shape}（{time.time() - t0:.0f}s）")
    # 用 TF-IDF 式的物品正規化，避免維度全被熱門大作佔走
    pop = X.sum(0) + 1
    from scipy import sparse
    Xw = sparse.csr_matrix(X / np.sqrt(pop)[None, :])
    m = NMF(n_components=k, init="nndsvda", max_iter=400, random_state=0)
    m.fit(Xw)
    H = m.components_                                    # k × items
    print(f"NMF 完成（{time.time() - t0:.0f}s），重建誤差 {m.reconstruction_err_:.1f}")
    allt = Counter(t for a in items for t in meta.get(int(a), [])[:10])
    n = len(items)
    dims = []
    for d in range(k):
        o = np.argsort(-H[d])
        top = [int(items[i]) for i in o[:30]]
        t50 = Counter(t for i in o[:50] for t in meta.get(int(items[i]), [])[:10])
        lift = sorted(((t, c / 50 / (allt[t] / n)) for t, c in t50.items() if c >= 8 and t not in GENERIC),
                      key=lambda x: -x[1])[:8]
        share = float(H[d, o[:30]].sum() / (H[d].sum() + 1e-9))
        dims.append({"dim": d, "top": top, "w": [float(H[d, i]) for i in o[:30]], "lift": lift, "conc": share})
    from pathlib import Path
    np.savez_compressed(Path(__file__).resolve().parents[2] / "data" / "cache" / "taste_dims.npz",
                        items=np.asarray(items, np.int64), H=H.astype(np.float32),
                        pop=np.asarray(pop).ravel().astype(np.float32))   # 給助理算玩家的品味組成（pop＝訓練時的物品正規化）
    p = config.RESULTS / "taste_dims.json"
    p.write_text(json.dumps({"k": k, "dims": dims}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"寫入 {p}（{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
