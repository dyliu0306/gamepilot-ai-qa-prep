"""離散時間存活的共用工具：切區間、危險率與存活率互換、含設限的負對數概似（完成清單 3-12、3-13）。"""
from __future__ import annotations

import numpy as np

from . import config

EDGES = np.asarray(config.BINS)
K = config.K


def discretize(hours: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """回傳 (bin, event_in_bin, at_risk[K])。

    事件落在區間 k：區間 0..k 在風險中，k 發生事件。
    設限落在區間 k：0..k−1 存活；超過區間中點時 k 也算存活（Gensheimer 與 Narasimhan 的慣例）。
    超過最後邊界：全部區間存活，視為行政設限。
    """
    hours = np.asarray(hours, float)
    event = np.asarray(event, int)
    over = hours > EDGES[-1]
    k = np.clip(np.searchsorted(EDGES, hours, side="left") - 1, 0, K - 1)
    ev = (event == 1) & ~over
    mid = (EDGES[k] + EDGES[k + 1]) / 2
    last_at_risk = np.where(ev, k, np.where(over, K - 1, np.where(hours >= mid, k, k - 1)))
    at_risk = np.arange(K)[None, :] <= last_at_risk[:, None]
    return k, ev.astype(int), at_risk


def targets(hours: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """訓練用 (y[K], mask[K])：y 在事件區間為 1，mask 標出在風險中的區間。"""
    k, ev, at_risk = discretize(hours, event)
    y = np.zeros_like(at_risk, dtype=np.float32)
    y[np.arange(len(k))[ev == 1], k[ev == 1]] = 1.0
    return y, at_risk.astype(np.float32)


def surv_from_hazard(h: np.ndarray) -> np.ndarray:
    """S 在每個區間右端點的值，形狀 [n, K]。"""
    return np.cumprod(1.0 - np.clip(h, 1e-7, 1 - 1e-7), axis=1)


def surv_at(S: np.ndarray, t: float) -> np.ndarray:
    """S(t)，t 必須是區間邊界（0 時為 1）。"""
    if t == 0:
        return np.ones(len(S))
    j = int(np.where(np.isclose(EDGES, t))[0][0])
    return S[:, j - 1]


def rmst(S: np.ndarray, tau: float) -> np.ndarray:
    """截斷在 tau 的限制平均存活時間（區間內線性內插），排序用的風險分數取其負值。"""
    s_left = np.concatenate([np.ones((len(S), 1)), S[:, :-1]], axis=1)
    widths = np.diff(EDGES)
    lo, hi = EDGES[:-1], EDGES[1:]
    frac = np.clip((tau - lo) / widths, 0, 1)
    seg = widths * frac * (s_left + (s_left + (S - s_left) * frac)) / 2
    return seg.sum(axis=1)


def nll(h: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    h = np.clip(h, 1e-7, 1 - 1e-7)
    ll = y * np.log(h) + (1 - y) * np.log(1 - h)
    return float(-(ll * mask).sum() / max(len(h), 1))
