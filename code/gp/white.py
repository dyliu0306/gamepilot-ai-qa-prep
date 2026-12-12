"""白名單模式（Demo 防現流）。

GP_WHITE_MODE=on 時，只有帶正確暗號的請求能使用 Gemini（Google 官方 API）；
其餘請求改走 SubQ（reasoning_effort=minimal）與 dvlpid 中轉站，不碰 Gemini 額度。
暗號由網址 ?white=<GP_WHITE_CODE> 帶入，前端寫進 cookie gp_white，後端中介層比對後設定本請求的旗標。
旗標用 ContextVar：請求內建立的背景任務（問 AI 的回合）會繼承，SSE 串流不必再帶暗號。
GP_WHITE_MODE 不是 on（預設、測試）時一律視為白名單，行為與改動前相同。
"""
from __future__ import annotations

import hmac
import json
import threading
from contextvars import ContextVar

from gp import config

COOKIE = "gp_white"
_flag: ContextVar[bool] = ContextVar("gp_white_flag", default=False)


def mode_on() -> bool:
    return config.env("GP_WHITE_MODE", "off").lower() in ("on", "1", "true")


def code() -> str:
    return config.env("GP_WHITE_CODE", "1212").strip()


def is_white() -> bool:
    """這個請求能不能用 Gemini。"""
    return (not mode_on()) or _flag.get()


def check(value: str) -> bool:
    return bool(value) and hmac.compare_digest(value.encode(), code().encode())


def set_flag(ok: bool):
    return _flag.set(ok)


def reset_flag(token) -> None:
    _flag.reset(token)


# ---------- 從寬認定：連過一次 ?white=暗號，IP 與帳號就記進名單 ----------
_lock = threading.Lock()
_store: dict | None = None


def _path():
    return config.DATA_DIR / "white_list.json"


def _load() -> dict:
    global _store
    if _store is None:
        try:
            _store = json.loads(_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _store = {}
        _store.setdefault("ips", [])
        _store.setdefault("accounts", [])
    return _store


def known(ip: str = "", account_id: int | None = None) -> bool:
    """IP 或帳號任一個在名單裡就算（從寬）。"""
    with _lock:
        st = _load()
        return bool(ip and ip in st["ips"]) or (account_id is not None and account_id in st["accounts"])


def register(ip: str = "", account_id: int | None = None) -> None:
    """把 IP 與帳號記進名單（寫檔，重啟後仍有效）。"""
    with _lock:
        st = _load()
        changed = False
        if ip and ip not in st["ips"]:
            st["ips"].append(ip)
            changed = True
        if account_id is not None and account_id not in st["accounts"]:
            st["accounts"].append(account_id)
            changed = True
        if changed:
            try:
                _path().parent.mkdir(parents=True, exist_ok=True)
                _path().write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
            except OSError:
                pass
