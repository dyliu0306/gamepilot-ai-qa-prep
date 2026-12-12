"""呼叫停玩時數模型（research/surv_server.py，127.0.0.1:8021）。

研究紀錄 24B／25A：模型依玩家遊戲庫預測每款候選「玩超過 t 小時的機率」；
α=0.2 的下界在測試集涵蓋率 0.81（產品條件少了評論版持久度，遊戲內 C 0.644）。
服務沒開或逾時就回傳空 dict，呼叫端不顯示時數預估；失敗後 60 秒內不再嘗試。
"""
from __future__ import annotations

import json
import time
import urllib.request

URL = "http://127.0.0.1:8021/predict"
_down_until = 0.0
_CACHE: dict = {}          # (遊戲庫雜湊, appid) → 預測；口味編輯後重排時不必重算


def predict(owned: dict, appids: list, timeout: float = 1.5) -> dict:
    """owned：{appid: {"hours": 小時}}；回傳 {appid: {"lo", "med", "s1", "s2"}}。"""
    global _down_until
    if not appids or time.time() < _down_until:
        return {}
    from . import taste
    if not taste.is_personal_ready(owned):
        return {}
    lib = {str(a): float(v.get("hours") or 0) for a, v in owned.items() if (v.get("hours") or 0) > 0}
    key = hash(tuple(sorted(lib.items())))
    need = [int(a) for a in appids if (key, int(a)) not in _CACHE]
    if need:
        body = json.dumps({"library": lib, "appids": need}).encode()
        try:
            req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                g = json.loads(r.read().decode())["games"]
        except Exception:  # noqa: BLE001
            _down_until = time.time() + 60
            return {}
        if len(_CACHE) > 20000:
            _CACHE.clear()
        for k, v in g.items():
            _CACHE[(key, int(k))] = v
    return {int(a): _CACHE[(key, int(a))] for a in appids if (key, int(a)) in _CACHE}


def _h(x: float) -> str:
    if x < 1:
        return "不到 1 小時"
    return f"{x:.0f} 小時" if x >= 10 else f"{x:.1f} 小時".replace(".0 ", " ")


RATIO = None     # 驗證前先關閉；原訂 1.5 倍。 個人預估與同款中位數差到這個倍數才說「比一般玩家多／少」（研究紀錄 31A 驗證）


def note(p: dict | None, typical: float | None = None) -> str:
    """推薦行的時數：個人化中間值，附上同款玩家的時數對照（簡介 v5：「預估其遊玩時數，並附上其他玩家的時數對照」）。

    雙邊區間太寬（上下限常差 20 倍以上），放在每一行沒有參考價值，改放註腳說明不確定性。
    """
    if not p:
        return ""
    med = p["med"]
    if med < 1:
        return "｜預估個人遊玩時數不到 1 小時" + (f"，同款玩家一般約 {_h(typical)}" if typical else "")
    s = f"｜預估個人遊玩時數約 {_h(med)}"
    if typical:
        s += f"，同款玩家一般約 {_h(typical)}"
        if RATIO and med >= RATIO * typical:
            s += "，預計會比一般玩家玩得更久"
        elif RATIO and med * RATIO <= typical:
            s += "，預計會比一般玩家更早停玩"
    return s


def range_note(p: dict | None) -> str:
    """單款查詢用的完整區間（研究紀錄 29A；措辭依 Savelli & Joslyn 2013、Hohle & Teigen 2018）。"""
    if not p:
        return ""
    lo, med, hi = p["lo"], p["med"], p.get("hi")
    if med < 1:
        return "｜依個人遊戲庫估計，這款遊戲的遊玩時數可能不到 1 小時"
    if not hi:                                            # 曲線到 500 小時還沒掉到 0.2：沒有可信的上限
        return f"｜依個人遊戲庫估計，通常至少會玩 {_h(lo)}，中位數約 {_h(med)}，投入較深的玩家時數會遠高於此"
    if lo < 1:
        return f"｜依個人遊戲庫估計，遊玩時數通常介於 1 小時內至 {_h(hi)}，中位數約 {_h(med)}"
    return f"｜依個人遊戲庫估計，遊玩時數通常介於 {_h(lo).replace(' 小時', '')} 到 {_h(hi)}，中位數約 {_h(med)}"


def ensure_server() -> str:
    """助理啟動時呼叫：8021 沒開就用研究端 venv（有 torch）在背景帶起 surv_server.py。

    回傳 "up"（已在跑）、"spawned"（剛啟動，載入模型約需數十秒）或 "missing"（找不到檔案）。
    子程序與助理脫鉤，助理重啟時不會重複載入。
    """
    import socket
    import subprocess
    import sys
    from pathlib import Path

    try:
        with socket.create_connection(("127.0.0.1", 8021), timeout=0.3):
            return "up"
    except OSError:
        pass
    research = Path(__file__).resolve().parents[2] / "research"
    py, script = research / ".venv" / "Scripts" / "python.exe", research / "surv_server.py"
    if not (py.exists() and script.exists()):
        return "missing"
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    subprocess.Popen([str(py), str(script)], cwd=str(research), stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags, close_fds=True)
    return "spawned"
