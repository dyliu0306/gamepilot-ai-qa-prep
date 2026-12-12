"""設定讀取。

讀取順序：行程環境變數 → 專案根目錄的 .env → Windows 使用者環境變數（HKCU\\Environment）。
最後一層讓組員從任何終端機執行 `python -m gp.jobs.…` 都讀得到金鑰，不必先跑 start.ps1。
金鑰欄位不出現在 repr 裡，避免被日誌印出。
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SEEDS_DIR = ROOT / "seeds"

load_dotenv(ROOT / ".env", override=False)


def _registry_user_env(name: str) -> str:
    if sys.platform != "win32":
        return ""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
            return str(value)
    except OSError:
        return ""


def env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value is None or value == "":
        value = _registry_user_env(name)
    return value.strip() if value else default


def _split(raw: str) -> list[str]:
    return [p.strip() for p in raw.split(",") if p.strip()]


def _secret() -> str:
    return field(default="", repr=False)


@dataclass(frozen=True)
class Settings:
    # 大模型（舊 DashScope 設定，CHAT_* 有設定時不使用）
    LLM_BASE_URL: str = ""
    LLM_API_KEY: str = _secret()
    LLM_API_KEYS: str = _secret()
    LLM_MODEL: str = ""
    # 大模型與備援。Windows 使用者環境變數會帶進每個行程，優先於 .env，
    # 所以 .env 改不動 LLM_*；2026-10-20 換供應商時改用新名稱。
    CHAT_BASE_URL: str = ""
    CHAT_API_KEY: str = _secret()
    CHAT_MODEL: str = ""
    CHAT_FALLBACK_BASE_URL: str = ""
    CHAT_FALLBACK_API_KEY: str = _secret()
    CHAT_FALLBACK_MODEL: str = ""
    # 額外送給供應商的參數（JSON）。留空時 MiniMax 自動帶 {"reasoning_effort": "low"}：
    # 2026-10-21 實測 MiniMax-M3.1-Flash 預設會先推理 3–11 秒才輸出內容，low 約 1.7 秒。
    CHAT_EXTRA_JSON: str = ""
    CHAT_FALLBACK_EXTRA_JSON: str = ""
    # 小模型備援。指南 7.2 寫的是 DashScope 的快速型模型，但帳號欠費；留空時暫用 CHAT_*（待決事項 1）
    SMALL_FALLBACK_BASE_URL: str = ""
    SMALL_FALLBACK_API_KEY: str = _secret()
    SMALL_FALLBACK_MODEL: str = ""
    # Agent 搜尋完只剩寫回答時用的模型（AGENT_REPLY_ROLE=reply 時才用）。留空時等於小模型
    REPLY_BASE_URL: str = ""
    REPLY_API_KEY: str = _secret()
    REPLY_MODEL: str = ""
    REPLY_EXTRA_JSON: str = ""
    # 回答模型的供應商：留空或 deepseek 用 REPLY_*；gemini 改用 GEMINI_KEY 與 GEMINI_REPLY_MODEL（gp/models/gemini.py）
    REPLY_PROVIDER: str = ""
    GEMINI_KEY: str = _secret()
    GEMINI_REPLY_MODEL: str = "3.5-flash-lite"
    # 舊嵌入模型設定（qwen3-embedding-8b 渠道已下架，僅保留給尚未重建前的評論向量相容）
    EMBED_BASE_URL: str = ""
    EMBED_API_KEY: str = _secret()
    EMBED_MODEL: str = "qwen3-embedding-8b"
    EMBED_DIMENSIONS: str = "1024"
    # 主嵌入端點（nvidia/nemotron-3.5-embed-8b，供遊戲向量、名稱向量、意圖分類器、知識庫使用）。
    # 留空時讀 NV_EMBED_BASE_URL、NV_EMBED_API_KEY、NV_EMBED_MODEL（和 gp.jobs.vectors_nv 同一組）
    GAME_EMBED_BASE_URL: str = ""
    GAME_EMBED_API_KEY: str = _secret()
    GAME_EMBED_MODEL: str = ""
    # 小模型
    LLM_ROUTER_BASE_URL: str = ""
    LLM_ROUTER_KEYS: str = _secret()
    LLM_ROUTER_MODEL: str = ""
    # 重排模型
    RERANK_BASE_URL: str = ""
    RERANK_API_KEY: str = _secret()
    RERANK_MODEL: str = "rerank-v4.0-pro"
    # Demo 不用重排：推薦保留 T3 的排序，評論檢索保留關鍵字與向量合併的排序。on 時兩處都恢復
    RERANK_ENABLED: str = "off"
    # 大模型備援
    OPENAI_API_KEY: str = _secret()
    # 外部資料
    STEAM_WEB_API_KEY: str = _secret()
    ITAD_API_KEY: str = _secret()
    IGDB_CLIENT_ID: str = ""
    IGDB_CLIENT_SECRET: str = _secret()
    # 帳號與登入
    PUBLIC_ORIGIN: str = "http://localhost:8010"
    SESSION_SECRET: str = _secret()
    ADMIN_STEAM_IDS: str = ""
    ADMIN_EMAILS: str = ""
    SMTP_HOST: str = ""
    SMTP_PORT: str = "587"
    SMTP_USER: str = ""
    SMTP_PASSWORD: str = _secret()
    MAIL_FROM: str = ""
    # 實體連結（指南 8.3）。初始值都是【假設】，用 D24a 歧義名稱子集調整
    ENTITY_THETA1: str = "0.80"        # 第一名分數至少要到這個值
    ENTITY_THETA2: str = "0.15"        # 第一名至少要領先第二名這麼多
    ENTITY_PRIOR_FLOOR: str = "0.80"   # 熱門度先驗換算到 [floor, 1]，冷門遊戲完全比對時仍能直接採用
    ENTITY_CONTEXT_BOOST: str = "1.3"  # 候選在焦點堆疊中或與焦點遊戲同系列
    ENTITY_DLC_BOOST: str = "1.2"      # 訊息提到 DLC、資料片時 DLC 候選的加權；沒提到時乘上倒數
    # 路由第二段（小模型）與大模型重新路由的等待上限，單位秒。超過就用第一段的結果，並記一筆事件
    ROUTE_LLM_TIMEOUT: str = "0.6"   # AGENT-1：小模型實測 5–25 秒，等不到；超過就用第一段（docs/checks/AGENT.md）
    # 理解 Agent（gp/runtime/understand.py）：understand 讀前幾輪對話整理查詢結構；legacy 是原本的小模型結構化路由
    ROUTE_MODE: str = "two_stage"
    UNDERSTAND_TIMEOUT: str = "25"
    # 聊天流程（gp/runtime/agent.py）：agent 是工具呼叫型 Agent，pipeline 是原本的路由、配方、撰寫流程
    CHAT_FLOW: str = "agent"
    AGENT_POLICY: str = "hybrid"   # hybrid：第一輪小模型、追問大模型；small、large：全部用同一個角色
    AGENT_HEDGE_S: str = "12"      # 主端點幾秒沒回就同時打下一個端點；0 關閉
    # 遊戲庫指令等小模型的秒數上限（指南要求遊戲庫結果更新 p95 ≤ 2.5 秒，留 0.3 秒給查詢與排序）。超過就只用規則的結果
    LIBRARY_LLM_TIMEOUT: str = "2.2"
    # 執行
    GP_LLM_CACHE: str = "off"
    GP_HIDE_ODD_GAMES: str = "on"
    GP_PORT: str = "8010"
    RELAY_GLOBAL_RPM: str = "60"
    RELAY_MAX_CONCURRENCY: str = "8"

    @property
    def llm_keys(self) -> list[str]:
        """大模型金鑰池：LLM_API_KEYS 優先，沒有就用單把 LLM_API_KEY。"""
        return _split(self.LLM_API_KEYS) or _split(self.LLM_API_KEY)

    @property
    def router_keys(self) -> list[str]:
        return _split(self.LLM_ROUTER_KEYS)

    @property
    def embed_dimensions(self) -> int | None:
        return int(self.EMBED_DIMENSIONS) if self.EMBED_DIMENSIONS.strip() else None

    @property
    def rerank_enabled(self) -> bool:
        return self.RERANK_ENABLED.lower() in ("on", "true", "1")

    @property
    def llm_cache_enabled(self) -> bool:
        return self.GP_LLM_CACHE.lower() in ("on", "true", "1")

    @property
    def hide_odd_games(self) -> bool:
        return self.GP_HIDE_ODD_GAMES.strip().lower() not in ("off", "false", "0", "no")

    def present(self, name: str) -> bool:
        return bool(getattr(self, name, ""))


def load_settings() -> Settings:
    values = {}
    for f in fields(Settings):
        default = f.default if isinstance(f.default, str) else ""
        values[f.name] = env(f.name, default)
    return Settings(**values)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def demo_db_path() -> Path:
    return Path(env("GP_DEMO_DB", str(DATA_DIR / "demo.db")))


def reviews_db_path() -> Path:
    return Path(env("GP_REVIEWS_DB", str(DATA_DIR / "reviews.db")))


def ratelimit_db_path() -> Path:
    return Path(env("GP_RATELIMIT_DB", str(DATA_DIR / "ratelimit.db")))


def vectors_dir() -> Path:
    """遊戲向量與名稱向量的目錄。預設 data/vectors_nv（nemotron，4,096 維）；GP_VECTORS_DIR 優先；
    新庫還沒建好時退回舊庫 data/vectors（qwen3，1,024 維）。"""
    explicit = env("GP_VECTORS_DIR")
    if explicit:
        return Path(explicit)
    nv = DATA_DIR / "vectors_nv"
    return nv if (nv / "games.npy").exists() else DATA_DIR / "vectors"


def legacy_vectors_dir() -> Path:
    """舊庫 data/vectors：qwen3 遊戲向量與 facet_*.npy（標籤型，不是語意向量，列與舊庫 games_appids.npy 對齊）。
    GP_VECTORS_DIR 有明確指定時（測試）跟著它走。"""
    explicit = env("GP_VECTORS_DIR")
    return Path(explicit) if explicit else DATA_DIR / "vectors"
