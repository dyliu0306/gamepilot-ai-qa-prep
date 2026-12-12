"""怪遊戲隱蔽判斷（只看遊戲名稱，外加手動名單）。

由環境變數 GP_HIDE_ODD_GAMES 控制（預設 on 隱藏；設為 off／0／false 時顯示全部）。
不修改資料庫內容，也不寫進 data/cache/gpa_kb.pkl，只在記憶體索引與知識庫載入時過濾。
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Iterable, Optional

from gp import config

# 英文色情／獵奇／惡搞關鍵字（一律對齊字界，避免誤傷普通英文詞）
RX_EN_SEXUAL = re.compile(
    r"(?:\b(?:"
    r"sex|sexual|porn|porno|hentai|nsfw|boobs?|tits|titties|dick|cock|penis|pussy|vagina|genital|"
    r"cum|cumshot|horny|slut|whore|milf|bdsm|fetish|erotic|erotica|orgasm|masturbat\w*|fap|fapping|"
    r"lewd|oppai|ecchi|nude|nudity|stripper|strip\s+poker|kamasutra|dildo|vibrator|butt\s*slapper|"
    r"panties|upskirt|paizuri|bukkake|ahegao|femdom|cuckold|cuck|ntr|incest|yiff|futanari|futa|"
    r"femboy|handjob|blowjob|creampie|gangbang|orgy|brothel|gachi|skibidi|gyat\w*|incel|"
    r"simp\s+simulator|ass\s+escape|watch\s+your\s+ass|lsp|r18|"
    r"sexy\s+(?:girls?|jigsaw|sniper|serial\s+killer|business|centaurs?)|"
    r"furry\s+(?:love|sex|hitler|shades|neighbou?r|boss|dragon|protogen|killer|shakespeare|angel)|"
    r"mister\s+furry|love\s+with\s+furry|my\s+furry|men\s+vs\s+furries"
    r")\b|^butt$)",
    re.I,
)

# 黏在其他字裡也算的字眼（Sexbot、HENTAICRAFT、[18+]、🔞…）；The Sexy Brutale 是正常的解謎遊戲
RX_SUBSTRING = re.compile(
    r"fuck|hentai|porn|milf|waifu|harem|18\+|🔞|cybersex|webcum|dickhard|insexsity|sexorcist|sextra\b|"
    r"sex(?:x|bot|stellar|natural|y(?! brutale))|\bsluts?\b|\blust\b|後宮|后宫|性交|"
    r"s\.e\.x|\bsexts\b|sexena|sexercise|sexland|sexcp|smutty|淫(?!雨)|全裸|裸大衣",
    re.I,
)

# 英文髒話與低俗梗標題（排除 bastard／badass 等常見遊戲名用字）
RX_EN_PROFANITY = re.compile(
    r"\b(?:"
    r"fuck\w*|motherfuck\w*|shit\w*|bitch\w*|cunt\w*|asshole\w*|bullshit|dipshit|jackass|dumbass|"
    r"piss\w*|turd|poop|your\s+mother|your\s+mom|ur\s+mom|your\s+stepmom|your\s+stepsister|your\s+wife"
    r")\b",
    re.I,
)

# 獵奇政治惡搞
RX_POL_PARODY = re.compile(
    r"(?:\b(?:hitler|fuhrer|führer|stalin|putin|trump|biden|kim\s+jong|mussolini|xi\s+jinping|mao\s+zedong)\b|"
    r"希特勒|史達林(?!格勒)|斯大林(?!格勒)|普丁|普京|川普|川建[國国]|特朗普|拜登|金正恩)",
    re.I,
)

# 中文髒話、色情與低俗標題（注意排除「白色情人節」誤中「色情」）
RX_ZH_VULGAR = re.compile(
    r"(?:屌|老母|你[媽妈]|他[媽妈]|[幹干]你|操你|肏|傻[逼屄]|[雞鸡]巴|小[雞鸡][雞鸡]|[陰阴][莖茎]|"
    r"自慰|射精|口交|做[愛爱]|性[愛爱]|(?<!白)色情|情色|[黃黄][油遊游]|肉便器|[癡痴][漢汉女]|"
    r"淫[亂乱蕩荡魔娃女婦妇]|強[姦奸]|强[姦奸]|[輪轮][姦奸]|[調调]教|榨精|榨[乾干]|乳交|精液|"
    r"[內内]射|潮吹|屁眼|肛[門门]|[雙双]修|[綠绿]帽|苦主|[饞馋]我身子|手[沖冲]|尻[槍枪]|"
    r"打[飛飞][機机]|打手[槍枪]|[擼撸]管|[飛飞][機机]杯|破[處处]|[賣卖]春|援交|[約约][炮砲]|炮友|"
    r"情趣|足交|[戀恋]足|巨乳|爆乳|美乳|乳[搖摇]|露[點点]|[無无][碼码]|[騎骑]乘|[後后]入|[顏颜]射|"
    r"[發发]情|春[藥药]|媚[藥药]|[蘿萝]莉控|正太控|男娘|[偽伪]娘|[藥药]娘|性奴|母[豬猪]|肉棒|[懶懒][覺觉]|"
    r"你的老婆|你的[後后][媽妈]|你的[繼继]妹|你的女[兒儿]|[脫脱]衣|裸[體体]|奶子|大奶|[澀瑟色]{2}|"
    r"18禁|成人向|奴[隸隶](?:之[劍剑]|鬥技場|斗技场|鬥士|斗士|皇女|之匣))"
)

def hide_enabled() -> bool:
    """目前設定是否啟用怪遊戲隱蔽（預設 True）。"""
    return config.get_settings().hide_odd_games


def overrides_path() -> Path:
    explicit = config.env("GP_ODD_GAMES_FILE")
    return Path(explicit) if explicit else config.SEEDS_DIR / "odd_games.json"


def _parse_id_list(items: object) -> set[int]:
    out: set[int] = set()
    if not isinstance(items, list):
        return out
    for x in items:
        if isinstance(x, dict):
            x = x.get("appid")
        try:
            aid = int(x)
            if aid > 0:
                out.add(aid)
        except (TypeError, ValueError):
            continue
    return out


def load_overrides(path: Optional[Path] = None) -> tuple[set[int], set[int]]:
    """讀取手動名單，回傳 (force_hide, force_show)。檔案不存在或格式錯誤時回傳空集合。"""
    p = path or overrides_path()
    if not p.is_file():
        return set(), set()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set(), set()
    if not isinstance(data, dict):
        return set(), set()
    return _parse_id_list(data.get("force_hide")), _parse_id_list(data.get("force_show"))


def match_reason(
    appid: int,
    name_zh: str = "",
    name_en: str = "",
    *,
    force_hide: Iterable[int] = (),
    force_show: Iterable[int] = (),
) -> Optional[str]:
    """依遊戲名稱判斷是否應隱藏；回傳命中原因代碼，不隱藏時回傳 None。"""
    aid = int(appid)
    if aid in force_show:
        return None
    if aid in force_hide:
        return "force_hide"
    names = f"{name_zh or ''} {name_en or ''}".strip()
    if names:
        if RX_ZH_VULGAR.search(names):
            return "kw_zh"
        if RX_EN_SEXUAL.search(names):
            return "kw_en_sexual"
        if RX_EN_PROFANITY.search(names):
            return "kw_en_profanity"
        if RX_POL_PARODY.search(names):
            return "kw_pol_parody"
        if RX_SUBSTRING.search(names):
            return "kw_substring"
    return None


_cache_lock = threading.Lock()
_cache_key: Optional[tuple] = None
_cache_val: frozenset[int] = frozenset()


def reset_cache() -> None:
    """清除行程內快取（測試或重載索引時使用）。"""
    global _cache_key, _cache_val
    with _cache_lock:
        _cache_key = None
        _cache_val = frozenset()


def _db_identity(conn: sqlite3.Connection) -> str:
    try:
        row = conn.execute("PRAGMA database_list").fetchone()
        if row and row[2]:
            return str(row[2])
    except sqlite3.Error:
        pass
    return f"mem:{id(conn)}"


def compute_hidden_appids(conn: sqlite3.Connection, *, path: Optional[Path] = None) -> frozenset[int]:
    """依目前資料庫與手動名單計算所有應隱藏的 appid（不含開關判斷）。"""
    force_hide, force_show = load_overrides(path)

    hidden: set[int] = set(force_hide) - force_show
    parents: list[tuple[int, int]] = []
    try:
        rows = conn.execute("SELECT appid, name_zh, name_en, parent_appid FROM games").fetchall()
    except sqlite3.Error:
        return frozenset(hidden)

    for r in rows:
        aid = int(r[0])
        if r[3] is not None:
            parents.append((aid, int(r[3])))
        if aid in force_show or aid in hidden:
            continue
        reason = match_reason(aid, r[1] or "", r[2] or "", force_hide=force_hide, force_show=force_show)
        if reason is not None:
            hidden.add(aid)

    # 若本體遊戲被隱藏，其 DLC 一併隱藏（除非該 DLC 在 force_show）
    for aid, parent_id in parents:
        if parent_id in hidden and aid not in force_show:
            hidden.add(aid)

    return frozenset(hidden)


def hidden_appids(conn: sqlite3.Connection, *, force: bool = False) -> frozenset[int]:
    """回傳應隱藏的 appid 集合。開關關閉時回傳空集合；開啟時快取於行程記憶體。"""
    if not force and not hide_enabled():
        return frozenset()
    ov_path = overrides_path()
    try:
        ov_mtime = ov_path.stat().st_mtime if ov_path.is_file() else -1.0
    except OSError:
        ov_mtime = -1.0
    key = (_db_identity(conn), str(ov_path), ov_mtime)
    with _cache_lock:
        global _cache_key, _cache_val
        if _cache_key == key:
            return _cache_val
    val = compute_hidden_appids(conn, path=ov_path)
    with _cache_lock:
        _cache_key = key
        _cache_val = val
    return val


def is_hidden(conn: sqlite3.Connection, appid: int) -> bool:
    """快速檢查單款 appid 目前是否處於隱藏狀態。"""
    if not hide_enabled():
        return False
    return int(appid) in hidden_appids(conn)
