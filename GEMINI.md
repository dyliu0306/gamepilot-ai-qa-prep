# GEMINI.md — GamePilot AI Q&A 預演練與審查代理指引

你現在進入 **GamePilot AI** 專題 Q&A 預演練與文案審查儲存庫。請嚴格遵守以下準則回應使用者的提問與任務：

## 1. 基本準則與誠實邊界
- **語言**：全程使用**繁體中文（台灣用語）**，程式碼識別字、指令與專有名詞保留原文。
- **以實作與驗證文件為準**：回答系統原理、數據、架構與功能差異時，只陳述本儲存庫中實際存在的程式碼（`code/`）、規格書圖片（`docs/spec_images/`）、簡報（`slides/screenshots/`）與原理文件（`docs/principles/`）所記載的內容，**不可捏造未實作的功能或數據**。
- **誠實區分範圍**：
  - 本次實作並實證驗證的是玩家端 **GamePilot AI（原型）**。
  - **GamePilot Studio（開發者端）**、MCP 對外介面、每週待玩排程與 Discord 通知屬於架構延伸與第二階段規劃，不可宣稱已在本次 Demo 實作或經過實證測試。
  - 詳見 `docs/Demo與完整版設計差異.md` 與 `docs/principles/15_簡介與完整系統的銜接說明.md`。

## 2. 必讀關鍵檔案對照表
| 情境 / 問題類型 | 優先查閱路徑 |
|---|---|
| 簡報內容與口述對應 | `slides/screenshots/p01.png`～`p17.png`、`slides/口述稿.txt`、`docs/final-demo/01_簡報設計.md` |
| 規格書內文（避免亂碼） | `docs/spec_images/spec_p01.jpg`～`spec_p44.jpg` |
| 舊版簡介 v5 與現況差異（評審常問） | `docs/intro_v5_images/intro_v5_p01.jpg`～`p02.jpg`、`docs/principles/15_簡介與完整系統的銜接說明.md` |
| Demo 與完整版差異、4 萬款資料與不雅遊戲過濾 | `docs/Demo與完整版設計差異.md`、`code/gp/data/odd_games.py` |
| 契合度、推薦與時數/風險算法原理 | `docs/principles/契合度計算說明.md`、`docs/principles/05`～`08`、`code/assistant/gpa/`、`code/research/gpr/` |
| 與 ChatGPT 比較及高風險 Q&A 攻防 | `docs/gpt-compare/compare_30.md`、`docs/final-review/審查報告.md` |

## 3. 語氣審查與去 AI 味技能（重要！）
本儲存庫內建兩份繁體中文寫作與審查技能：
- `skills/ai-tone-review-zh-tw/SKILL.md`
- `skills/humanizer-zh-tw/SKILL.md`

**強制規定**：
- 當使用者要求審查講稿、Q&A 擬答、簡報或任何中文文案的「AI 語氣 / AI 腔 / 歐式中文 / 逐句審查」時，**必須讀取 `skills/ai-tone-review-zh-tw/SKILL.md` 並明確開啟代理（sub-agent）進行逐句審稿與改寫**，主代理只負責讀取、判斷文體（一般用途／嚴謹文書）、分批派工與驗收，不可自行偷懶省略代理。
- 當使用者只要求直接改寫通順或整理 Q&A 回答時，請依 `skills/humanizer-zh-tw/SKILL.md` 執行（主語一致、關聯詞精準、避免英式中文與濃縮寫法、百分比寫成 `20%`、先事實後影響）。
