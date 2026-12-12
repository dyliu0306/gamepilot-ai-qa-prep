# GamePilot AI 專題 Q&A 預演練與代理協作資料倉

本儲存庫彙整 **GamePilot AI（中原大學資管系 115 學年度畢業專題競賽｜組別 A03）** 的簡報截圖、規格書（已轉為圖片）、舊版專題簡介（v5）、核心程式碼重點、系統原理文件、Demo 與完整版設計差異說明，以及繁體中文語氣審查與去 AI 味技能檔。

主要用途為搭配 **Gemini 網頁版「任務」模式** 進行 **決賽 Q&A 預演練、跨文件查證與文案修繕**，亦開放給其他使用者參考與測試（本儲存庫為階段性公開用途，後續將會刪除）。

---

## 目錄結構總覽

```text
.
├── GEMINI.md                              # 給 Gemini 代理的系統導讀、演練準則與技能開啟指示
├── README.md                              # 本文件（結構說明與使用方式）
├── slides/
│   ├── screenshots/                       # 決賽簡報截圖 P1～P17（p01.png～p17.png）
│   └── 口述稿.txt                          # 簡報口述逐字稿
├── docs/
│   ├── spec_images/                       # 決賽規格書.pdf 轉存圖片（44 頁，避免文字層亂碼）
│   ├── intro_v5_images/                   # A03GamePilot AI_簡介_v5預覽.pdf 轉存圖片（2 頁，舊版對照用）
│   ├── Demo與完整版設計差異.md              # Demo 原型 vs 完整版系統設計差異、約 4 萬款資料與不雅遊戲過濾緣由
│   ├── Gemini代理協作手法.md               # gh repo 交付與 Gemini 任務模式協作規範
│   ├── final-demo/                        # 決賽總控時間軸、簡報設計與 Demo 劇本
│   ├── final-review/審查報告.md            # 簡報與 Demo 嚴格審查報告（含高風險追問攻防點）
│   ├── gpt-compare/compare_30.md          # 與 ChatGPT 免費網頁版 30 題實測對照紀錄
│   └── principles/                        # 詳細演算法與系統原理文件
│       ├── 契合度計算說明.md               # 五條入口的契合度公式、拆解長條與實作誤差盤點
│       ├── GamePilot系統原理導覽.html      # 互動式系統原理導覽頁
│       ├── 04_系統架構素材.md
│       ├── 04B_硬體需求與能耗推估補充.md
│       ├── 05_系統設計_總覽與特徵工程.md
│       ├── 06_系統設計_共玩關聯_品味推薦_品味維度.md
│       ├── 07_系統設計_遊玩時數預估與入坑風險.md
│       ├── 08_系統設計_後端串接_意圖解析_個人化_查核_流程.md
│       ├── 12_實驗分析素材摘要.md
│       ├── 14_結論_貢獻_限制素材.md
│       ├── 15_簡介與完整系統的銜接說明.md   # 解釋簡介 v5 與現行規格書的差異與銜接說法
│       └── 交接_qwen下架與書面落差_2026-12-06.md
├── code/                                  # GamePilot 核心程式碼重點（已去除資料庫、金鑰與個資）
│   ├── assistant/gpa/                     # 預設工具呼叫型 AI 助理、推薦、融合與時數引擎
│   ├── gp/                                # 後端 API、雙軌橋接、排行篩選與怪遊戲名稱過濾
│   └── research/gpr/                      # 離線 EASE / NMF / 融合 / 存活分析 / 保形風險控制模型
└── skills/                                # 繁體中文審查與改寫技能
    ├── ai-tone-review-zh-tw/SKILL.md      # AI 語氣審查（須開啟代理／sub-agent 逐句審稿）
    └── humanizer-zh-tw/SKILL.md           # 去 AI 味繁體中文改寫規則
```

---

## 給 Gemini 與使用者的快速提示

1. **Q&A 模擬演練**：
   - 請先閱讀 `GEMINI.md`、`slides/screenshots/`（P1～P17）、`docs/Demo與完整版設計差異.md` 與 `docs/principles/15_簡介與完整系統的銜接說明.md`。
   - 若要查證規格書或舊版簡介細節，請直接檢視 `docs/spec_images/` 與 `docs/intro_v5_images/` 的圖片（已轉圖檔以確保不會產生 PDF 文字亂碼）。
2. **開啟 AI 語氣審查（務必開啟代理）**：
   - 當使用者要求「審查 AI 語氣」「逐句審查」「修繕 Q&A 講稿或簡報文案」時，**請務必依據 `skills/ai-tone-review-zh-tw/SKILL.md` 開啟 sub-agent（代理）分批逐句審稿**，不可由主代理直接略過代理自行修改；所有改寫規則一律以 `skills/humanizer-zh-tw/SKILL.md` 為準。
3. **技術細節查證**：
   - 若涉及契合度分數、60–98 換算、EASE／融合模型、遊玩時數區間、入坑風險控制或怪遊戲過濾，請優先參照 `docs/principles/契合度計算說明.md`、`docs/principles/05`～`08` 及 `code/` 內的實際程式碼。
