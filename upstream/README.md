# HakkaCL 三層上游 × 四層產物架構契約

本文件定義 `rime-hakka` 自 **v0.2.6** 起採用的分層邊界。HakkaCL 不另立冗餘的單方言平鋪上游倉庫（避免與學術田野字詞表形成雙真源），而是以**三層上游 → 四層正交 Rime 產物**維持可追溯性與零污染。

---

## 一、三層上游邊界

### Layer 1：學術語言學真源（外部唯讀依賴，嚴禁複製）

由同級倉庫維護，同時服務 `to-hakka`、`hakka-cldf`、`hakka-atlas`、`rime-hakka` 與 `rime-hakka-web`：

- [`Hakka-Char-Tables`](https://github.com/HakkaCL/Hakka-Char-Tables)：十個方言腔單字音表（CC BY 4.0，嚴格限定單點田野文獻）
- [`Hakka-Word-Tables`](https://github.com/HakkaCL/Hakka-Word-Tables)：九個方言腔田野詞表（CC BY 4.0，嚴格限定單點田野文獻，已區分 `詞 / 熟語 / 諺語 / 歇後語 / 框式`）
- [`to-hakka`](https://github.com/HakkaCL/to-hakka)：標準惠陽腔音系規範化衍生字詞表（`data/standard/惠陽標準_chars.tsv`、`data/standard/惠陽標準_words.tsv`；已與上述田野表完全同構為有表頭 10 欄／7 欄 TSV，**非原始單點田調**，故不併入田野表倉庫）

> 凡屬田野調查／方言志正字正音之修訂，請直接提交至 Layer 1 上游倉庫。

### Layer 2：輸入法專屬增量上游（`rime-hakka/upstream/` 與 `data/`）

僅存放「不適合寫入學術田野表、但輸入法編譯與日常打字需要」的真源資料，**絕不複製 Layer 1 任何詞條**：

- 現行已啟用（位於 `data/`）：
  - `data/corpus_priors.tsv`：匿名整數詞頻先驗
  - `data/common_chars.txt`：CC0 常用繁體單字集合
  - `data/hakka_predict.tsv`：靜態 1–3 字聯想預測表
  - `data/review_candidates/`：低資源方言腔人工審校候選佇列（未併入正式詞典）
- 預留給下一階段（**v0.3.0**）社區協作：
  - `upstream/overrides/`：宣告式輸入法特例與讀音／詞頻覆寫（收編目前硬編碼於建構腳本的規則）
  - `upstream/proper_nouns.tsv`：當代客語專名（地名、機構、品牌等）
  - `upstream/lettered.tsv`：常用字母混合詞（如 `App`、`K房`）

### Layer 3：四層正交 Rime 產物（倉庫根目錄）

各方言腔由 `import_tables` 明確組合四個職責分離的成品層：

| 層級 | 檔案 | 來源與約束 | 預設掛載 |
|---|---|---|---|
| **L1 核心田野詞典** | `hakka_<d>.dict.yaml` | 100% 可回溯至 Layer 1 田野真源（零語料挖掘碎片滲漏，由 `validate_rime.py --strict-upstream` 把關） | 必選 |
| **L2 現代泛漢語增補** | `hakka_<d>_common.dict.yaml` | 《廣韻》中古音樞紐＋聲調類 G2P 與防劫持上限校準 | 預設開（可卸） |
| **L3 語料解碼短語／片段** | `hakka_<d>_frag.dict.yaml` | 語料自動挖掘之解碼短語與片段（僅 6 個有連續語料腔，共 37,270 條；4 個零語料腔無此檔） | 預設開（可卸） |
| **L4 統計語法模型** | `hakka_<d>.gram` | `Rime::Grammar/1.0`（`librime-octagram`）上下文語法模型 | 預設開 |

---

## 二、路線圖狀態（v0.2.7）

1. **已完成 — 方式 B（保留學術邊界、統一表格 Schema）**：標準惠陽腔表留在 `to-hakka`（精簡兩欄運行時表保持原樣），並已額外匯出與 `Hakka-Char-Tables` / `Hakka-Word-Tables` 完全同構的 `data/standard/惠陽標準_{chars,words}.tsv`（有表頭 10 欄／7 欄），徹底移除無表頭與跨表反推特判。
2. **已完成 — 模組化編譯鏈與 Plum 2.0 配方收編**：已建立 `scripts/compiler/`（`upstream`、`weights`、`frag`、`panlex`、`gram`、`render`）、納管 `tools/hakka_gram_tool.cpp`（含 `tools/darts.h`），並補齊全部 13 份 Plum 2.0 `.recipe.toml`（含 `[[steps]]` 與 `[params]`）。
3. **未來可選**：視社區需求啟動 `upstream/proper_nouns.tsv`、`upstream/lettered.tsv` 與 `upstream/overrides/`，以及進一步實驗文白異讀規則與零 Lua 普客混打可選方案。
