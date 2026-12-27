# rime-hakka｜客家話 Rime 輸入方案

[![CI](https://github.com/HakkaCL/rime-hakka/actions/workflows/ci.yml/badge.svg)](https://github.com/HakkaCL/rime-hakka/actions/workflows/ci.yml)

適用於 Rime（鼠鬚管 Squirrel／小狼毫 Weasel／中州韻 Fcitx5-Rime／同文 Trime／倉輸入法）的客家話拼音輸入方案（**v0.2.8**），預設採用**標準惠陽腔**（`hakka_huiyang`，收錄 9,852 單字、26,634 純田野原生詞彙，另掛載 9,895 條現代常用詞增補、75 條語料解碼短語與 2.64 MB 官方客語語法模型）。

- **全繁體詞庫＋港臺繁體字形切換**：單字與詞彙均為繁體中文，不含簡體詞條；自 **v0.2.6** 起內建預設關閉的 OpenCC 區域繁體字形開關（`原生繁體 / 香港繁體 t2hk / 臺灣繁體 t2tw`），預設保持客語原生繁體不動。
- **H++ 1–8 調詞典＋純字母無調輸入**：詞典完整保留 H++ 1–8 調（用於候選標調提示與普通話反查），日常直接無調連打，數字鍵 `1–9` 專心選詞。
- **客語上下文語法模型（`.gram`）**：每個方言點內建 2.31–2.65 MB 官方 `Rime::Grammar/1.0`（`librime-octagram`）語法模型，大幅提升整句連打與模糊音容錯準確率（`<1 ms`）；鼠鬚管 ≥ 1.0、小狼毫 ≥ 0.15、Fcitx5-Rime、倉輸入法、同文新版皆原生支援，未內建 `octagram` 的舊版前端會自動優雅退化為獨立詞典而不會報錯。
- **可開關現代常用詞增補（`_common.dict.yaml`）**：透過《廣韻》中古音樞紐＋聲調類 G2P 與防劫持權重上限生成，補齊「其實、手機、銀行、電腦」等日常現代詞，同時保護客語原生口語搭配不被劫持，核心方言詞典與增補表分離存放；**v0.2.1** 進一步針對零連續語料方言點（香港、寶安、惠東、淡水）加入多字讀音質量校準與未見古舊詞條折扣，顯著改善香港新界腔與深圳寶安腔的常用詞與口語多音字排序。
- **v0.2.2 拼寫兼容修正**：`iu` 單獨作 `yiu`；`iun`/`iung`/`iud`/`iug`/`iui` 作 `yun`/`yung`/`yud`/`yug`/`yui`；`ia`/`ie`/`io` 作 `ya`/`ye`/`yo`，不再生成 `yu`、`yia` 等。
- **v0.2.3 梅縣腔雙源詞庫升級**：同步整合《梅縣方言詞典》雙源字詞表（單字增至 4,208、原生詞增至 10,011、現代詞增補增至 +9,101，重訓 `.gram` 語法模型），詞典剝除 `*` 變調標記保留本調，並新增梅縣成音節鼻音 `ng → n` 相容規則（直打 `ng` 或 `n` 皆可全拼輸入）。
- **v0.2.4 開放書面客語 `.gram` 增強**：在保留十方言核心字詞頻次與全部 `<EOS>` 統計的前提下，以開放授權書面客語語料（客家話維基百科、`Elearning-Hakka`、`moedict-data-tiengong`，嚴格排除 `CC BY-ND` 來源）彙總增補句內二元／三元 PMI 統計至 `.gram` 模型（2.31–2.65 MB），顯著提升外部連續書面文本與跨口音連打準確率。
- **v0.2.6 四層模組化架構升級**：
  - **語料挖掘短語徹底分離（`*_frag.dict.yaml`）**：將 6 個有連續語料腔中的 **37,270** 條語料自動挖掘短語／片段從主詞典獨立拆出至 `hakka_<方言>_frag.dict.yaml`（解碼行為與 `v0.2.5` 完全 bit-exact 等價），令十個主 `.dict.yaml` 100% 回復純田野真源（架構契約見 [`upstream/README.md`](upstream/README.md)）。
  - **香港新界腔分散度門控校準（`All9_eta0.50`）**：對跨支系單一語料主導字進行分散度門控降權，降低跨片區虛詞滲漏，於現行 `v0.2.5` `.gram` 基準上提升 `LearnHakka-HK`（`75.20% → 75.46%`）與 `HKI-Stories-20 OOV`（`68.62% → 69.04%`, `p=0.0002`）。
  - **可選港臺繁體字形切換**：全方案新增預設關閉（`reset: 0`）的 `原生繁體 / 香港繁體 (t2hk) / 臺灣繁體 (t2tw)` 切換，嚴禁簡體轉換。
  - **Plum 2.0 `recipe.toml` 支援**：新增根目錄 `recipe.toml`，相容新版 `rime-cli` 與傳統 `recipe.yaml`。
- **v0.2.7 工程收口與上游同構升級**：
  - **十腔上游 Schema 全面同構（方式 B）**：標準惠陽腔改讀 `to-hakka/data/standard/惠陽標準_{chars,words}.tsv`（與 `Hakka-Char-Tables`／`Hakka-Word-Tables` 完全同構的有表頭 10 欄／7 欄 TSV），徹底移除無表頭與跨表反推特判，同時保留田野倉的學術純度。
  - **Plum 2.0（`rime-cli`）全套配方補齊**：根目錄 `recipe.toml` 補齊 `[[steps]] add = ["hakka_huiyang"]`，並新增全部 10 腔、`all` 與參數化 `nl_fuzzy` 的 `.recipe.toml`（與 `.recipe.yaml` 雙軌並存）。
  - **模組化編譯鏈收編**：重構 `scripts/compiler/`（`upstream`、`weights`、`frag`、`panlex`、`gram`、`render`）並納管官方 `Rime::Grammar/1.0` 編譯工具 `tools/hakka_gram_tool.cpp`（內含 `darts.h`），`validate_rime.py --audit-grams` 可一鍵完成 `.gram` 字典樹 roundtrip 與可達性健檢。
- **v0.2.8 現代詞文白校準、繁體異體借音與編譯鏈收官**：
  - **現代詞層文白異讀精校（`upstream/wenbai_literary.tsv`）**：嚴格限縮於 `*_common.dict.yaml` 且通過方言封閉守衛（核心單字表須實收雙讀）與口語排除清單，共精校 19 條規則／159 筆現代詞文讀音（零衝突、零改動田野核心詞表）。
  - **繁體常用異體借音表（`upstream/variant_borrow.tsv`）**：收錄 40 組繁體對繁體常用異體（如 `裡←裏`、`錶←表`、`妳←你`、`滙←匯`、`群←羣`、`峰←峯`、`台←臺` 等；零簡體滲入），僅補齊各腔核心字表缺收字並以 `0.15×` 折扣寫入 `*_common.dict.yaml`，累計補入 248 筆且不搶佔正字排序。
  - **完整 `scripts/compiler/` 編譯鏈收官＋單元測試**：補齊獨立 MIT 實作 `crf.py`（MT-LCRF）、`hpylm.py`（3-Tier HPYLM + `<EOS>` `.gram` 匯出）、`weights.py`（MC-Pivot 先驗與 Reading-Mass 校準）、`panlex.py`（三階段 MC-Pivot G2P 與 Layer-2 守衛），並新增 `tests/test_compiler.py` 納入 CI。
- **相容常見拼寫習慣**：`y-`/`w-` 零聲母、`-p/-t/-k` 入聲尾、`v-→w-` 與首字母簡拼皆可直輸。
- **普通話反查**：按 `` ` `` 鍵輸入普通話拼音，即時查出對應漢字與客拼讀音。
- **客語專屬詞頻**：停用官話預設詞頻，總權重對齊 `librime` 內部 10⁸ 尺度，`𠊎、佢、係、唔、食、屋下` 等日常客語字詞優先排序（校準框架與說明見 [`docs/weighting-algorithm.md`](docs/weighting-algorithm.md)）。

---

## 安裝方式

### 方式一：東風破（`rime-cli` / Plum）安裝（推薦）

#### 新版 `rime-cli`（Plum 2.0，自動加入方案列表並部署）

```bash
# 預設安裝標準惠陽腔並自動探測本機前端（鼠鬚管、小狼毫、ibus-rime 等）部署
rime install HakkaCL/rime-hakka --deploy --frontend auto

# 按需安裝單一方言點（例：梅縣腔）
rime install HakkaCL/rime-hakka:recipes/meixian --deploy --frontend auto

# 啟用泥來混同（單向 n- → l-，參數化補丁）
rime install HakkaCL/rime-hakka:recipes/nl_fuzzy schema=hakka_meixian --deploy --frontend auto
```

> `--frontend auto` 會自動探測本機安裝的 Rime 前端並寫入用戶目錄重新部署；省略則僅安裝至 `~/.rime/target`。

#### 傳統東風破（`rime-install`）

```bash
# 預設僅安裝標準惠陽腔（hakka_huiyang）
bash rime-install HakkaCL/rime-hakka
```

> 普通話反查需要本地已安裝朙月拼音；若尚未安裝，執行 `bash rime-install luna-pinyin` 即可。

### 方式二：手動下載安裝

1. 從 [Releases](https://github.com/HakkaCL/rime-hakka/releases) 下載 `rime-hakka.zip`（標準惠陽腔）並解壓；
2. 將 `hakka_huiyang.schema.yaml`、`hakka_huiyang.dict.yaml`、`hakka_huiyang_common.dict.yaml`、`hakka_huiyang_frag.dict.yaml` 與 `hakka_huiyang.gram` 複製到 Rime 用戶目錄：
   - **macOS（鼠鬚管 Squirrel）**：`~/Library/Rime/`
   - **Windows（小狼毫 Weasel）**：`%APPDATA%\Rime\`
   - **Linux（Fcitx5-Rime）**：`~/.local/share/fcitx5/rime/`
   - **Android（同文 Trime）／iOS（倉輸入法）**：App 對應的 `rime` 目錄
3. 參考 [`default.custom.yaml.example`](default.custom.yaml.example) 將 `hakka_huiyang` 加入 `default.custom.yaml` 的 `schema_list`，點擊「重新部署」後按 `` Ctrl+` ``（或 `F4`）切換啟用。

---

## 打字與按鍵說明

### 1. 無調連打與選詞

- 直接輸入純字母即可整句連打，`Space` 與數字鍵 `1–9` 照常選詞，例如輸入 `ngai he hag ga ngin` → `𠊎係客家人`，`sid fan` → `食飯`。
- 詞典內部完整保留 H++ 1–8 調（標準惠陽腔為六調 `1` 陰平、`2` 陽平、`3` 上聲、`5` 去聲、`7` 陰入、`8` 陽入），候選詞旁與普通話反查皆會自動顯示完整帶調客拼。

### 2. 常見拼寫相容

| 習慣 | 規範寫法 | 相容輸入 |
|---|---|---|
| 齊齒／合口零聲母 | `i-` / `u-`（如 `id7`、`iu1`、`un1`） | `y-` / `yi-` / `w-` / `wu-`（`yid`、`yiu`、`yun`、`wun`；`ia` 作 `ya`） |
| 入聲韻尾 | `-b` / `-d` / `-g` | `-p` / `-t` / `-k`（`sit`、`hak`、`yip`） |
| 聲母 `v-` | `v-`（如 `va5`、`vug7`） | `w-`（`wa`、`wuk`） |
| 簡拼 | 完整拼音 | 首字母或雙字母聲母 `ng` |

> 單獨 `iu` 作 `yiu`；帶韻尾時去 `i`：`iun`→`yun`、`iung`→`yung`、`iud`→`yud`、`iug`→`yug`、`iui`→`yui`。`ia`/`ie`/`io` 系列作 `ya`/`ye`/`yo`（如 `iang`→`yang`），不作 `yia`/`yie`/`yio`。

### 3. 普通話反查

輸入反引號 `` ` `` 後鍵入普通話拼音（如 `` `chifan ``、`` `shuijiao ``、`` `xi'an ``），候選詞旁即以 `[...]` 顯示對應的 H++ 客拼讀音。

### 4. 泥來混同（`n- → l-` 懶音，預設關閉）

標準惠陽腔預設保持泥來分立（`n-` 與 `l-` 區分）。若日常口語習慣將泥母 `n-` 讀作 `l-`（如打 `la` 出 `拿`、`lam` 出 `男／南`、`li` 出 `你`、`lan` 出 `難`、`lui` 出 `內`；**單向 `n- → l-`**，不影響 `ng-` 如 `𠊎`/`人`，候選旁仍顯示規範 `n-` 讀音），可任選其一方式開啟：

- **方式一：東風破一鍵啟用（推薦，升級方案不丟設定）**

  ```bash
  bash rime-install HakkaCL/rime-hakka:recipes/nl_fuzzy
  # 如需套用到其他泥來分立方案（例如梅縣腔）：
  # bash rime-install HakkaCL/rime-hakka:recipes/nl_fuzzy:schema=hakka_meixian
  ```

- **方式二：手動補丁（升級不丟設定）**

  在 Rime 用戶目錄新建或編輯 `hakka_huiyang.custom.yaml`，加入：

  ```yaml
  patch:
    "speller/algebra/+":
      - derive/^n([aeiou])/l$1/
      - abbrev/^l.+$/l/
  ```

- **方式三：** 直接取消 `hakka_huiyang.schema.yaml` 內 `# - derive/^n([aeiou])/l$1/` 前的 `#` 號。

修改後點擊「**重新部署**」即生效；如需關閉恢復泥來分立，刪除上述補丁行（或加回 `#` 號）並重新部署即可。

### 5. 關閉候選注音提示、語法模型、現代詞增補或切換區域繁體字形（可選）

方案預設在候選詞旁顯示客拼讀音以便核對聲調；如需關閉，在 `hakka_huiyang.custom.yaml` 加入：

```yaml
patch:
  translator/spelling_hints: 0
```

- **如需切換香港／臺灣繁體字形**：按 `` Ctrl+` ``（或 `F4`）開啟選單，於 `原生繁體`、`香港繁體`（OpenCC `t2hk.json`）、`臺灣繁體`（OpenCC `t2tw.json`）間切換（預設保持 `原生繁體`）。
- **如需停用 `.gram` 語法模型**（改回純單元詞頻解碼），在 `hakka_huiyang.custom.yaml` 加入 `translator/contextual_suggestions: false` 與 `grammar/language: ""` 並重新部署。
- **如需停用現代常用詞增補或語料解碼短語**（僅保留純田野原生方言詞典），在 `hakka_<方言>.dict.yaml` 的 `import_tables:` 下方註釋掉 `- hakka_<方言>_common` 與／或 `- hakka_<方言>_frag`（僅 6 個有連續語料腔附帶 `_frag`）並重新部署即可。

---

## 其他方言點（可選）

預設安裝不會下載其他方言點檔案。若需使用其他客家方言點，可透過東風破按需單獨安裝，或於 [Releases](https://github.com/HakkaCL/rime-hakka/releases) 下載對應單獨壓縮包：

```bash
# 按需安裝單一方言點（例：梅縣腔）
bash rime-install HakkaCL/rime-hakka:recipes/meixian

# 或一次安裝全部方言點
bash rime-install HakkaCL/rime-hakka:recipes/all
```

| 方言點 | 代碼 | 單字 | 原生詞 | 現代詞 | 相容與備註 |
|---|---|---:|---:|---:|---|
| **梅縣腔** | `meixian` | 4,208 | 10,011 | +9,132 | `em/en/eb/ed`、`ji/qi/xi`、`ng→n`、`ii→i` |
| **長汀腔** | `changting` | 4,714 | 16,120 | +8,803 | 五調；`oo→o`、`zh/ch/sh/rh`、`ii→i` |
| **興寧腔** | `xingning` | 7,251 | 5,787 | +11,220 | `zh/ch/sh/rh`、`ii→i` |
| **五華腔** | `wuhua` | 4,804 | 3,214 | +11,844 | 華城；`zh/ch/sh/rh`、`ii→i` |
| **大埔百侯腔** | `dabu` | 3,728 | 2,099 | +11,564 | `ee→e`、`zh/ch/sh/rh`、`ii→i` |
| **深圳寶安腔** | `baoan` | 15,506 | 60,867 | +6,778 | 喉塞音 `'iu`→`iiu`（相容 `iu`） |
| **香港新界腔** | `hk` | 9,833 | 26,634 | +9,904 | 喉塞音 `'iu`→`iiu`（相容 `iu`） |
| **惠東大嶺腔** | `huidong` | 967 | 760 | +2,585 | 地方土語精簡詞庫 |
| **惠陽淡水腔** | `danshui` | 790 | 607 | +2,396 | 地方土語精簡詞庫；`ii→i` |

> **說明**：東風破配方為 `recipes/<代碼>`，方案 ID 為 `hakka_<代碼>`，選單顯示名稱均為「客家話·\<方言點\>」。除長汀腔為五調無入聲（`12356`）外，其餘均為六調（`123578`），各附 2.31–2.65 MB `.gram` 語法模型；`zh/ch/sh/rh` 表示相容 `zh/ch/sh→z/c/s` 與 `rh→r`。

---

## 參與開發與本地重建

詞庫由同級目錄的 [`Hakka-Char-Tables`](https://github.com/HakkaCL/Hakka-Char-Tables)、[`Hakka-Word-Tables`](https://github.com/HakkaCL/Hakka-Word-Tables) 與 [`to-hakka`](https://github.com/HakkaCL/to-hakka)（`data/standard/` 同構標準表）生成，編譯邏輯模組化於 `scripts/compiler/`：

```bash
python3 scripts/build_rime.py --mode sync --apply-upstream-common  # 同步 schema/配方/版本號並冪等套用 Layer-2 文白與異體借音表
python3 scripts/build_rime.py --mode public    # 僅用公開上游表＋data/corpus_priors.tsv 重建 HEB-V 詞典
python3 scripts/build_rime.py --mode full --corpora-dir <dir> --build-grams  # 含語料短語挖掘與 .gram 重訓（可選 --fit-crf / --hpylm-gram / --mc-pivot）
python3 scripts/validate_rime.py --strict-upstream --audit-grams  # 全量校驗（含 L1 純度、Layer-2 表與 .gram 可達性）
pytest -v tests/test_compiler.py               # 編譯鏈單元測試（MT-LCRF 梯度、3-Tier HPYLM `.gram`、文白與借音守衛）
python3 scripts/build_predict_db.py --input <corpus.jsonl.gz> --out data/hakka_predict.tsv  # 重建聯想預測表
```

`tools/hakka_gram_tool.cpp`（搭配內置 `tools/darts.h`）可用 `g++ -O3 -std=c++17 tools/hakka_gram_tool.cpp -o tools/hakka_gram_tool` 直接編譯，產生與官方 `librime-octagram` 位元組相容的 `.gram` 模型。

### 附屬資料資源

- **`data/hakka_predict.tsv`**：`librime-predict` 相容之 1–3 字聯想預測表（0.45 MiB，21,513 條上下文），可由 `scripts/build_predict_db.py` 由開放語料獨立重建。
- **`data/review_candidates/`**：含惠東大嶺腔與惠陽淡水腔之中古音＋泛粵台片優先人工審校單字表（`hakka_{huidong,danshui}_mc_candidates.tsv`），以及由 `scripts/build_cross_dialect_candidates.py` 生成的十腔跨腔候選詞表與 118 組單字缺位檢核表（`cross_dialect_words/`；獨立於已核驗 `.dict.yaml`，須經母語者確認後方可併入正式詞表）。

## 授權

- **方案設定、配方與腳本**：[MIT License](LICENSE)
- **資料來源與授權歸屬**：詳見 [NOTICE.md](NOTICE.md)
