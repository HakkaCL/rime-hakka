# rime-hakka｜客家話 Rime 輸入方案

[![CI](https://github.com/HakkaCL/rime-hakka/actions/workflows/ci.yml/badge.svg)](https://github.com/HakkaCL/rime-hakka/actions/workflows/ci.yml)

適用於 Rime（鼠鬚管 Squirrel／小狼毫 Weasel／中州韻 Fcitx5-Rime／同文 Trime／倉輸入法）的客家話拼音輸入方案（**v0.3.0**），涵蓋十個客家方言點，預設為**標準惠陽腔**（`hakka_huiyang`）；亦提供免安裝[線上網頁試打版](https://hakkacl.github.io/rime-hakka-web/)。

- **全繁體詞庫＋區域字形切換**：單字與詞彙均為繁體中文（完整收錄 `𠊎` 等客語本字），不含簡體詞條；內建預設關閉的 OpenCC 字形開關（`原生繁體 / 香港繁體 t2hk / 臺灣繁體 t2tw`），預設保持客語原生繁體。
- **H++ 1–8 調詞典＋純字母無調輸入**：詞典完整保留 H++ 1–8 調（供候選標調提示與普通話反查），日常直接無調連打，數字鍵 `1–9` 專心選詞。
- **四層模組化詞庫架構**：純田野核心詞典（`*.dict.yaml`）、現代常用詞與繁體補字擴充（`*_common.dict.yaml`，含現代詞文白異讀校準與常用繁體異體借音）、語料解碼短語（`*_frag.dict.yaml`，僅 6 個有連續語料腔附帶）與語法模型（`*.gram`）分層存放，核心詞庫不受外部詞條污染且各層可獨立開關（架構規格見 [`upstream/README.md`](upstream/README.md)）。
- **客語上下文語法模型（`.gram`）**：十個方言點各內建 2.28–2.68 MB 官方 `Rime::Grammar/1.0`（`librime-octagram`）語法模型，提升整句連打與模糊音容錯準確率（`<1 ms`）；鼠鬚管 ≥ 1.0、小狼毫 ≥ 0.15、Fcitx5-Rime、倉輸入法與新版同文皆原生支援，未內建 `octagram` 的舊版前端會自動退化為純詞典解碼。
- **客語專屬詞頻**：停用官話預設詞頻，總權重對齊 `librime` 內部 10⁸ 尺度，`𠊎、佢、係、唔、食、屋下` 等日常客語字詞優先排序（見 [`docs/weighting-algorithm.md`](docs/weighting-algorithm.md)）。
- **常見拼寫相容與普通話反查**：支援 `y-`/`w-` 零聲母、`-p/-t/-k` 入聲尾、`v-→w-` 與首字母簡拼；按 `` ` `` 鍵輸入普通話拼音可即時反查漢字與 H++ 帶調客拼。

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

## 支援方言點

預設安裝僅包含**標準惠陽腔**。其餘九個客家方言點可透過東風破按需單獨安裝，或於 [Releases](https://github.com/HakkaCL/rime-hakka/releases) 下載對應壓縮包：

```bash
# 按需安裝單一方言點（例：梅縣腔）
bash rime-install HakkaCL/rime-hakka:recipes/meixian

# 或一次安裝全部方言點
bash rime-install HakkaCL/rime-hakka:recipes/all
```

| 方言點 | 代碼 | 單字 | 原生詞 | 常用詞擴充 | `.gram` | 相容與備註 |
|---|---|---:|---:|---:|---:|---|
| **標準惠陽腔（預設）** | `huiyang` | 9,852 | 26,634 | +121,335 (2.87M) | 2.67M | 預設方案；六調、泥來分立 |
| **梅縣腔** | `meixian` | 4,208 | 10,011 | +128,403 (2.94M) | 2.67M | `em/en/eb/ed`、`ji/qi/xi`、`ng→n`、`ii→i` |
| **長汀腔** | `changting` | 4,714 | 16,120 | +127,670 (2.99M) | 2.60M | 五調；`oo→o`、`zh/ch/sh/rh`、`ii→i` |
| **興寧腔** | `xingning` | 7,251 | 5,787 | +128,160 (3.00M) | 2.68M | `zh/ch/sh/rh`、`ii→i` |
| **五華腔** | `wuhua` | 4,804 | 3,214 | +131,035 (3.07M) | 2.57M | 華城；`zh/ch/sh/rh`、`ii→i` |
| **大埔百侯腔** | `dabu` | 3,728 | 2,099 | +131,493 (3.09M) | 2.67M | `ee→e`、`zh/ch/sh/rh`、`ii→i` |
| **深圳寶安腔** | `baoan` | 15,506 | 60,867 | +115,744 (2.78M) | 2.53M | 喉塞音 `'iu`→`iiu`（相容 `iu`） |
| **香港新界腔** | `hk` | 9,833 | 26,634 | +121,710 (2.88M) | 2.51M | 喉塞音 `'iu`→`iiu`（相容 `iu`） |
| **惠東大嶺腔** | `huidong` | 967 | 760 | +122,909 (2.79M) | 2.29M | 地方土語核心＋純繁體補字擴編 |
| **惠陽淡水腔** | `danshui` | 790 | 607 | +123,217 (2.81M) | 2.28M | 地方土語核心＋純繁體補字擴編；`ii→i` |

> **可選大容量擴展包（`ext-240k`）**：桌面重度長文用戶可從 [Releases](https://github.com/HakkaCL/rime-hakka/releases) 下載 `rime-hakka-v0.3.0-ext-240k.zip`，解壓覆蓋同名 `hakka_<代碼>_common.dict.yaml` 後重新部署即可（核心詞典與 `.gram` 完全相容）。

> **說明**：東風破配方為 `recipes/<代碼>`，方案 ID 為 `hakka_<代碼>`，選單顯示名稱均為「客家話·\<方言點\>」。除長汀腔為五調無入聲（`12356`）外，其餘均為六調（`123578`），各附 2.28–2.68 MB `.gram` 語法模型；`zh/ch/sh/rh` 表示相容 `zh/ch/sh→z/c/s` 與 `rh→r`。

---

## 參與開發與本地重建

詞庫由同級目錄的 [`Hakka-Char-Tables`](https://github.com/HakkaCL/Hakka-Char-Tables)、[`Hakka-Word-Tables`](https://github.com/HakkaCL/Hakka-Word-Tables) 與 [`to-hakka`](https://github.com/HakkaCL/to-hakka)（`data/standard/` 標準表）生成，編譯邏輯位於 `scripts/compiler/`：

```bash
python3 scripts/build_rime.py --mode sync --apply-upstream-common  # 同步 schema、配方、版本號並套用文白與異體借音表
node scripts/export_tshetuinh_table.mjs --out dist/tshetuinh_toned.json --sources <typeduck_essay.txt>,<essay.txt>,data/corpus_priors.tsv,data/common_chars.txt  # 匯出 10 腔 TshetUinh 補字音表
python3 scripts/build_rime.py --mode v030 --common-top-k 100000 --build-ext-dir dist/ext --ext-top-k 240000 --typeduck-essay <typeduck_essay.txt> --rime-essay <essay.txt>  # 建置 100k 預設詞庫、可選 240k 擴展包與 .gram
python3 scripts/build_rime.py --mode public    # 僅用公開上游表＋data/corpus_priors.tsv 建置詞典
python3 scripts/build_rime.py --mode full --corpora-dir <dir> --build-grams  # 含語料短語挖掘與 .gram 訓練（可選 --fit-crf / --hpylm-gram / --mc-pivot）
python3 scripts/validate_rime.py --strict-upstream --audit-grams  # 全量校驗（含核心純度、附屬表與 .gram 可達性）
pytest -v tests/test_compiler.py               # 編譯鏈單元測試
python3 scripts/build_predict_db.py --input <corpus.jsonl.gz> --out data/hakka_predict.tsv  # 建置聯想預測表
```

`tools/hakka_gram_tool.cpp`（搭配內置 `tools/darts.h`）可用 `g++ -O3 -std=c++17 tools/hakka_gram_tool.cpp -o tools/hakka_gram_tool` 直接編譯，產生與官方 `librime-octagram` 位元組相容的 `.gram` 模型。

### 附屬資料資源

- **`data/hakka_predict.tsv`**：`librime-predict` 相容之 1–3 字聯想預測表（0.45 MiB，21,513 條上下文），可由 `scripts/build_predict_db.py` 由開放語料獨立重建。
- **`data/review_candidates/`**：含惠東大嶺腔與惠陽淡水腔之中古音＋泛粵台片優先人工審校單字表（`hakka_{huidong,danshui}_mc_candidates.tsv`），以及由 `scripts/build_cross_dialect_candidates.py` 生成的十腔跨腔候選詞表與 118 組單字缺位檢核表（`cross_dialect_words/`；獨立於已核驗 `.dict.yaml`，須經母語者確認後方可併入正式詞表）。

## 授權

- **方案設定、配方與腳本**：[MIT License](LICENSE)
- **資料來源與授權歸屬**：詳見 [NOTICE.md](NOTICE.md)
