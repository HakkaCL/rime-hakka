# 詞頻權重演算法說明

在 Rime 的 `script_translator` 中，若啟用內建 `use_preset_vocabulary: true`（八股文 `essay.txt`），書面官話詞頻會壓過客語高頻口語詞（例如打 `ngai` 時 `崖`/`艾`/`礙` 壓過 `𠊎`、打 `gi` 時 `其`/`機` 壓過 `佢`、打 `he` 時 `系`/`繫` 壓過 `係`、打 `sid` 時 `識`/`實`/`石` 壓過 `食`）。

本倉庫全面停用官話八股文（`use_preset_vocabulary: false`），由 [`scripts/compute_weights.py`](../scripts/compute_weights.py) 為每個方言點的每一條 `（字／詞，讀音）` 計算校準後的整數權重 $w \in [1, 8{,}000{,}000]$，直接供 Rime 的 Viterbi 動態規劃解碼使用。

---

## 六層語言學訊號

### 1. 變異數穩定化泛客語口語頻次（Pan-Hakka Empirical Bayes PPM）
統計先驗來自 `data/corpus_priors.tsv`（涵蓋九個客語來源、95,275 個繁體字詞形的純數字頻次與跨來源離散度，僅收錄公開字詞表內詞目，不含例句或釋義）。

為平衡不同來源語料規模差異，避免大語料單邊主導、同時抑制極小語料出現單次命中雜訊，採**凹函數樣本量加權（$\sqrt{N_s}$）＋經驗貝葉斯平滑＋Gries 離散度 $1 - \mathrm{DP}_{\text{norm}}$**：

$$\bar{p}_{\text{pool}}(x) = \frac{\sum_s c_s(x)}{\sum_s N_s}, \qquad \hat{p}_s(x) = \frac{c_s(x) + \alpha_0 \bar{p}_{\text{pool}}(x)}{N_s + \alpha_0} \quad (\alpha_0 = 15{,}000)$$

$$\hat{r}_{\text{pan}}(x) = 10^6 \cdot \frac{\sum_s \sqrt{N_s}\,\hat{p}_s(x)}{\sum_s \sqrt{N_s}} \cdot \Big(0.35 + 0.65\,(1 - \mathrm{DP}_{\text{norm}}(x))\Big)$$

### 2. 方言點層級收縮後驗（Hierarchical Dialect Shrinkage）
各方案依 `presets/dialects.yaml` 綁定對應的在地語料權重，按有效語料量 $N_{\text{loc}, d}$ 在在地頻次與泛客語先驗間平滑插值：

$$\lambda_d = \frac{N_{\text{loc}, d}}{N_{\text{loc}, d} + \kappa_d} \quad (\kappa_d = 35{,}000), \qquad \hat{r}_d(x) = \lambda_d \hat{r}_{\text{loc}, d}(x) + (1 - \lambda_d)\hat{r}_{\text{pan}}(x)$$

因此長汀特有的 `渠`/`嘞`、興寧的 `裏`、五華的 `哩`、梅縣的 `欸`/`脈個` 皆能於各自腔調自然登頂，而語料規模較小的方言點則穩定借力泛客語共識。

### 3. 帶讀音守衛的同語素異形詞池化（Reading-Guarded Variant Pooling）
不同文獻對同一閉類核心客語語素採用不同寫法，若分開計數會稀釋權重。演算法僅針對**同一語素的跨文獻異形字**進行池化，並以讀音正則嚴格限定：
- 第一人稱：`𠊎 / 倕 / 涯 / 崖`（限定 `ngai/nga/nia`，不影響香港／寶安古讀 `倕 sui2`）
- 第二人稱：`你 / 爾 / 汝 / 攸`（限定 `ngi/ni/n/hen`）
- 第三人稱：`佢 / 渠`（限定 `gi/gia/gie/ge`，不影響梅惠「水渠」`ki2`；長汀優先 `渠`，其餘腔優先 `佢`）
- 否定／存無／領屬：`唔 / 毋`、`冇 / 無`、`個 / 嘅`

其餘單一字形高頻詞（如 `係`、`食`、`行`、`轉`、`過`、`添`、`曉`）則直接依自身真實語料頻次排序，絕不與其他語素混池。

### 4. 字—音聯合後驗分流 $P(r \mid c, d)$
權重按 **`（字，讀音）` 聯合二元組**計算，避免文白異讀與罕用破音倒掛：

$$P(r \mid c, d) = \frac{\big(n_{\text{word}}(c, r, d) + \beta_{\text{override}}\big)\,\gamma(r) + \beta_0(c, r)\,\gamma(r)}{\sum_{r'} \Big[\big(n_{\text{word}}(c, r', d) + \beta_{\text{override}}\big)\,\gamma(r') + \beta_0(c, r')\,\gamma(r')\Big]}$$

其中 $n_{\text{word}}(c, r, d)$ 由該腔多字詞表按詞頻加權逐位對齊累積，$\gamma(r)$ 對 `又讀`（×0.35）、`書面`（×0.55）、`同音借字`（×0.45）、`存疑`（×0.25）平滑降權。例如標準惠陽腔中 `食` 的權重幾乎全歸 `sid8`，打 `ci` 時不會被古讀 `食 ci5` 搶位。

### 5. 結構化詞彙先驗（常用繁體字底座＋跨腔共識）
- **CC0 常用繁體字底座**（`data/common_chars.txt`，4,159 字）＋詞表構詞度 $\log(1 + \deg_d(c))$：確保現代通用繁體字穩定排在生僻字之前，同時不壓過客語高頻口語同音字。
- **跨腔詞表共識度 $C(w) \in \{1..9\}$**：在越多客家方言點詞表共同收錄的詞（如 `食飯`、`日頭`、`屋下`、`唔係`），加成越高；`諺語`（×0.16）、`歇後語`（×0.14）、`書面`（×0.45）與 `又讀`（×0.38）則受控降權。

### 6. 兩階段 Rime Viterbi 長度校準
在 Rime 的對數機率解碼下，長度為 $L$ 的詞條 $w = c_1\cdots c_L$ 勝過逐字切分 $c_1 + \cdots + c_L$ 的門檻為：

$$w_{\text{split}}(w) = \frac{\prod_{i=1}^L w_{\text{char}}(c_i, r_i)}{W_d^{L-1}}$$

演算法執行兩遍自洽計算，以實際詞典總質量 $W_d = \sum w_{\text{char}} + \sum w_{\text{word}}$ 校準切分門檻，使具備口語語料或跨腔共識的常用客語詞彙平滑整詞上屏，而孤立書面詞與長諺語不干擾日常連打。
