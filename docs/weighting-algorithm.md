# 詞頻權重演算法說明

在 Rime 的 `script_translator` 中，若啟用內建 `use_preset_vocabulary: true`（八股文 `essay.txt`），書面官話詞頻會壓過客語高頻口語詞（例如打 `ngai` 時 `捱`/`崖`/`艾` 壓過 `𠊎`、打 `gi` 時 `車`/`機` 壓過 `佢`、打 `he` 時 `系`/`繫` 壓過 `係`、打 `sid` 時 `識`/`實`/`石` 壓過 `食`）。

本倉庫全面停用官話八股文（`use_preset_vocabulary: false`），由 [`scripts/compute_weights.py`](../scripts/compute_weights.py)（**HEB-V** 引擎，對應 `v0.2.0` 方案詞庫）為每個方言點的每一條 `（字／詞，讀音）` 計算校準後的整數權重 $w \in [1, 8{,}000{,}000]$，直接供 Rime 的 Viterbi 動態規劃解碼使用；完整理論公式與零洩漏評測見 [`paper/`](../paper/README.md)。

---

## 六層語言學訊號

### 1. 凹權重泛客語口語頻次平滑（Pan-Hakka Concave-Weighted Rate Smoothing）
統計先驗來自 `data/corpus_priors.tsv`（涵蓋九個客語來源、653,065 漢字、95,272 個繁體字詞形的純數字頻次與等份跨來源離散度，僅收錄公開字詞表內詞目，不含例句或釋義）。各腔點維持其文獻本字體例，例如梅縣第二人稱以「㚢」為主、興寧 `ŋai²` 第一人稱記作「𠊎」且 `nia¹` 合音記作「⿰亻惹」，而「倕」僅作為香港、寶安與惠陽古讀 `sui2`（「誰」）收錄。

為平衡 367.3 倍的來源規模差異，採**凹函數樣本量加權（$\sqrt{N_s}$）＋ Dirichlet 風格加性平滑（$\alpha_0 = 15{,}000$）＋等份 Gries 離散度 $\delta(x) = 1 - \mathrm{DP}_{\text{norm}}(x)$**（底線 $\eta = 0.35$）：

$$\bar{p}_{\text{pool}}(x) = \frac{\sum_s c_s(x)}{\sum_s N_s}, \qquad \hat{p}_s(x) = \frac{c_s(x) + \alpha_0 \bar{p}_{\text{pool}}(x)}{N_s + \alpha_0}$$

$$\hat{r}_{\text{pan}}(x) = 10^6 \cdot \frac{\sum_s \sqrt{N_s}\,\hat{p}_s(x)}{\sum_s \sqrt{N_s}} \cdot \Big(\eta + (1-\eta)\,\delta(x)\Big)$$

### 2. 單步層級頻率收縮與跨腔異源同形字隔離（Hierarchical Rate Shrinkage & Homograph Isolation）
各方案依 `presets/dialects.yaml` 綁定在地來源權重 $\tilde{\omega}_{d,s}$，以**單步 Dirichlet 風格層級頻率收縮**（收縮強度 $\kappa_d = 10{,}000$）按各來源真實樣本量 $N_s$ 向泛客語速率收縮：

$$\hat{r}_d(x) = \sum_s \tilde{\omega}_{d,s}\,\frac{10^6\,c_s(x) + \kappa_d\,\hat{r}_{\text{pan}}(x)}{N_s + \kappa_d}$$

同時引入**音系守衛跨腔異源同形字隔離**：若某字屬於六組跨文獻異形功能詞池（`1SG/2SG/3SG/NEG/EXIST_NEG/POSSESSIVE`），但在目標方言 $d$ 的字表中**完全沒有任何讀音符合該功能池的音系正則**（例如惠陽／香港／五華的「水渠」`渠 ki2`／`ki1`、寶安文讀 `汝 i3`、興寧非否定音節 `毋 vu1`／`vu2`、文讀 `無 vu2`），則切斷跨腔泛客語代詞頻次遷移（令 $\hat{r}_{\text{pan}}(c) = 0$），僅保留在地真實詞頻。

### 3. 帶音系守衛的閉類語素池化（Reading-Guarded Morpheme Pooling）
針對六組跨文獻異形功能詞及兩組單形高頻口語錨點，嚴格以各腔真實音系反射正則限定池化範圍（不含文讀異層）：
- 第一人稱（`1SG`）：`𠊎 / 涯 / 崖`（`^(ngai|nga)[1235]?$`；五華優先 `𠊎 / 崖`）
- 第二人稱（`2SG`）：`你 / 㚢 / 爾 / 汝`（`^(ngi|ni|li|n|hen)[1235]?$`，含港寶泥來合流 `li`；梅縣優先 `㚢`）
- 第三人稱（`3SG`）：`佢 / 渠`（`^(gi|gia|gie|ge)[1235]?$`；長汀優先 `渠`，其餘腔優先 `佢`）
- 否定／存無／領屬：`唔 / 毋`、`冇 / 無`（僅限重唇口語層 `mo/moo/mau/meu`，排除文讀 `vu`）、`個 / 嘅`
- 單形高頻口語錨點：`係`（`COPULA`）、`食`（`CORE_EAT`）

功能詞讀音證據依**同池匹配序號**（而非全字表序號）衰減，確保香港詞表中位於次序的 `食 sid8` 不受前置古讀 `食 ci5` 壓制，而多調功能詞（如長汀 `個 ge3/ge5/ge6`）仍保持主調第一。

### 4. 平方根壓縮字—音權重分配 $P_d(r \mid c)$
權重按 **`（字，讀音）` 聯合二元組**計算，**無人工逐條賦權表**（僅保留 Signal 3 中 3 組透明、可消融的方言用字偏好與 `build_rime.py` 中 3 條詞庫清理規則）。建置規則包括：缺少「𠊎」時補上腔點設定的 1SG 讀音；五華「哩」僅回收 `li3`／`li1`；已有閉類字的新增讀音至少需要兩個一對一詞條對齊支持。多字詞對齊以低雜訊詞典平滑（$\epsilon_{\text{dict}} = 0.15$）結合口語對數詞頻累積，再經**平方根證據壓縮**（與 Signal 1 的 $\sqrt{N_s}$ 凹權重對稱），防止大量文讀複合詞反客為主淹沒口語單字主讀音：

$$n_{\text{word}}(c, r, d) = \sum_{\substack{w \in \mathcal{E}_d^{\text{word}} \\ (c,r) \leadsto w}} \bigl(0.15 + 1.5\ln(1 + \hat{r}_d(w))\bigr)\,\gamma(w)\,\tau(w)$$

$$\alpha_r = \Bigl(\sqrt{n_{\text{word}}(c, r, d)} + \beta_{\text{fn}}(c, r) + \beta_0(c, r)\Bigr)\,\gamma(r), \qquad P_d(r \mid c) = \frac{\alpha_r}{\sum_{r'} \alpha_{r'}}$$

其中 $\beta_0$ 對字表首讀音取 $2.0$、其餘讀音取 $0.30/(1+0.35\,\mathrm{ord})$；$\gamma(\cdot)$ 對 `又讀`、`書面`、`同音借字`、`存疑` 平滑降權。

### 5. 結構化詞彙先驗（常用繁體字底座＋跨腔共識）
- 單字基礎質量採簡潔上限包絡 $M_d(c) = \max\bigl\{320\,\hat{r}_d(c)^{\zeta_c},\, \Lambda_d(c)\bigr\}$（$\zeta_c = 0.94$），由 CC0 4,159 常用繁體字底座、詞表構詞度 $\deg_d(c)$ 與十方言字表共識 $C(c)$ 構成。
- 多字詞質量採 $\zeta_w = 0.90$ 與九詞表共識度 $C(w) \in \{1..9\}$ 調節，`諺語`（×0.16）、`歇後語`（×0.14）、`書面`（×0.45）與 `又讀`（×0.38）受控降權。

### 6. 兩階段 Rime Viterbi 長度校準
在 Rime 的對數機率解碼下，長度為 $L$ 的詞條 $w = c_1\cdots c_L$ 勝過逐字切分 $c_1 + \cdots + c_L$ 的門檻為：

$$w_{\text{split}}(w) = \frac{\prod_{i=1}^L w_{\text{char}}(c_i, r_i)}{W_d^{L-1}}$$

演算法執行兩遍自洽計算，以實際詞典總質量 $W_d = \sum w_{\text{char}} + \sum w_{\text{word}}$ 校準切分門檻，使具備口語語料或跨腔共識的常用客語詞彙平滑整詞上屏（CSER = 0.00%），而孤立書面詞與長諺語不干擾日常連打。
