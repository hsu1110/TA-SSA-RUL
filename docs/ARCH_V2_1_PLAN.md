# Architecture 2.1 / 2.2 修改與驗證計畫（基於 `arch-v2-dual-scale` 深度診斷與過渡區間文獻整合）

> 更新日期：2026-12-29｜適用分支：`arch-v2-dual-scale`  
> 定位：本文件統整 `arch-v2` 首輪實驗診斷、計畫覆核抓出的隱藏漏洞，以及參考 **Zhan et al. (IEEE TII 2026, *EnsER-EDL*)** 的不確定性感知過渡區間辨識方法，劃分為 **Wave 1（`v2.1` 地基修復）** 與 **Wave 2（`v2.2` 因果 ER-EDL 過渡區間門控升級）** 兩波執行，供本機環境逐步更新與驗證。

---

## 0. 硬性紅線（實作與驗證不可違反）

1. **嚴格封鎖工況 3（`Bearing3_*`）**：在四項鎖定準則（[CRITERIA.md](../outputs/results/task_a/source_loco/robustness/CRITERIA.md) 的 B / C / D / F）於來源端 LOCO（工況 1 ↔ 2）達標並鎖定版本前，嚴禁讀取或評估工況 3。
2. **禁止修改 `v1` 鎖定檔案**：[task_a_v1_lock.json](../configs/task_a_v1_lock.json) 內列管的 6 支核心檔案不可變動（`src/methods/ta_ssa.py`、`online_rul.py`、`source_stats.py`、`src/models/backbone_1d.py`、`src/datasets/xjtu_sy.py`、`src/utils/metrics.py`）。
3. **保留統一骨幹介面與純線性頭**：RUL 主模型末端一律為 `nn.Linear(256, 1)`（訓練與推論不接 Sigmoid/ReLU，僅計分時裁切至 `[0, 1]`）。
4. **嚴格因果與零目標標籤洩漏**：
   - 跨檔序列僅能左填充；
   - **每顆軸承自身基準標準化嚴禁使用「前 20% 總壽命」**（線上測試不可預知總長），必須嚴格使用**固定前 $M_0$ 檔（如 $M_0 = 10$）**的因果基準（$t \le M_0$ 用累計統計量、$t > M_0$ 鎖定前 $M_0$ 檔統計量）；
   - TTA 介面 `adapt_and_predict(x_snap)` 僅接收當前單檔資訊，每顆軸承獨立重置，維持所有正規化層 `eval()`（凍結 running stats），並遵守 Update-then-Predict。
5. **禁止移植 `v3`–`v6.5` 輸出後處理補丁**：維持乾淨特徵層對齊。
6. **禁止全域幅值隨機縮放增強**：振動總能量直接反映軸承退化程度，訓練資料增強不得乘以隨機全域倍率。
7. **自動化測試通過**：每波修改完成後，全套 `pytest -q`（既有 98 項＋新增測試）必須全數通過。

---

## 1. 現況數據與四大根因診斷

### 1.1 `arch-v2` 首輪關鍵數據速覽（LOCO 工況 1 ↔ 2，3 seeds）

詳細報告見 [Backbone 比較報告](../outputs/results/dual_scale/backbone_comparison/REPORT.md) 與 [雙尺度 TTA 報告](../outputs/results/dual_scale/tta_loco/REPORT.md)。

| 模型／方法 | 雙向健康 MAE ↓ | 雙向退化 RMSE ↓ | 雙向全期 RMSE ↓ | `c1→c2` 退化 RMSE | `c2→c1` 退化 RMSE | 退化高估 >0.10 ↓ | 退化高估懲罰 ↓ | 準則 B/C/D/F |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 舊版 `ResNet1D18`（無重疊 Source-Only） | 0.0582 | **0.2136** | 0.1559 | 0.1873 | **0.2398** | **33.41%** | **85.77** | 舊基準 |
| 舊版 `ResNet1D18 + v6`（含補丁參考） | 0.0292 | 0.2119 | 0.1465 | — | — | 34.14% | — | 4/6（C, D 失敗） |
| `B0 resnet1d18`（Welch 單幀 Source-Only） | 0.0455 | 0.2485 | 0.1791 | 0.1856 | 0.3113 | 47.82% | 133.11 | 未進 TTA |
| `B1 drsn1d`（Welch 單幀 Source-Only） | 0.0793 | 0.2410 | 0.1793 | 0.2142 | 0.2678 | 35.56% | 103.41 | 未進 TTA |
| `B2 drsn_gru`（Source-Only） | **0.0240** | 0.2233 | **0.1548** | **0.1522** | 0.2945 | 46.76% | 259.57 | 基準 |
| `B2 drsn_gru + TA-SSA v2` | 0.0021 | 0.2452 | 0.1657 | **0.1463** | 0.3442 | 56.12% | 270.01 | **0/4** |
| `B2 drsn_gru + TA-SSA 3-Stage` | 0.0014 | 0.2489 | 0.1676 | 0.1484 | 0.3494 | 56.63% | 272.79 | **0/4** |
| `B3 drsn_mtcn`（Source-Only） | 0.1039 | 0.2447 | 0.1995 | 0.2107 | 0.2788 | 33.76% | 129.85 | 基準 |
| `B3 drsn_mtcn + TA-SSA v1` | 0.0510 | 0.2395 | 0.1711 | 0.1866 | 0.2923 | 40.04% | 154.68 | **2/4 (B, F)** |
| `B3 drsn_mtcn + TA-SSA v2` | 0.0546 | 0.2381 | 0.1717 | 0.1882 | 0.2880 | 40.35% | 146.77 | **2/4 (B, F)** |
| `B3 drsn_mtcn + TA-SSA 3-Stage` | 0.0536 | 0.2422 | 0.1736 | 0.1907 | 0.2938 | 39.47% | 162.69 | **2/4 (B, F)** |

### 1.2 四大根因（含覆核新抓出的隱藏 Bug）

1. **前處理端（Welch 過早過擬合＋缺乏軸承自身因果相對基準）**
   - 單檔 31 窗平均成 1 張零變異快照，使 `B0 resnet1d18` 有 **3/6 個 run 選在 Epoch 1**、`B2 drsn_gru` 有 **3/6 個 run 選在 Epoch 1–2**（見 [per_seed_bearing.csv](../outputs/results/dual_scale/backbone_comparison/per_seed_bearing.csv) 與 [manifest.csv](../outputs/results/dual_scale/backbone_comparison/manifest.csv)）。
   - 同時只用「來源工況全域均值/標準差」標準化目標工況，無法消除工況 2 → 工況 1 基準能量落差，導致 `Bearing1_4` 全程卡死於 `1.0`（單顆高估懲罰 `2,494`）。
2. **Backbone 端（容量與 BN-TTA 親和度錯配）**
   - `B2 drsn_gru`（847k 參數）有 **81.6%（691k）集中在無 BN 的 2 層 GRU**，TTA 僅能調 1,952 參數（0.23%），且 PCA 前 32 維累計解釋變異比達 `99.93%–99.98%`（表徵高度塌縮）。
   - `B3 drsn_mtcn`（371k 參數）全路徑帶 `BatchNorm1d`（TTA 可調 3,872 參數、1.04%）對 TTA 最友善，但多尺度分組＋GAU 自注意力在僅 4 顆訓練軸承下難訓（`c2→c1` 驗證 RMSE `0.18`），導致 Source-Only 起跑太弱（`0.1995`）。
3. **對齊與力度控制端（Adam 吃掉軟門控＋初期盲推 27 步＋Stage 2 非線性耦合）**
   - [`ta_ssa_dual.py`](../src/methods/ta_ssa_dual.py) 用固定 `Adam(lr=0.002)` 搭配純 Loss 乘 $\gamma_t$，被 Adam 分母抵銷，軟門控區間實質仍全速更新。
   - `init_files=10` 搭配未下修的 `steps_initial=3`，前 10 檔盲推 **27 步**（舊版僅 9 步），且無來源權重錨點正則。
   - `3-Stage` 的 `loss_perp` 混入 `d_std.square()` 與偏向 $w$ 的 $\alpha_d$、門檻 `stage2_c=5.5` 過寬，且沒有對非線性網路輸出 $\hat y$ 做防漂移保護。
4. **【新發現 Bug】左填充退出視窗造成的「`t ≈ seq_len` 假漂移懸崖」與單一距離門控盲區**
   - 在時序骨幹（`seq_len = 16`）中，`init_files = 10 < seq_len = 16`！整個校準期（`t = 1..10`）的輸入序列都塞滿 **6–16 份重複的 `snap[0]`**，導致校準期特徵人為聚集、估出的 $\sigma_{d,0}$ 嚴重偏小。
   - 一旦時間推進到 **`t ≈ 16`**、`snap[0]` 滑出視窗，就算軸承仍 100% 健康，監控距離也會瞬間跳升並觸發誤關門——這精準對應 [stage_gates.png](../outputs/results/dual_scale/tta_loco/stage_gates.png) 中 **`Bearing1_4`（`FPT=84`）竟然在第 14–22 檔就雙門齊關**的異常現象！

---

## 2. Wave 1（`arch-v2.1`）：地基修復修改規格

### 模組 1：資料前處理與來源訓練
**目標檔案**：`src/datasets/dual_scale_xjtu.py`、`configs/dual_scale_loco.yaml`、`scripts/90_benchmark_backbones_loco.py`

1. **Stochastic Welch（延遲動態抽樣，防記憶體暴漲）**
   - 新增子視窗頻譜快取 `data/processed/dual_scale/xjtu_welch_subwin_w2048_s1024_fp16.pt`，存每檔 31 個 Hann 窗子頻譜 `(N, 31, 2, 1024)`（`float16`，全來源 10 顆約 277 MB，嚴禁寫入正規化統計量與工況 3）。
   - **效能防坑**：**不可**在 epoch 前預先展開 `(N, 16, 31, 2, 1024)`（會佔 >4 GB 記憶體）；必須在 `_prepare_batch` 抽出目標時間索引後，才對該 batch 的快照即時隨機抽 **`k = 12`** 個子視窗（可消融測 8）取平均並標準化。
   - 搭配輕微**窄頻遮罩（SpecAugment）**：`p = 0.5` 隨機選 1 段寬度 `U[4, 24]` bins 填 `0.0`（正規化均值位置）；**嚴禁全域幅值縮放**。
   - 驗證與測試期一律固定使用**完整 31 窗平均**。
2. **升級為主流程：嚴格因果「相對自身健康基準」4 通道輸入 `(S_t, ΔS_t)`**
   - 借鑑 Zhan et al. (2026) 的軸承自身健康基準概念，但改為**嚴格因果版**（固定前 $M_0 = 10$ 檔，絕不偷看總壽命前 20%）：
     $$\bar S_{\text{init}}(t) = \frac{1}{\min(t, M_0)} \sum_{j=1}^{\min(t, M_0)} S_j^{\text{full31}}$$
     $$\tilde S_t = \frac{S_t - \mu_{\text{train}}}{\sigma_{\text{train}} + 10^{-6}}, \qquad \Delta \tilde S_t = \frac{S_t - \bar S_{\text{init}}(t)}{\sigma_{\text{train}} + 10^{-6}}$$
   - 串接為 **4 通道輸入 `(4, 1024)`**（訓練與測試採完全一致的因果定義；實作上保留 `use_relative_delta: true | false` 開關，與純 2 通道做乾淨配對消融）。
   - *為何除 $\sigma_{\text{train}}$ 而非單顆軸承初期 std*：避免初期 10 檔方差極小時除零爆炸，同時完整保留「相對於自己前 10 分鐘增加了多少能量」的跨工況不變量。
3. **訓練正則化與穩健選模**
   - `train.weight_decay`: `1e-4` → **`1e-3`**。
   - 選模從單一 epoch 改為 **`min_select_epoch = 5` ＋ 3-epoch 移動平均 `val_rmse`**（避免 52 檔的單一驗證軸承 `Bearing1_5` 單輪偶然波動誤選過擬合模型）。

---

### 模組 2：Backbone 精簡化與消融補全
**目標檔案**：`src/models/bearing_backbones.py`、`tests/test_dual_scale.py`

所有骨幹（含現有 B0–B3）支援可配置 `in_channels`（`2` 或 `4`），並新增以下 3 組精簡骨幹註冊至 `BACKBONES`：

1. **`drsn_tcn`（主力候選 B3-lite：DRSN + 精簡純因果 TCN）**
   - 前端：`DRSNSnapshotEncoder(in_channels=in_channels, out_dim=128)`。
   - 後端時序：移除 GAU 與多尺度分組分支，改為 **3 層標準因果殘差塊 `CausalTCNResBlock`**（`128→128→128→256`，`kernel_size=3`，`dilation=(1, 2, 4)`，`dropout=0.2`；有效感受野 $1 + 2(2)(1+2+4) = 29 \ge 16$）。
   - 每塊結構：`CausalConv1d → BatchNorm1d → ReLU → Dropout → CausalConv1d → BatchNorm1d + Shortcut → ReLU`，取最後時間步 `out[:, :, -1]` 接 `nn.Linear(256, 1)`。
   - TTA 可調層：全路徑 `BatchNorm1d`（排除 `shrinkage`）。
2. **`resnet_tcn`（前端消融 B3-lite-plain：標準 ResNet + 精簡純因果 TCN）**
   - 與 `drsn_tcn` 完全同構，僅將前端 `SoftThresholdBlock1D` 換成不含軟閾值的標準殘差塊 `BasicBlock`，用來檢驗 DRSN 軟閾值在 `c2→c1` 是加分還是誤殺早期微弱退化。
3. **`drsn_gru_lite`（輕量 GRU 對照 B2-lite）**
   - 前端同 `DRSNSnapshotEncoder`；後端縮為 **1 層** `GRU(128, 128)` + `Dropout(0.2)` + `Linear(128, 256, bias=False)` + **`BatchNorm1d(256)`**（約 26 萬參數，大幅降低 2 層 GRU 的 69 萬過擬合容量，並提供 BN 統計錨點）。

---

### 模組 3：對齊力度控制、`3-Stage` 淨化與左填充防誤關門
**目標檔案**：`src/methods/ta_ssa_dual.py`、`configs/dual_scale_loco.yaml`、`scripts/91_eval_dual_scale_tta_loco.py`、`tests/test_dual_scale.py`

1. **修正 Adam 吃掉軟門控 $\gamma$（方向與步長徹底解耦）**
   - 新增開關 `lr_gate: bool = True`、`anchor_reg: float = 0.01`、`stage2_lr_scale: float = 0.3`、`preserve_weight: float = 1.0`。
   - 初始化儲存初始來源仿射參數 `self.init_affine = [p.detach().clone() for p in self.affine]`。
   - 動態設定學習率：
     - `v1` / `v2` / `hard`：
       $$\text{lr}_t = \text{lr}_{\text{base}} \cdot \gamma_t$$
       對齊損失不再乘 $\gamma_t$。
     - `three_stage`（**修正 Stage 2 全速漂移漏洞**）：
       $$\text{lr}_t = \text{lr}_{\text{base}} \cdot \Big(\gamma_\parallel + \beta_\perp(\gamma_\perp - \gamma_\parallel)\Big), \qquad \beta_\perp = 0.3$$
       （Stage 1 滿速 `1.0`；進入 Stage 2 時明確降速至 `0.3` 並隨 $\gamma_\perp$ 平滑歸零）。
2. **淨化 `3-Stage` 正交損失＋加入顯式退化軸輸出保護項**
   - 定義歸一化方向權重 $w_{\text{dir}} = \frac{\gamma_\parallel}{\gamma_\perp + 10^{-8}} \in [0, 1]$。
   - 將 `d_std.square()` 從 `loss_perp` **移回 `loss_par`**；`loss_perp` 移除偏向 $w$ 的 $\alpha_d$ 加權改用均等權重 $\bar\alpha \sum_d d_{\mu,\perp,d}^2$。
   - **新增 Stage 2 顯式退化軸輸出保護項**：每步更新前以 `torch.no_grad()` 記錄當批更新前預測均值 $\bar{\hat y}_t^{\text{pre}}$，在損失中加入：
     $$\mathcal L_{\text{preserve}} = (1 - w_{\text{dir}}) \cdot \lambda_{\text{pres}} \cdot \big(\bar{\hat y}_t - \bar{\hat y}_t^{\text{pre}}\big)^2$$
     強制 BN 更新在 Stage 2 修正正交工況偏移時，**於非線性網路實際輸出層面上鎖住當批 RUL 不被向上推高**（100% 無標籤、無來源、可微分）。
   - 總損失加上**來源權重錨點正則（Trust Region）**：
     $$\mathcal L_{\text{total}} = \big(w_{\text{dir}}\mathcal L_\parallel + \mathcal L_\perp + \mathcal L_{\text{preserve}}\big) + \lambda_{\text{anc}} \sum_j \|\theta_j - \theta_{j,0}\|_2^2$$
3. **下修初期預算＋收緊 Stage 2 門檻＋修復左填充假漂移懸崖**
   - `tta.steps_initial`: `3` → **`1`**（前 10 檔實際更新由 27 步降回 9 步，對齊舊版合理預算）。
   - `tta.stage1_c: 3.0`、`tta.stage2_c`: `5.5` → **`4.5`**，並整合 `v2` 原始距離急煞（連續 3 檔 $r_t \ge \delta_1$ 先關 $\gamma_\parallel = 0$；單檔 $r_t \ge \delta_2$ 立刻關 $\gamma_\perp = 0$）。
   - **修復 `init_files=10 < seq_len=16` 左填充假漂移 Bug**：
     - 監控距離改從**單快照編碼器 `encoder_frozen.snapshot_encoder`**（零左填充偽影！）抽取特徵計算（在 `source_stats` 同步存單快照投影基，或直接使用未經左填充的快照特徵算歐氏漂移），或同步消融 `seq_len = 8` vs `16`，徹底消除 `t ≈ 16` 處左填充滑出造成的假觸發！
4. **新增單元測試斷言（`tests/test_dual_scale.py`）**
   - 驗證 `lr_gate=True` 下，$\gamma_t = 0.1$ 時的實測參數位移 `step_l2` 顯著小於 $\gamma_t = 1.0$（如 $< 0.25\times$）。
   - 驗證 `in_channels=4` 因果相對特徵對未來檔案的擾動為零洩漏，且新骨幹 `drsn_tcn` / `resnet_tcn` / `drsn_gru_lite` 全數通過因果與 norm 排除測試。

---

## 3. Wave 2（`arch-v2.2`）：融合 Zhan et al. (IEEE TII 2026) 的因果 `EnsER-EDL` 過渡區間監控器

> **參考論文**：Y. Zhan, Y. Wu, Z. Kong, X. Jin, and Z. Xu, *"Uncertainty-Aware Transition Interval Identification for Bearing Remaining Useful Life Prediction,"* **IEEE Transactions on Industrial Informatics (TII)**, 2026 (DOI: `10.1109/TII.2026.3719152`).

### 3.1 借鑑邊界（哪些要吸收、哪些**不可**照搬）

| 論文原設計 | 我們是否採用？ | 理由與跨工況調整方式 |
|---|---|---|
| **僅用明確健康/退化樣本訓 ER-EDL，不強標過渡期** | **採用** | 避免人為單點 FPT 誤標模糊過渡樣本，讓不確定性自然定位過渡區間 |
| **Evidence Regularization（ER）+ $M=5$ 集成總不確定性 $U_t$** | **採用** | 有效壓低模糊樣本過度自信，大幅降低單一模型/單一 seed 波動 |
| **乘積過渡分數 $q_t = U_t^n A_t^n$＋Algorithm 1 線上因果三狀態機（95% 分位數自動標定 $\eta_q, l_q, l_s$）** | **採用** | 同時要求高不確定性＋類別模糊＋連續持續性，徹底解決單點毛刺誤關門與手工調 $3\sigma/4.5\sigma$ 爭議 |
| **16 維物理統計特徵＋每顆軸承前 20% 做 z-score** | **改寫為因果版** | 保留 16 維跨工況不變物理特徵，但**嚴禁偷看前 20% 總壽命**；改用固定前 $M_0=10$ 檔做因果穩健標準化（加來源尺度下界保護）＋因果中值濾波 |
| **同工況直接輸入未校正特徵進 EDL** | **不可照搬** | 跨工況 OOD 本身會讓健康期 $U_t$ 飆高；必須改用「**軸承自身前 $M_0$ 檔相對標準化後的 16 維物理特徵**」作為 EDL 輸入，先消掉工況靜態尺標差 |
| **H / T / D 三套獨立 RUL 預測器＋融合網路** | **暫不採用** | 每 fold 僅 4 顆訓練軸承，獨立訓三套模型極易過擬合且偏離 TA-SSA 單骨幹研究主軸；改由 ER-EDL 狀態機直接驅動 **TA-SSA 3-Stage** |

### 3.2 因果 `EnsER-EDL` 監控器實作規格（新增 `src/methods/edl_monitor.py`）

1. **跨工況物理特徵與因果標準化**
   - 每支 CSV（雙通道各取或合併能量）提取論文同款 **16 維物理統計特徵**：
     - 11 個時域：均值、RMS、變異數、偏度、峭度、峰峰值、熵、波峰因數、波形因數、脈衝因數、裕度因數；
     - 5 個頻域：總頻譜能量＋4 個等寬子頻帶能量。
   - **嚴格因果軸承基準標準化**：對每顆軸承僅用前 $M_0 = 10$ 檔估計穩健中位數 $m_i$ 與尺度 $s_i = \max(\text{MAD}_i, \rho_{\text{floor}} \cdot s_{\text{train}})$（$t \le 10$ 用累計前 $t$ 檔），接**因果滑動中值濾波**（只看過去 5 檔，不可居中濾波！），再組長度 `seq_len = 16` 的滑動序列。
2. **來源端明確樣本篩選與 $M=5$ ER-EDL 訓練（嚴格僅用 4 顆來源訓練軸承）**
   - 明確健康 $\Omega_H$：訓練軸承離線 FPT 前段（如前 20% 且標準化 RMS $\le 3$）；
   - 明確退化 $\Omega_D$：訓練軸承末段（後 20% 且標準化 RMS $\ge d_{\text{RMS}}$，XJTU-SY 參考論文取 `8`，短退化軸承保底至少取最後 5 檔）；
   - 中間樣本完全不參與分類訓練。
   - 模型採論文 Table I 精簡架構：2 層因果 `LSTM(16→64→32)` + `Linear(32→64) + ReLU + Dropout` + `Linear(64→2) + Softplus` 輸出證據向量 $e = [e_H, e_D]$，以論文 Eq. (21) 訓練 $M = 5$ 個獨立初始化模型（$\tau_m=0.7, \gamma=7, \lambda_{\text{ER}}=0.8, \lambda_{\text{KL}}=1.0$）。
3. **線上因果三狀態機（Algorithm 1 Online Mode）與參數自動標定**
   - 僅在 4 顆來源訓練軸承上計算 $w=9$（因果移動平均）、Running Min-Max 正規化、$q_t = U_t^n A_t^n$，自動求得 95% 分位數門檻 $\eta_q$ 與持續長度 $l_q, l_s$，鎖定後套用於目標工況。
   - 目標串流嚴格逐檔回傳狀態 $s_t \in \{\text{H}, \text{T}, \text{D}\}$、退化機率 $\bar p_{t,D}$、總不確定性 $U_t$ 與過渡分數 $q_t$。
4. **與 `TA-SSA 3-Stage` 無縫對接**
   - 狀態 **`H`**（$t < \tau_L$）：$\gamma_\parallel = 1.0,\; \gamma_\perp = 1.0$ → 完整健康對齊（受 `steps_initial=1` 與 `anchor_reg` 保護）。
   - 狀態 **`T`**（$\tau_L \le t \le \tau_R$，過渡區間）：
     - $\gamma_\parallel = \min\big(\gamma_{\parallel,t-1},\; \text{clip}(1 - 2\bar p_{t,D},\, 0,\, 1)\big)$（隨退化機率升向 0.5 平滑歸零），
     - $\gamma_\perp = \min\big(\gamma_{\perp,t-1},\; \text{clip}(1 - \bar p_{t,D},\, 0.2,\, 1)\big)$，
     - 自動啟用低學習率（$\beta_\perp=0.3$）＋**輸出保護正交對齊 $\mathcal L_{\text{preserve}}$**。
   - 狀態 **`D`**（$t > \tau_R$，連續 $l_s$ 步退化主導確認）：$\gamma_\parallel = \gamma_\perp = 0.0$，永久鎖定參數！

---

## 4. 修改前後三代總對比表

| 面向 | 目前 `arch-v2` | Wave 1（`arch-v2.1`） | Wave 2（`arch-v2.2`） |
|---|---|---|---|
| **檔內頻譜與訓練增強** | 固定 31 窗平均（零變異，Epoch 1 過擬合） | 訓練延遲動態抽 12 子窗 Stochastic Welch + 窄頻遮罩；驗證/測試 31 窗全平均 | 同 `v2.1` |
| **跨工況輸入基準** | 僅用來源全域 `(mean, std)` 2 通道 | 升級為 **4 通道 `(S_t, ΔS_t)`**（嚴格因果前 10 檔相對變化量，保留 2 通道消融） | 同 `v2.1`（另附因果標準化 16 維物理特徵給監控器） |
| **驗證選模** | 單一 epoch 最低 `val_rmse` | `min_select_epoch=5` + **3-epoch 移動平均** + `weight_decay=1e-3` | 同 `v2.1` |
| **主力時序骨幹** | `drsn_gru`（無 BN GRU 飽和）或 `drsn_mtcn`（GAU 難訓） | 精簡全 BN **`drsn_tcn` / `resnet_tcn`**（去 GAU）+ `drsn_gru_lite` + `B0` 對照 | 沿用 Wave 1 勝出骨幹 |
| **對齊力度控制** | 固定 `Adam(lr=0.002)` + Loss 乘 $\gamma$；初期盲推 27 步 | **`lr_gate` 解耦**（Stage 2 衰減 `0.3`）+ **`steps_initial=1`（9 步）** + 錨點正則 $\lambda_{\text{anc}}$ | 同 `v2.1` |
| **Stage 2 正交保護** | `d_std` 與 $\alpha_d$ 混在 `loss_perp`，無輸出保護 | `d_std` 歸 `loss_par`、`loss_perp` 均等加權＋**顯式輸出保護項 $\mathcal L_{\text{preserve}}$** | 同 `v2.1` |
| **過渡區間偵測（H/T/D）** | 單一凍結距離＋手工 $3\sigma/5.5\sigma$（有 `t≈16` 左填充懸崖 Bug） | 先修左填充懸崖（監控改用無填充 `snapshot_encoder` 或測 `seq_len=8`）＋收緊 `4.5σ` 急煞 | **因果 `EnsER-EDL` 集成不確定性＋Algorithm 1 自動標定三狀態機**（與距離門控配對消融） |

---

## 5. 本機分階段驗證清單（控制變數 Checkbox）

### Wave 1 — Step 1：驗證前處理、因果相對 4 通道與訓練修正
- [ ] 完成模組 1（`Stochastic Welch` 延遲抽樣、`use_relative_delta` 2 通道 vs 4 通道、`weight_decay=1e-3`、3-epoch 移動平均選模）並跑 `pytest -q`
- [ ] 先在 `resnet1d18` 與 `drsn_mtcn` 比較 2 通道 vs 4 通道：
  ```bash
  python scripts/90_benchmark_backbones_loco.py --backbones resnet1d18 drsn_mtcn
  ```
- [ ] **驗收檢查**：
  1. 最佳 `epoch` 全部 $\ge 5$，不再集中於 Epoch 1–2；
  2. `B0 resnet1d18` 雙向全期 RMSE 顯著低於原 `0.1791`，目標追平或優於舊版無重疊 `0.1559`；
  3. 確認 4 通道 `(S_t, ΔS_t)` 是否明顯緩解 `Bearing1_4`（`c2→c1`）的 `1.0` 水平飽和。

### Wave 1 — Step 2：驗證新精簡 Backbone（Milestone 2 Source-Only）
- [ ] 完成模組 2（`drsn_tcn`、`resnet_tcn`、`drsn_gru_lite`）並跑 `pytest -q`
- [ ] 在 Step 1 勝出的輸入設定下比較 4 組骨幹：
  ```bash
  python scripts/90_benchmark_backbones_loco.py --backbones resnet1d18 drsn_gru_lite drsn_tcn resnet_tcn
  ```
- [ ] **驗收檢查**：
  1. 對照 `drsn_tcn` vs `resnet_tcn`，判斷 DRSN 軟閾值在 `c2→c1` 是否有正面效益；
  2. 挑選雙向全期 RMSE 最低、高估率最低且全路徑帶 BN 的主力骨幹（預期為 `drsn_tcn` 或 `resnet_tcn`），並保留 `resnet1d18` 作標準基線。

### Wave 1 — Step 3：驗證力度控制、左填充修復與淨化版 `3-Stage`（Milestone 3 八法 TTA）
- [ ] 完成模組 3（`lr_gate`、`stage2_lr_scale=0.3`、`steps_initial=1`、`anchor_reg`、輸出保護項 $\mathcal L_{\text{preserve}}$、無左填充距離監控）並跑 `pytest -q`
- [ ] 執行八法評測：
  ```bash
  python scripts/91_eval_dual_scale_tta_loco.py --backbones drsn_tcn resnet_tcn resnet1d18
  ```
- [ ] **驗收檢查**：
  1. 確認 `traces` 內 `step_l2` 隨 $\gamma$ 下降而等比例縮小（不再全速推進）；
  2. 確認 `stage_gates.png` 中 `Bearing1_4` 不再於 `t ≈ 16` 處因左填充退出而誤關門；
  3. 確認淨化版 `TA-SSA 3-Stage` 追平或超越 `TA-SSA v2`，檢核 [criteria_check.md](../outputs/results/dual_scale/tta_loco/criteria_check.md) 通過數。

### Wave 2 — Step 4：驗證因果 `EnsER-EDL` 過渡區間監控器（`arch-v2.2`）
- [ ] 實作 `src/methods/edl_monitor.py`（因果 16 維物理特徵＋$M=5$ ER-EDL＋Algorithm 1 線上三狀態機）與因果/無洩漏測試
- [ ] 在來源端 LOCO `c1↔c2` 上先單獨稽核監控器品質：檢查目標工況健康期 $U_t$ 是否維持低值（無跨工況 OOD 誤報）、抓出的 $[\tau_L, \tau_R]$ 是否包覆離線 FPT 且跨 seed 穩定（$\sigma_c, \sigma_w$、IoU）
- [ ] 接入 Wave 1 勝出骨幹與淨化版 `TA-SSA 3-Stage`，與距離版門控（`v1` / `v2` / `3-Stage-dist`）做嚴格配對比較，檢查 B / C / D / F 是否達成 **4/4 全過**。

---

## 6. 預期成果量化目標（LOCO `c1↔c2` 雙向等權，3 seeds）

| 評估層面 | `arch-v2` 現況 | Wave 1 (`v2.1`) 預期目標 | Wave 2 (`v2.2` + ER-EDL) 預期目標 |
|---|---|---|---|
| **Source-Only 主力骨幹** | `drsn_mtcn` 全期 `0.1995` / 退化 `0.2447`；`Bearing1_4` 飽和 `1.0` | 全期 **`0.145 – 0.160`**；退化 **`0.195 – 0.215`**；`Bearing1_4` 解除全程貼死 `1.0` | 同 Wave 1（共用同顆預訓練骨幹，確保 TTA 公平對照） |
| **乾淨版 TA-SSA 絕對成績（零補丁）** | `drsn_mtcn + v1` 全期 `0.1711` / 退化 `0.2395`（輸舊 `v6` `0.1465`） | 全期 **`0.132 – 0.146`**（零補丁追平或勝過舊 `v6`）；健康 MAE 降 **40%–50%** | 進一步壓低退化誤停與過渡誤差，全期挑戰 **`< 0.135`** |
| **力度控制與過渡區間品質** | `step_l2` 不隨 $\gamma$ 降；`Bearing1_4` 於 `t≈16` 誤關門；`3-Stage` 輸 `v2` | `step_l2` 隨 $\gamma$ 線性衰減；消除 `t≈16` 假觸發；`3-Stage` 優於或追平 `v2` | 無手工 $\sigma$ 門檻；過渡區間 $[\tau_L, \tau_R]$ 穩定對齊實際退化起始、顯著降低單點毛刺誤判 |
| **鎖定準則（B / C / D / F）** | `drsn_gru` **0/4**；`drsn_mtcn` **2/4 (B, F)** | 推進至 **3/4（B, C, F）**，有機會觸及 **4/4** | 目標穩定達成 **4/4 全數通過**，進入鎖定與解封工況 3 審查 |

---

## 7. 等 Wave 1＋Wave 2 跑完再評估的項目（現階段先不動）

為避免一次改動過多變因造成歸因混淆，以下項目**明確延後至上述實驗完成後再視結果決定**：

1. **解封工況 3（Task A 正式測試）與擴充 Task B / Task C（PRONOSTIA）**：必須等 LOCO `c1↔c2` 準則達標並寫入新版鎖定檔後，才進行單次正式測試。
2. **訓練端非對稱損失（Asymmetric Training Loss）或 Huber Loss**：目前維持標準 `MSELoss` 與舊版公平比較；若 Wave 1＋Wave 2 跑完後 C 已通過而唯獨 D（指數高估懲罰）差臨門一腳，再評估是否在來源訓練加入輕微非對稱懲罰。
3. **退化期單調遞減自監督約束（Monotonicity Loss）**：先觀察解除飽和＋精準 `[\tau_L, \tau_R]` 後的退化曲線品質，若退化段仍有震盪才當作額外正則選項。
4. **分階段多預測頭（如 Zhan et al. 2026 的獨立 H/T/D 預測分支）**：每 fold 僅 4 顆訓練軸承，獨立訓三分支過擬合風險高，且偏離單一純線性頭子空間對齊主軸；僅當單一線性頭在 Wave 2 後仍明顯受限於非線性分段映射時再考慮。


---

## 8. 審查修訂補充（2026-12-30）

以下 5 項為啟動 Wave 1（`arch-v2.1`）實作前確認並落實的技術修訂，與前文規格併行生效：

1. **無左填充監控器統計（128 維 `snapshot_encoder` PCA）**
   - 時序骨幹（`is_temporal = True`）之 `source_stats` 同步保存 `snapshot_encoder`（128 維）的等軸承未加權 PCA 投影基：`snap_mu_S`、`snap_V_s`、`snap_k = 16`、`snap_explained_var_ratio`。
   - 監控距離採**未加權**均方距離（各維權重均為 `1 / snap_k`），徹底排除左填充退出懸崖與回歸權重 `alpha` 偏差；非時序骨幹維持原有 256 維 PCA 監控。
2. **`Adam` 動量重置與損失分項紀錄（含 `loss_preserve` 非零梯度修正）**
   - `DualScaleTASSA` 採用 `adam_betas = [0.5, 0.99]`，並於 `three_stage` 由 Stage 1 切換至 Stage 2（`gamma_par < 0.5`）時單次執行 `optimizer.state.clear()`，避免殘留動量跨階段推進。
   - **梯度有效性修正**：若在 `steps_later = 1` 下將 `loss_preserve` 錨定至「當步更新前」自身參數，則於 `theta = theta_pre` 處恆有 `pred_mean - pred_pre_mean = 0`，導致梯度恆為零。因此於 Stage 1 → 2 切換瞬間單次凍結快照 `self._stage2_ref_encoder`（不含任何標籤或未來資訊），在 Stage 2 以當批 `pred_ref_mean` 作為無標籤參考基準，使 `loss_preserve` 在單步更新下亦具備真實可微保護梯度，同時不會將已適應特徵拉回未適應的 Source-Only。
   - `last_steps` 拆分記錄 `loss_align`、`loss_preserve`、`loss_anchor`、`lr`、`step_l2`。
3. **輸入模式權重隔離與 3-Epoch 移動平均選模**
   - 2 通道（`welch2`）與 4 通道（`delta4`）之權重與統計量嚴格隔離於 `outputs/checkpoints/dual_scale_v21/{input_mode}/{backbone}/`。
   - 3-epoch 移動平均選模於 `epoch >= 5`（`min_select_epoch = 5`）時，只要 `mean(val_rmse[e-2:e+1])` 創歷史新低，即保存第 `e` 個 epoch 權重。
4. **因果相對特徵線上/離線一致性驗證**
   - 實作有狀態 `CausalSnapshotPreprocessor`，並透過單元測試驗證 `t = 1..10` 與 `t > 10` 的逐檔線上處理輸出與離線 `compute_causal_features` 完全一致，且擾動未來檔案對過去特徵為零影響。
5. **Wave 2（`EnsER-EDL`）啟動前必修正項預告（本波暫不實作）**
   - 取消線上 per-bearing Running Min-Max（改用來源鎖定分位數/邊界）；
   - 將 EDL 序列分類器精簡至 `< 2k` 參數並改採留一軸承 OOF 門檻校準，待 Wave 1 驗證完成並由使用者審核後再啟動 Wave 2。
