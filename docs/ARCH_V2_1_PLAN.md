# Architecture 2.1 修改與驗證計畫（基於 `arch-v2-dual-scale` 診斷）

> 整理日期：2026-12-29｜適用分支：`arch-v2-dual-scale`  
> 定位：本文件記錄 `arch-v2` 首輪實驗後的深度診斷、三大模組修改規格（前處理／Backbone／對齊力度控制）、修改前後對比、分階段驗證清單與預期成果，供本機環境更新與實測對照使用。

---

## 0. 硬性紅線（實作與驗證不可違反）

1. **嚴格封鎖工況 3（`Bearing3_*`）**：在四項鎖定準則（[CRITERIA.md](../outputs/results/task_a/source_loco/robustness/CRITERIA.md) 的 B / C / D / F）於來源端 LOCO（工況 1 ↔ 2）達標並鎖定版本前，嚴禁讀取或評估工況 3。
2. **禁止修改 `v1` 鎖定檔案**：[task_a_v1_lock.json](../configs/task_a_v1_lock.json) 內列管的 6 支核心檔案不可變動（`src/methods/ta_ssa.py`、`online_rul.py`、`source_stats.py`、`src/models/backbone_1d.py`、`src/datasets/xjtu_sy.py`、`src/utils/metrics.py`）。
3. **保留統一骨幹介面與純線性頭**：末端一律為 `nn.Linear(256, 1)`（訓練與推論不接 Sigmoid/ReLU，僅計分時裁切至 `[0, 1]`）。
4. **嚴格因果與零目標標籤洩漏**：跨檔序列僅能左填充；TTA 介面 `adapt_and_predict(x_snap)` 僅接收當前單張正規化頻譜；每顆測試軸承獨立重置；TA-SSA 全程維持所有正規化層 `eval()`（凍結來源 `running_mean/var`），並遵守 Update-then-Predict。
5. **禁止移植 `v3`–`v6.5` 輸出後處理補丁**：維持乾淨特徵層對齊。
6. **禁止全域幅值隨機縮放增強**：振動總能量直接反映軸承退化程度，訓練資料增強不得任意乘以隨機全域倍率。
7. **自動化測試通過**：修改完成後，既有 98 項測試與新增測試（`pytest -q`）必須全數通過。

---

## 1. 現況數據與三大根因診斷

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

### 1.2 三大根因

1. **前處理端（Welch 單快照導致極早過擬合）**
   - 舊版每支 CSV 切 16 個無重疊子視窗，天然帶檔內微小擾動；新版取 31 窗平均成 1 張零變異固定快照，使短退化軸承（如 `Bearing2_4` 僅 11 退化檔）每 epoch 被重複抽樣十餘次。
   - 實測 [per_seed_bearing.csv](../outputs/results/dual_scale/backbone_comparison/per_seed_bearing.csv) 與 [manifest.csv](../outputs/results/dual_scale/backbone_comparison/manifest.csv) 顯示：`B0 resnet1d18` 有 **3/6 個 run 選在 Epoch 1**，`B2 drsn_gru` 有 **3/6 個 run 選在 Epoch 1–2**（全部在 Epoch 1–10），導致完全同一顆 `ResNet1D18` 換成 Welch 後反輸舊版（`0.1791` vs `0.1559`）。
2. **Backbone 端（容量與 BN-TTA 親和度錯配）**
   - `B2 drsn_gru`（847,169 參數）有 **81.6%（691,200）參數集中在無 BN 的 2 層 GRU**，TTA 僅能調 1,952 個參數（0.23%）；PCA 前 32 維累計解釋變異比高達 `99.93%–99.98%`（表徵高度塌縮），且在 `c2→c1` 的 `Bearing1_4` 上全程輸出飽和卡死於 `1.0`（單顆高估懲罰 `2,494`）。
   - `B3 drsn_mtcn`（370,945 參數）全路徑皆有 `BatchNorm1d`（TTA 可調 3,872 參數、1.04%），對 TTA 極度友善（全期降 13%–14% 且過 B、F），但多尺度分組卷積＋GAU 自注意力在僅 4 顆訓練軸承下太難收斂（`c2→c1` 驗證 RMSE 高達 `0.18`），導致 Source-Only 起跑點太差（`0.1995`）。
3. **對齊與力度控制端（Adam 吃掉軟門控＋初期盲推過猛＋Stage 2 耦合）**
   - [`ta_ssa_dual.py`](../src/methods/ta_ssa_dual.py) 仍採固定 `Adam(lr=0.002)` 搭配純 Loss 乘 $\gamma_t$；因 Adam 的 $m_t / (\sqrt{v_t} + \epsilon)$ 對標量梯度縮放不敏感，軟門控區間實質仍幾乎全速更新，直到低於 `1e-3` 才斷崖停更。
   - `init_files` 由 3 檔拉長為 10 檔，但 `steps_initial=3` 未下調，造成校準期盲推 **`9 × 3 = 27` 步**（舊版僅 9 步），且無來源權重錨點正則。
   - `TA-SSA 3-Stage` 的 `loss_perp` 仍包含 `d_std.square()` 與偏向 $w$ 的 $\alpha_d$ 加權，且 `stage2_c = 5.5` 比 `v2` 拖更晚才鎖定，反而多累積了 `c2→c1` 高估（懲罰 `+64.8` vs `v2` 的 `+33.0`）。

---

## 2. 三大模組修改規格

### 模組 1：資料前處理與來源訓練
**目標檔案**：`src/datasets/dual_scale_xjtu.py`、`configs/dual_scale_loco.yaml`、`scripts/90_benchmark_backbones_loco.py`

1. **實作 Stochastic Welch（訓練隨機子集平均＋驗證／測試完整平均）**
   - 在 `src/datasets/dual_scale_xjtu.py` 新增子視窗頻譜提取與快取函式（例如 `welch_subwindows(signal, window_size=2048, stride=1024) -> (31, 2, 1024)`，以 `float16` 儲存於 `data/processed/dual_scale/xjtu_welch_subwin_w2048_s1024_fp16.pt`，全來源 10 顆約 277 MB，嚴禁寫入正規化統計量與工況 3）。
   - `norm_mean`、`norm_std` 仍僅由當前 fold 的 4 顆訓練軸承完整 31 窗平均頻譜計算（維持與現有正規化尺度一致）。
   - **訓練抽樣階段**（`scripts/90_benchmark_backbones_loco.py`）：
     - 對抽出的每個快照（含時序序列內的每個時間步），從 31 個子視窗中**隨機抽 `k = 8` 或 `12` 個**（無放回）取平均，再做 `(x - norm_mean) / (norm_std + 1e-6)`。
     - 可選配輕微**窄頻遮罩（SpecAugment）**：以 `p = 0.5` 隨機選 1 段頻率區間（寬度 `U[4, 24]` bins，約佔 1,024 bins 的 0.4%–2.3%）填為 `0.0`（正規化後均值位置）。
     - **嚴禁**對整張頻譜乘隨機倍率（保護整體能量與 RUL 的對應關係）。
   - **驗證與測試階段**：固定取全部 31 個子視窗平均（零隨機性、低雜訊）。
2. **訓練正則化與選模暖身**
   - `configs/dual_scale_loco.yaml` 調整：
     - `train.weight_decay`: `0.0001` → `0.001`
     - 新增 `train.min_select_epoch: 5`（前 4 個 epoch 不覆寫 `best_state`，避免 Epoch 1 隨機波動選模）
     - 新增 `data.train_welch_subwindows: 12`（預設 12，可消融測 8）與 `data.train_freq_mask_max_width: 24`

---

### 模組 2：Backbone 精簡化與消融補全
**目標檔案**：`src/models/bearing_backbones.py`、`tests/test_dual_scale.py`

保留既有 B0–B3 不刪（維持向後相容），新增以下 3 組精簡骨幹並註冊於 `BACKBONES`：

1. **`drsn_tcn`（主力候選 B3-lite：DRSN + 精簡純因果 TCN）**
   - 前端：沿用 `DRSNSnapshotEncoder(in_channels=2, out_dim=128)`。
   - 後端時序：移除 `CausalGatedAttentionUnit`（GAU）與多尺度分組分支，改為 **3 層標準因果殘差塊 `CausalTCNResBlock`**：
     - Block 1：`128 → 128`，`kernel_size=3`，`dilation=1`，`dropout=0.2`
     - Block 2：`128 → 128`，`kernel_size=3`，`dilation=2`，`dropout=0.2`
     - Block 3：`128 → 256`，`kernel_size=3`，`dilation=4`，`dropout=0.2`（shortcut 用 `1×1 Conv + BN` 對齊通道）
     - 每塊結構：`CausalConv1d → BatchNorm1d → ReLU → Dropout → CausalConv1d → BatchNorm1d + Shortcut → ReLU`
     - 總有效感受野為 $1 + 2(3-1)(1+2+4) = 29 \ge 16$，完整涵蓋 `seq_len=16`。
   - 末端：取最後時間步 `out[:, :, -1]`（256 維）接純線性頭 `nn.Linear(256, 1)`。
   - TTA 可調層：`_collect_main_path_norms(self.encoder, include_layernorm=False)`（全路徑 `BatchNorm1d`，排除 `shrinkage`）。
2. **`resnet_tcn`（前端消融 B3-lite-plain：輕量 ResNet + 精簡純因果 TCN）**
   - 與 `drsn_tcn` 結構、通道數完全相同，僅將前端 `DRSNSnapshotEncoder` 的 `SoftThresholdBlock1D` 換成不含軟閾值的標準殘差塊 `BasicBlock`（16→32→64→128）。
   - 用途：直接驗證 DRSN 軟閾值是否會在 `c2→c1` 誤把早期微弱退化歸零。
3. **`drsn_gru_lite`（輕量 GRU 對照 B2-lite）**
   - 前端：沿用 `DRSNSnapshotEncoder(in_channels=2, out_dim=128)`。
   - 後端：**1 層**單向因果 `nn.GRU(128, 128, num_layers=1, batch_first=True)` + `Dropout(0.2)` + `Linear(128, 256, bias=False)` + **`BatchNorm1d(256)`**（取代原本 `LayerNorm(256)`，提供來源統計錨點）。
   - 總參數量降至約 26 萬（大幅減少 2 層 GRU 的 69 萬過擬合參數）。

---

### 模組 3：對齊力度控制與 `3-Stage` 正交淨化
**目標檔案**：`src/methods/ta_ssa_dual.py`、`configs/dual_scale_loco.yaml`、`scripts/91_eval_dual_scale_tta_loco.py`、`tests/test_dual_scale.py`

1. **方向與步長解耦（修正 Adam 吃掉軟門控 $\gamma$）**
   - 新增建構參數 `lr_gate: bool = True`、`anchor_reg: float = 0.01`（保留 `lr_gate=False, anchor_reg=0.0` 供配對消融）。
   - 初始化時記錄初始來源仿射參數快照：`self.init_affine = [p.detach().clone() for p in self.affine]`。
   - 每次更新前動態設定優化器學習率：
     - `v1` / `v2` / `hard`：
       $$\text{lr}_t = \text{lr}_{\text{base}} \cdot \gamma_t$$
       而對齊損失不再乘 $\gamma_t$：$\mathcal L_{\text{align}} = \sum_{d=1}^K \alpha_d (d_{\mu,d}^2 + d_{\sigma,d}^2)$。
     - `three_stage`：
       $$\text{lr}_t = \text{lr}_{\text{base}} \cdot \gamma_\perp$$
       而對齊損失內僅放歸一化方向權重：
       $$w_{\text{dir}} = \frac{\gamma_\parallel}{\gamma_\perp + 10^{-8}} \in [0, 1]$$
2. **淨化 `3-Stage` 正交損失與門檻**
   - 將 `d_std.square()` 從 `loss_perp` **移回 `loss_par`**（進入過渡期後不再強壓特徵變異數回健康區）。
   - `loss_perp` 移除偏重 $w$ 的 $\alpha_d$ 加權，改為**均等權重**（並乘以 `self.alpha.mean()` 保持與 `loss_par` 相同數值量級）：
     $$\mathcal L_\parallel = \sum_{d=1}^K \alpha_d \big(d_{\mu,\parallel,d}^2 + d_{\sigma,d}^2\big), \qquad \mathcal L_\perp = \bar\alpha \sum_{d=1}^K d_{\mu,\perp,d}^2$$
     $$\mathcal L_{\text{3-stage}} = w_{\text{dir}} \cdot \mathcal L_\parallel + \mathcal L_\perp$$
   - 門檻收緊並整合 `v2` 原始距離急煞：
     - `stage1_c: 3.0`、`stage2_c: 4.5`（由 `5.5` 收緊至 `4.5`）。
     - 若未平滑 `raw_distance >= delta1` 連續 3 檔，立刻令 $\gamma_\parallel = 0.0$；若 `raw_distance >= delta2`（或連續 3 檔超過 `delta2 - 0.5 * scale`），立刻令 $\gamma_\perp = 0.0$ 鎖定參數。
3. **下修初期盲推預算＋來源錨點正則（Trust Region）**
   - `configs/dual_scale_loco.yaml`：
     - `tta.init_files: 10`（維持）
     - `tta.steps_initial`: `3` → **`1`**（前 10 檔實際更新由 27 步降回 9 步）
     - `tta.steps_later: 1`（維持）
     - `tta.anchor_reg: 0.01`（於 `_compute_loss` 加上 $\lambda_{\text{anc}} \sum_j \|\theta_j - \theta_{j,0}\|_2^2$，另可消融測 `0.0` 與 `0.05`）
     - `tta.lr`: 優先對照 `0.002` 與 `0.001`
4. **新增力度控制單元測試（`tests/test_dual_scale.py`）**
   - 驗證開啟 `lr_gate=True` 後，當 $\gamma_t$ 降為 `0.1` 時，實際參數位移 `step_l2` 顯著小於 $\gamma_t = 1.0$（例如小於其 `0.25` 倍），且 `anchor_reg > 0` 下所有凍結參數與 buffers 仍 bit-identical。
   - 驗證 `drsn_tcn`、`resnet_tcn`、`drsn_gru_lite` 均通過因果無洩漏、快速軌跡對等與 `shrinkage` 排除測試。

---

## 3. 修改前後總對比表

| 面向 | 修改前（`arch-v2`） | 修改後（`arch-v2.1`） | 解決的具體問題 |
|---|---|---|---|
| **訓練期 Welch 輸入** | 每檔 1 張固定 31 窗平均快照（零變異） | 訓練隨機抽 12 子窗平均（Stochastic Welch）+ 窄頻遮罩；驗證/測試 31 窗全平均 | 消除短退化軸承 1 epoch 背死、`B0` 反輸舊版 |
| **訓練正則與選模** | `weight_decay=1e-4`、無最小 epoch 限制 | `weight_decay=1e-3` + `min_select_epoch=5` | 防止 Epoch 1–2 早熟過擬合選模 |
| **主力時序骨幹** | `drsn_gru`（85 萬參數、82% 在無 BN GRU）或 `drsn_mtcn`（含 GAU、Source-Only 弱） | **`drsn_tcn` / `resnet_tcn`**（全路徑 BN、無 GAU）+ 輕量 `drsn_gru_lite` | 同時取得強 Source-Only 起跑點與全 BN 高 TTA 親和度 |
| **軟門控力度控制** | 固定 `Adam(lr=0.002)` + Loss 乘 $\gamma_t$（被 Adam 抵銷） | **`lr_t = base_lr * gamma_t`**（`3-Stage` 用 `gamma_perp` 控 LR、比值控方向） | 讓實際參數位移 `step_l2` 真隨門控平滑遞減 |
| **初期校準更新預算** | 前 10 檔 × 3 步 = **27 步**、無權重錨點 | 前 10 檔 × 1 步 = **9 步** + 來源錨點正則 $\lambda_{\text{anc}}\|\theta - \theta_0\|_2^2$ | 避免健康期推過頭造成退化期高估偏置 |
| **`3-Stage` 正交實作** | `d_std` 與 $\alpha_d$ 留在 `loss_perp`、`stage2_c=5.5` | `d_std` 移回 `loss_par`、`loss_perp` 均等加權、`stage2_c=4.5` + 急煞 | 消除 Stage 2 耦合與比 `v2` 晚停的高估 |

---

## 4. 本機分階段驗證清單（嚴格控制變數）

建議按以下 3 步驟依序執行，每步先確認過關再進下一步：

### Step 1：驗證前處理與訓練修正（先不動 TTA）
- [ ] 完成模組 1（Stochastic Welch + `weight_decay=1e-3` + `min_select_epoch=5`）與單元測試：`pytest -q`
- [ ] 先只跑兩組舊骨幹對照：
  ```bash
  python scripts/90_benchmark_backbones_loco.py --backbones resnet1d18 drsn_mtcn
  ```
- [ ] **驗收檢查**：
  1. `manifest.csv` / `per_seed_bearing.csv` 中最佳 `epoch` 均 $\ge 5$，不再集中於 Epoch 1–2；
  2. `B0 resnet1d18` 雙向全期 RMSE 應明顯低於原 `0.1791`，目標追平或優於舊版無重疊 `0.1559`；
  3. `drsn_mtcn` 雙向全期 RMSE 應明顯優於原 `0.1995`。

### Step 2：驗證新精簡 Backbone（Milestone 2 Source-Only）
- [ ] 完成模組 2（`drsn_tcn`、`resnet_tcn`、`drsn_gru_lite`）並確認 `pytest -q` 通過
- [ ] 跑完整 4 組新舊基準 Source-Only 比較：
  ```bash
  python scripts/90_benchmark_backbones_loco.py --backbones resnet1d18 drsn_gru_lite drsn_tcn resnet_tcn
  ```
- [ ] **驗收檢查**：
  1. 比較 `drsn_tcn` vs `resnet_tcn`，確認 DRSN 軟閾值在 `c2→c1` 是加分還是誤殺微弱退化；
  2. 觀察 `comparison.png` 右下角 `Bearing1_4`（`c2→c1`）是否解除「全程貼死 `1.0`」現象；
  3. 選出雙向全期 RMSE 最佳、高估率最低且全路徑含 BN 的主力骨幹（預期為 `drsn_tcn` 或 `resnet_tcn`），並保留 `resnet1d18` 當標準單幀基線。

### Step 3：驗證力度控制與淨化版 `3-Stage`（Milestone 3 八法 TTA）
- [ ] 完成模組 3（`lr_gate`、`steps_initial=1`、`anchor_reg`、淨化 `3-Stage`）並確認 `pytest -q` 通過
- [ ] 在 Step 2 選出的主力骨幹＋標準基線 `resnet1d18` 上執行八法評測：
  ```bash
  python scripts/91_eval_dual_scale_tta_loco.py --backbones drsn_tcn resnet_tcn resnet1d18
  ```
- [ ] **驗收檢查**：
  1. 檢查 replay `traces` 的 `step_l2` 欄位，確認過渡期 $\gamma$ 下降時實際 BN 位移同步縮小；
  2. 確認 `TA-SSA 3-Stage` 的退化 RMSE 與 `c2→c1` 高估懲罰不再輸給 `TA-SSA v2`；
  3. 檢視 [criteria_check.md](../outputs/results/dual_scale/tta_loco/criteria_check.md) 的 **B / C / D / F** 通過數（若通過數仍受 `anchor_reg` 或 `lr` 影響，僅在 LOCO `c1↔c2` 內做小範圍配對消融：`anchor_reg ∈ {0.0, 0.01, 0.05}`、`lr ∈ {0.001, 0.002}`）。

---

## 5. 預期成果與風險預案

### 5.1 預期量化目標（LOCO `c1↔c2` 雙向等權，3 seeds）

| 指標類別 | `arch-v2` 現況 | `arch-v2.1` 預期區間 | 說明 |
|---|---|---|---|
| **Source-Only（主力 TCN 骨幹）** | `drsn_mtcn` 全期 `0.1995` / 退化 `0.2447`；`B0` 全期 `0.1791` | 全期 RMSE **`0.150 – 0.165`**；退化 RMSE **`0.205 – 0.220`**；高估率 **`≤ 33%`** | 移除 GAU 難訓瓶頸＋Stochastic Welch 補回樣本多樣性，預期回到並超越舊版無重疊基準（`0.1559` / `0.2136`） |
| **乾淨版 TA-SSA 絕對成績（零補丁）** | `drsn_mtcn + v1` 全期 `0.1711` / 退化 `0.2395`（落後舊 `v6` 的 `0.1465`） | 全期 RMSE **`0.135 – 0.148`**；健康 MAE 降幅 **40%–50%** | 全 BN 因果 TCN 結合乾淨版 TA-SSA，有望零補丁追平甚至勝過 `main` 舊版 `v6` |
| **`c2→c1` 退化誤差與力度控制** | `drsn_mtcn` 上 `c2→c1` 退化差 `+0.009 ~ +0.015`，高估懲罰 `+33 ~ +65` | `c2→c1` 退化 RMSE 差縮至 **`≤ +0.002` 或轉負**；`3-Stage` 優於或追平 `v2` | LR 門控＋初期 9 步＋錨點正則＋淨化 Stage 2 直接止血過渡期高估 |
| **鎖定準則通過數（B / C / D / F）** | `drsn_gru` **0/4**；`drsn_mtcn` **2/4 (B, F)** | 目標 **3/4（B, C, F）**，挑戰 **4/4 全過** | 全部達標後才檢視是否鎖定版本並解封工況 3 |

### 5.2 風險預案（若 Step 2 後 `Bearing1_4` 仍嚴重飽和）
- 若跑完 **Step 1 + Step 2** 後，所有新骨幹在 `c2→c1` 的 `Bearing1_4` 上 Source-Only 退化 RMSE 仍 $> 0.45$（曲線幾乎貼在 `0.9–1.0`），代表單純「絕對頻譜幅值」在工況 2 → 工況 1 存在結構性尺標落差，繼續調 TTA 收益有限。
- **備案診斷方向**：改在特徵層驗證「**相對軸承自身初期健康期（前 $M_0$ 檔）的頻譜變化量 $\Delta S_t = S_t - \bar S_{\text{init}}$**」作為額外輸入通道（維持嚴格因果、無標籤），讓模型不只看絕對振動強度，也看相對於該軸承健康基準的頻譜演變。
