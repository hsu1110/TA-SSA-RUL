# TA-SSA 跨工況軸承 RUL 預測實驗實作計畫

## 0. 硬性設計不變量 (Invariants)

所有程式碼必須嚴格遵守以下 8 條規格：

1. **單一預訓練骨幹**：`Source-Only`、`SSA (Online RUL)`、所有消融組與 `TA-SSA` 必須共用同一顆離線預訓練完成的 1D 模型權重（Checkpoint）、相同前處理、相同隨機種子與相同評估指標。
2. **純線性迴歸頭**：模型切分為特徵提取器 $g_\phi(x) = z \in \mathbb{R}^D$ 與單層線性迴歸頭 $h_\psi(z) = w^\top z + b$（`nn.Linear(D, 1)`）。訓練與推論時 `nn.Linear` 後方禁止接 Sigmoid 或 ReLU；僅於計算評估指標時對預測值執行 `clamp(0.0, 1.0)`。
3. **保序串流測試與獨立重置**：目標工況測試 DataLoader 必須設定 `shuffle=False`、`drop_last=False`。每顆測試軸承完測後，必須將模型權重、優化器狀態、佇列與門控狀態完全重置回初始 Source-Only Checkpoint。
4. **BN 模式與可更新參數**：
   - 在 `TA-SSA` 與所有純健康對齊消融組中，凍結線性頭 $h_\psi$ 與全部 `Conv1d`，**僅開放 `encoder` 內 `BatchNorm1d` 的仿射參數（`weight`、`bias`）更新**，且所有 `BatchNorm1d` **強制維持 `eval()` 模式**（鎖定來源 `running_mean` 與 `running_var`）。
   - `SSA (Online RUL)` 之 BN 模式依 Phase 1.5 核對 `refs/regression-tta/adaptation.py` 原作實作設定。
5. **雙編碼器隔離**：監控編碼器 $g_{\phi_0}$ 必須透過 `copy.deepcopy(model.encoder)` 建立，全程鎖定 `eval()` 且全部參數 `requires_grad_(False)`。
6. **嚴格無來源且零目標標籤洩漏 (Source-Free & Target-Label-Free)**：
   - Phase 5 與 Phase 6 禁止讀取任何來源原始波形資料，僅允許載入來源 checkpoint 與離線來源摘要（含 FR 所需分箱統計）。
   - `ssa.py` 與 `ta_ssa.py` 測試適應迴圈僅允許接收輸入訊號張量 $B_t$，**嚴禁傳入或讀取目標軸承之 `y_true`、`is_healthy` 或 `fpt.yaml` 中的** $t_{\text{FPT}}$（目標標籤僅供串流結束後計算評估指標）。
7. **評估標籤與階段劃分定義**：
   - **Ground Truth**：統一採標準兩段式 RUL（$t$ 與離線估計退化起點 $t_{\text{FPT}}$ 一律為 **1-indexed 原始 CSV 檔案編號**；$t \le t_{\text{FPT}}$ 時 $y_t = 1.0$，$t > t_{\text{FPT}}$ 時線性遞減至 $0.0$；同一支 CSV 切出之所有視窗共享相同標籤）。
   - **線上 H / T / D 三階段區間**：由 `TA-SSA` 線上無標籤軟門控 $\gamma_t$ 動態估計定義：$\gamma_t > 0.95$ 為健康期 H；$0.05 \le \gamma_t \le 0.95$ 為線上估計過渡區間 $T [\hat\tau_L, \hat\tau_U]$；$\gamma_t < 0.05$ 為退化期 D（與離線估計標籤轉折點 $t_{\text{FPT}}$ 嚴格區分）。
8. **數值穩定性與裝置規範**：
   - 所有線上變異數計算一律使用 `unbiased=False`；標準差計算一律寫為 `torch.sqrt(var + 1e-6)`（`+ 1e-6` 位於根號內）。
   - 當目標串流最後一批樣本數 `len(B_t) < 2` 且未使用特徵佇列時，跳過該步適應更新，直接前向推論。
   - Phase 4 共變異矩陣與 `torch.linalg.eigh` 強制於 CPU `torch.float64` 執行。
   - **Update-then-Predict**：所有 TTA 方法在該批執行完參數更新（或跳過更新）後，必須再以 `torch.no_grad()` 執行一次前向傳播輸出最終預測值 $\hat y_t$。

---

## 1. 專案目錄結構

```text
TA-SSA-RUL/
├── PLAN.md
├── requirements.txt
├── configs/
│   ├── default.yaml               # 預設超參數範本
│   ├── xjtu_fpt.yaml              # XJTU-SY 15 顆軸承離線估計 t_FPT (1-indexed file_idx) 設定表
│   ├── pronostia_fpt.yaml         # PRONOSTIA 17 顆軸承離線估計 t_FPT (1-indexed file_idx) 設定表
│   ├── xjtu_speed_extrap.yaml     # Task A: XJTU Cond 1+2 -> Cond 3 (2400 rpm)
│   ├── xjtu_load_extrap.yaml      # Task B: XJTU Cond 2+3 -> Cond 1 (12 kN)
│   └── pronostia_load_extrap.yaml # Task C: PRONOSTIA Cond 1+2 -> Cond 3 (5.0 kN)
├── refs/
│   ├── regression-tta/            # ICLR 2025 原版 SSA 官方碼
│   ├── DL-based-Diagnosis/        # 西安交大 1D-ResNet / 1D-CNN 參考碼
│   ├── wdcnn_ref/                 # WDCNN 參考碼
│   └── SSA_NOTES.md               # 原版 SSA 實作對照筆記
├── data/
│   ├── raw/
│   │   ├── XJTU-SY/
│   │   └── PRONOSTIA/             # 含 Learning_set/ 與 Full_Test_Set/
│   └── processed/                 # 僅存「未正規化」特徵張量快取 (.pt)
├── src/
│   ├── utils/
│   │   ├── device.py              # 裝置偵測與 seed_everything()
│   │   └── metrics.py             # Macro-Average 評估指標
│   ├── datasets/
│   │   ├── xjtu_sy.py             # XJTU-SY 讀取、切片與兩段式標籤
│   │   ├── pronostia.py           # PRONOSTIA 雙目錄遞迴讀取（含分隔符自動處理）
│   │   └── samplers.py            # Per-Bearing Balanced Sampler
│   ├── models/
│   │   └── backbone_1d.py         # 1D-ResNet18 與 WDCNN（統一介面）
│   └── methods/
│       ├── source_only.py         # Baseline 1
│       ├── ssa.py                 # SSA (Online RUL)，單批雙向 KL
│       └── ta_ssa.py              # TA-SSA 與 5 組消融開關統一實作
├── scripts/
│   ├── 01_verify_and_eda_xjtu.py
│   ├── 01b_verify_and_eda_pronostia.py
│   ├── 02_train_source.py
│   ├── 03_extract_stats.py
│   ├── 04_run_benchmark.py
│   └── 05_plot_results.py
├── tests/
│   └── test_invariants.py         # 自動化不變量單元測試
└── outputs/
    ├── checkpoints/
    ├── results/
    └── figures/
```

---

## 2. 預設超參數設定檔範本 (`configs/default.yaml`)

```yaml
experiment:
  name: xjtu_speed_extrap
  seeds: [42, 123, 2026]

data:
  dataset: xjtu_sy                 # xjtu_sy | pronostia
  input_type: fft                  # fft | time
  window_size: 2048
  windows_per_file: 16             # xjtu_sy=16, pronostia=1
  fpt_config: configs/xjtu_fpt.yaml
  fpt_consecutive_files: 5         # 自動初估 t_FPT 需連續超過 3-sigma 門檻之檔案數（防單點毛刺）

model:
  name: resnet1d                   # resnet1d | wdcnn
  in_channels: 2
  feat_dim: 256

train_source:
  epochs: 80
  batch_size: 64
  lr: 1.0e-3
  weight_decay: 1.0e-4
  samples_per_bearing_per_epoch: 1024
  healthy_degrad_ratio: 0.5        # 每顆軸承健康與退化段 1:1 採樣

subspace:
  pca_dim_K: 32                    # 或設為 null 並以 variance_ratio=0.98 自動決定
  variance_ratio: 0.98
  normalize_w: false               # 依 refs/SSA_NOTES.md 核對結果調整

tta:
  batch_size: 16                   # xjtu_sy=16 (1 min/batch); pronostia 覆寫為 8
  lr: 2.0e-3
  optimizer: adam
  grad_clip: 1.0
  init_steps_per_batch: 3          # 初期基準窗 t <= M0 每批更新步數（確保短命軸承充分校準）
  steps_per_batch: 1               # t > M0 每批更新步數
  init_batches_M0: 3               # xjtu_sy=3 (3 min); pronostia 覆寫為 3 (24 files ~4 min)
  bootstrap_samples: 200
  bootstrap_seed: 0
  sigma_floor_ratio: 0.10          # sigma_d0 保護下界係數（公式中記為 \rho_{\text{floor}}）
  ema_beta: 0.7
  threshold_c: 4.5                 # 軟門控過渡中點 (3sigma->0.953, 4.5sigma->0.500, 6sigma->0.047)
  hard_threshold_c: 4.5            # 與 Soft Gate 同中心；3.0 僅供來源端敏感度分析
  sigmoid_k: 2.0
  queue_size_Q: 64                 # xjtu_sy=64; pronostia 覆寫為 32
  std_target: within               # within | pooled
  lambda_sigma: 1.0
  monotonic_gate: true
  skip_threshold: 1.0e-3
  eps: 1.0e-6
```

---

## 3. 分階段實作規格

最新實驗矩陣依 [會議決議](DISCUSSION.md) 更新。雙基準 v2 的啟動條件見 [研究問題](RESEARCH.md)。

### Phase 1：環境建置與參考程式碼下載

#### 任務清單
- [ ] **1.1 建立專案目錄**：依第 1 節建立完整資料夾。
- [x] **1.2 建立虛擬環境**（Python 3.10 或 3.11，Windows PowerShell）：
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  python -m pip install --upgrade pip
  ```
- [x] **1.3 建立 `requirements.txt` 並安裝相依套件**：
  - 套件清單：`torch`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `pyyaml`, `matplotlib`, `seaborn`, `tqdm`, `pytest`（不安裝 `rul-datasets` / `pytorch-lightning`）。
  - 實作 `src/utils/device.py`：提供 `get_device()`（自動偵測 CUDA / ROCm / DirectML / MPS / CPU）與 `seed_everything(seed)`。
- [x] **1.4 下載外部參考專案至 `refs/`**：
  ```powershell
  mkdir refs
  git clone https://github.com/kzkadc/regression-tta.git refs/regression-tta
  git clone https://github.com/ZhaoZhibin/DL-based-Intelligent-Diagnosis-Benchmark.git refs/DL-based-Diagnosis
  git clone https://github.com/AaronCosmos/wdcnn_bearning_fault_diagnosis.git refs/wdcnn_ref
  ```
- [x] **1.5 產出 `refs/SSA_NOTES.md`**：閱讀 `refs/regression-tta/` 內 `train_source.py`、`feature_stats.py`、`adaptation.py`，逐項記錄：
  1. PCA 主成分數 $K$ 選取邏輯。
  2. $\alpha_d = 1 + |w^\top v_d^s|$ 中 $w$ 是否正規化。
  3. 雙向對稱 KL 散度公式與 `eps` 數值保護位置。
  4. 線上測試時 BN 為 `train()` 或 `eval()`，以及優化器與學習率設定。

#### 驗收標準
1. `python -c "from src.utils.device import get_device, seed_everything; seed_everything(42); print(get_device())"` 執行成功。
2. `refs/regression-tta/`、`refs/DL-based-Diagnosis/`、`refs/wdcnn_ref/` 與 `refs/SSA_NOTES.md` 均存在。

---

本機已用 Python 3.10.11、PyTorch 2.14.1 CPU 與 NumPy 2.2.6 驗證環境和首次來源端試驗。

### Phase 2：XJTU-SY 資料驗證、探索與前處理管線

#### 任務清單
- [ ] **2.1 下載與放置 XJTU-SY 原始資料**（人工由 `https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets` 取得並解壓至 `data/raw/XJTU-SY/`）：
  - `35Hz12kN/`（Cond 1: `2100 rpm / 12 kN`, `Bearing1_1` 至 `Bearing1_5`）
  - `37.5Hz11kN/`（Cond 2: `2250 rpm / 11 kN`, `Bearing2_1` 至 `Bearing2_5`）
  - `40Hz10kN/`（Cond 3: `2400 rpm / 10 kN`, `Bearing3_1` 至 `Bearing3_5`）
  - CSV 規格：取樣率 25.6 kHz，每分鐘採一檔（1.28 秒、32,768 點），有表頭、逗號分隔，2 通道（水平、垂直振動）。
- [ ] **2.2 撰寫 `scripts/01_verify_and_eda_xjtu.py`**：
  - 檢查 15 顆軸承資料夾存在，並以自然數字排序（`int(Path(f).stem)`）讀取 `1.csv, 2.csv, ..., N.csv`。
  - 印出 15 顆軸承總檔案數（分鐘數）表，計算每分鐘雙通道 RMS，依初期穩態 $3\sigma$ 門檻搭配**連續 `fpt_consecutive_files`（預設 5）個檔案皆超過門檻**之防毛刺條件離線估算各軸承退化起點 $t_{\text{FPT}}$（定義為 **1-indexed 原始檔案編號**，取連續越界之首檔），輸出 `configs/xjtu_fpt.yaml` 與 15 子圖 `outputs/figures/eda_xjtu_rms.png`。
  - 核對短命軸承 `Bearing3_5`（總長 114 分鐘）之 $t_{\text{FPT}}$ 合理性，並驗證所有目標軸承滿足 $M_0 < t_{\text{FPT}}$（以檔案編號計）。
- [ ] **2.3 實作 `src/datasets/xjtu_sy.py`**：
  - 每支 CSV（32,768 點，檔案編號 `file_idx` 記為 $t \in [1, T_{\text{end}}]$）無重疊切分為 `16` 個 `window_size = 2048` 視窗，對應單檔 1 分鐘等於 1 個測試 batch（`batch_size = 16`）。
  - 輸入模式轉換（依 `input_type`）：
    - `fft`：`np.log1p(np.abs(np.fft.rfft(x, axis=-1))[..., 1:])`，輸出形狀 `(2, 1024)`。
    - `time`：原始雙通道波形，輸出形狀 `(2, 2048)`。
  - **快取防洩漏規範**：`data/processed/xjtu_{input_type}.pt` **僅儲存未正規化的特徵張量與 `file_idx`**；禁止將任何跨任務統計量寫入快取。全局每通道 `(mean, std)` 須於 Phase 3 依當次任務的 `train_bearings` 動態計算，並僅透過傳入 `(mean, std)` 在 Dataset `__getitem__` 執行 `(x - mean) / (std + 1e-6)`（禁止單窗 Z-score）。
  - 兩段式標籤（以 1-indexed 檔案編號 $t$ 對照 `configs/xjtu_fpt.yaml` 之 $t_{\text{FPT}}$；同一支 CSV 切出之全部 16 個視窗共享相同標籤）：
    - $t \le t_{\text{FPT}}$：$y_t = 1.0$，`is_healthy = True`
    - $t > t_{\text{FPT}}$：$y_t = \frac{T_{\text{end}} - t}{T_{\text{end}} - t_{\text{FPT}}} \in [0, 1)$，`is_healthy = False`
- [ ] **2.4 建立任務切分設定檔**：
  - `configs/xjtu_speed_extrap.yaml`（**Task A：高轉速外插**）：Train `1_1..1_4, 2_1..2_4`；Source Val `1_5, 2_5`；Target Test `3_1..3_5`。
  - `configs/xjtu_load_extrap.yaml`（**Task B：高負載外插**）：Train `2_1..2_4, 3_1..3_4`；Source Val `2_5, 3_5`；Target Test `1_1..1_5`。

#### 驗收標準
1. `outputs/figures/eda_xjtu_rms.png` 與 `configs/xjtu_fpt.yaml` 產出完成，且每顆軸承檔名順序嚴格遞增、所有 $t_{\text{FPT}}$ 單位確認為 1-indexed 檔案編號。
2. 確認 `data/processed/xjtu_fft.pt` 不含正規化統計量，且 Task A / Task B 的 Train、Val、Test 軸承集合兩兩交集為空。

---

### Phase 3：統一 1D 骨幹、平衡採樣與 Baseline 1 (Source-Only)

Task A 的來源端使用八顆訓練軸承與兩顆驗證軸承。設定、逐顆標籤及選模結果見 [Task A 設定](configs/xjtu_speed_extrap.yaml)、[FPT 稽核](outputs/results/task_a/source_fpt.csv) 與 [Source-Only 報告](outputs/results/task_a/SOURCE_ONLY.md)。工況 3 的正式評估另行進行。

#### 任務清單
- [ ] **3.1 實作 `src/models/backbone_1d.py`**：
  - 實作 `ResNet1D18`（4 階段 1D Residual Blocks + `BatchNorm1d` + `AdaptiveAvgPool1d(1)`，$D = 256$）。
  - 實作 `WDCNN`：首層 `Conv1d(2, 16, kernel_size=64, stride=16, padding=24)` + `BatchNorm1d` + `ReLU` + `MaxPool1d(2, 2)`，後續 4 層均採 **`Conv1d(..., kernel_size=3, stride=1, padding=1)`** + `BatchNorm1d` + `ReLU` + `MaxPool1d(2, 2)`（通道數 `16 -> 32 -> 64 -> 128 -> 256`），最後接 `AdaptiveAvgPool1d(1)` 輸出 $D = 256$（確保 `fft` 長度 `1024` 經 5 階段下採樣後為 $1024 \to 32 \to 16 \to 8 \to 4 \to 2 \to 1$，不發生維度塌陷）。
  - 統一類別介面：
    ```python
    class RULBackbone1D(nn.Module):
        def extract_features(self, x: torch.Tensor) -> torch.Tensor: ...       # (B, D)
        def predict_from_features(self, z: torch.Tensor) -> torch.Tensor: ...  # (B, 1), 無 Sigmoid
        def forward(self, x: torch.Tensor) -> torch.Tensor: ...
        def get_regression_weight(self) -> torch.Tensor: ...                   # (D,)
    ```
- [ ] **3.2 實作 `src/datasets/samplers.py` (`PerBearingBalancedSampler`)**：
  - 每個 Epoch 對每顆來源訓練軸承抽取固定總量 `samples_per_bearing_per_epoch`（預設 `1024`），其中健康段（`is_healthy=True`）與退化段（`is_healthy=False`）各佔 50%（不足時採有放回重抽樣）。
- [ ] **3.3 實作 `src/utils/metrics.py`**：
  - 單軸承指標（計算前對預測值執行 `y_pred = np.clip(y_pred, 0.0, 1.0)`）：
    - `RMSE`：$\sqrt{\frac{1}{N}\sum_{i=1}^N (\hat y_i - y_i)^2}$
    - `MAE`：$\frac{1}{N}\sum_{i=1}^N |\hat y_i - y_i|$
    - `Asymmetric_Score`（令 $e_i = \hat y_i - y_i$，越低越好）：

      $$
      S = \frac{1}{N}\sum_{i=1}^{N} \begin{cases} \exp(e_i / 0.10) - 1, & e_i > 0 \\ \exp(-e_i / 0.13) - 1, & e_i \le 0 \end{cases}
      $$

    - `Health_MAE`：僅對 $y_i = 1.0$ 樣本計算 MAE。
    - `Degrad_RMSE`：僅對 $y_i < 1.0$ 樣本計算 RMSE。
  - 多軸承彙總一律回傳 **Macro-Average**（逐顆軸承算完後取平均）與逐顆明細字典。
- [ ] **3.4 實作 `scripts/02_train_source.py`**：
  - 僅使用當次任務 `train_bearings` 計算每通道全局 `norm_mean`、`norm_std`（形狀 `(2, 1)`）。
  - 使用 `MSELoss`、`AdamW(lr=1e-3, weight_decay=1e-4)` 與 `CosineAnnealingLR` 訓練 `80` Epochs。
  - 依 Source Val 最低 **Macro-RMSE** 存檔至 `outputs/checkpoints/{exp_name}_seed{seed}_source.pt`，檔內同步包含 `model_state_dict`、`norm_mean`、`norm_std` 與完整設定檔。
- [ ] **3.5 實作 `src/methods/source_only.py`**：
  - 載入 Checkpoint，於 `model.eval()` 與 `torch.no_grad()` 下逐顆評估目標工況並輸出 `outputs/figures/baseline1_source_only.png`。

#### 驗收標準
1. `ResNet1D18` 與 `WDCNN` 皆通過 `(2, 1024)` 與 `(2, 2048)` 虛擬張量前向形狀測試。
2. 報告 Task A Source Val Macro-RMSE（0.10 為參考目標）；Target Test (`2400 rpm`) 成功輸出 5 顆軸承指標與預測曲線圖。

---

### Phase 4：離線來源子空間統計量提取 (CPU `float64`、等軸承加權)

Task A 已完成三個 seed 的來源統計。各自的 `*_source_stats.pt` 位於本機 `outputs/checkpoints/`；[統計摘要](outputs/results/task_a/tta_validation/source_stats.csv) 記錄來源 checkpoint 雜湊、最小變異數與 PCA 覆蓋率。

#### 任務清單
- [ ] **4.1 實作 `scripts/03_extract_stats.py`**：
  - 載入 Phase 3 Checkpoint（含 `norm_mean`、`norm_std`），以 `model.eval()` 與 `torch.no_grad()` 掃過全部 `train_bearings`（設共有 $B_{\text{train}}$ 顆訓練軸承，第 $b$ 顆總樣本數為 $N_b$），收集 $Z_S \in \mathbb{R}^{N \times D}$、`is_healthy` 與 `bearing_id`。
  - **將** $Z_S$ **與線性頭權重** $w$ **轉至 CPU `torch.float64`**，並對每筆樣本賦予**等軸承權重** $p_i = \frac{1}{B_{\text{train}} \cdot N_{b(i)}}$（滿足 $\sum_{i=1}^N p_i = 1$，防止長壽軸承壟斷主成分與均值），依序計算：
    1. 等軸承加權全壽命均值：

       $$
       \mu_S = \sum_{i=1}^{N} p_i z_i \in \mathbb{R}^D
       $$

    2. 等軸承加權中心化共變異矩陣：

       $$
       \Sigma_S = \sum_{i=1}^{N} p_i (z_i - \mu_S)(z_i - \mu_S)^\top \in \mathbb{R}^{D \times D}
       $$

    3. 執行 `eigvals, eigvecs = torch.linalg.eigh(Sigma_S)`，反轉為由大到小排序；依設定取前 $K$ 維得 $V_s \in \mathbb{R}^{D \times K}$ 與 $\lambda^{\text{all}} \in \mathbb{R}^K$（並截斷下界 $\ge 10^{-8}$）。
    4. 退化方向權重：$\alpha_d = 1 + |w^\top v_d^s|$（$d = 1, \dots, K$；依 `normalize_w` 決定是否先單位化 $w$）。
    5. 純健康期中心化投影與等軸承健康基準（對每顆訓練軸承 $b$ 取 `is_healthy == True` 樣本算投影 $\tilde Z_{S,b}^H = (Z_{S,b}^H - \mu_S) V_s$，並賦予健康樣本等軸承權重 $p_i^H = \frac{1}{B_{\text{train}} \cdot N_{b(i)}^H}$）：
       - 等軸承健康均值：先算各訓練軸承健康均值 $\mu_b^H = \text{mean}(\tilde Z_{S,b}^H, \text{dim}=0)$，再取等權平均 $\mu^H = \frac{1}{B_{\text{train}}} \sum_{b=1}^{B_{\text{train}}} \mu_b^H$。
       - 等軸承合併健康變異數與標準差：$\lambda^H = \sum_{i \in H} p_i^H (\tilde z_i^H - \mu^H)^2$，$\sigma^H = \sqrt{\lambda^H + 10^{-6}}$。
       - 單軸承內平均健康標準差 $\sigma_{\text{within}}^H$：先對每顆訓練軸承各自計算健康段投影之 $\sqrt{\text{var}(\tilde Z_{S,b}^H, \text{dim}=0, \text{unbiased}=\text{False}) + 10^{-6}}$，再對所有訓練軸承取等權平均。
  - 為 FR 另存訓練軸承特徵與預測輸出的逐維分箱邊界及直方圖機率，評估時與同一 seed 的 checkpoint 配對。
  - 轉回 `torch.float32` 儲存至 `outputs/checkpoints/{exp_name}_seed{seed}_source_stats.pt`，鍵值包含：`{mu_S, V_s, alpha, var_all, mu_H, std_H, std_H_within, var_H, K, explained_var_ratio}`。

#### 驗收標準
1. 印出 $K$、累計解釋變異比、$\min(\lambda^{\text{all}})$ 與 $\min(\lambda^H)$，且驗證各訓練軸承總權重相等（$\sum_{b(i)=b} p_i = 1 / B_{\text{train}}$）。
2. `source_stats.pt` 體積 $< 1$ MB，不含任何原始訊號張量。

---

### Phase 5：外部對照組 BN-adapt、FR 與 SSA (Online RUL)

Task A 已完成兩顆來源驗證軸承的逐 seed 比較，見[分期誤差與配對差值](outputs/results/task_a/tta_validation/VALIDATION.md)。設定已鎖定，工況 3 的五顆軸承已完成正式評估，見[六法逐顆分期結果與門控圖](outputs/results/task_a/condition3_v1/REPORT.md)。

#### 任務清單
- [ ] **外部對照組**：BN-adapt 僅以無標籤批次調整 BN 統計。FR 依據回歸版論文附錄 C.3，從訓練軸承離線保存特徵及線性頭輸出的直方圖與分箱資訊，目標端以 soft-binning 對齊。兩組皆沿用相同來源 checkpoint、保序批次、逐軸承重置及評估規則；記錄 BN 統計更新時機，避免同批重複寫入 running statistics。
- [ ] **5.1 實作 `src/methods/ssa.py`**（對照 `refs/regression-tta/adaptation.py` 與 `refs/SSA_NOTES.md`）：
  - 初始化：載入 Source-Only Checkpoint 與 `source_stats.pt`；凍結全部參數後，僅開啟 `encoder` 內 `BatchNorm1d` 之 `weight` 與 `bias` 梯度（BN 執行模式依 `refs/SSA_NOTES.md` 設定），建立 `Adam(lr=tta.lr)`。
  - 介面強制只接受單批訊號 `adapt_and_predict(batch_x)`（嚴禁傳入目標標籤）。
  - 逐顆目標軸承線上迴圈（`shuffle=False, drop_last=False`，完測重置）：
    1. 若 `len(B_t) < 2`，跳過更新直接以 `torch.no_grad()` 輸出 $\hat y_t$。
    2. 計算中心化子空間投影 $\tilde Z_t = (g_\phi(B_t) - \mu_S) V_s$。
    3. 計算目標批次均值 $\tilde\mu_t$ 與變異數 $\tilde\lambda_t = \text{var}(\tilde Z_t, \text{dim}=0, \text{unbiased}=\text{False}) + 10^{-6}$。
    4. 計算雙向對稱 KL 散度損失（目標為全壽命 $\mathcal N(0, \lambda_d^{\text{all}})$）：

       $$
       \mathcal L_{\text{SSA}} = \sum_{d=1}^{K} \alpha_d \Big[ D_{\text{KL}}\big(\mathcal N(0, \lambda_d^{\text{all}}) \Vert \mathcal N(\tilde\mu_{t,d}, \tilde\lambda_{t,d})\big) + D_{\text{KL}}\big(\mathcal N(\tilde\mu_{t,d}, \tilde\lambda_{t,d}) \Vert \mathcal N(0, \lambda_d^{\text{all}})\big) \Big]
       $$

       其中一維高斯 KL 為：

       $$
       D_{\text{KL}}\big(\mathcal N(\mu_1, \lambda_1) \Vert \mathcal N(\mu_2, \lambda_2)\big) = \frac{1}{2}\left(\log\frac{\lambda_2}{\lambda_1} + \frac{\lambda_1 + (\mu_1 - \mu_2)^2}{\lambda_2} - 1\right)
       $$

    5. 反向傳播、梯度裁切 `clip_grad_norm_(params, grad_clip)`、`optimizer.step()`（執行 `steps_per_batch=1` 步）。
    6. **Update-then-Predict**：以 `torch.no_grad()` 重新前向推論輸出該批預測 $\hat y_t$。

#### 驗收標準
1. 在 Task A 5 顆軸承完整執行無 `NaN` / `Inf`。
2. 輸出 `outputs/figures/check_ssa_behavior.png` 對比 True RUL、Source-Only 與 SSA (Online RUL)。

---

### Phase 6：TA-SSA、5 組消融實作與不變量測試

#### 任務清單
- [ ] **6.1 實作統一類別 `TASSAAdapter` (`src/methods/ta_ssa.py`)**：
  介面強制只接受單批輸入張量 `adapt_and_predict(batch_x)`（回傳 `(y_hat, d_t, gamma_t)`，嚴禁接收目標標籤）。支援以下參數矩陣涵蓋主角與全部消融組：

  | 組別名稱 | `gate_mode` | `use_frozen_monitor` | `loss_type` | 備註 |
  | :--- | :---: | :---: | :---: | :--- |
  | `TA-SSA (Ours)` | `"soft"` | `True` | `"w2"` | `monotonic_gate=True`, $c=4.5, k=2.0$ |
  | `Ablation 1: w/o Gate` | `"none"` | `True` | `"w2"` | $\gamma_t \equiv 1.0$ |
  | `Ablation 2: w/o Healthy Anchor` | `"soft"` | `True` | `"w2"` | 改用全壽命 PCA 中心（投影均值為零）及各主成分標準差，其餘設定同 v1 |
  | `Ablation 3: Hard Gate` | `"hard"` | `True` | `"w2"` | 過 $\delta_{\text{hard}}$（$c_{\text{hard}}=4.5$）永久鎖 $0$ |
  | `Ablation 4: w/o Frozen Monitor` | `"soft"` | `False` | `"w2"` | 用適應中 $g_\phi$ 監控 |
  | `Ablation 5: KL Divergence` | `"soft"` | `True` | `"kl"` | 對稱 KL 對齊純健康區 |

- [ ] **6.2 實作雙編碼器隔離與同尺度 Bootstrap 漂移監控**：
  1. **雙編碼器初始化**：
     - 適應模型 `model` 全層 `eval()`，凍結全部參數後僅對 `model.encoder` 之 `BatchNorm1d` 開啟 `weight / bias` 梯度。
     - 凍結監控器 `encoder_frozen = copy.deepcopy(model.encoder)`，鎖定 `eval()` 且全部 `requires_grad_(False)`。
     - 計算歸一化子空間權重 $\tilde\alpha_d = \alpha_d / \sum_{j=1}^K \alpha_j$。
  2. **批次漂移定義（基準與線上同尺度）**：
     對任一批次特徵集合 $\tilde Z^{\text{mon}} \in \mathbb{R}^{m \times K}$ 與自身健康中心 $\tilde\mu_0^{\text{tgt}} \in \mathbb{R}^K$，定義該批次之子空間加權平均距離為：

     $$
     r(\tilde Z^{\text{mon}}) = \frac{1}{m}\sum_{i=1}^{m} \sqrt{\sum_{d=1}^{K} \tilde\alpha_d \big(\tilde z_{i,d}^{\text{mon}} - \tilde\mu_{0,d}^{\text{tgt}}\big)^2 + 10^{-8}}
     $$

  3. **初期基準窗協定** ($t = 1, \dots, M_0$)：
     - **監控特徵抽取時機**：每個時間步 $t$（包含 $t \le M_0$ 與 $t \ge M_0 + 1$）皆必須於 **`optimizer.step()` 執行前**，在 `torch.no_grad()` 下抽取 $\tilde Z_t^{\text{mon}} = (g_{\text{mon}}(B_t) - \mu_S) V_s$（若 `use_frozen_monitor=True` 則 $g_{\text{mon}} = g_{\phi_0}$，否則為當前尚未更新之 `model.encoder`）。
     - 在 $t \le M_0$ 期間，將 $\tilde Z_t^{\text{mon}}$ 存入初期緩衝區，並強制設定 $\gamma_t = 1.0$ 執行 Phase 6.3 之健康對齊更新與推論。
     - **`d_t` 回傳邊界規範**：於 $t = 1, \dots, M_0 - 1$ 期間因基準尚未鎖定，固定回傳 `d_t = float("nan")`（確保後續繪圖留白、不出現掉至 $0.0$ 之假折線）。
     - 於第 $M_0$ 批結束時，合併緩衝區為 $Z_{\text{init}} \in \mathbb{R}^{N_0 \times K}$：
       - 鎖定自身健康中心 $\tilde\mu_0^{\text{tgt}} = \text{mean}(Z_{\text{init}}, \text{dim}=0)$。
       - 以固定種子（`bootstrap_seed=0`）從 $Z_{\text{init}}$ 有放回重抽樣 `bootstrap_samples=200` 組大小為 `batch_size` 的偽批次，各計算 $r^{(b)}$；令保護下界係數 $\rho_{\text{floor}} =$ `sigma_floor_ratio`，鎖定帶下界保護之批次統計量與門檻：

         $$
         \mu_{d,0} = \text{mean}(r^{(b)}), \quad \sigma_{d,0} = \max\big(\text{std}(r^{(b)}), \rho_{\text{floor}} \cdot \mu_{d,0}\big) + 10^{-6}
         $$

         $$
         \delta = \mu_{d,0} + c \cdot \sigma_{d,0}, \quad \delta_{\text{hard}} = \mu_{d,0} + c_{\text{hard}} \cdot \sigma_{d,0}
         $$

       - **初始化 EMA 與門控狀態**：$d_{M_0} = \mu_{d,0}$、$\gamma_{M_0} = 1.0$，並於 $t = M_0$ 回傳 `d_t = float(mu_{d,0})`。
  4. **線上漂移與門控更新** ($t \ge M_0 + 1$)：
     - 於 `optimizer.step()` 執行前抽取 $\tilde Z_t^{\text{mon}}$，計算 $r_t = r(\tilde Z_t^{\text{mon}})$ 與 EMA 漂移 $d_t = \beta \cdot d_{t-1} + (1 - \beta) \cdot r_t$。
     - 依 `gate_mode` 計算 $\gamma_t$：
       - `"soft"`：$\gamma_t^{\text{raw}} = \frac{1}{1 + \exp\big(k \cdot (d_t - \delta) / \sigma_{d,0}\big)}$；若 `monotonic_gate=True`，則 $\gamma_t = \min(\gamma_{t-1}, \gamma_t^{\text{raw}})$。
       - `"none"`：$\gamma_t = 1.0$。
       - `"hard"`：若先前已觸發或 $d_t \ge \delta_{\text{hard}}$ 則永久設 $\gamma_t = 0.0$，否則 $\gamma_t = 1.0$。

- [ ] **6.3 實作滑動特徵佇列、** $W_2^2$ **/ KL 切換與 Update-then-Predict**：
  1. 維護容量 `Q` 之 FIFO 歷史特徵佇列 `queue`（僅存 `.detach()` 後的投影特徵）。
  2. 決定該批更新步數：`n_steps = init_steps_per_batch`（若 $t \le M_0$）或 `steps_per_batch`（若 $t > M_0$）。
  3. 若 $\gamma_t \ge 10^{-3}$：
     - 執行 `n_steps` 次梯度步迴圈（每次迴圈皆重新前向 $g_\phi(B_t)$ 建圖，避免重複對同一計算圖反向傳播）：
       - 計算帶梯度投影特徵 $\tilde Z_t = (g_\phi(B_t) - \mu_S) V_s$。
       - 將歷史 `queue`（若有，皆已 `.detach()`）與 $\tilde Z_t$ 串接成 $\tilde Q_t$（保留最新 `Q` 筆，確保 $\tilde Z_t$ 完整參與梯度）。
       - 若 $|\tilde Q_t| \ge 2$，計算 $\tilde\mu_t = \text{mean}(\tilde Q_t, \text{dim}=0)$、$\tilde\lambda_t = \text{var}(\tilde Q_t, \text{dim}=0, \text{unbiased}=\text{False})$、$\tilde\sigma_t = \sqrt{\tilde\lambda_t + 10^{-6}}$。
       - 依 `std_target` 選取目標標準差 $\sigma_{\text{ref}}^H$（`"within"` 用 $\sigma_{\text{within}}^H$；`"pooled"` 用 $\sigma^H$），計算對齊損失：
         - `"w2"`：

           $$
           \mathcal L_{\text{align}} = \sum_{d=1}^{K} \alpha_d \Big[ (\tilde\mu_{t,d} - \mu_d^H)^2 + \lambda_\sigma (\tilde\sigma_{t,d} - \sigma_{\text{ref},d}^H)^2 \Big]
           $$

         - `"kl"`：以雙向對稱 KL 對齊 $\mathcal N(\mu_d^H, (\sigma_{\text{ref},d}^H)^2)$。
       - 計算 $\mathcal L_{\text{TA-SSA}} = \gamma_t \cdot \mathcal L_{\text{align}}$，反向傳播、梯度裁切 `grad_clip` 並執行 `optimizer.step()`。
     - 完成 `n_steps` 更新後，以 `torch.no_grad()` 將更新後的 $\tilde Z_t^{\text{new}}$ 推入 `queue`（截斷至長度 `Q`）。
  4. 若 $\gamma_t < 10^{-3}$：跳過反向傳播與佇列更新。
  5. **Update-then-Predict**：以 `torch.no_grad()` 執行 `y_hat = model(B_t)`，回傳 `(y_hat, d_t, gamma_t)`。

- [ ] **6.4 撰寫自動化不變量測試 (`tests/test_invariants.py`)**：
  撰寫 `pytest` 測試涵蓋以下 6 項斷言：
  1. 跑完完整串流後，`encoder_frozen` 所有參數與初始值完全相等（`torch.equal`）。
  2. 所有 `Conv1d` 參數與 `head` 參數與初始值完全相等。
  3. `TA-SSA` 全部 `BatchNorm1d` 的 `running_mean` 與 `running_var` 與初始值完全相等。
  4. 觸發 $\gamma_t < 10^{-3}$ 後的後續所有步驟，`BatchNorm1d` 的 `weight` 與 `bias` 零變動。
  5. 注入最後一批長度為 1（`len(B_t) == 1`）的測試串流，`SSA (Online RUL)` 與 `TA-SSA` 皆不產生 `NaN` 或 `Inf`（驗證 `y_hat` 全為有限值，且 `TA-SSA` 僅在 $t < M_0$ 時回傳 `d_t = nan`、於 $t \ge M_0$ 時全為有限值）。
  6. 檢查 `SSAAdapter.adapt_and_predict` 與 `TASSAAdapter.adapt_and_predict` 函式簽章僅接收輸入張量（無 `y_true` / `is_healthy` / `fpt` 參數），且 $d_t = \mu_{d,0}$ 時軟門控輸出滿足 $\gamma_t^{\text{raw}} > 0.99$。

#### 驗收標準
1. `pytest tests/test_invariants.py` 全部通過。
2. 輸出 `Bearing3_1`（長壽）與 `Bearing3_5`（短命）之 `(d_t, gamma_t)` 診斷圖，檢查健康期是否維持 $\gamma_t > 0.95$、進入退化前平滑由 $1 \to 0$ 且無反彈；逐軸承報告相對於 Source-Only 與 SSA (Online RUL) 的配對差值，並記錄實際 BN 更新量及有效更新步數。優於對照組屬研究假說。

---

### Phase 7：完整 10 組自動化基準測試、論文圖表與 PRONOSTIA 擴充

#### 任務清單
- [ ] **7.1 實作一鍵基準腳本 (`scripts/04_run_benchmark.py`)**：
  - 針對指定任務 YAML 執行 `seeds = [42, 123, 2026]`，依序跑完以下 **10 組對照**，輸出 Mean $\pm$ Std 至 `outputs/results/{exp_name}_summary.csv` 與 `.md`（並存逐軸承預測軌跡 `.npz` 供繪圖）：
    1. `Source-Only`
    2. `BN-adapt`
    3. `Feature Restoration (FR)`
    4. `SSA (Online RUL)`
    5. `TA-SSA v1`
    6. `w/o Gate`
    7. `w/o Healthy Anchor`
    8. `Hard Gate`
    9. `w/o Frozen Monitor`
    10. `KL Divergence (w/o W2)`
- [ ] **7.2 實作繪圖腳本 (`scripts/05_plot_results.py`)**（同時輸出 300 DPI PNG 與向量 PDF 至 `outputs/figures/`）：
  - **圖 1（全壽命 RUL 預測對比）**：繪製 True RUL、Source-Only、SSA (Online RUL)、Hard Gate、TA-SSA，背景依 TA-SSA $\gamma_t$ 繪製三階段色帶（H: `#dbeafe`、$T [\hat\tau_L, \hat\tau_U]$: `#fef3c7`、D: `#ffe4e6`）。
  - **圖 2（長壽 vs. 短命軸承監控軌跡）**：上下雙圖呈現振動 RMS、$d_t$（$t < M_0$ 留白）、$\delta$ 與 $\gamma_t$。
  - **圖 3（消融量化對比長條圖）**：對比 10 組之 Macro-RMSE、`Health_MAE`、`Degrad_RMSE`、`Asymmetric_Score`。
  - **圖 4（超參數敏感度分析）**：在來源驗證或留一來源工況的 pseudo-target 上掃描 $k \in \lbrace 1.0, 1.5, 2.0, 3.0 \rbrace$、$c \in \lbrace 3.5, 4.0, 4.5, 5.5 \rbrace$、`tta.lr` $\in \lbrace 5\times 10^{-4}, 10^{-3}, 2\times 10^{-3}, 5\times 10^{-3} \rbrace$ 與 $Q \in \lbrace 32, 64, 128 \rbrace$。
- [ ] **7.3 執行 Task B（XJTU-SY 高負載外插）**：
  - 以 `configs/xjtu_load_extrap.yaml` 依序執行 `02_train_source.py` $\to$ `03_extract_stats.py` $\to$ `04_run_benchmark.py` $\to$ `05_plot_results.py`。
- [ ] **7.4 擴充第二主力資料集 PRONOSTIA (FEMTO-ST) 並執行 Task C**：
  - 人工下載完整全壽命版 PRONOSTIA 資料集（含 `Learning_set/` 與 `Full_Test_Set/`，參考 `https://github.com/wkzs111/phm-ieee-2012-data-challenge-dataset`）至 `data/raw/PRONOSTIA/`。
  - **PRONOSTIA 雙目錄掃描與 CSV 解析規格 (`src/datasets/pronostia.py`)**：
    - 遞迴掃描 `data/raw/PRONOSTIA/Learning_set/`（含 `Bearing1_1, 1_2, 2_1, 2_2, 3_1, 3_2`）與 `data/raw/PRONOSTIA/Full_Test_Set/`（含其餘 11 顆全壽命軸承），自動建立 `bearing_name -> folder_path` 映射表。
    - 僅讀取 `acc_*.csv` 檔案（排除 `temp_*.csv`），依檔名編號自然排序。
    - 檔案**無表頭（`header=None`）**、共 6 欄，水平與垂直振動位於**索引 `4` 與 `5`**（0-indexed）。
    - **混合分隔符自動處理**：檢查首行是否含分號 `;` 自動切換分隔符（`sep = ";" if ";" in first_line else ","`），正確解析如 `Bearing1_4` 等分號格式檔案。
    - 每檔長度 2,560 點（取樣率 25.6 kHz，每 10 秒 1 檔），每檔擷取前 `window_size = 2048` 點（`windows_per_file = 1`），FFT 輸出形狀為 `(2, 1024)`；未正規化張量與 1-indexed `file_idx` 快取至 `data/processed/pronostia_{input_type}.pt`。
  - 撰寫 `scripts/01b_verify_and_eda_pronostia.py`，驗證 17 顆全壽命軸承雙目錄檔案數與分隔符解析無誤，採相同 `fpt_consecutive_files` 連續越界防毛刺規則估算 1-indexed 檔案編號 $t_{\text{FPT}}$，產出 `configs/pronostia_fpt.yaml` 與 `outputs/figures/eda_pronostia_rms.png`，確認所有目標軸承滿足 $M_0 \times B < t_{\text{FPT}}$（以檔案編號計）。
  - 建立 `configs/pronostia_load_extrap.yaml`（**Task C：高負載突發退化外插**）：
    - Train：`Bearing1_1..1_6` (`1800 rpm / 4.0 kN`) + `Bearing2_1..2_6` (`1650 rpm / 4.2 kN`)
    - Source Val：`Bearing1_7` + `Bearing2_7`
    - Target Test：`Bearing3_1, Bearing3_2, Bearing3_3` (`1500 rpm / 5.0 kN`)
    - 覆寫 TTA 參數（適配 `Bearing3_3` 僅 434 檔長度）：`tta.batch_size: 8`（`Bearing3_3` 共 55 批）、`tta.init_batches_M0: 3`（24 檔約 4 分鐘）、`tta.queue_size_Q: 32`。
  - 依序執行 `02_train_source.py` $\to$ `03_extract_stats.py` $\to$ `04_run_benchmark.py` $\to$ `05_plot_results.py`。

#### 驗收標準
1. 完整產出 Task A（XJTU 高轉速外插）、Task B（XJTU 高負載外插）與 Task C（PRONOSTIA 高負載外插）三組 10 列對比成績表（CSV + Markdown）。
2. `outputs/figures/` 內四類論文圖表之 300 DPI PNG 與向量 PDF 皆已產出且無缺漏。
