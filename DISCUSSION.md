# 研究討論與待驗證事項

> 2026-12-10 整理。此檔為會議及研究待辦，不代表已修改核心演算法。

## 1. 單次突發偏移與永久誤判

情境：仍健康的軸承因瞬間振動或量測干擾出現單批異常，之後回復正常。現行 Hard Gate 在 EMA 漂移超過門檻後永久停止；Soft Gate 採歷史最小 gamma，可能永久降低 Loss 權重。EMA 只能平滑，極大的單次異常仍可能造成多批越界。

候選：
- 連續 N 批越界才確認永久狀態（2、3、5 批僅候選）。
- 分開暫停更新與永久鎖定；對可疑異常批次暫停更新，恢復正常後可恢復暫停前狀態，確認持續漂移才鎖定。
- 使用原始漂移與 EMA 的聯合判斷，或其他 robust detector，避免單點經 EMA 拖尾被當成持續偏移。

驗證：來源驗證串流注入單次與短暫異常（控制幅度、位置）、觀察正常持續退化、比較誤觸發率、偵測延遲、RUL 誤差及 gamma/更新量。固定污染注入規則與種子，勿根據正式目標結果調參。先保留 v1，未完成驗證不直接修改門控。

## 2. Adam 與 Soft Gate

gamma 乘上 Loss 不保證參數更新量等比例縮小。先記錄每步 BN affine 更新範數、梯度範數、gamma、LR；若無法有效限制更新，再獨立比較 gamma 調節 LR 或最終參數更新量。不要同時更換 anchor、門控與 optimizer。

## 3. Hard Gate 比較

現行 3σ 停止點與 Soft Gate 4.5σ 中心不一致。正式形式比較採同中心 4.5σ，原 3σ 保留為候選敏感度設定；相同中心仍不保證相同適應預算，需報告有效更新數及累積更新量。永久停止後仍以當前模型持續推論。

## 4. FIFO 與初期更新預算

SSA 原版改寫是單批、每批一步；v1 使用歷史特徵與初期三步。需做控制變數診斷，避免把 queue 或更新預算的效果歸因於門控與健康基準。舊特徵由歷史參數提取，可能存在 representation staleness，先量化再決定是否改。

## 5. 會議決策（本次計畫更新）

- 移除 Fixed-Window Short/Long 正式實驗。
- 加入 BN-adapt、FR、w/o Healthy Anchor；正式 v1 實驗為 4 個 baseline + 1 個主方法 + 5 個消融／機制比較。
- 過渡期對齊列為候選 v2，見 RESEARCH.md。先做來源端特徵探索，不把未驗證方案直接寫成必須實作的演算法。
- 目前 RUL 標籤維持兩段式，FPT 為離線估計而非物理真值。

## 6. Task A 啟動紀錄與論文主張範圍

Task A 保留工況 3 的五顆軸承，適合檢驗較高轉速、較低負載這個未見工況下的整體轉移效果。三個 XJTU-SY 工況的轉速與負載一起變動，Task A、B 均無法單獨識別其中一者的因果效果。每個 seed 先逐軸承算指標，再對軸承等權平均；比較方法時保留同顆軸承、同一 seed 的配對差值。16 個同檔視窗共享訊號來源和 RUL 標籤，不能當成 16 個獨立軸承。

### 首次來源端試驗

使用 Task A 訓練軸承 Bearing1_1 的完整 123 檔，每分鐘量測 1.28 秒雙通道振動。逐檔依數字編號檢查樣本數與通道，非重疊切成 16 個 2,048 點視窗，取 log1p 幅值頻譜並去除 DC。共 1,968 個視窗，每檔輸出形狀為 (16, 2, 1024)，全數通過有限值檢查。

本次試驗固定以前 20 檔分別估計各通道 RMS 的平均值及母體標準差，從第 21 檔起尋找同一通道連續五檔高於平均值加三個標準差的首檔。水平通道在第 70–74 檔符合條件，離線標記為第 70 檔，最早可在第 74 檔確認。依專案兩段式標籤，第 1–70 檔為平台段，第 71–123 檔為遞減段。前 20 檔與通道合併方式都是這次先導試驗的選擇，須用其餘來源軸承檢查後再固定正式標籤規則。

資料取自 [XJTU-SY 官方資料說明](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets) 所述資料集的[公開鏡像第一個分卷](https://huggingface.co/datasets/DavidNguyen/XJTU-SY_Bearing_Datasets/blob/274226336036cd8deb2c40b4ba323af2d11a7290/Data/XJTU-SY_Bearing_Datasets.part01.rar)。本次下載該分卷前 83,886,080 bytes（SHA-256 `a9712c0ee15d607b3c12dd7e3fe0941951dbbcda7dbdef73aa7971a0694a33ed`），完整擷取其中 Bearing1_1 的 1.csv 至 123.csv。將此軸承置於 `data/raw/XJTU-SY/35Hz12kN/Bearing1_1/`，從專案根目錄執行 `python scripts/01_xjtu_source_pilot.py` 即可重算。[逐檔 RMS](outputs/results/pilot_bearing1_1/rms.csv) · [試驗摘要](outputs/results/pilot_bearing1_1/summary.json)

後續使用另外七顆來源訓練軸承檢查標記規則能否涵蓋持續退化，再以兩顆獨立來源驗證軸承選 Source-Only checkpoint。預先定義找不到連續越界時的缺值處理，並記錄每顆軸承的有效階段樣本數。正式目標工況保留至方法及超參數鎖定後評估。

### Task A 來源端複核

同一規則在八顆訓練軸承及兩顆來源驗證軸承均能標記 FPT。每顆在確認檔之後，至少一個通道的 RMS 持續越界。原始檔名均連續，2,182 檔的 CRC 已逐檔與資料分卷核對。若其他軸承無法得到連續五檔越界，稽核程式會保留缺值，訓練程式會指明該顆軸承並停止。

本次取用同一鏡像的前兩個 RAR 分卷。分卷 01 的 SHA-256 為 `c500657353f089a4ab50212ff4ddfc7b982729e92e2b127440c8ad881d80b968`，分卷 02 為 `4dfa6286a8e9c7cec1e925b347642349f36e27ab3f703c90d1d08977b7b4f61f`。[固定版本的資料分卷](https://huggingface.co/datasets/DavidNguyen/XJTU-SY_Bearing_Datasets/tree/274226336036cd8deb2c40b4ba323af2d11a7290/Data)

各顆的退化段長度相差很大。Bearing2_4 只有 11 個退化檔，階段平衡採樣會重複使用這些視窗。Bearing2_3 在第 128 檔出現持續偏移，約第 310 檔之後才出現更明顯的振幅上升。兩段式標籤在兩者之間已持續下降。解讀該顆的退化誤差時，應保留「首次持續越界」與物理退化速度的差異。[逐顆 FPT 曲線](outputs/results/task_a/source_fpt.png) · [訓練與驗證結果](outputs/results/task_a/SOURCE_ONLY.md)

三個 seed 均訓練 80 個 epoch，依兩顆來源驗證軸承等權的 Macro-RMSE，分別選出 seed 42 的第 24、seed 123 的第 36 與 seed 2026 的第 43 個 epoch。三次驗證 Macro-RMSE 為 0.0775 ± 0.0039（樣本標準差）。Bearing1_5、Bearing2_5 的退化期 RMSE 接近（0.0762、0.0768），健康期 MAE 則相差約一倍（0.0815、0.0390）。後續健康期對齊實驗可以直接用這三份來源 checkpoint 做配對比較。

### Task A 外部對照組的來源驗證

三份 checkpoint 重播兩顆來源驗證軸承。Source-Only 的逐檔平均預測與訓練後報告的最大絕對差為 1.5 × 10⁻⁷。BN-adapt、FR 與 SSA 的健康 MAE、退化 RMSE 在每個軸承與 seed 的配對中皆上升。只換成當批 BN 統計的 BN-adapt，健康 MAE 就分別增加 0.1961 與 0.2213。FR 在 Bearing2_5 的健康 MAE 低於 BN-adapt，但退化 RMSE 上升至 0.4189。

當批 16 個視窗都出自同一檔，處於相同壽命位置。目前結果顯示使用當批 BN 已足以使此設定的來源驗證誤差上升。FR 與 SSA 也使用當批 BN，因此單從這些結果無法將其誤差全部歸因於對齊損失。此比較仍限兩顆已用於選模的來源驗證軸承。[逐顆與逐 seed 結果](outputs/results/task_a/tta_validation/VALIDATION.md)

### TA-SSA v1 與固定來源 BN 的 SSA

Source-Only、固定來源 BN 的 SSA 與 TA-SSA v1 共用三份 checkpoint。兩顆軸承、三個 seed 的六組配對中，v1 的健康 MAE 均低於 Source-Only，退化 RMSE 與全期 RMSE 則均升高。與固定 BN 的 SSA 相比，v1 的平均健康與退化誤差在兩顆軸承均較低；Bearing1_5 的 seed 42 是退化 RMSE 的例外。v1 和 SSA 的健康基準、損失、佇列、更新步數與門控均有差異，本次比較無法獨立估計門控的貢獻。

依 seed 而定，Bearing1_5 從第 37 或 40 檔起停止更新（離線 FPT 30），Bearing2_5 從第 159、164 或 169 檔起停止（離線 FPT 122）。Bearing1_5 的 seed 42 在第 35 至 36 檔，γ 從 0.9138 降到 0.0671，但實際 BN 位移 L2 只從 0.0388 降至 0.0377；第 37 檔起為零。停止後仍使用已適應的參數持續推論。[逐顆報告與診斷圖](outputs/results/task_a/ta_ssa_v1_validation/VALIDATION.md)

### 只改變門控方式的來源驗證

三組保留相同健康基準、凍結的來源 BN 統計、FIFO、Adam 與初期更新步數。三種門控的健康 MAE 在 Bearing1_5 均約 0.0154，在 Bearing2_5 均約 0.0104。無門控組持續更新時，退化 RMSE 分別為 0.2532、0.5115；兩種門控的退化誤差均較低。此比較包含低於 0.001 時停止更新的效果。

兩種有門控的方法逐檔 γ 與更新步數完全相同。用 γ 調 Adam 學習率，兩顆軸承退化期的累計步長都比 v1 小，但退化 RMSE 只在 Bearing1_5 的三個 seed 一致下降（平均差 −0.0052）。Bearing2_5 有一個 seed 下降、兩個上升（平均差 +0.0029）。兩種門控的退化誤差仍高於既有 Source-Only。此結果支持使用門控限制持續健康對齊，尚不足以據此將 v1 全面替換為學習率門控。[消融表與更新曲線](outputs/results/task_a/gate_ablation/ABLATION.md)

### v1 健康基準、監控器與損失的單項消融

將健康基準換成全壽命基準，Bearing1_5、Bearing2_5 的健康 MAE 分別由 0.0154、0.0104 升至 0.1937、0.2202。退化 RMSE 在 Bearing1_5 降至 0.0995，在 Bearing2_5 升至 0.1530。健康期的改善依賴基準選擇；退化期的影響隨軸承而異。

在 Bearing2_5 上改用適應中編碼器監控，三個 seed 的最低 γ 分別為 0.9952、0.9311、0.9983，全部持續更新至第 339 檔。退化期平均累計步長從 v1 的 2.261 增至 14.082，退化 RMSE 由 0.1459 升至 0.5114，接近無門控的 0.5115。硬門控與軟門控共用 4.5σ 中心，硬門控的退化 RMSE 在 Bearing1_5 較低、在 Bearing2_5 較高。用對稱 KL 取代 W₂ 時，兩顆的平均退化 RMSE 均較 v1 高。這些結果僅支持在來源驗證串流上的機制判讀；工況 3 仍保留。[分期誤差、更新量與十組方法總表](outputs/results/task_a/mechanism_ablation/ABLATION.md)

### 鎖定 v1 後的 Task A 工況 3 正式測試

種子 42、123、2026 共用來源驗證選定的 checkpoint，各自使用配對的健康統計。六種方法在五顆軸承上共完成 90 組重播。資料來自[與來源端相同版本的六個分卷](https://huggingface.co/datasets/DavidNguyen/XJTU-SY_Bearing_Datasets/tree/274226336036cd8deb2c40b4ba323af2d11a7290/Data)，完整性核對涵蓋工況 3 全部 7,034 檔。測試前已提交[設定鎖](configs/task_a_v1_lock.json)。

五顆等權後，v1 的健康 MAE 為 0.0656，低於 Source-Only 的 0.1212。Bearing3_2 至 Bearing3_5 的 12 組配對均有健康期改善。退化 RMSE 則從 Source-Only 的 0.3775 升至 0.4021，全期 RMSE 分別為 0.3067、0.3076。六種方法中，SSA 的退化 RMSE 最低（0.3236），Source-Only 的全期 RMSE 最低。Bearing3_2 的健康 MAE 從 0.0734 降至 0.0112，退化 RMSE 卻從 0.4000 升至 0.5297。逐顆結果支持描述這個分期差異，整體優於 Source-Only 的假說未獲支持。

Bearing3_1 的離線 FPT 在第 24 檔，三個 seed 直到第 2414–2426 檔才首次停更。Bearing3_5 的 FPT 在第 32 檔，三個 seed 在第 9–11 檔便已停更，後續持續以當時的參數推論。以這套離線分期為參照，門控的停更時間可早於或晚於分界。[六法逐顆誤差、門控與實際更新量](outputs/results/task_a/condition3_v1/REPORT.md)

### Task A 工況 3 五組消融

按來源驗證時的五種單項變更，各重播五顆軸承及三個 seed。以下差值以消融組減去鎖定的 v1。三個 seed 共用相同的五條測試序列。[逐顆分期結果與配對差值](outputs/results/task_a/condition3_ablation/REPORT.md)

- **硬門控**的全期 RMSE 為 0.3002，三個 seed 的五顆平均都低於 v1 與 Source-Only。退化 RMSE 為 0.3915，低於 v1 的 0.4021，仍高於 Source-Only 的 0.3775。相對 v1，退化誤差在 Bearing3_1、3_2、3_4 下降，在 3_3、3_5 上升。
- **無門控**讓健康 MAE 降至 0.0396，改善主要來自 Bearing3_5。退化 RMSE 在全部 15 組配對都高於 v1 與 Source-Only，五顆平均較 v1 上升 0.12824。Bearing3_3 和 3_5 的增幅分別為 0.23064 和 0.26420。
- **全壽命基準**使 Bearing3_1、3_2、3_4 的退化 RMSE 都低於兩組對照，但五顆健康 MAE 都高於 v1。Bearing3_3 與 3_5 的退化 RMSE 分別比 v1 上升 0.36855、0.22543，抵銷其餘三顆的改善。
- **適應中監控器**在 Bearing3_1、3_2、3_4 的九次重播都持續更新至最後一檔，這三顆的平均退化 RMSE 各與無門控相差不到 0.0003。只有 Bearing3_5 的平均退化 RMSE 較 v1 低（−0.00180）。
- **對稱 KL**在各顆與 v1 共用相同的逐檔門控權重，平均退化 RMSE 增加 0.01368。只有 Bearing3_1 的退化 RMSE 下降，增幅最大的是 Bearing3_3（+0.04751）。

**Bearing3_2 敏感度分析。** 這顆的離線 FPT 為第 1230 檔。硬門控在第 1028–1130 檔停更，v1 在第 1759–2226 檔停更。三個 seed 的硬門控退化 RMSE 都低於 v1，平均下降 0.05152。事後只對其餘四顆等權平均時，硬門控相對 v1 的退化 RMSE 差從 −0.01060 縮至 −0.00037，全期 RMSE 差從 −0.00731 變成 +0.00002。正式結果包含全部五顆。這項消融同時改變門控權重與停更時間，無法從中單獨估計提前停更的效果。

### Task A 來源驗證的 TA-SSA v2 門控時機

本輪 v2 只調整停更時間，沿用 v1 單一健康基準與軟權重。當未平滑的平均半徑高於初始均值至少 4.5 個校準尺度，或連續三檔高出至少 3 個尺度，從當檔更新前永久停更。兩顆來源驗證軸承的歷史漂移軌跡參與規則設計，以下為開發驗證結果。RESEARCH.md 中的雙基準仍是獨立候選方向。

六組配對的健康 MAE 與 v1 一致。退化 RMSE 從 0.15443 降至 0.13719，仍高於 Source-Only 的 0.07652。Bearing2_5 的三個 seed 分別比 v1 提早 35、29、4 檔停更，退化 RMSE 降幅分別為 0.05233、0.01511、0.00945。只改門控時機能減少這兩顆軸承的退化期誤差，但各 seed 的停更時間差異仍大。[逐顆分數與實際更新量](outputs/results/task_a/timing_v2_validation/REPORT.md)
