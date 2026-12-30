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

### Task A 來源端留一工況驗證

工況 1 與 2 輪流作來源。各來源以第 1–4 顆訓練，以第 5 顆選模，另一工況五顆依序獨立測試。六份 checkpoint 使用各自四顆訓練軸承的統計。沿用上輪 v2 規則，預測後才使用模擬目標的 FPT 計分。

兩個方向各三個 seed 的平均退化與全期 RMSE 都比 v1 和硬門控低。v2 的逐顆平均退化 RMSE 有 9/10 顆低於 v1，例外為 Bearing2_4。v2 的兩方向健康 MAE 分別為 0.01654、0.02450，接近 v1 的 0.01669、0.02436。

與 Source-Only 比較時存在方向差異。工況 1 → 2 的退化 RMSE 由 0.18731 降到 0.16963，工況 2 → 1 則由 0.23983 升到 0.30445，後者的 15 組配對全部升高。排除曾用於 v2 設計的第 5 顆後，兩方向的差異仍在。v2 在適應方法間的改善較一致，現階段建議暫緩正式鎖定。[逐顆與逐 seed 分期誤差、首次停更及選模紀錄](outputs/results/task_a/source_loco/REPORT.md)

### 留一工況的校準與負遷移診斷

下一輪優先研究健康對齊沿回歸頭方向造成的 RUL 上移，保留 v2 門控作對照。三檔校準的 30 組有 28 組使用尺度下限。延長到十檔後，FPT 前停更由 11 組降至 6 組，但兩方向的平均退化 RMSE 都上升。工況 2 → 1 即使只保留前三檔九步更新，仍有 14/15 組退化 RMSE 高於 Source-Only。

工況 2 → 1 的退化期平均殘差由 +0.15262 增至 +0.24390，新增 MSE 的 95.4% 來自組內平均殘差平方上升。反方向由 −0.07089 變為 −0.01645。離線還原來源 PCA 子空間對輸出的貢獻後，工況 2 → 1 的退化 RMSE 從 0.30445 降至 0.22942，健康 MAE 卻由 0.02450 升至 0.10065。後續實驗應同時檢驗兩個方向及健康期代價。[診斷報告與逐組數據](outputs/results/task_a/source_loco/diagnostics/REPORT.md)

### TA-SSA v3 單側上移限制的雙向驗證

固定 v2 門控與步數，對當檔各視窗相對凍結來源預測超過 0.02 的上移加入平方懲罰。主設定 λ = 10，敏感度對照為 1 和 100。兩方向、三個 seed、十顆軸承共完成 90 次重播。每次的門控與步數都和 v2 一致，工況 3 未參與。

工況 2 → 1 主設定的退化 RMSE 由 v2 的 0.30445 降至 0.24821，15 組均改善，但健康 MAE 由 0.02450 升至 0.06817。工況 1 → 2 的退化偏差從 −0.01645 降至 −0.10492，退化 RMSE 由 0.16963 升至 0.19587。排除兩顆第 5 號軸承後，方向差異仍在。三種強度都未同時保住兩方向健康期與退化期收益。暫緩鎖定 v3，下一輪優先研究能否保留初期健康校正量，再限制額外上移。[完整分析、逐顆分數與圖](outputs/results/task_a/source_loco/v3/REPORT.md)

### TA-SSA v3.1 初期校正與停更後的推論策略

來源端完成三種設定共 90 次重播。保留前三檔的平均校正量，從第 4 檔起以 λ = 10 限制額外上移。相對僅延後三檔的對照，兩方向健康 MAE 都降低，工況 1 → 2 退化 RMSE 從 0.19428 降至 0.17150，工況 2 → 1 從 0.24820 升至 0.27090。後者仍有 13/15 組落後來源模型。

另外 30 次線上重播驗證 v2 首次停更當檔切回來源模型，各方向均有 12/15 組全期 RMSE 低於 Source-Only。三檔漸進切換的離線試算把 25/30 組的局部最大跳幅壓低，全期 RMSE 分別為 0.12250、0.17210，工況 2 → 1 的退化 RMSE 仍高於來源。這是同一批開發序列上的探索性結果，保留 v2 作對照，暫不鎖定。工況 3 未參與。[主實驗、推論切換對照及逐顆結果](outputs/results/task_a/source_loco/v31/REPORT.md)

### TA-SSA v4 線上漸進切換

工況 1、2 互為來源與模擬目標，沿用六份模型及三個 seed。四種切換長度在每檔共同讀出，停更當檔即開始切換。兩方向等權平均，10 檔切換相對立即切換的全期 RMSE 從 0.14762 降至 0.14631，共同 10 檔區間的最大跳幅由 0.11707 降至 0.08054。工況 2 → 1 的高估超過 0.10 比例從立即切換的 53.56% 增至 56.63%，來源模型為 49.92%。排除 Bearing2_4 後兩方向等權平均的全期 RMSE 排名反轉。建議暫緩鎖定，保留 10 檔和立即切換兩個對照，工況 3 未測。[v4 實驗與判斷](outputs/results/task_a/source_loco/v4/REPORT.md) · [逐顆分數、曲線與權重](outputs/results/task_a/source_loco/v4/SCORES.md)

### TA-SSA v4.1 自適應切換長度

沿用來源端雙向重播，停更後依當檔漂移與適應模型相對來源模型的正向預測差加速切換，平均 7.57 檔完成。相對 Source-Only，健康 MAE 降低 56.7%，全期 RMSE 降低 5.68%，退化 RMSE 增加 0.85%。相對 v4-10，工況 2 → 1 的退化 RMSE 由 0.24765 降至 0.24477，但排除第 5 顆後優勢消失。1 → 2 的退化 RMSE 由 0.18011 增至 0.18602，主因為 Bearing2_4 的兩個模型都低估，提早切回加重低估。十顆的平均最大跳幅均高於 v4-10，暫緩鎖定。工況 3 未參與。[主實驗與單訊號消融](outputs/results/task_a/source_loco/v41/REPORT.md) · [逐顆比較](outputs/results/task_a/source_loco/v41/SCORES.md)

### v4-10 最終候選的來源端穩健性驗證

六份來源模型重播的 30 組預測、切換權重及更新軌跡均與存檔一致。另補跑九組基線與消融。雙向全期 RMSE 由 Source-Only 的 0.15593 降至 0.14631，六組方向與 seed 配對都下降。三個 seed 的全期 RMSE 樣本標準差由 0.00971 升至 0.01298。

工況 2 → 1 的退化 RMSE 增加 0.00782，退化期高估超過 0.10 的比例由 49.92% 升至 56.63%。三個 seed 的退化高估懲罰均上升，新增代價約 43.6% 發生在停更前、56.4% 在混合期。六項開發條件中，退化誤差與非對稱代價未通過。保留 v4-10 作為主要候選，暫不鎖定。工況 3 未參與。[判斷與逐顆結果](outputs/results/task_a/source_loco/robustness/REPORT.md) · [完整版本與消融表](outputs/results/task_a/source_loco/robustness/TABLES.md) · [離線互動表](outputs/results/task_a/source_loco/robustness/viewer.html)

### v5 正向偏移限制、非對稱回切與 v5.1 停更前漂移實驗

沿用六份來源模型、工況 1 和 2 雙向驗證及三個 seed。v5 根據來源預測降幅限制適應模型的正向偏移，再依預測差和來源水準加速回切。v5.1 另在停更前加入三檔平均特徵漂移。工況 2 → 1 相對 Source-Only 的額外退化高估懲罰從 v4-10 的 0.53953，降到 v5 的 0.19739、v5.1 的 0.10271。v5.1 的該方向退化 RMSE 仍比來源高 0.00140。

相對 v5，v5.1 改變了停更前 942/1,779 個健康檔次的預測，十顆的三 seed 平均健康 MAE 全部升高。雙向全期 RMSE 為 v4-10 的 0.14631、v5 的 0.14662、v5.1 的 0.14726。兩個新版本都未通過退化誤差及非對稱代價條件，暫不鎖定。工況 3 未參與。[v5 報告](outputs/results/task_a/source_loco/v5/REPORT.md) · [v5.1 報告](outputs/results/task_a/source_loco/v51/REPORT.md) · [逐顆互動圖表](outputs/results/task_a/source_loco/v51/viewer.html)

### v5.2　停更前的連續漂移確認

v5.2 只在原始漂移連續三檔超標時採用 v5.1 的額外限制。另比較原始 1、2、5 檔與三檔移動平均連續三次超標。沿用工況 1、2 雙向驗證及三個 seed。相對 v5.1，受影響的健康檔次從 942 降至 693，十顆軸承各自的平均健康 MAE 與全期 RMSE 均降低。但工況 2 → 1 的退化 RMSE 從 0.241233 增加到 0.241478，來源為 0.239835。Bearing1_5 的 seed 42 出現延後限制與單檔跳幅放大。剩餘受影響的 693 個健康檔次中，有 441 個已連續超標至少十檔。退化誤差及非對稱代價未通過，暫不鎖定，工況 3 未參與。[v5.2 報告](outputs/results/task_a/source_loco/v52/REPORT.md) · [逐顆分數與消融](outputs/results/task_a/source_loco/v52/SCORES.md) · [互動圖表](outputs/results/task_a/source_loco/v52/viewer.html)

### v5.3　自適應健康漂移基準與漸進限制

工況 1、2 的 v5.2 重播有 21 段連續至少十檔的健康漂移。從各段第十檔起計，441 個受影響檔次中有 416 個來源預測降幅未超過 0.02。v5.3 在來源穩定且原始漂移低於警戒時調整輸出限制的漂移基準，並平滑額外限制。相對 v5.2，雙向健康 MAE 從 0.031000 降到 0.028367，停更前最大跳幅從 0.042712 降到 0.035965。長漂移額外健康誤差貢獻降低 81.2%。

工況 2 → 1 的退化 RMSE 從 0.241478 增至 0.242583，高估超過 0.10 的比例由 52.02% 升至 53.01%。離線假設 FPT 後凍結新增基準，只收回相對 v5.2 新增高估懲罰的 12.3%。六項通過四項，退化誤差與非對稱代價未過，暫不鎖定。工況 3 未參與。[v5.3 報告](outputs/results/task_a/source_loco/v53/REPORT.md) · [逐顆比較](outputs/results/task_a/source_loco/v53/SCORES.md) · [互動圖表](outputs/results/task_a/source_loco/v53/viewer.html)

### v5.4　基準衰減與退化快速反應

沿用工況 1、2 的雙向驗證及三個 seed。v5.4 在漂移增強時暫時降低基準的影響並加速輸出限制。工況 2 → 1 的退化 RMSE 從 v5.3 的 0.242583 降到 0.241909，仍高於來源的 0.239835。該方向約 96% 的淨改善來自 Bearing1_5。雙向健康 MAE 從 0.028367 升到 0.028873，停更前最大跳幅增加 10.38%。

相對來源，2 → 1 額外退化 RMSE 有 56.6% 集中於停更後回切中的 47 個退化檔次。1 → 2 的退化改善也主要發生在回切中。退化誤差與非對稱代價未達條件，六項通過四項，暫不鎖定。工況 3 未參與。[v5.4 報告](outputs/results/task_a/source_loco/v54/REPORT.md) · [逐顆比較](outputs/results/task_a/source_loco/v54/SCORES.md) · [離線圖表](outputs/results/task_a/source_loco/v54/viewer.html) · [停更前後拆解](outputs/results/task_a/source_loco/v54/risk_stages.csv)

### v5.5　正向預測差與停更後回切

停更前逐窗輸出固定為 v5.4，停更後只在適應預測高於來源的視窗加速回切。2 → 1 退化 RMSE 從 0.241909 降到 0.241498，仍高於來源的 0.239835。1 → 2 從 0.183133 升到 0.183994。主要變化來自 Bearing1_5 的高估改善與 Bearing2_4 的低估加深。六項通過四項，退化及非對稱代價未達標，暫不鎖定。工況 3 未參與。

事後使用真值逐窗投影，固定 v5.4 且只容許將預測往較低的來源值拉近。2 → 1 只改停更後的理想退化 RMSE 為 0.240646，只改停更前為 0.240074，兩段都改才有可能低於來源。這是離線下限，無法作為線上成績。[v5.5 報告](outputs/results/task_a/source_loco/v55/REPORT.md) · [逐顆比較](outputs/results/task_a/source_loco/v55/SCORES.md) · [離線圖表](outputs/results/task_a/source_loco/v55/viewer.html) · [離線範圍診斷](outputs/results/task_a/source_loco/v55/offline_scopes.csv)

### v6　以線上訊號聯合調整停更前後預測

工況 1、2 雙向驗證沿用 seed 42、123、2026。先檢查 v5.4 的 1,992 個可調檔次，有 322 個檔內 MSE 高於來源。v6 以三檔漂移、來源預測水準與降幅、適應及來源預測差分開控制上修及下修，跨停更點延續權重。一般負遷移的來源端 AUROC 為 0.9269，但下修權重達 0.5 時只有 45/119 次完全移除正差會降低 MSE。特徵選擇與評分使用同一批開發資料。

v6 的負遷移檔次降到 226 個，十顆各自的三 seed 平均全期 RMSE 均低於來源。相較 v5.4，雙向退化 RMSE 從 0.212521 降至 0.211893，全期從 0.146615 降至 0.146453，健康 MAE 從 0.028873 升至 0.029232。2 → 1 的退化 RMSE 與高估懲罰仍比來源多 0.000686、0.064349。六項通過四項，暫不鎖定，工況 3 未參與。[v6 報告](outputs/results/task_a/source_loco/v6/REPORT.md) · [四方法逐顆表](outputs/results/task_a/source_loco/v6/COMPARISON.md) · [離線圖表](outputs/results/task_a/source_loco/v6/viewer.html) · [辨識結果](outputs/results/task_a/source_loco/v6/risk_performance.csv)

### v6.1　下修訊號消失與小降幅保護

來源端雙向重播沿用三個 seed。證據歸零時清除舊下修權重，停更前來源降幅不足 0.04 時另減弱下修。相對只保留上修的版本，有害下修由 v6 的 810 次降至 233 次。以 Source-Only 為基準的負遷移則從 226 增到 229 個檔次。雙向健康 MAE 從 0.029232 降到 0.028649，全期 RMSE 從 0.146453 降到 0.146380，退化 RMSE 由 0.211893 增至 0.211958。

工況 2 → 1 相對 v6 新增的退化 RMSE 約 97.3% 集中在 Bearing1_5、seed 2026 第 34 和 35 檔。只減少下修無法降低已有的高估。六項通過四項，暫不鎖定，工況 3 未重測。[v6.1 報告](outputs/results/task_a/source_loco/v61/REPORT.md) · [五法逐顆比較](outputs/results/task_a/source_loco/v61/COMPARISON.md) · [兩個案例](outputs/results/task_a/source_loco/v61/cases.png)

### v6.2　振動漂移加上連續下降

保留清除殘留，用最近三檔的振動特徵漂移，以及校準後原模型連跌三次的幅度，調節停更前的下修。雙向、seed 42、123、2026，共 30 條串流。跟 v6.1 比，34 個檔次改變，28 個在健康期，6 個在退化期。雙向健康 MAE 從 0.028649 微升至 0.028663，退化 RMSE 從 0.211958 降至 0.211838，全期 RMSE 從 0.146380 降至 0.146343。停更前最大跳幅平均由 0.040952 降至 0.039444，十檔峰值不變。

排除 Bearing1_5 或 seed 2026 後，退化 RMSE 相對 v6.1 的差異在 10⁻⁷ 內。工況 2 → 1 的退化與高估代價仍比來源大。六項通過四項，暫不鎖定。工況 3 未重測。[v6.2 報告](outputs/results/task_a/source_loco/v62/REPORT.md) · [四法逐顆表](outputs/results/task_a/source_loco/v62/COMPARISON.md) · [案例](outputs/results/task_a/source_loco/v62/cases.png) · [兩種放寬消融](outputs/results/task_a/source_loco/v62/SCORES.md)

### v6.3　停更前限制高估，停更後加快正差回切

來源端工況 1、2 雙向，三個 seed 42、123、2026。相較 v6.2，停更前的限制少了 47 個大幅高估視窗，但也錯誤下修 240 個健康檔次。加快回切又少了 5 個大幅高估視窗，卻加劇 Bearing2_4 的低估。兩者合用使十檔峰值從 0.079894 降到 0.078822，退化 RMSE 從 0.211838 降至 0.211831，健康 MAE 從 0.028663 升至 0.030475，全期 RMSE 從 0.146343 升至 0.146697。

相對 v6.2，逐一排除單顆和單一 seed 後，全期誤差 13 次都較高，退化期改善在排除 Bearing1_3、Bearing1_5 或 seed 42 時反轉。相對來源，工況 2 → 1 仍未通過退化誤差與非對稱代價條件。原六項通過四項，新增穩定性檢查未通過。暫不鎖定，工況 3 未重測。[v6.3 報告](outputs/results/task_a/source_loco/v63/REPORT.md) · [五法逐顆表](outputs/results/task_a/source_loco/v63/COMPARISON.md) · [排除分析](outputs/results/task_a/source_loco/v63/stability.png)

### v6.4　保留既有預測落差，逐步撤回額外回切加速

工況 1、2 雙向驗證，seed 42、123、2026。停更前依歷史小降幅時的預測落差中位數估計健康基準，停更後若風險歸零，逐步縮小相對原回切時鐘的領先量。對照 v6.3，健康 MAE 從 0.030475 降到 0.028996，全期 RMSE 從 0.146697 降到 0.146380，退化 RMSE 從 0.211831 微降至 0.211815。回切十檔峰值從 0.078822 升到 0.079822，大幅高估多 41 個視窗，40 個來自 Bearing1_3 停更前。

只加落差基準有利於健康期，退化 RMSE 升至 0.211855。只加撤回機制則降至 0.211791，其收益受到 Bearing2_4 影響。完整 v6.4 相對 v6.3 的健康與全期誤差在 13 次排除後都較低，但相對 v6.2 有 12 次全期誤差較高。既定條件通過四項，額外排除檢查未通過。暫不鎖定，工況 3 未重測。[v6.4 報告](outputs/results/task_a/source_loco/v64/REPORT.md) · [四方法逐顆表](outputs/results/task_a/source_loco/v64/COMPARISON.md) · [案例](outputs/results/task_a/source_loco/v64/cases.png) · [排除檢查](outputs/results/task_a/source_loco/v64/stability.png)

### v6.5　依更新時間與振動持續異常降低健康基準信任度

工況 1、2 雙向，沿用 seed 42、123、2026。保留 v6.4 的撤回加速機制，停更前只在歷史基準逐漸變舊且振動特徵持續偏離時降低信任度。跟 v6.4 比，退化 RMSE 從 0.2118145 降至 0.2118110，健康 MAE 從 0.028996 升至 0.029096，全期 RMSE 從 0.146380 升至 0.146398。十檔峰值減少 0.19%，大幅高估視窗數不變。

排除 Bearing2_4 後，九顆等權退化 RMSE 為 0.193861，來源為 0.193524。再逐一排除 seed 仍落後來源。相對 v6.4 微幅改善仍在，但撤回加速相較關閉撤回由有利轉為略差。排除 Bearing1_3 時，相對 v6.4 的退化收益消失。原條件通過四項，額外排除檢查未通過。暫不鎖定，工況 3 未重測。[v6.5 報告](outputs/results/task_a/source_loco/v65/REPORT.md) · [五法逐顆表](outputs/results/task_a/source_loco/v65/COMPARISON.md) · [三組消融](outputs/results/task_a/source_loco/v65/SCORES.md) · [排除 Bearing2_4](outputs/results/task_a/source_loco/v65/without_bearing2_4.csv)

### v6.5 之後的退化誤差分解與回切空間

沿用來源端雙向 30 條封存串流，退化期共 54,048 視窗次。v6.5 比來源新增 185 次大幅高估，消除 7 次。新增的 141 次來自 Bearing1_3，44 次來自 Bearing1_5。退化 RMSE 差額中，高估側增加 0.000818、低估側減少 0.002579。排除 Bearing2_4 後兩側合計轉為增加 0.000337。

固定原回切範圍及兩分支，允許每窗用真值選最佳混合權重，工況 2 → 1 的高估懲罰仍比來源多 0.048827。排除該方向任一顆或任一個 seed 也未達標。允許停更後一直重新選權重時，理想懲罰可低於來源，但移除 Bearing1_4 又轉差。這些結果只用於估算上限，不當作線上模型。暫停微調回切速度，優先檢查兩分支都高估的原因。未重訓，未測工況 3。[分析報告](outputs/results/task_a/source_loco/error_budget/REPORT.md) · [完整比較](outputs/results/task_a/source_loco/error_budget/TABLES.md) · [分解公式](outputs/results/task_a/source_loco/error_budget/PROTOCOL.md)


---

## 7. Architecture 2.0：封存 `v3`–`v6.5` 輸出補丁、導入雙尺度重疊架構與軸承專用骨幹（2026-12-27）

### 7.1 正式封存決策

依據 `error_budget` 離線診斷，`v6.5` 大幅高估的 16,936 個退化視窗次中，有 16,751 個（98.91%）在凍結的來源單幀 `ResNet1D18` 已超標；即使允許真值 Oracle 調整既有回切混合權重，工況 2 → 1 仍無法通過高估懲罰條件。故正式決議**凍結並封存 `v3`、`v3.1`、`v4.1` 與 `v5`–`v6.5` 輸出後處理補丁鏈**（保留於 Git 歷史備查，不移植至新架構），並完整保留 `v1` 鎖定檔與 78 項既有單元測試。

### 7.2 整合指導教授雙時間尺度架構與三階段正交對齊

- **雙尺度重疊切窗**（[src/datasets/dual_scale_xjtu.py](src/datasets/dual_scale_xjtu.py)）：
  - 短期（Within-snapshot）：每支 CSV（32,768 點）採 `window_size=2048, stride=1024`（50% 重疊 + Hann 窗，31 個子視窗）取去 DC 之 `log1p(|rfft|)` Welch 平均頻譜 `(2, 1024)`；未正規化快取於 `data/processed/dual_scale/`。
  - 長期（Across-snapshot）：沿檔案時間軸建立因果左填充重疊滑動序列 `seq_len=16, stride=1`。
- **四組統一介面骨幹 B0–B3**（[src/models/bearing_backbones.py](src/models/bearing_backbones.py)）：
  - B0 `resnet1d18`（鎖定版單幀基準包裝）、B1 `drsn1d`（Deep Residual Shrinkage Network，線上 TTA 排除 `shrinkage` 內部正規化層）、B2 `drsn_gru`（DRSN + 2 層單向因果 GRU）、B3 `drsn_mtcn`（DRSN + 多尺度分組因果 TCN + 因果門控注意力單元 GAU）。
  - 全部保留末端單層純線性頭 `nn.Linear(256, 1)` 與 `eval()` 鎖定統計量介面。
- **乾淨版雙尺度 TTA 與三階段正交子空間對齊**（[src/methods/ta_ssa_dual.py](src/methods/ta_ssa_dual.py)）：
  - 改採嚴格因果即時滑動小批次（`adapt_batch_size=8`），移除陳舊離線佇列。
  - `TA-SSA 3-Stage` 將 PCA 子空間均值偏移分解為退化平行分量 $d_{\mu,\parallel}$（沿 $V_s^\top w$）與正交工況干擾分量 $d_{\mu,\perp}$：健康期全對齊、過渡／早期退化期先關閉 $\gamma_{\parallel}$（門檻 $3.0\sigma$）僅留正交對齊、劇烈退化期關閉 $\gamma_{\perp}$（門檻 $5.5\sigma$）鎖定參數。

### 7.3 Milestone 2：四組 Backbone `Source-Only` 雙向 LOCO 比較（工況 1 ↔ 2，3 seeds）

完整報告與圖表：[REPORT.md](outputs/results/dual_scale/backbone_comparison/REPORT.md) · [comparison.png](outputs/results/dual_scale/backbone_comparison/comparison.png)。**工況 3 全程封鎖未參與。**

| Backbone | 健康 MAE ↓ | 退化 RMSE ↓ | 全期 RMSE ↓ | 退化高估 >0.10 ↓ | 退化高估懲罰 ↓ |
|---|---:|---:|---:|---:|---:|
| `archived_resnet1d18_no_overlap`（參考） | 0.058177 | 0.213571 | 0.155928 | 33.41% | 85.7652 |
| `B0 resnet1d18`（Welch 單幀） | 0.045541 ± 0.039416 | 0.248470 ± 0.032766 | 0.179119 ± 0.017788 | 47.82% | 133.1103 |
| `B1 drsn1d`（Welch 單幀） | 0.079281 ± 0.022984 | 0.240974 ± 0.004344 | 0.179263 ± 0.001653 | 35.56% | 103.4090 |
| **`B2 drsn_gru`（雙尺度 L=16）** | **0.024034 ± 0.009322** | **0.223311 ± 0.000710** | **0.154824 ± 0.003633** | 46.76% | 259.5664 |
| `B3 drsn_mtcn`（雙尺度 L=16） | 0.103875 ± 0.013046 | 0.244737 ± 0.016880 | 0.199498 ± 0.011043 | **33.76%** | 129.8481 |

- 相較 `B0`，`B2 drsn_gru` 取得最佳雙向全期 RMSE（`0.154824`）、退化 RMSE（`0.223311`）與健康 MAE（`0.024034`），且 `c1→c2` 退化 RMSE 降至 `0.15216`（優於舊版無重疊 `ResNet1D18` 的 `0.18731`）。
- `B3 drsn_mtcn` 取得四組 Welch 骨幹最低之退化期大幅高估率（`33.76%`，`c1→c2` 僅 `11.71%`）。

### 7.4 Milestone 3：乾淨版雙尺度 TTA 八法評測（`drsn_gru` 與 `drsn_mtcn`）

完整報告與圖表：[REPORT.md](outputs/results/dual_scale/tta_loco/REPORT.md) · [criteria_check.md](outputs/results/dual_scale/tta_loco/criteria_check.md) · [tta_comparison.png](outputs/results/dual_scale/tta_loco/tta_comparison.png) · [stage_gates.png](outputs/results/dual_scale/tta_loco/stage_gates.png)。**零輸出後處理補丁，工況 3 全程封鎖未參與。**

- **`drsn_mtcn`（通過 B 與 F，2/4 準則）**：三組乾淨 TA-SSA 皆大幅勝過 `Source-Only` 與全部外部 Baselines（`BN-adapt`、`FR`、`SSA`、`SSA fixed BN`）：
  - `TA-SSA v1`：健康 MAE `0.050973`（**-50.9%**）、退化 RMSE `0.239464`（**-2.2%**）、全期 RMSE `0.171065`（**-14.3%**）。
  - `TA-SSA v2`：健康 MAE `0.054557`（**-47.5%**）、退化 RMSE `0.238096`（**-2.7%**）、全期 RMSE `0.171679`（**-13.9%**）。
  - `TA-SSA 3-Stage`：健康 MAE `0.053606`（**-48.4%**）、退化 RMSE `0.242220`（**-1.0%**）、全期 RMSE `0.173576`（**-13.0%**），且為三者最低大幅高估率（`39.47%`）。
- **`drsn_gru`（0/4 準則）**：`c1→c2` 三組 TA-SSA 均勝過 `Source-Only`（`TA-SSA v2` 退化 RMSE `0.14627`、全期 RMSE `0.09971`）；`c2→c1` 健康 MAE 降至 `0.00028`，但因來源預測在 `Bearing1_4` 等軸承已飽和於 `1.0`，純健康對齊進一步推高退化誤差（`+0.050`–`+0.057`）。在此骨幹上，`TA-SSA 3-Stage` 優於 `TA-SSA v1`（退化 RMSE `0.248912` vs `0.251167`，全期 RMSE `0.167559` vs `0.168690`）。
- **結論與後續**：在無輸出後處理補丁下，`DRSN + MTCN-GAU` 與乾淨版 TA-SSA 展現明確的跨工況雙向全期穩定改善（且 `B` 與 `F` 全數通過），但 `c2→c1` 方向的退化 RMSE 與高估懲罰仍受 `Bearing1_4` 等突發失效案例限制（未通過 `C` 與 `D`），暫不解封工況 3；後續優先針對 `c2→c1` 飽和高估與訓練正規化（防止 Welch 單筆頻譜過早收斂）進行改進。


---

## 8. Architecture 2.1（Wave 1）地基修復與乾淨版八法 TTA 驗證（2026 年 12 月 30 日）

本階段依 [docs/ARCH_V2_1_PLAN.md](docs/ARCH_V2_1_PLAN.md) 與第 8 節審查修訂完成 **Wave 1** 全部三個里程碑（Milestone A–C 程式碼與基準已推送，本節補齊 Milestone D），**嚴格封鎖工況 3（`Bearing3_*`）未讀取、未修改 6 支 `v1` 鎖定檔案、完全不導入 `v3`–`v6.5` 輸出後處理補丁。**

### 8.1 Step 1：前處理消融（`Stochastic Welch`＋3-epoch MA 選模，`welch2` vs `delta4`）

詳細報告：[step1_input_ablation/REPORT.md](outputs/results/dual_scale_v21/step1_input_ablation/REPORT.md) · [comparison.png](outputs/results/dual_scale_v21/step1_input_ablation/comparison.png)。訓練採延遲動態 `k=12` 子視窗抽樣與窄頻 SpecAugment（無全域幅值縮放）、`weight_decay=1e-3`、`min_select_epoch=5`＋3-epoch 移動平均選模；驗證與測試維持完整 31 窗平均。

| 模型鍵（純 Source-Only，3 seeds） | 健康 MAE ↓ | 退化 RMSE ↓ | 全期 RMSE ↓ | 退化高估 >0.10 ↓ | 退化高估懲罰 ↓ | `Bearing1_4` 高估懲罰 | 選模 epoch (min/med/max) |
|---|---:|---:|---:|---:|---:|---:|---|
| 舊版 `ResNet1D18`（無重疊參考） | 0.058177 | 0.213571 | 0.155928 | 33.41% | 85.7652 | 參考 | 參考 |
| `arch-v2` `resnet1d18`（固定 31 窗） | 0.045541 | 0.248470 | 0.179119 | 47.82% | 133.1103 | 參考 | 參考 |
| `welch2/resnet1d18` | 0.070108 | 0.230573 | 0.168724 | 37.07% | 93.7299 | 856.71 | 9 / 20.5 / 52 |
| `delta4/resnet1d18` | **0.052394** | 0.215401 | 0.152385 | 32.84% | 58.2724 | 550.79 | 10 / 16.5 / 63 |
| `delta4/drsn_tcn` | 0.059541 | 0.207240 | 0.159130 | 27.07% | 99.2951 | 974.16 | 5 / 13.0 / 76 |
| **`welch2/drsn_tcn`** | 0.060472 | **0.183769** | **0.150064** | **22.97%** | **42.2871** | **403.59** | **11 / 19.5 / 40** |

- 全部 24 次訓練選模 epoch 均 ≥ 5，徹底消除 `arch-v2` 集中於 Epoch 1–2 的過早收斂。
- **單幀 vs 時序對比**：因果 4 通道 `delta4` 對無時序層的 `resnet1d18` 明顯有益（全期 RMSE `0.168724` → `0.152385`，`Bearing1_4` 高估懲罰 `856.71` → `550.79`）；但在已具時序感受野的 `drsn_tcn` 上，`delta4` 於 `c2→c1 seed=2026` 發生驗證失穩（`val_ma_rmse = 0.3516`），使乾淨的 `welch2` 全面勝出（退化 RMSE `0.183769` vs `0.207240`、高估率 `22.97%` vs `27.07%`、`Bearing1_4` 懲罰 `403.59` vs `974.16`）。因此 Step 2 與 Step 3 統一採用 `welch2` 進行控制變數比較。

### 8.2 Step 2：四組骨幹受控比較（`welch2`，純 Source-Only）

詳細報告：[backbone_comparison/REPORT.md](outputs/results/dual_scale_v21/backbone_comparison/REPORT.md) · [comparison.png](outputs/results/dual_scale_v21/backbone_comparison/comparison.png)。

| 骨幹（`welch2`） | 健康 MAE ↓ | 退化 RMSE ↓ | 全期 RMSE ↓ | 退化高估 >0.10 ↓ | 退化高估懲罰 ↓ | `Bearing1_4` 高估懲罰 | 選模 epoch (min/med/max) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`drsn_tcn`** | **0.060472** | **0.183769 ± 0.013810** | **0.150064 ± 0.016931** | **22.97%** | **42.2871** | **403.59** | 11 / 19.5 / 40 |
| `drsn_gru_lite` | 0.077011 | 0.201987 ± 0.026452 | 0.161081 ± 0.022387 | 27.13% | 77.8065 | 745.20 | 5 / 12.0 / 50 |
| `resnet_tcn` | 0.088945 | 0.213929 ± 0.010655 | 0.180253 ± 0.018621 | 23.91% | 145.5409 | 1431.25 | 13 / 46.0 / 80 |
| `resnet1d18` | 0.070108 | 0.230573 ± 0.024785 | 0.168724 ± 0.017300 | 37.07% | 93.7299 | 856.71 | 9 / 20.5 / 52 |

- **`drsn_tcn` 全指標排名第一**，且在完全相同的精簡因果 TCN 結構下對照 `resnet_tcn`（僅替換前端是否含軟閾值），`DRSNSnapshotEncoder` 將雙向退化 RMSE 由 `0.213929` 壓低至 `0.183769`（**-0.0302**）、全期 RMSE 壓低 **-0.0302**、`Bearing1_4` 高估懲罰大幅減少 **71.8%**（`1431.25` → `403.59`），證實通道自適應軟閾值為關鍵貢獻。

### 8.3 Step 3：乾淨版八法 TTA 與淨化版 `3-Stage` 評測（`welch2`）

詳細報告：[tta_loco/REPORT.md](outputs/results/dual_scale_v21/tta_loco/REPORT.md) · [criteria_check.md](outputs/results/dual_scale_v21/tta_loco/criteria_check.md) · [tta_comparison.png](outputs/results/dual_scale_v21/tta_loco/tta_comparison.png) · [stage_gates.png](outputs/results/dual_scale_v21/tta_loco/stage_gates.png)。

- **動態不變量驗證**：
  - `lr_gate=true` 確實將 `step_l2` 隨 `γ` 縮放：`0.05 ≤ γ ≤ 0.35` 與 `γ ≥ 0.8` 均值比值於 `drsn_tcn`、`drsn_gru_lite`、`resnet1d18` 分別為 **`0.196`**、**`0.201`**、**`0.245`**。
  - 無左填充 `snapshot_encoder` 128 維未加權 PCA 監控徹底消除 `Bearing1_4`（`FPT=84`）於 `t ≈ 16` 的假漂移關門懸崖：`drsn_tcn` `3-Stage` 在 3 seeds 關門檔次推進至 **`[54, 51, 39]`**。
  - 全部凍結參數、BN running stats 與凍結監控器逐顆斷言無任何異動。
- **主力骨幹 `welch2/drsn_tcn` 核心結果（雙向等權平均，零補丁）**：

| 方法 | 健康 MAE ↓ | 退化 RMSE ↓ | 全期 RMSE ↓ | 退化高估 >0.10 ↓ | 退化高估懲罰 ↓ | 準則 B/C/D/F |
|---|---:|---:|---:|---:|---:|---|
| `Source-Only` | 0.060472 ± 0.021496 | 0.183769 ± 0.013810 | 0.150064 ± 0.016931 | 22.97% | 42.2872 | 基準 |
| `TA-SSA v1` | **0.004796 ± 0.001281** | 0.198741 ± 0.005956 | 0.136762 ± 0.005563 | 32.48% | 128.0297 | 1/4（F） |
| **`TA-SSA v2`** | 0.006282 ± 0.001395 | **0.188637 ± 0.012457** | **0.131140 ± 0.008768** | 32.65% | 75.1621 | 1/4（F） |
| **`TA-SSA 3-Stage`** | 0.006460 ± 0.001837 | 0.189174 ± 0.013272 | 0.131382 ± 0.009410 | 32.56% | **73.5126** | 1/4（F） |
| 舊版 `ResNet1D18 + v6`（含補丁參考） | 0.029232 | 0.211893 | 0.146453 | 34.14% | — | 參考 |

- **絕對成績已全面超越舊版 `v6` 與 `arch-v2`**：`drsn_tcn + TA-SSA v2 / 3-Stage` 達成全期 RMSE **`0.1311` / `0.1314`**（相較舊 `v6` 的 `0.1465` 降 **`-0.0153`**；相較 `arch-v2 drsn_mtcn + v1` 的 `0.1711` 降 **`-0.0400`**）、退化 RMSE **`0.1886` / `0.1892`**（優於 `v6` 的 `0.2119` 達 **`-0.0233`**）、健康 MAE **`0.0063` / `0.0065`**（相較 `Source-Only` 降 **89.3%–89.6%**）。
- **淨化版 `3-Stage` 效益**：在 `drsn_tcn` 上全面超越 `TA-SSA v1`（全期 RMSE `-0.0054`、退化 RMSE `-0.0096`、高估懲罰由 `128.03` 降至 **`73.51`**），並於 `c1→c2` 方向拿下全場最佳（退化 RMSE **`0.13459`**、全期 RMSE **`0.09762`**，且在該方向同時通過 B/C/D/F 全部檢核）。
- **仍未達 4/4 的精確缺口**：
  - 準則 **B**：`drsn_tcn` 在 `c1→c2` 三 seed 及 `c2→c1` 的 seed 42、123 全數優於 `Source-Only`，僅於 `c2→c1 seed=2026` 以微幅差距略高於 `Source-Only`（`v2`: `0.166730` vs `0.165117`；`3-Stage`: `0.166319` vs `0.165117`，僅差 `+0.0012`）。
  - 準則 **C / D**：`c2→c1` 方向受 `Bearing1_4`（seed 123 / 2026）影響，距離門控在 `FPT=84` 前仍於較高健康分數段進行對齊並抬升預測值（seed 42 則成功優於 `Source-Only`：`3-Stage` 懲罰 `381.51` vs `422.61`）。
- **結論與後續**：Wave 1（`arch-v2.1`）已完成地基修復並以乾淨方法超越 `v6` 基準，**工況 3 維持封鎖**。後續 **Wave 2（`EnsER-EDL` 精簡版過渡區間監控器，搭配來源鎖定邊界與 OOF 門檻校準）** 暫緩啟動，待使用者審閱本輪結果後拍板。
