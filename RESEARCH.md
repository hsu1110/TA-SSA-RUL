# TA-SSA 研究問題與候選方案

> 2026-12-10：此文件記錄尚未驗證的研究方向，不是 PLAN.md 的硬性實作規格。先完成 Task A 的來源模型、外部 baseline 與 TA-SSA v1，再依來源端分析決定候選方案是否升級為正式計畫。

## 1. 研究問題

- RQ1：在未知工況、無目標標籤、保序線上串流下，TTA 是否改善 RUL 預測？比較 Source-Only、BN-adapt、FR、SSA (Online RUL)。
- RQ2：健康期基準、漂移監控及門控是否能減少適應對退化資訊的干擾？比較 TA-SSA v1 與 baseline、消融組。
- RQ3（候選）：同階段對齊是否能在過渡期進一步校正工況偏移，而非將已退化特徵拉回健康分布？

## 2. 過渡期對齊的前置探索

目前 v1 的 H/T/D 是由線上門控權重估計，並不是物理退化標籤。來源 RUL 標籤仍採離線 FPT 的兩段式定義。v1 在 T 區仍對齊健康基準，只降低 Loss 權重。

先在來源訓練／驗證軸承上分析：
- 固定來源 PCA 下的 PC1/PC2 時序軌跡、各工況健康與退化特徵；必要時輔以同一套來源擬合的 UMAP。
- 每顆來源軸承使用同樣的 Frozen Monitor、初期基準、EMA 和漂移尺度，估計 H/T/D；與來源離線 FPT、RUL、RMS 比較，檢查相同漂移量是否對應相近退化程度。
- 統計每顆軸承及每個工況 T 階段的樣本數、覆蓋率、持續時間、均值及標準差；若直接跳過 T 或樣本不足，不得硬造 Transition Anchor。
- 量化健康到過渡的位移向量、跨工況方向相似度及階段間距離，不能只憑二維圖判斷。
- 過渡區間定義候選：相同監控規則（優先）、FPT 附近來源端窗口、來源 RUL 分段。最後一種不得用目標真實 RUL 選取 anchor。
- 所有設計及超參數選擇使用來源驗證或留一來源工況的 pseudo-target；正式目標資料的事後視覺化只用於報告，不回流調參。

## 3. TA-SSA v2：候選雙基準

| 階段 | v1 | v2 候選 |
|---|---|---|
| H | 健康基準 | 健康基準 |
| T | 健康基準、降低 Loss 權重 | 健康／過渡基準之平滑切換 |
| D | 限制或停止 | 限制或停止 |

- PCA、線性頭、前處理、來源 checkpoint 不變；離線保存 Healthy Anchor 與 Transition Anchor，兩者使用一致的等軸承統計規則。
- 僅使用凍結監控器與當前／歷史輸入估計階段；不能使用目標 FPT、RUL、失效時間。
- 硬切換雙基準可作初步參考；優先探索平滑加權：L = a_t [(1-q_t)L_H + q_t L_T]。q_t 控制基準選擇，a_t 控制適應強度；二者須明確分離。可由相同漂移訊號建立，但不可未經驗證直接沿用 v1 的 gamma 同時作兩種角色。
- H 以 L_H 為主，T 逐漸提高 L_T 權重，D 限制更新；具體 q_t、a_t 映射及停止門檻在來源驗證後鎖定。Loss 加權不等同 Adam 更新幅度，應記錄實際參數位移。
- FIFO 跨階段混合可能污染統計量；候選採階段切換清理、階段專屬佇列或依階段加權。先與同樣 queue 策略的 v1 比較，以隔離 anchor 的貢獻。
- 若來源 T 樣本不足、方向差異大或監控不可靠，回退 v1；暫不將完整退化期作單一 anchor，以免混合不同 RUL 程度。

## 4. 評估與啟動條件

先以來源端留工況模擬確認階段對應、樣本量及特徵結構合理，再決定實作 v2。v1/v2 比較須固定 checkpoint、seed、資料順序、更新預算、BN 模式，另外控制 queue 與門控差異。評估使用 Macro-RMSE、Health MAE、Degrad RMSE；如能預先建立共用離線過渡區間，再報告 Transition RMSE 與有效軸承數（無區間者 NA），不可用各方法自行偵測的 T 直接比較。先確認可行性，不預設 v2 必須勝過 v1。若 v2 成為最終方法，重新設計對應消融（例如去除 Transition Anchor）。

## 5. 其他候選方法

RSD：原論文提供 source-free 改寫思路，但目標單批 SVD 的秩與穩定性受小 batch 限制；待 BN-adapt、FR、SSA 完成後再評估。Prototype、VM、TTT、DANN 暫不列正式實作。後續亦應補充符合相同 source-free 線上 RUL 設定的代表性 PHM 文獻，避免僅與通用回歸 TTA 方法比較。

參考：Adachi et al., ICLR 2025, Test-Time Adaptation for Regression by Subspace Alignment（Figure 2、Appendix C.3、D.10）；[官方程式碼](https://github.com/kzkadc/regression-tta)。
