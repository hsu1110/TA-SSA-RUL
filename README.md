# TA-SSA｜換了轉速和負載，還能估準軸承的剩餘壽命嗎？

**Task A 研究進度 · 2026 年 12 月 30 日**

**Architecture 2.1（Wave 1）進度（分支 `arch-v2-dual-scale`）｜完成 `Stochastic Welch` 前處理消融、精簡四骨幹比較與乾淨版八法 TTA／淨化版 `3-Stage` 評測。** 在**零輸出後處理補丁**與**工況 3 全程封鎖**下，主力骨幹 `welch2/drsn_tcn` 搭配 `TA-SSA v2` / `3-Stage` 取得雙向全期 RMSE **`0.131140` / `0.131382`**、退化 RMSE **`0.188637` / `0.189174`**、健康 MAE **`0.006282` / `0.006460`**（全面超越舊版 `ResNet1D18 + v6` 的 `0.146453 / 0.211893 / 0.029232` 與 `arch-v2 drsn_mtcn` 的 `0.171065 / 0.239464`）。`lr_gate` 與無左填充 `snapshot_encoder` 監控皆通過動態驗證；準則檢核目前通過 **1/4（F）**，僅因 `c2→c1` `Bearing1_4`（seed 123 / 2026）仍未達 C / D 且 seed 2026 全期 RMSE 差 `Source-Only` `0.0012`，暫緩解封工況 3 並待審閱後決定 Wave 2（`EnsER-EDL`）。[Step 1 消融報告](outputs/results/dual_scale_v21/step1_input_ablation/REPORT.md) · [Step 2 骨幹報告](outputs/results/dual_scale_v21/backbone_comparison/REPORT.md) · [Step 3 TTA 報告](outputs/results/dual_scale_v21/tta_loco/REPORT.md) · [準則檢核](outputs/results/dual_scale_v21/tta_loco/criteria_check.md) · [門控與步長圖](outputs/results/dual_scale_v21/tta_loco/stage_gates.png)

**Architecture 2.0 進度（2026 年 12 月 27 日｜分支 `arch-v2-dual-scale`）｜完成雙尺度重疊架構、四組軸承 Backbone（B0–B3）基準比較與乾淨版 TA-SSA／三階段正交對齊評測。** 已封存 `v3`–`v6.5` 輸出後處理補丁，保留 `v1` 鎖定檔與全套 98 項單元測試通過；**工況 3 全程封鎖未參與。** 在 `drsn_mtcn` 上，乾淨版 `TA-SSA v1` / `v2` / `3-Stage` 均大幅優於 `Source-Only` 與四組外部 Baselines（全期 RMSE 相較 `Source-Only` 降 **13.0%–14.3%**、健康 MAE 降 **47.5%–50.9%**、退化 RMSE 降 **1.0%–2.7%**），並通過跨 seed（B）與逐顆排除（F）檢核；但 `c2→c1` 退化期與高估懲罰（C、D）仍未達標，暫緩解封工況 3。[Backbone 比較報告](outputs/results/dual_scale/backbone_comparison/REPORT.md) · [Backbone 圖](outputs/results/dual_scale/backbone_comparison/comparison.png) · [雙尺度 TTA 報告](outputs/results/dual_scale/tta_loco/REPORT.md) · [準則檢核](outputs/results/dual_scale/tta_loco/criteria_check.md) · [三階段門控圖](outputs/results/dual_scale/tta_loco/stage_gates.png)

**封存紀錄（v1–v6.5）｜完成 v6.5 退化誤差分解與回切上限診斷。** 退化期整體改善主要來自減少低估。v6.5 大幅高估的 16,936 個視窗次中，16,751 個在來源模型已超標。若固定回切起訖及兩個模型，只調回切期間的混合權重，即使知道真值，工況 2 → 1 仍過不了高估懲罰條件。此為來源端離線診斷，工況 3 未參與。[本輪報告](outputs/results/task_a/source_loco/error_budget/REPORT.md) · [誤差分解](outputs/results/task_a/source_loco/error_budget/decomposition.png) · [逐顆改善上限](outputs/results/task_a/source_loco/error_budget/limits.png) · [實際與理想分數表](outputs/results/task_a/source_loco/error_budget/TABLES.md)

**最近模型｜v6.5 已完成來源端雙向驗證，暫不鎖定。** 用距上次更新的檔數與振動持續異常程度調整健康落差基準。跟 v6.4 比，退化 RMSE 只降 0.00000353，大幅高估視窗數不變。排除 Bearing2_4 後，全期仍優於來源，退化誤差則高於來源。工況 3 未重測。[v6.5 報告](outputs/results/task_a/source_loco/v65/REPORT.md) · [排除 Bearing2_4](outputs/results/task_a/source_loco/v65/without_bearing2_4.png) · [五方法逐顆表](outputs/results/task_a/source_loco/v65/COMPARISON.md) · [排除分析](outputs/results/task_a/source_loco/v65/stability.png) · [下載離線圖表](https://github.com/hsu1110/TA-SSA-RUL/raw/refs/heads/main/outputs/results/task_a/source_loco/v65/viewer.html)

換了轉速或負載，健康軸承的振動也會改變。模型若把這種變化看成磨損，就會太早預測壽命快用完。可是，如果它一直把新振動當成正常現象，又可能低估真正的磨損。這份研究在找出模型該何時調整、何時停下，以及停下後該相信哪個預測。

**第一次看請先讀 [從量測到 v6 的圖解導讀](docs/BEGINNER_GUIDE.md)。準備上台可直接看 [三分鐘講稿與常見問答](docs/TALK.md)。**

![同一顆軸承在健康期和退化期的預測差異](docs/rul_example.png)

虛線是事後標出的參考壽命。第 18 檔，綠線比藍線更接近參考值。到了第 36 檔，兩條線都估得太高，藍線反而更準。這也是我們要把健康期和退化期分開計分的原因。

## 目前可以報告的結果

工況 1 和 2 輪流當訓練環境與模擬新環境。共 10 顆軸承，各重播 3 次。表中誤差愈小愈好，健康期看平均錯多少，退化與全期的分數會加重較大的錯誤。

| 方法 | 健康期 MAE | 退化期 RMSE | 全期 RMSE | 退化期高估超過 0.10 的比例 |
|---|---:|---:|---:|---:|
| 原模型 Source-Only | 0.058177 | 0.213571 | 0.155928 | 33.41% |
| v4-10 | 0.025007 | 0.213882 | 0.146309 | 36.76% |
| v5.4 | 0.028873 | 0.212521 | 0.146615 | 34.70% |
| v5.5 | 0.029001 | 0.212746 | 0.146796 | 34.55% |
| **v6** | **0.029232** | **0.211893** | **0.146453** | **34.14%** |
| v6.1 | 0.028649 | 0.211958 | 0.146380 | 34.31% |
| v6.2 | 0.028663 | 0.211838 | 0.146343 | 34.16% |
| v6.3 | 0.030475 | 0.211831 | 0.146697 | 34.01% |
| v6.4 | 0.028996 | 0.211815 | 0.146380 | 34.11% |
| v6.5 | 0.029096 | 0.211811 | 0.146398 | 34.11% |

- v6 相較原模型，健康期誤差減少 **49.75%**，退化期減少 **0.79%**，全期減少 **6.08%**。十顆軸承各自的三次平均全期誤差都降低。
- v4-10 的全期誤差略小，v6 的退化誤差及大幅高估比例較低。若只看全期排名，會漏掉這項差別。
- **v6 暫不定案。** 六項條件通過四項。用工況 2 訓練、工況 1 驗證時，退化誤差及高估代價仍高於原模型。
- **先前 v1 已測過工況 3。** 上表是反覆用於開發的工況 1、2 結果。v6 尚未在工況 3 評估，不能把 6.08% 當作工況 3 成績。

## 從公司電腦查資料

| 想看什麼 | 直接開啟 |
|---|---|
| 為什麼從 v1 一直改到 v6 | [初學者導讀](docs/BEGINNER_GUIDE.md) · [實驗紀錄](DISCUSSION.md) |
| 報告時怎麼說、老師可能問什麼 | [口頭講稿與問答](docs/TALK.md) |
| 最新五方法逐顆成績及消融 | [v6.5 逐顆比較](outputs/results/task_a/source_loco/v65/COMPARISON.md) · [消融表](outputs/results/task_a/source_loco/v65/SCORES.md) · [各 seed CSV](outputs/results/task_a/source_loco/v65/per_seed.csv) |
| 保留既有落差與撤回加速 | [v6.4 報告](outputs/results/task_a/source_loco/v64/REPORT.md) · [兩個案例](outputs/results/task_a/source_loco/v64/cases.png) |
| 降低高估與加快回切的代價 | [v6.3 報告](outputs/results/task_a/source_loco/v63/REPORT.md) · [排除分析](outputs/results/task_a/source_loco/v63/stability.png) |
| 漂移和連跌能否辨識退化 | [v6.2 報告](outputs/results/task_a/source_loco/v62/REPORT.md) · [兩個案例](outputs/results/task_a/source_loco/v62/cases.png) |
| 上一輪如何保護健康期 | [v6.1 報告](outputs/results/task_a/source_loco/v61/REPORT.md) · [v6.1 逐顆比較](outputs/results/task_a/source_loco/v61/COMPARISON.md) |
| 為什麼保留 v6 但還不定案 | [v6 分析](outputs/results/task_a/source_loco/v6/REPORT.md) · [六項標準](outputs/results/task_a/source_loco/robustness/CRITERIA.md) |
| 所有對照實驗與每次重播 | [v1 至 v4.1](outputs/results/task_a/source_loco/robustness/TABLES.md) · [v6 與消融](outputs/results/task_a/source_loco/v6/SCORES.md) · [逐次 CSV](outputs/results/task_a/source_loco/v6/per_seed.csv) |
| 早期工況 3 正式結果 | [v1 六法比較](outputs/results/task_a/condition3_v1/REPORT.md) · [五組消融](outputs/results/task_a/condition3_ablation/REPORT.md) |

上面 Markdown 和圖片可直接在 GitHub 閱讀。要展開每個 seed 的曲線與表格，請[下載 v6 離線圖表](https://github.com/hsu1110/TA-SSA-RUL/raw/refs/heads/main/outputs/results/task_a/source_loco/v6/viewer.html)，用瀏覽器開啟下載的 HTML。若顯示程式碼，可從[檔案頁](outputs/results/task_a/source_loco/v6/viewer.html)選 Download raw file。閱讀成果不需安裝 Python。

## 研究與重現

TA-SSA 全名為 Transition-Aware Significant-Subspace Alignment。此處研究的是依退化狀態調整特徵對齊和壽命預測的方法。[原始計畫](PLAN.md) 和 [候選構想](RESEARCH.md) 保留早期設計，實際執行內容以各版本報告與程式為準。

公開內容包含分析、程式、測試、彙整數據和圖表。原始振動檔、模型權重、處理快取與本機暫存未隨本次同步。重新跑完整實驗需要在本機備妥這些輸入，詳見 [v6 重現步驟](outputs/results/task_a/source_loco/v6/REPORT.md)。兩張入門圖可透過 [繪圖腳本](scripts/61_plot_briefing.py) 用已公開的表格重建。
