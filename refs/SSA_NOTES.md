# SSA 對照組的實作依據

核對版本為 [kzkadc/regression-tta，c1c72f1](https://github.com/kzkadc/regression-tta/tree/c1c72f19b1018ad76d2e63897d53ea652228ac43)。來源模型由 `train_source.py` 訓練，`feature_stats.py` 在 eval 模式計算來源特徵均值與樣本共變異矩陣，再用 `eigh` 求基底。

| 項目 | 官方實作 | 本研究的 SSA (Online RUL) |
| --- | --- | --- |
| PCA | 依設定取最大 K 個特徵值，影像設定 K=100，California 為 5 | 來源軸承等權，預設 K=32，各方法共用來源統計 |
| 維度權重 | 回歸頭原始權重直接投影，範例設定為 1 + abs(wᵀv)，無單位化 | 使用相同權重定義 |
| 損失 | 兩個方向的一維 Gaussian KL 相加。設定的 1e-8 加在各方向的被除變異數，log 直接取原變異數。目標端使用 PyTorch 預設樣本變異數 | 單批一步，使用母體變異數與計畫中的變異數下界，末批不足兩筆時跳過更新 |
| BN 與 optimizer | SVHN、UTKFace 影像設定使用 train mode 及特徵 BN affine 的 Adam，lr=0.001。California 設定為 eval 且更新特徵提取器，lr=0.0001 | 影像設定是 1D BN 對照的起點。明列採用的 BN 模式、學習率與梯度裁切 |
| 串流與預測 | 影像設定打散批次，線上指標採更新前預測；另有適應完成後的離線評估 | 依時間順序、逐軸承重置、同一批更新後預測。若 BN 在 train mode，預測時須避免將同一批再次計入 running statistics |

正式對照亦包含 BN-adapt 和 FR。回歸版 FR 使用來源特徵及預測輸出的逐維直方圖，須在來源統計提取階段存好 bin 定義和機率，才能只靠來源摘要執行測試適應。[論文附錄 C.3](https://proceedings.iclr.cc/paper_files/paper/2025/file/c19c4def293b6a63db1ff27143dd4f10-Paper-Conference.pdf)
