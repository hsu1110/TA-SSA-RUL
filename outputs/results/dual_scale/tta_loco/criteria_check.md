# Architecture 2.0 鎖定準則檢核（CRITERIA.md B / C / D / F）

## Backbone: `drsn_gru`

### TA-SSA v1（0/4 通過）
- [FAIL] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:-0.00143, c2_to_c1:+0.05714]
- [FAIL] D (Asymmetric & Over <= Src) [c1_to_c2.asymmetric_score:+0.2656, c1_to_c2.degrad_score:+0.8870, c1_to_c2.degrad_over:+1.7176, c2_to_c1.asymmetric_score:+12.5555, c2_to_c1.degrad_score:+27.0739, c2_to_c1.degrad_over:+27.1082]
- [FAIL] F (Leave-one-bearing-out Full RMSE < Src)

### TA-SSA v2（0/4 通過）
- [FAIL] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:-0.00589, c2_to_c1:+0.04972]
- [FAIL] D (Asymmetric & Over <= Src) [c1_to_c2.asymmetric_score:+0.1505, c1_to_c2.degrad_score:+0.4713, c1_to_c2.degrad_over:+1.3053, c2_to_c1.asymmetric_score:+8.6566, c2_to_c1.degrad_score:+19.5564, c2_to_c1.degrad_over:+19.5902]
- [FAIL] F (Leave-one-bearing-out Full RMSE < Src)

### TA-SSA 3-Stage（0/4 通過）
- [FAIL] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:-0.00374, c2_to_c1:+0.05494]
- [FAIL] D (Asymmetric & Over <= Src) [c1_to_c2.asymmetric_score:+0.2907, c1_to_c2.degrad_score:+0.7958, c1_to_c2.degrad_over:+1.6548, c2_to_c1.asymmetric_score:+11.2437, c2_to_c1.degrad_score:+24.7515, c2_to_c1.degrad_over:+24.7851]
- [FAIL] F (Leave-one-bearing-out Full RMSE < Src)

## Backbone: `drsn_mtcn`

### TA-SSA v1（2/4 通過）
- [PASS] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:-0.02408, c2_to_c1:+0.01354]
- [FAIL] D (Asymmetric & Over <= Src) [c1_to_c2.degrad_over:+0.9003, c2_to_c1.asymmetric_score:+13.3318, c2_to_c1.degrad_score:+48.2469, c2_to_c1.degrad_over:+48.7633]
- [PASS] F (Leave-one-bearing-out Full RMSE < Src)

### TA-SSA v2（2/4 通過）
- [PASS] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:-0.02248, c2_to_c1:+0.00920]
- [FAIL] D (Asymmetric & Over <= Src) [c1_to_c2.degrad_over:+0.8491, c2_to_c1.asymmetric_score:+8.5127, c2_to_c1.degrad_score:+32.4421, c2_to_c1.degrad_over:+33.0013]
- [PASS] F (Leave-one-bearing-out Full RMSE < Src)

### TA-SSA 3-Stage（2/4 通過）
- [PASS] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:-0.02003, c2_to_c1:+0.01499]
- [FAIL] D (Asymmetric & Over <= Src) [c1_to_c2.degrad_over:+0.8645, c2_to_c1.asymmetric_score:+18.3988, c2_to_c1.degrad_score:+64.2752, c2_to_c1.degrad_over:+64.8112]
- [PASS] F (Leave-one-bearing-out Full RMSE < Src)

