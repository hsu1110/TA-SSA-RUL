# arch-v2.1 (welch2) 鎖定準則檢核（CRITERIA.md B / C / D / F）

## Backbone: `drsn_tcn`

### TA-SSA v1（1/4 通過）
- [FAIL] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:-0.01176, c2_to_c1:+0.04171]
- [FAIL] D (Asymmetric & Over <= Src) [c2_to_c1.asymmetric_score:+52.6798, c2_to_c1.degrad_score:+171.2728, c2_to_c1.degrad_over:+171.8793]
- [PASS] F (Leave-one-bearing-out Full RMSE < Src)

### TA-SSA v2（1/4 通過）
- [FAIL] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:-0.01772, c2_to_c1:+0.02746]
- [FAIL] D (Asymmetric & Over <= Src) [c2_to_c1.asymmetric_score:+19.5794, c2_to_c1.degrad_score:+65.4132, c2_to_c1.degrad_over:+65.9575]
- [PASS] F (Leave-one-bearing-out Full RMSE < Src)

### TA-SSA 3-Stage（1/4 通過）
- [FAIL] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:-0.01870, c2_to_c1:+0.02951]
- [FAIL] D (Asymmetric & Over <= Src) [c2_to_c1.asymmetric_score:+18.5831, c2_to_c1.degrad_score:+62.1383, c2_to_c1.degrad_over:+62.6860]
- [PASS] F (Leave-one-bearing-out Full RMSE < Src)

## Backbone: `drsn_gru_lite`

### TA-SSA v1（0/4 通過）
- [FAIL] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:-0.03827, c2_to_c1:+0.03581]
- [FAIL] D (Asymmetric & Over <= Src) [c1_to_c2.degrad_over:+0.5106, c2_to_c1.asymmetric_score:+19.7394, c2_to_c1.degrad_score:+63.5333, c2_to_c1.degrad_over:+63.8761]
- [FAIL] F (Leave-one-bearing-out Full RMSE < Src)

### TA-SSA v2（1/4 通過）
- [FAIL] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:-0.03238, c2_to_c1:+0.03374]
- [FAIL] D (Asymmetric & Over <= Src) [c1_to_c2.degrad_over:+0.9364, c2_to_c1.asymmetric_score:+9.9388, c2_to_c1.degrad_score:+32.0797, c2_to_c1.degrad_over:+32.4359]
- [PASS] F (Leave-one-bearing-out Full RMSE < Src)

### TA-SSA 3-Stage（1/4 通過）
- [FAIL] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:-0.03212, c2_to_c1:+0.03435]
- [FAIL] D (Asymmetric & Over <= Src) [c1_to_c2.degrad_over:+1.0216, c2_to_c1.asymmetric_score:+12.5547, c2_to_c1.degrad_score:+40.5292, c2_to_c1.degrad_over:+40.9097]
- [PASS] F (Leave-one-bearing-out Full RMSE < Src)

## Backbone: `resnet1d18`

### TA-SSA v1（0/4 通過）
- [FAIL] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:+0.01632, c2_to_c1:+0.01062]
- [FAIL] D (Asymmetric & Over <= Src) [c1_to_c2.asymmetric_score:+3.0624, c1_to_c2.degrad_score:+3.8520, c1_to_c2.degrad_over:+5.6741, c2_to_c1.asymmetric_score:+42.5874, c2_to_c1.degrad_score:+140.4230, c2_to_c1.degrad_over:+140.1573]
- [FAIL] F (Leave-one-bearing-out Full RMSE < Src)

### TA-SSA v2（0/4 通過）
- [FAIL] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:+0.00266, c2_to_c1:+0.00981]
- [FAIL] D (Asymmetric & Over <= Src) [c1_to_c2.asymmetric_score:+0.5495, c1_to_c2.degrad_score:+0.6386, c1_to_c2.degrad_over:+2.1465, c2_to_c1.asymmetric_score:+29.7773, c2_to_c1.degrad_score:+100.0484, c2_to_c1.degrad_over:+99.7869]
- [FAIL] F (Leave-one-bearing-out Full RMSE < Src)

### TA-SSA 3-Stage（0/4 通過）
- [FAIL] B (Cross-seed RMSE & Health MAE)
- [FAIL] C (Degrad RMSE <= Src) [c1_to_c2:+0.00271, c2_to_c1:+0.01139]
- [FAIL] D (Asymmetric & Over <= Src) [c1_to_c2.asymmetric_score:+0.5016, c1_to_c2.degrad_score:+0.5867, c1_to_c2.degrad_over:+2.0650, c2_to_c1.asymmetric_score:+30.2599, c2_to_c1.degrad_score:+101.4158, c2_to_c1.degrad_over:+101.1790]
- [FAIL] F (Leave-one-bearing-out Full RMSE < Src)

