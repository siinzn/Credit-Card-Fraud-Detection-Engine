# Experiment Results

Model - Logistic Regression | PR_AUC - 0.188090 | ROC-AUC - 0.833460| Legit Accuracy - 0.994151 
Model - XGBoost | PR_AUC - 0.184470 | ROC-AUC - 0.800713| Legit Accuracy - 0.994151 | Best iteration - 42 #no scale_pos_weight
Model - XGBoost with scale_pos_weight | PR_AUC - 0.270908 | ROC-AUC - 0.960185| Legit Accuracy - 0.994151 | Best iteration - 1 #full weight
Model - XGBoost with scale_pos_weight | PR_AUC - 0.292143 | ROC-AUC - 0.963848| Legit Accuracy - 0.994151 | Best iteration - 1 #sqrt of neg_pos_ratio
Model - XGBoost with scale_pos_weight | PR_AUC - 0.259790 | ROC-AUC - 0.957345| Legit Accuracy - 0.994151 | Best iteration - 0 #no scale_pos_weight but with new setup

## XGBoost Model with sqrt of scale_pos_weight wins since it has the highest PR_AUC. Will be used further. 

Model - XGBoost with scale_pos_weight | PR_AUC - 0.898849 | ROC-AUC - 0.998056| Legit Accuracy - 0.994151 | Best iteration - 36 | Feature set - raw_plus_derived
Model - XGBoost with scale_pos_weight | PR_AUC - 0.904356 | ROC-AUC - 0.998417| Legit Accuracy - 0.994151 | Best iteration - 47 | Feature set - derived_only
//below is just the same as above but then the table is sorted so the change in prauc is due to that rather than an improvment
Model - XGBoost with scale_pos_weight | PR_AUC - 0.896531 | ROC-AUC - 0.998005 | Legit Accuracy - 0.994151 | Best iteration - 43 | Feature set - raw_plus_derived
Model - XGBoost with scale_pos_weight | PR_AUC - 0.904216 | ROC-AUC - 0.998314 | Legit Accuracy - 0.994151 | Best iteration - 79 | Feature set - derived_only

Model - XGBoost with scale_pos_weight | PR_AUC - 0.896531 | ROC-AUC - 0.998005 | Legit Accuracy - 0.994151 | Best iteration - 43 | Feature set - raw_plus_derived
Model - XGBoost with scale_pos_weight | PR_AUC - 0.904216 | ROC-AUC - 0.998314 | Legit Accuracy - 0.994151 | Best iteration - 79 | Feature set - derived_only
Model - XGBoost with scale_pos_weight | PR_AUC - 0.937746 | ROC-AUC - 0.998978 | Legit Accuracy - 0.994151 | Best iteration - 98 | Feature set - derived_plus_velocity

## XGBoost Model with sqrt of scale_pos_weight and derived_plus_velocity wins since it has the highest PR_AUC.

### Tuning
Model - XGBoost with scale_pos_weight | PR_AUC - 0.922995 | ROC-AUC - 0.998829 | Legit Accuracy - 0.994151 | Best iteration - 535 | Feature set - derived_plus_velocity | Max_depth - 3 | Learning_rate - 0.1
Model - XGBoost with scale_pos_weight | PR_AUC - 0.918164 | ROC-AUC - 0.998699 | Legit Accuracy - 0.994151 | Best iteration - 991 | Feature set - derived_plus_velocity | Max_depth - 3 | Learning_rate - 0.05
Model - XGBoost with scale_pos_weight | PR_AUC - 0.933822 | ROC-AUC - 0.999082 | Legit Accuracy - 0.994151 | Best iteration - 504 | Feature set - derived_plus_velocity | Max_depth - 4 | Learning_rate - 0.1
Model - XGBoost with scale_pos_weight | PR_AUC - 0.933313 | ROC-AUC - 0.998991 | Legit Accuracy - 0.994151 | Best iteration - 332 | Feature set - derived_plus_velocity | Max_depth - 5 | Learning_rate - 0.1
Model - XGBoost with scale_pos_weight | PR_AUC - 0.935354 | ROC-AUC - 0.999061 | Legit Accuracy - 0.994151 | Best iteration - 187 | Feature set - derived_plus_velocity | Max_depth - 6 | Learning_rate - 0.1
Model - XGBoost with scale_pos_weight | PR_AUC - 0.937822 | ROC-AUC - 0.999084 | Legit Accuracy - 0.994151 | Best iteration - 113 | Feature set - derived_plus_velocity | Max_depth - 6 | Learning_rate - 0.2
Model - XGBoost with scale_pos_weight | PR_AUC - 0.936138 | ROC-AUC - 0.999054 | Legit Accuracy - 0.994151 | Best iteration - 85 | Feature set - derived_plus_velocity | Max_depth - 7 | Learning_rate - 0.2
Model - XGBoost with scale_pos_weight | PR_AUC - 0.936351 | ROC-AUC - 0.999034 | Legit Accuracy - 0.994151 | Best iteration - 505 | Feature set - derived_plus_velocity | Max_depth - 6 | Learning_rate - 0.05
Model - XGBoost with scale_pos_weight | PR_AUC - 0.924283 | ROC-AUC - 0.998718 | Legit Accuracy - 0.994151 | Best iteration - 998 | Feature set - derived_plus_velocity | Max_depth - 6 | Learning_rate - 0.01
Model - XGBoost with scale_pos_weight | PR_AUC - 0.929218 | ROC-AUC - 0.998946 | Legit Accuracy - 0.994151 | Best iteration - 183 | Feature set - derived_plus_velocity | Max_depth - 4 | Learning_rate - 0.2

## Max_depth - 6 and Learning_rate - 0.2 moves forward

## On Test Table
PR-AUC: 0.8978 | ROC-AUC: 0.9976
BLOCK (0.84): precision 0.8652 | recall 0.8051 | flagged 1996
REVIEW (0.62): precision 0.7386 | recall 0.8667 | flagged 2517
Tiers on test: BLOCK 1996 (fraud 1727) | REVIEW 521 (fraud 132) | ALLOW 553202 (fraud 286)
Total: 555719 transactions, 2145 fraud
Note: test below val targets (BLOCK precision 90.3% -> 86.5%, recall at REVIEW 90.1% -> 86.7%); expected from selecting thresholds on val plus temporal drift. Not re-tuned.

## test PR-AUC 0.898