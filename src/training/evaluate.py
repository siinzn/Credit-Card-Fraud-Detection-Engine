import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, precision_score, recall_score

def evaluate(y_true, y_score, threshold=None):
    PR_AUC = average_precision_score(y_true=y_true, y_score=y_score)
    ROC_AUC = roc_auc_score(y_true, y_score)
    results = {
        "pr_auc": PR_AUC, 
        "roc_auc": ROC_AUC,
        }
    if threshold is not None:
        y_pred = (y_score >= threshold).astype(int)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred)
        flagged = int(y_pred.sum())
        results['precision'] = precision
        results['recall'] = recall
        results['flagged'] = flagged

    return results
