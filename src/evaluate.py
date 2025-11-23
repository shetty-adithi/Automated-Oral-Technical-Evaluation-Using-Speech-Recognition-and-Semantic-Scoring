import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
from src import config
from src.utils import ensure_dir

def evaluate(df, pred_col=f"normalized_score_0_{int(config.SCALE_TO)}", human_col=config.COLUMN_HUMAN_SCORE):
    if human_col not in df.columns:
        print("[WARN] No human scores found.")
        return {}
    df = df.dropna(subset=[pred_col, human_col])
    y_true = df[human_col].astype(float).values
    y_pred = df[pred_col].astype(float).values

    pear, _ = pearsonr(y_true, y_pred)
    spear, _ = spearmanr(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print("\n📊 Evaluation Results:")
    print(f"Pearson r: {pear:.3f}")
    print(f"Spearman ρ: {spear:.3f}")
    print(f"MAE: {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R²: {r2:.3f}")

    plt.figure(figsize=(6,6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'k--')
    plt.xlabel("Human Score")
    plt.ylabel("Predicted Score")
    plt.title(f"Pearson={pear:.3f}, Spearman={spear:.3f}")
    ensure_dir(config.OUTPUT_CSV.replace(".csv",".png"))
    plt.savefig(config.OUTPUT_CSV.replace(".csv",".png"), bbox_inches='tight')
    plt.close()
    return {"pearson": pear, "spearman": spear, "mae": mae, "rmse": rmse, "r2": r2}
