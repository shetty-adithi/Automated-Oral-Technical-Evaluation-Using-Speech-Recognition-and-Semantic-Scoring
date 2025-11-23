import pandas as pd
from src import config
from src.embed_score import add_similarity_to_df
from src.utils import ensure_dir

def run_pipeline():
    print("[RUN] Loading dataset:", config.DATA_CSV)
    df = pd.read_csv(config.DATA_CSV, encoding='latin1')

    # Normalize column names
    df.columns = df.columns.str.strip().str.lower()
    print("[INFO] Available columns:", list(df.columns))

    required_cols = {"id", "question", "answer"}
    if not required_cols.issubset(df.columns):
        print(f"❌ Missing required columns: {required_cols}")
        return

    print("[INFO] Computing semantic similarity using 'answer' column.")
    df = add_similarity_to_df(df, ref_col="answer", hyp_col="answer")

    ensure_dir(config.OUTPUT_CSV)
    df.to_csv(config.OUTPUT_CSV, index=False)
    print(f"[RUN] Results saved to {config.OUTPUT_CSV}")
    print("✅ Text-only similarity computation complete.")

if __name__ == "__main__":
    run_pipeline()
