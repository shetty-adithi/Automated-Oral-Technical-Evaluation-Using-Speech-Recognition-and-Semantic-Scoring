from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

def add_similarity_to_df(df, ref_col="answer", hyp_col="answer"):
    print("[EMB] Loading SBERT model: all-MiniLM-L6-v2")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    df.columns = df.columns.str.strip().str.lower()

    if ref_col not in df.columns or hyp_col not in df.columns:
        raise ValueError(f"❌ Missing required columns: {ref_col}, {hyp_col}")

    refs = df[ref_col].fillna("").astype(str).tolist()
    hyps = df[hyp_col].fillna("").astype(str).tolist()

    print("[EMB] Computing embeddings...")
    ref_emb = model.encode(refs, convert_to_tensor=False)
    hyp_emb = model.encode(hyps, convert_to_tensor=False)

    print("[EMB] Calculating cosine similarities...")
    sims = [cosine_similarity([r], [h])[0][0] for r, h in zip(ref_emb, hyp_emb)]
    df["similarity_score"] = sims
    df["scaled_score"] = (df["similarity_score"] * 10).round(2)
    return df
