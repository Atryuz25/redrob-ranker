import streamlit as st
import pandas as pd
import json
from src.scoring import score_all
from src.reasoning import build_reasoning

st.title("Redrob Ranker — Sandbox Demo")
uploaded = st.file_uploader("Upload a small candidates JSON/JSONL sample", type=["json", "jsonl"])
if uploaded:
    content = uploaded.read().decode("utf-8")
    if uploaded.name.endswith(".jsonl"):
        records = [json.loads(l) for l in content.splitlines() if l.strip()]
    else:
        records = json.loads(content)
    df = pd.DataFrame(records)
    scored = score_all(df)
    scored = scored.sort_values("composite_score", ascending=False)
    scored["reasoning"] = scored.apply(build_reasoning, axis=1)
    st.dataframe(scored[["candidate_id", "composite_score", "reasoning"]])
