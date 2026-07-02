import argparse
import time
import pandas as pd

from src.data_loading import load_candidates
from src.scoring import score_all
from src.reasoning import build_reasoning


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    t0 = time.time()
    df = load_candidates(args.candidates)
    print(f"Loaded {len(df)} candidates in {time.time()-t0:.1f}s")

    scored = score_all(df)
    print(f"Scored all candidates in {time.time()-t0:.1f}s total")

    # Filter honeypots BEFORE selecting top 100 (hard filter, not just penalty)
    pool = scored[~scored["is_honeypot"]].copy()
    pool["score"] = pool["composite_score"].round(4)
    pool = pool.sort_values(["score", "behavioral_score", "candidate_id"], ascending=[False, False, True]).reset_index(drop=True)

    top100 = pool.head(100).copy()
    top100["rank"] = range(1, len(top100) + 1)
    top100["reasoning"] = top100.apply(build_reasoning, axis=1)

    output = top100[["candidate_id", "rank", "score", "reasoning"]]
    output.to_csv(args.out, index=False)
    print(f"Wrote {len(output)} rows to {args.out} in {time.time()-t0:.1f}s total")


if __name__ == "__main__":
    main()
