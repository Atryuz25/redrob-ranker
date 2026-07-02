import gzip
import json
import pandas as pd

def load_candidates(path: str) -> pd.DataFrame:
    opener = gzip.open if path.endswith(".gz") else open
    records = []
    with opener(path, "rt", encoding="utf-8") as f:
        if path.endswith(".json"):
            records = json.load(f)
        else:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
    df = pd.DataFrame(records)
    assert "candidate_id" in df.columns, "candidate_id missing — schema mismatch"
    return df
