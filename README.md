# Redrob Candidate Ranker

## Approach
Weighted rule-based scorer + local TF-IDF semantic similarity. No LLM calls, no GPU,
no network during ranking — required by the compute constraints in submission_spec.md
Section 3 (network off, CPU only, 5 min for 100K candidates).

Each scoring component is mapped directly to an explicit sentence in the JD
(see submission_metadata.yaml methodology_summary for the full mapping).

## Reproduce
pip install -r requirements.txt
python rank.py --candidates ./data/candidates.jsonl.gz --out ./output/submission.csv

Runtime on [your machine spec]: X.X seconds for 100,000 candidates.

## Honeypot handling
Candidates are checked for internal profile inconsistencies (experience/history
mismatch, expert-proficiency-with-zero-duration skills, implausible education timing)
and filtered from the pool before top-100 selection.
