import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .constants import JD_QUERY_TEXT
from .features import (
    title_role_relevance, company_type_score, skill_trust_score,
    experience_fit, behavioral_score, location_fit, disqualifier_multiplier,
)
from .honeypot import is_honeypot

WEIGHTS = {
    "title_role": 0.25,
    "skill_trust": 0.20,
    "company_type": 0.15,
    "semantic": 0.15,
    "behavioral": 0.10,
    "experience": 0.08,
    "location": 0.05,
}
# sums to 0.98 — fine, leaves small headroom; normalize isn't required since it's relative ranking


def build_candidate_text(cand: dict) -> str:
    parts = [cand.get("profile", {}).get("summary", "")]
    for r in cand.get("career_history", []):
        parts.append(r.get("description", ""))
    parts.extend(s.get("name", "") for s in cand.get("skills", []))
    return " ".join(parts)


def compute_semantic_scores(records: list[dict]) -> np.ndarray:
    corpus = [build_candidate_text(c) for c in records]
    vectorizer = TfidfVectorizer(max_features=20000, stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(corpus + [JD_QUERY_TEXT])
    jd_vec = tfidf_matrix[-1]
    cand_matrix = tfidf_matrix[:-1]
    sims = cosine_similarity(cand_matrix, jd_vec).flatten()
    # normalize to [0,1]
    if sims.max() > sims.min():
        sims = (sims - sims.min()) / (sims.max() - sims.min())
    return sims


def score_all(df: pd.DataFrame) -> pd.DataFrame:
    records = df.to_dict("records")

    honeypot_flags = [is_honeypot(c) for c in records]

    title_scores, company_scores, exp_scores, behav_scores, loc_scores = [], [], [], [], []
    skill_scores, matched_skills_list, mult_list, flags_list = [], [], [], []

    for c in records:
        title_scores.append(title_role_relevance(c))
        company_scores.append(company_type_score(c))
        exp_scores.append(experience_fit(c))
        behav_scores.append(behavioral_score(c))
        loc_scores.append(location_fit(c))
        sscore, matched = skill_trust_score(c)
        skill_scores.append(sscore)
        matched_skills_list.append(matched)
        mult, flags = disqualifier_multiplier(c)
        mult_list.append(mult)
        flags_list.append(flags)

    semantic_scores = compute_semantic_scores(records)

    composite = (
        WEIGHTS["title_role"] * np.array(title_scores) +
        WEIGHTS["skill_trust"] * np.array(skill_scores) +
        WEIGHTS["company_type"] * np.array(company_scores) +
        WEIGHTS["semantic"] * semantic_scores +
        WEIGHTS["behavioral"] * np.array(behav_scores) +
        WEIGHTS["experience"] * np.array(exp_scores) +
        WEIGHTS["location"] * np.array(loc_scores)
    ) * np.array(mult_list)

    out = df.copy()
    out["title_role_score"] = title_scores
    out["company_type_score"] = company_scores
    out["skill_trust_score"] = skill_scores
    out["matched_skills"] = matched_skills_list
    out["semantic_score"] = semantic_scores
    out["behavioral_score"] = behav_scores
    out["experience_score"] = exp_scores
    out["location_score"] = loc_scores
    out["disqualifier_mult"] = mult_list
    out["disqualifier_flags"] = flags_list
    out["is_honeypot"] = honeypot_flags
    out["composite_score"] = composite
    return out
