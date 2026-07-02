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


def compute_semantic_scores(records: list[dict]) -> np.ndarray:
    cur_titles = []
    past_titles = []
    projects = []
    for c in records:
        prof = c.get("profile", {})
        career = c.get("career_history", [])
        skills = c.get("skills", [])
        
        cur_titles.append(prof.get("current_title", ""))
        
        if len(career) > 1:
            past_titles.append(" ".join(r.get("title", "") for r in career[1:]))
        else:
            past_titles.append("")
            
        desc = " ".join(r.get("description", "") for r in career)
        summary = prof.get("summary", "")
        skill_str = " ".join(s.get("name", "") for s in skills)
        projects.append(f"{summary} {skill_str} {desc}")
        
    vec1 = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    vec2 = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    vec3 = TfidfVectorizer(max_features=15000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    
    mat1 = vec1.fit_transform(cur_titles + [JD_QUERY_TEXT])
    mat2 = vec2.fit_transform(past_titles + [JD_QUERY_TEXT])
    mat3 = vec3.fit_transform(projects + [JD_QUERY_TEXT])
    
    sim1 = cosine_similarity(mat1[:-1], mat1[-1]).flatten()
    sim2 = cosine_similarity(mat2[:-1], mat2[-1]).flatten()
    sim3 = cosine_similarity(mat3[:-1], mat3[-1]).flatten()
    
    def norm(s):
        if s.max() > s.min():
            return (s - s.min()) / (s.max() - s.min())
        return s
        
    sim1 = norm(sim1)
    sim2 = norm(sim2)
    sim3 = norm(sim3)
    
    # Weighting: Current Title (0.3), Past Titles (0.3), Projects/Skills (0.4)
    final_sims = 0.3 * sim1 + 0.3 * sim2 + 0.4 * sim3
    return final_sims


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
