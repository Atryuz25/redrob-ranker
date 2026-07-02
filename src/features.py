import re
import numpy as np
from datetime import date
from dateutil import parser as dateparser
from .constants import (
    TODAY, SERVICES_COMPANIES, NEUTRAL_FICTIONAL_COMPANIES, KNOWN_PRODUCT_COMPANIES,
    ML_TITLE_KEYWORDS, PRODUCTION_ML_PHRASES, MUST_HAVE_SKILLS, NICE_TO_HAVE_SKILLS,
    CV_SPEECH_ROBOTICS_SKILLS, NLP_IR_SKILLS, BOILERPLATE_AI_CURIOUS_PHRASE,
    PREFERRED_LOCATIONS, WELCOME_LOCATIONS,
)

PROFICIENCY_WEIGHT = {"beginner": 0.25, "intermediate": 0.5, "advanced": 0.75, "expert": 1.0}


def _safe_lower(s):
    return (s or "").lower()


def title_role_relevance(cand: dict) -> float:
    """Recency-weighted match of titles + description text against ML/search/ranking keywords."""
    score = 0.0
    total_weight = 0.0

    def title_hit(title):
        t = _safe_lower(title)
        return any(kw in t for kw in ML_TITLE_KEYWORDS)

    def desc_hit_count(desc):
        d = _safe_lower(desc)
        return sum(1 for p in PRODUCTION_ML_PHRASES if p in d)

    # current role
    profile = cand.get("profile", {})
    cur_title = profile.get("current_title", "")
    weight = 1.0
    total_weight += weight
    if title_hit(cur_title):
        score += weight

    for role in cand.get("career_history", []):
        end_date = role.get("end_date")
        if end_date:
            try:
                months_ago = (TODAY - dateparser.parse(end_date).date()).days / 30.44
            except Exception:
                months_ago = 36
        else:
            months_ago = 0  # current role
        w = 1.0 / (1.0 + max(months_ago, 0) / 12.0)
        total_weight += w
        if title_hit(role.get("title", "")):
            score += w
        hits = desc_hit_count(role.get("description", ""))
        score += w * min(hits, 4) * 0.15  # cap contribution from description hits per role

    return min(score / max(total_weight, 1e-6), 1.0)


def company_type_score(cand: dict) -> float:
    """1.0 if any product-company exposure, ~0.1 if ENTIRE career is services-only."""
    companies = [role.get("company", "") for role in cand.get("career_history", [])]
    companies_l = [_safe_lower(c) for c in companies]
    if not companies_l:
        return 0.5

    all_services = all(c in SERVICES_COMPANIES for c in companies_l)
    if all_services:
        return 0.1  # heavy penalty per JD explicit disqualifier

    has_known_product = any(c in KNOWN_PRODUCT_COMPANIES for c in companies_l)
    if has_known_product:
        return 1.0

    # neutral fictional companies / mixed history — treat as acceptable, not penalized
    return 0.7


def skill_trust_score(cand: dict) -> tuple[float, list[str]]:
    """Returns (score in [0,1], list of matched must-have canonical skill names)."""
    skills = cand.get("skills", [])
    assessment_scores = cand.get("redrob_signals", {}).get("skill_assessment_scores", {}) or {}

    skill_lookup = {}
    for s in skills:
        name_l = _safe_lower(s.get("name", ""))
        skill_lookup[name_l] = s

    matched_canonical = []
    total_trust = 0.0
    n_must_have = len(MUST_HAVE_SKILLS)

    for canonical, variants in MUST_HAVE_SKILLS.items():
        best_trust_for_this = 0.0
        matched_name = None
        for variant in variants:
            for name_l, s in skill_lookup.items():
                if variant in name_l:
                    prof = PROFICIENCY_WEIGHT.get(s.get("proficiency", "beginner"), 0.25)
                    dur = min(1.0, (s.get("duration_months") or 0) / 24.0)
                    endorse = min(1.0, np.log1p(s.get("endorsements") or 0) / np.log1p(20))
                    trust = prof * (0.5 + 0.3 * dur + 0.2 * endorse)  # duration/endorsements can't zero it out alone
                    # boost if a platform assessment score exists for this skill
                    for assess_name, assess_val in assessment_scores.items():
                        if variant in _safe_lower(assess_name):
                            trust = max(trust, assess_val / 100.0)
                    if trust > best_trust_for_this:
                        best_trust_for_this = trust
                        matched_name = s.get("name")
        if best_trust_for_this > 0.15:
            total_trust += best_trust_for_this
            matched_canonical.append(matched_name or canonical)

    score = min(total_trust / n_must_have, 1.0)
    return score, matched_canonical


def experience_fit(cand: dict) -> float:
    yoe = cand.get("profile", {}).get("years_of_experience", 0) or 0
    if 5 <= yoe <= 9:
        return 1.0
    elif 3 <= yoe < 5:
        return 0.6 + 0.4 * (yoe - 3) / 2
    elif 9 < yoe <= 12:
        return 1.0 - 0.5 * (yoe - 9) / 3
    elif 2 <= yoe < 3:
        return 0.3
    elif 12 < yoe <= 15:
        return 0.3
    else:
        return 0.1


def behavioral_score(cand: dict) -> float:
    sig = cand.get("redrob_signals", {})
    last_active = sig.get("last_active_date")
    try:
        days_inactive = (TODAY - dateparser.parse(last_active).date()).days if last_active else 999
    except Exception:
        days_inactive = 999
    recency = max(0.0, 1.0 - days_inactive / 180.0)

    response = sig.get("recruiter_response_rate", 0) or 0
    responsiveness = response
    if response < 0.15:
        responsiveness *= 0.5  # extra floor penalty

    notice = sig.get("notice_period_days", 90) or 90
    if notice <= 30:
        notice_score = 1.0
    elif notice <= 60:
        notice_score = 0.85
    else:
        notice_score = 0.50

    open_flag = 1.0 if sig.get("open_to_work_flag") else 0.5
    verified = 0.5 * (1 if sig.get("verified_email") else 0) + 0.5 * (1 if sig.get("verified_phone") else 0)
    interview_rate = sig.get("interview_completion_rate", 0.5) or 0.5

    combined = (
        0.30 * recency + 0.25 * responsiveness + 0.15 * notice_score +
        0.10 * open_flag + 0.10 * verified + 0.10 * interview_rate
    )
    return min(max(combined, 0.0), 1.0)


def location_fit(cand: dict) -> float:
    profile = cand.get("profile", {})
    loc = _safe_lower(profile.get("location", ""))
    willing = cand.get("redrob_signals", {}).get("willing_to_relocate", False)

    if any(p in loc for p in ["noida", "pune"]):
        return 1.0
    if any(w in loc for w in ["hyderabad", "mumbai", "delhi ncr", "delhi"]):
        return 0.95
    return 0.80 if willing else 0.40


def disqualifier_multiplier(cand: dict) -> tuple[float, dict]:
    """Returns (multiplier in [0.1, 1.0], flags dict for reasoning)."""
    flags = {}
    mult = 1.0

    profile = cand.get("profile", {})
    summary = _safe_lower(profile.get("summary", ""))
    career = cand.get("career_history", [])
    skills = cand.get("skills", [])
    skill_names = {_safe_lower(s.get("name", "")) for s in skills}

    # boilerplate AI-curious trap
    if BOILERPLATE_AI_CURIOUS_PHRASE in summary:
        mult *= 0.35
        flags["boilerplate_ai_curious"] = True

    # CV/speech/robotics without NLP/IR exposure
    cv_speech_hits = len(skill_names & CV_SPEECH_ROBOTICS_SKILLS)
    nlp_ir_hits = len(skill_names & NLP_IR_SKILLS)
    if cv_speech_hits >= 3 and nlp_ir_hits == 0:
        mult *= 0.5
        flags["cv_speech_no_nlp"] = True

    # senior title, no hands-on evidence recently
    cur_title = _safe_lower(profile.get("current_title", ""))
    if any(t in cur_title for t in ["manager", "lead", "architect", "director"]):
        recent_desc = _safe_lower(career[0].get("description", "")) if career else ""
        hands_on_words = ["built", "implemented", "wrote", "shipped", "designed", "coded", "developed"]
        if not any(w in recent_desc for w in hands_on_words):
            mult *= 0.6
            flags["senior_no_hands_on"] = True

    # pure research, no production
    prod_words = ["production", "shipped", "deployed", "live", "in prod"]
    any_prod_evidence = any(any(w in _safe_lower(r.get("description", "")) for w in prod_words) for r in career)
    if not any_prod_evidence and len(career) > 0:
        mult *= 0.85  # softer penalty
        flags["no_explicit_production_evidence"] = True

    # The "Title-Chaser" Penalty
    if len(career) >= 3:
        recent_roles = career[:4]
        total_tenure_months = sum(r.get("duration_months", 0) or 0 for r in recent_roles)
        avg_tenure_years = (total_tenure_months / 12.0) / len(recent_roles)
        if avg_tenure_years < 1.8:
            mult *= 0.85
            flags["title_chaser"] = True

    # The "LangChain Wrapper" Filter
    pre_llm_keywords = {"tf-idf", "bm25", "scikit-learn", "xgboost", "elasticsearch", "solr", "faiss", "random forest", "svm"}
    recent_keywords = {"langchain", "openai", "prompt engineering", "gpt"}
    has_recent_llm = False
    has_historic_ml = False
    
    for i, role in enumerate(career):
        desc = _safe_lower(role.get("description", ""))
        is_recent = i == 0
        if is_recent and any(k in desc for k in recent_keywords):
            has_recent_llm = True
        if not is_recent and any(k in desc for k in pre_llm_keywords):
            has_historic_ml = True
            
    if has_recent_llm and not has_historic_ml:
        if not any(k in skill_names for k in pre_llm_keywords):
            mult *= 0.70
            flags["langchain_wrapper_only"] = True

    return max(mult, 0.1), flags
