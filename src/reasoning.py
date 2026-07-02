def build_reasoning(row) -> str:
    parts = []
    profile_title = row.get("profile", {}).get("current_title", "unknown title")
    yoe = row.get("profile", {}).get("years_of_experience", 0)
    parts.append(f"{profile_title} with {yoe:.1f} yrs experience")

    matched = row.get("matched_skills", [])
    if matched:
        parts.append(f"matches on {', '.join(matched[:3])}")

    if row.get("title_role_score", 0) > 0.6:
        parts.append("career history shows direct search/ranking/ML production work")
    elif row.get("title_role_score", 0) < 0.25:
        parts.append("CONCERN: limited evidence of hands-on ML/search work in career history")

    flags = row.get("disqualifier_flags", {}) or {}
    if flags.get("boilerplate_ai_curious"):
        parts.append("CONCERN: profile reads as a domain professional casually exploring AI tools, not an applied ML background")
    if flags.get("cv_speech_no_nlp"):
        parts.append("CONCERN: background skews computer vision/speech without NLP/retrieval exposure")
    if flags.get("senior_no_hands_on"):
        parts.append("CONCERN: senior/lead title with limited recent hands-on coding evidence")
    if row.get("company_type_score", 1.0) <= 0.15:
        parts.append("CONCERN: entire career at IT-services firms, no product-company exposure")

    sig = row.get("redrob_signals", {}) or {}
    resp = sig.get("recruiter_response_rate")
    if resp is not None and resp < 0.2:
        parts.append(f"CONCERN: low recruiter response rate ({resp:.2f})")
    notice = sig.get("notice_period_days")
    if notice and notice > 90:
        parts.append(f"long notice period ({notice} days)")

    return "; ".join(parts) + "."
