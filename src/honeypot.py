from datetime import date
from dateutil import parser as dateparser

def is_honeypot(cand: dict) -> bool:
    profile = cand.get("profile", {})
    yoe = profile.get("years_of_experience", 0) or 0
    career = cand.get("career_history", [])

    # 1. years_of_experience vs sum of career_history durations mismatch
    total_months = sum(r.get("duration_months", 0) or 0 for r in career)
    implied_years = total_months / 12.0
    if implied_years > 0 and abs(implied_years - yoe) / max(yoe, 1) > 0.6:
        return True

    # 2. expert-proficiency skills with near-zero duration and zero endorsements
    suspicious_skill_count = 0
    for s in cand.get("skills", []):
        if (s.get("proficiency") == "expert"
                and (s.get("duration_months") or 0) < 6
                and (s.get("endorsements") or 0) == 0):
            suspicious_skill_count += 1
    if suspicious_skill_count >= 2:
        return True

    # 3. education end_year implausibly after career already underway for years
    if career:
        try:
            first_start = dateparser.parse(career[-1].get("start_date", "")).date()
            for edu in cand.get("education", []):
                end_year = edu.get("end_year")
                if end_year and end_year > first_start.year + 3:
                    return True
        except Exception:
            pass

    return False
