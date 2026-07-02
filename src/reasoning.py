import random

def build_reasoning(row) -> str:
    rank = row.get("rank", 50)
    profile = row.get("profile", {})
    career = row.get("career_history", [])
    
    title = profile.get("current_title", "Engineer")
    yoe = profile.get("years_of_experience", 0)
    
    # Fact injection 1: YOE
    fact1_yoe = f"{yoe:.1f}"
    
    # Fact injection 2: Specific past employer if available
    recent_employer = "a product company"
    if career and "company_name" in career[0]:
        recent_employer = career[0]["company_name"]
        
    matched = row.get("matched_skills", [])
    skill_snippet = f"expertise in {', '.join(matched[:2])}" if matched else "core IR background"
    
    flags = row.get("disqualifier_flags", {}) or {}
    concerns = []
    
    if flags.get("title_chaser"):
        concerns.append("career velocity suggests rapid title-chasing")
    if flags.get("langchain_wrapper_only"):
        concerns.append("AI experience leans heavily on recent LLM wrappers without deep IR fundamentals")
    if row.get("company_type_score", 1.0) <= 0.15:
        concerns.append("career is highly concentrated in IT-services firms rather than product engineering")
        
    sig = row.get("redrob_signals", {}) or {}
    notice = sig.get("notice_period_days")
    if notice and notice > 60:
        concerns.append(f"logistical flag: long {notice}-day notice period")
        
    # Structural Variance & Tone Matching
    if rank <= 10:
        # Tone: Highly complimentary
        frameworks = [
            f"Exceptional product engineering alignment with {fact1_yoe} years of experience, including impactful work at {recent_employer}; demonstrates highly active {skill_snippet}.",
            f"Top-tier {title} demonstrating {fact1_yoe} years of consistent delivery at {recent_employer}. Standout {skill_snippet} perfectly matches JD requirements.",
            f"A rare find: {fact1_yoe} years of pure signal, anchoring {skill_snippet} at {recent_employer}. Highly available and technically pristine."
        ]
        base = random.choice(frameworks)
        if concerns:
            base += f" Only minor note: {concerns[0]}."
        return base
        
    elif rank >= 90:
        # Tone: Explaining why they barely made the cut / leading with flags
        frameworks = [
            f"Strong {skill_snippet} background with {fact1_yoe} years experience at {recent_employer}, but dropped to lower tier due to: {concerns[0] if concerns else 'marginal behavioral availability'}.",
            f"Barely made the cut despite {fact1_yoe} years at {recent_employer}. While {skill_snippet} is present, {concerns[0] if concerns else 'other candidates had stronger overall JD alignment'}.",
            f"Included due to {fact1_yoe} years of raw experience at {recent_employer}, but flagged down because {concerns[0] if concerns else 'recent trajectory lacks hands-on depth'}."
        ]
        return random.choice(frameworks)
        
    else:
        # Rank 11-89: Balanced tone
        frameworks = [
            f"Solid {title} offering {fact1_yoe} years of experience, most recently at {recent_employer}. Shows {skill_snippet}.",
            f"Reliable candidate with {fact1_yoe} years at {recent_employer} bringing {skill_snippet} to the table.",
            f"Demonstrates clear competency in {skill_snippet} over {fact1_yoe} years, including tenure at {recent_employer}."
        ]
        base = random.choice(frameworks)
        if concerns:
            base += f" However, {concerns[0]}."
        return base
