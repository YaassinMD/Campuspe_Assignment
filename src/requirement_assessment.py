"""Requirement extraction and deterministic resume-to-JD assessment."""

import re
from datetime import date


SCORE_WEIGHTS = {"skills": 0.70, "experience": 0.20, "education": 0.10}
SUITABILITY_THRESHOLDS = {"suitable": 70, "partially_suitable": 35}

SKILL_ALIASES = {
    "python": ("python",), "java": ("java",), "javascript": ("javascript", "js"),
    "c++": ("c++", "cpp"), "c#": ("c#", "c sharp"), "sql": ("sql",),
    "html": ("html",), "css": ("css",), "react": ("react", "react.js", "reactjs"),
    "node.js": ("node.js", "nodejs", "node js"),
    "machine learning": ("machine learning", "ml"),
    "deep learning": ("deep learning",),
    "natural language processing": ("natural language processing", "nlp"),
    "tensorflow": ("tensorflow",), "pytorch": ("pytorch",),
    "scikit-learn": ("scikit-learn", "sklearn", "scikit learn"),
    "pandas": ("pandas",), "numpy": ("numpy",), "flask": ("flask",),
    "fastapi": ("fastapi",), "aws": ("aws", "amazon web services"),
    "azure": ("azure", "microsoft azure"), "docker": ("docker",),
    "kubernetes": ("kubernetes", "k8s"), "git": ("git",), "linux": ("linux",),
    "mongodb": ("mongodb", "mongo db"), "mysql": ("mysql", "my sql"),
    "postgresql": ("postgresql", "postgres", "postgre sql"),
    "power bi": ("power bi", "powerbi"), "tableau": ("tableau",),
    "excel": ("excel", "microsoft excel"), "communication": ("communication",),
    "data analysis": ("data analysis", "data analytics"),
}

PREFERRED_MARKERS = re.compile(
    r"\b(preferred|preferably|desirable|nice to have|good to have|"
    r"bonus|a plus|plus|advantageous|optional|ideally)\b", re.I
)
MANDATORY_MARKERS = re.compile(
    r"\b(required|required qualification|required skill|must have|must be|"
    r"mandatory|minimum|required to|need to have)\b", re.I
)


def _contains_phrase(text, phrase):
    # Phrase boundaries prevent Java matching JavaScript, while allowing spaces,
    # dots and hyphens in common variants.
    parts = [re.escape(part) for part in re.split(r"[\s.-]+", phrase.strip()) if part]
    if not parts:
        return False
    pattern = r"(?<!\w)" + r"[\s.-]*".join(parts) + r"(?!\w)"
    return re.search(pattern, text, re.I) is not None


def extract_skills(text):
    text = text or ""
    found = set()
    for canonical, aliases in SKILL_ALIASES.items():
        if any(_contains_phrase(text, alias) for alias in aliases):
            found.add(canonical)
    return found


def extract_skill_requirements(job_description):
    """Return recognized JD skills with required/preferred/mandatory metadata."""
    text = job_description or ""
    requirements = {}
    # Classify each mention inside its own sentence/bullet segment so a later
    # "preferred" heading cannot relabel earlier required skills.
    segments = list(re.finditer(r"[^;\n.!?]+", text))
    for skill in extract_skills(text):
        aliases = SKILL_ALIASES[skill]
        spans = []
        for alias in aliases:
            parts = [re.escape(part) for part in re.split(r"[\s.-]+", alias.strip()) if part]
            pattern = r"(?<!\w)" + r"[\s.-]*".join(parts) + r"(?!\w)"
            spans.extend(m.span() for m in re.finditer(pattern, text, re.I))
        contexts = []
        for start, end in spans:
            segment = next((m.group(0) for m in segments if m.start() <= start <= m.end()), "")
            contexts.append(segment)
        preferred = any(PREFERRED_MARKERS.search(context) for context in contexts)
        mandatory = (not preferred) and any(MANDATORY_MARKERS.search(context) for context in contexts)
        requirements[skill] = {
            "priority": "preferred" if preferred else "required",
            "mandatory": mandatory,
        }
    return requirements


EXPERIENCE_PATTERNS = (
    re.compile(r"(\d+)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:professional\s+)?experience", re.I),
    re.compile(r"(?:minimum\s+of|minimum|at\s+least)\s+(\d+)\s*\+?\s*(?:years?|yrs?)", re.I),
    re.compile(r"(\d+)\s*\+?\s*(?:years?|yrs?)\s+(?:in|of)\s+(?:a\s+)?(?:relevant\s+)?(?:related\s+)?(?:role|experience)", re.I),
)

WORK_SECTION = re.compile(
    r"^\s*(?:professional\s+)?(?:work\s+)?(?:experience|employment(?:\s+history)?|"
    r"career\s+history|internships?)\b\s*[:—-]?\s*(.*)$", re.I
)
NON_WORK_SECTION = re.compile(
    r"^\s*(?:education|academic|skills|technical\s+skills|projects?|certifications?|"
    r"summary|objective|interests|publications|awards|references)\b", re.I
)
MONTH_NAMES = {
    name.lower(): index
    for index, names in enumerate((
        ("jan", "january"), ("feb", "february"), ("mar", "march"),
        ("apr", "april"), ("may",), ("jun", "june"), ("jul", "july"),
        ("aug", "august"), ("sep", "sept", "september"),
        ("oct", "october"), ("nov", "november"), ("dec", "december"),
    ), start=1)
    for name in names
}
MONTH_NAME_PATTERN = r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
YEAR_PATTERN = r"(?:19\d{2}|20\d{2})"
DATE_TOKEN = rf"(?:(?:{MONTH_NAME_PATTERN})\s+{YEAR_PATTERN}|(?:0?[1-9]|1[0-2])/{YEAR_PATTERN}|{YEAR_PATTERN})"
DATE_RANGE_PATTERN = re.compile(
    rf"(?<![\w/])(?P<start>{DATE_TOKEN})(?![\w/])\s*(?:–|—|−|\bto\b|-)\s*"
    rf"(?P<end>{DATE_TOKEN}|present|current(?:ly)?(?:\s+working)?|ongoing)(?![\w/])", re.I
)
INTERNSHIP_MARKER = re.compile(r"\b(intern(?:ship)?|trainee|co-op|cooperative education)\b", re.I)
FULL_TIME_MARKER = re.compile(r"\b(full[ -]?time|permanent)\b", re.I)


def _date_token_to_month(token, is_end=False):
    month_name = re.fullmatch(rf"({MONTH_NAME_PATTERN})\s+({YEAR_PATTERN})", token, re.I)
    if month_name:
        return int(month_name.group(2)), MONTH_NAMES[month_name.group(1).lower()[:3]]
    numeric = re.fullmatch(rf"(0?[1-9]|1[0-2])/({YEAR_PATTERN})", token)
    if numeric:
        return int(numeric.group(2)), int(numeric.group(1))
    if re.fullmatch(YEAR_PATTERN, token):
        # A year-only range has no reliable month boundaries. Use a one-year
        # approximation per year difference instead of inventing exact months.
        year = int(token)
        return (year, 1) if not is_end else (year, 1)
    return None


def _extract_work_section(text):
    lines = []
    active = False
    for line in (text or "").splitlines():
        header = WORK_SECTION.match(line)
        if header:
            active = True
            if header.group(1).strip():
                lines.append(header.group(1).strip())
            continue
        if active and NON_WORK_SECTION.match(line):
            break
        if active:
            lines.append(line.strip())
    return lines


def _collect_employment_periods(text, as_of=None):
    as_of = as_of or date.today()
    current_index = as_of.year * 12 + as_of.month - 1
    lines = _extract_work_section(text)
    periods = []
    for line_index, line in enumerate(lines):
        for match in DATE_RANGE_PATTERN.finditer(line):
            end_text = match.group("end")
            start_parts = _date_token_to_month(match.group("start"))
            is_present = bool(re.fullmatch(r"present|current(?:ly)?(?:\s+working)?|ongoing", end_text, re.I))
            end_parts = _date_token_to_month(end_text, is_end=True) if not is_present else None
            if start_parts is None:
                continue

            start_index = start_parts[0] * 12 + start_parts[1] - 1
            if is_present:
                end_exclusive = current_index + 1
            elif end_parts is not None:
                end_index = end_parts[0] * 12 + end_parts[1] - 1
                # Month endpoints are inclusive. Year-only endpoints remain
                # approximate and use the year difference as the estimate.
                start_is_year_only = bool(re.fullmatch(r"19\d{2}|20\d{2}", match.group("start")))
                end_is_year_only = bool(re.fullmatch(r"19\d{2}|20\d{2}", end_text))
                if start_is_year_only and end_is_year_only:
                    end_exclusive = end_index
                else:
                    end_exclusive = end_index + 1
            else:
                continue

            if start_index >= end_exclusive or end_exclusive > current_index + 1:
                continue

            context = " ".join(lines[max(0, line_index - 1):line_index + 1])
            if INTERNSHIP_MARKER.search(context):
                category = "internship"
            elif FULL_TIME_MARKER.search(context):
                category = "full_time"
            else:
                category = "other"
            periods.append({
                "start": start_index,
                "end": end_exclusive,
                "category": category,
                "approximate": bool(
                    re.fullmatch(r"19\d{2}|20\d{2}", match.group("start"))
                    or re.fullmatch(r"19\d{2}|20\d{2}", end_text)
                ),
                "ongoing": is_present,
            })
    return periods


def _merged_months(periods):
    intervals = sorted((item["start"], item["end"]) for item in periods)
    if not intervals:
        return 0
    total = 0
    start, end = intervals[0]
    for next_start, next_end in intervals[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return total + end - start


def extract_resume_experience(text, as_of=None):
    """Extract non-overlapping work months from resume work-history sections.

    Returns an empty duration when date evidence is absent; explicit duration
    wording is retained as a fallback for resumes without parseable date ranges.
    """
    periods = _collect_employment_periods(text, as_of=as_of)
    if periods:
        internships = [period for period in periods if period["category"] == "internship"]
        full_time = [period for period in periods if period["category"] == "full_time"]
        other_work = [period for period in periods if period["category"] == "other"]
        total_months = _merged_months(periods)
        return {
            "months": total_months,
            "years": total_months / 12,
            "internship_months": _merged_months(internships),
            "full_time_months": _merged_months(full_time),
            "other_work_months": _merged_months(other_work),
            "periods_found": len(periods),
            "approximate": any(period["approximate"] for period in periods),
            "ongoing": any(period["ongoing"] for period in periods),
            "source": "employment dates",
        }

    duration_years = extract_experience(text)
    if duration_years is None:
        return {
            "months": None, "years": None, "internship_months": None,
            "full_time_months": None, "other_work_months": None, "periods_found": 0,
            "approximate": False, "ongoing": False, "source": "unknown",
        }
    return {
        "months": duration_years * 12, "years": float(duration_years),
        "internship_months": None, "full_time_months": None, "other_work_months": None,
        "periods_found": 0, "approximate": True, "ongoing": False,
        "source": "stated duration",
    }


def extract_experience(text):
    text = text or ""
    for pattern in EXPERIENCE_PATTERNS:
        match = pattern.search(text)
        if match:
            return int(match.group(1))
    return None


def extract_education_level(text):
    text = (text or "").lower()
    if re.search(r"\b(ph\.?d\.?|doctorate|doctoral)\b", text):
        return 3
    if re.search(r"\b(m\.?\s?tech|master(?:'s)?|mba|mca|m\.?\s?sc|msc)\b", text):
        return 2
    if re.search(r"\b(b\.?\s?tech|b\.?\s?e\.?|bachelors?|bachelor's|b\.?\s?sc|bsc|bca)\b", text):
        return 1
    return 0


def _component_score(value, available, unknown_value=0.5):
    if not available:
        return None
    return unknown_value if value is None else value


def assess_requirements(resume, job_description, weights=None, thresholds=None):
    """Score recognized requirements; unknown candidate evidence receives neutral credit."""
    weights = {**SCORE_WEIGHTS, **(weights or {})}
    thresholds = {**SUITABILITY_THRESHOLDS, **(thresholds or {})}
    resume_skills = extract_skills(resume)
    jd_skill_requirements = extract_skill_requirements(job_description)
    required = {s for s, info in jd_skill_requirements.items() if info["priority"] == "required"}
    preferred = set(jd_skill_requirements) - required
    matched_required = required & resume_skills
    matched_preferred = preferred & resume_skills
    missing_required = required - resume_skills
    missing_preferred = preferred - resume_skills

    skill_score = None
    if jd_skill_requirements:
        # Required coverage drives the skill score. Preferred coverage adds
        # credit but missing preferred items cannot outweigh complete required
        # coverage.
        if required and preferred:
            skill_score = (
                0.8 * len(matched_required) / len(required)
                + 0.2 * len(matched_preferred) / len(preferred)
            )
        elif required:
            skill_score = len(matched_required) / len(required)
        else:
            skill_score = len(matched_preferred) / len(preferred)

    resume_experience = extract_resume_experience(resume)
    resume_exp = resume_experience["years"]
    jd_exp = extract_experience(job_description)
    exp_value = None if jd_exp is None else (
        None if resume_exp is None else min(resume_exp / jd_exp, 1.0) if jd_exp else 1.0
    )
    resume_edu = extract_education_level(resume)
    jd_edu = extract_education_level(job_description)
    edu_value = None if jd_edu == 0 else (
        None if resume_edu == 0 else float(resume_edu >= jd_edu)
    )

    raw_components = {
        "skills": _component_score(skill_score, bool(jd_skill_requirements)),
        "experience": _component_score(exp_value, jd_exp is not None),
        "education": _component_score(edu_value, jd_edu != 0),
    }
    active_weights = {key: weights[key] for key, value in raw_components.items() if value is not None}
    if active_weights:
        weight_total = sum(active_weights.values())
        score = 100 * sum(raw_components[key] * weight for key, weight in active_weights.items()) / weight_total
    else:
        score = 0.0

    # Explicitly mandatory misses count against the result without acting as an
    # automatic rejection; the deduction is capped so one miss is not decisive.
    mandatory_missing = {s for s in missing_required if jd_skill_requirements[s]["mandatory"]}
    mandatory_penalty = min(15.0, 5.0 * len(mandatory_missing))
    score = max(0.0, score - mandatory_penalty)

    if score >= thresholds["suitable"]:
        label = "Suitable"
    elif score >= thresholds["partially_suitable"]:
        label = "Partially Suitable"
    else:
        label = "Unsuitable"

    return {
        "score": round(score, 2), "suitability": label,
        "matched_skills": sorted(matched_required | matched_preferred),
        "missing_required_skills": sorted(missing_required),
        "missing_preferred_skills": sorted(missing_preferred),
        "required_skills": sorted(required), "preferred_skills": sorted(preferred),
        "mandatory_missing_skills": sorted(mandatory_missing),
        "experience": {**resume_experience, "resume_years": resume_exp, "required_years": jd_exp,
                       "status": "not specified" if jd_exp is None else
                       "not detected" if resume_exp is None else
                       "meets" if resume_exp >= jd_exp else "below requirement"},
        "education": {"resume_level": resume_edu, "required_level": jd_edu,
                      "status": "not specified" if jd_edu == 0 else
                      "not detected" if resume_edu == 0 else
                      "meets" if resume_edu >= jd_edu else "below requirement"},
        "component_scores": {key: None if value is None else round(value * 100, 2)
                             for key, value in raw_components.items()},
        "mandatory_penalty": mandatory_penalty,
    }
