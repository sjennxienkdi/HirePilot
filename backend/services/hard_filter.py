"""Deterministic structured hard-criteria resume filtering & university-tier recognition.

Provides instant (<5ms) zero-LLM evaluation of HR hard requirements on existing & newly screened
candidates:
- Minimum / maximum years of experience
- Minimum education degree (college / bachelor / master / phd)
- University tier (985 / 211 / QS-overseas / any) using authoritative Chinese + global university sets
- Required hard skills (all / any matching against parsed skills + raw resume text)
- Minimum AI match score (0–10) & city/location keyword
"""

from __future__ import annotations

import json
import re
from typing import Any

# Full 39 Project-985 universities (official names + common Chinese abbreviations)
UNIVERSITIES_985: tuple[str, ...] = (
    "清华大学", "北京大学", "浙江大学", "上海交通大学", "复旦大学", "南京大学",
    "中国科学技术大学", "哈尔滨工业大学", "西安交通大学", "武汉大学", "华中科技大学",
    "中山大学", "北京航空航天大学", "北京理工大学", "同济大学", "南开大学", "天津大学",
    "东南大学", "四川大学", "厦门大学", "山东大学", "吉林大学", "中南大学",
    "大连理工大学", "西北工业大学", "华南理工大学", "重庆大学", "电子科技大学",
    "湖南大学", "兰州大学", "东北大学", "中国农业大学", "北京师范大学", "中国人民大学",
    "华东师范大学", "中国海洋大学", "中央民族大学", "西北农林科技大学", "国防科技大学",
)

ALIASES_985: dict[str, str] = {
    "中科大": "中国科学技术大学",
    "上交大": "上海交通大学",
    "哈工大": "哈尔滨工业大学",
    "西交大": "西安交通大学",
    "华科": "华中科技大学",
    "北航": "北京航空航天大学",
    "北理工": "北京理工大学",
    "西工大": "西北工业大学",
    "华南理工": "华南理工大学",
    "成电": "电子科技大学",
    "人大": "中国人民大学",
    "北师大": "北京师范大学",
    "华东师大": "华东师范大学",
    "国防科大": "国防科技大学",
}

# Representative Project-211 universities (non-985; 985 universities are automatically 211 too)
UNIVERSITIES_211_EXTRA: tuple[str, ...] = (
    "北京邮电大学", "北京交通大学", "北京科技大学", "北京工业大学", "北京化工大学",
    "北京林业大学", "北京中医药大学", "北京外国语大学", "北京体育大学", "中国传媒大学",
    "中央财经大学", "中国政法大学", "对外经济贸易大学", "华北电力大学", "中国矿业大学",
    "中国石油大学", "中国地质大学", "中央音乐学院", "上海财经大学", "上海大学",
    "华东理工大学", "东华大学", "上海外国语大学", "海军军医大学", "第二军医大学",
    "南京航空航天大学", "南京理工大学", "河海大学", "南京农业大学", "南京师范大学",
    "中国药科大学", "苏州大学", "江南大学", "合肥工业大学", "安徽大学",
    "福州大学", "南昌大学", "郑州大学", "武汉理工大学", "华中农业大学",
    "华中师范大学", "中南财经政法大学", "湖南师范大学", "暨南大学", "华南师范大学",
    "广西大学", "海南大学", "西南交通大学", "西南财经大学", "西南大学",
    "四川农业大学", "贵州大学", "云南大学", "西藏大学", "西安电子科技大学",
    "长安大学", "西北大学", "陕西师范大学", "空军军医大学", "第四军医大学",
    "哈尔滨工程大学", "东北林业大学", "东北农业大学", "辽宁大学", "大连海事大学",
    "延边大学", "东北师范大学", "内蒙古大学", "太原理工大学", "河北工业大学",
    "天津医科大学", "宁夏大学", "青海大学", "新疆大学", "石河子大学",
    "中国科学院大学", "国科大",
)

ALIASES_211: dict[str, str] = {
    "北邮": "北京邮电大学",
    "西电": "西安电子科技大学",
    "南航": "南京航空航天大学",
    "南理工": "南京理工大学",
    "上财": "上海财经大学",
    "央财": "中央财经大学",
    "华理": "华东理工大学",
    "合工大": "合肥工业大学",
    "哈工程": "哈尔滨工程大学",
    "西南交大": "西南交通大学",
    "中传": "中国传媒大学",
    "武理": "武汉理工大学",
    "苏大": "苏州大学",
}

# Well-known QS Top-100 / prestigious overseas & HK/Macau/TW universities
UNIVERSITIES_OVERSEAS_TOP: tuple[str, ...] = (
    "MIT", "Massachusetts Institute of Technology", "麻省理工",
    "Stanford", "斯坦福", "Harvard", "哈佛", "Carnegie Mellon", "CMU", "卡内基梅隆",
    "UC Berkeley", "Berkeley", "伯克利", "Caltech", "加州理工",
    "Oxford", "牛津大学", "Cambridge", "剑桥大学", "Imperial College", "帝国理工",
    "UCL", "伦敦大学学院", "ETH Zurich", "苏黎世联邦理工", "EPFL",
    "NUS", "National University of Singapore", "新加坡国立",
    "NTU", "Nanyang Technological University", "南洋理工",
    "HKU", "香港大学", "HKUST", "香港科技大学", "CUHK", "香港中文大学",
    "香港理工大学", "香港城市大学",
    "Columbia University", "哥伦比亚大学", "Cornell", "康奈尔",
    "Princeton", "普林斯顿", "Yale", "耶鲁", "University of Chicago", "芝加哥大学",
    "UPenn", "宾夕法尼亚大学", "University of Michigan", "密歇根大学",
    "Georgia Tech", "佐治亚理工", "UIUC", "UCLA", "UCSD", "NYU", "纽约大学",
    "University of Toronto", "多伦多大学", "Waterloo", "滑铁卢大学",
    "University of Tokyo", "东京大学", "Kyoto University", "京都大学",
    "KAIST", "Seoul National University", "University of Melbourne", "墨尔本大学",
    "University of Sydney", "悉尼大学", "UNSW", "新南威尔士大学",
    "University of Edinburgh", "爱丁堡大学", "University of Manchester", "曼彻斯特大学",
    "TU Munich", "慕尼黑工业大学",
)

EDUCATION_RANKS: dict[str, int] = {
    "any": 0,
    "不限": 0,
    "": 0,
    "college": 1,
    "大专": 1,
    "专科": 1,
    "bachelor": 2,
    "本科": 2,
    "学士": 2,
    "master": 3,
    "硕士": 3,
    "研究生": 3,
    "phd": 4,
    "doctor": 4,
    "博士": 4,
}

EDUCATION_LABELS: dict[int, str] = {
    0: "不限",
    1: "大专及以上",
    2: "本科及以上",
    3: "硕士及以上",
    4: "博士",
}

SCHOOL_TIER_LABELS: dict[str, str] = {
    "any": "不限院校",
    "985": "985 院校",
    "211": "985 / 211 院校",
    "top_global": "985 / 211 / 海外名校",
}


def parse_education_rank(raw: str) -> int:
    """Convert any Chinese/English degree string into an ordinal rank (0..4)."""
    txt = (raw or "").strip().lower()
    if not txt or txt in ("any", "不限", "无要求", "未知"):
        return 0
    if any(k in txt for k in ("博士", "phd", "ph.d", "doctor")):
        return 4
    if any(k in txt for k in ("硕士", "研究生", "master", "m.s", "msc", "meng", "mba")):
        return 3
    if any(k in txt for k in ("本科", "学士", "bachelor", "b.s", "b.e", "beng", "统招本", "全日制本")):
        return 2
    if any(k in txt for k in ("大专", "专科", "高职", "associate", "college")):
        return 1
    return 0


_CN_GEO_PREFIXES = (
    "北京", "上海", "天津", "重庆", "杭州", "西安", "桂林", "南京", "武汉", "成都", "广州", "深圳",
    "苏州", "宁波", "青岛", "大连", "沈阳", "长春", "哈尔滨", "合肥", "福州", "厦门", "南昌", "郑州",
    "太原", "济南", "长沙", "昆明", "兰州", "石家庄", "贵阳", "南宁", "海口", "银川", "西宁", "拉萨",
    "乌鲁木齐", "呼和浩特", "无锡", "常州", "扬州", "徐州", "温州", "绍兴", "嘉兴", "烟台", "潍坊",
    "河南", "河北", "山东", "山西", "陕西", "江苏", "浙江", "福建", "广东", "广西", "江西", "安徽",
    "湖北", "湖南", "四川", "云南", "贵州", "辽宁", "吉林", "黑龙江", "内蒙古", "新疆", "青海", "宁夏",
    "海南", "西藏", "甘肃", "华北", "华东", "华南", "华中", "西南", "西北", "东北", "东南", "中南",
    "南方", "北方", "东方", "西方", "中国", "国家", "国防", "中央", "首都",
)


def _match_cn_university(uni: str, text: str, exact_schools: list[str]) -> bool:
    """Match a Chinese university name accurately without substring collisions
    (e.g. '电子科技大学' must NOT match '杭州电子科技大学' or '西安电子科技大学',
    while still matching '毕业于电子科技大学' or '电子科技大学（成都）')."""
    # 1. Exact/prefix match on structured education school entries (most authoritative)
    for sch in exact_schools:
        clean_sch = re.sub(r"[\s（）()·\-]+", "", sch)
        if clean_sch == uni or clean_sch.startswith(uni):
            return True
    # 2. Free-text scan with geographic prefix collision guard
    idx = 0
    while True:
        pos = text.find(uni, idx)
        if pos == -1:
            return False
        prefix_window = text[max(0, pos - 4) : pos]
        if not any(prefix_window.endswith(gp) for gp in _CN_GEO_PREFIXES):
            return True
        idx = pos + len(uni)


def detect_university_info(parsed: dict[str, Any], raw_text: str = "") -> dict[str, str]:
    """Identify the highest-tier university from parsed education entries + raw resume text.

    Returns `{school_name, school_tier}` where `school_tier` is one of:
    `985` | `211` | `海外名校` | `普通院校` | `未识别`.
    """
    edu_schools: list[str] = []
    for item in (parsed.get("education") or []):
        if isinstance(item, dict):
            sch = str(item.get("school") or item.get("university") or "").strip()
            if sch:
                edu_schools.append(sch)
        elif isinstance(item, str) and item.strip():
            edu_schools.append(item.strip())

    # Search parsed education strings first, then top portion of raw resume text
    free_text = (raw_text or "")[:3000]
    search_haystack = "\n".join(edu_schools) + "\n" + free_text
    hay_low = search_haystack.lower()

    # 1. Project 985 check (exact official name with geo-prefix guard or explicit alias)
    for uni in UNIVERSITIES_985:
        if _match_cn_university(uni, free_text, edu_schools):
            return {"school_name": uni, "school_tier": "985"}
    for alias, full_name in ALIASES_985.items():
        if re.search(rf"(?<![\u4e00-\u9fff]){re.escape(alias)}(?![\u4e00-\u9fff])", search_haystack):
            return {"school_name": full_name, "school_tier": "985"}
    if re.search(r"(?:985\s*工程|985\s*高校|双一流\s*985|985/211|985、211|985院校)", search_haystack):
        return {"school_name": edu_schools[0] if edu_schools else "985院校", "school_tier": "985"}

    # 2. Project 211 check
    for uni in UNIVERSITIES_211_EXTRA:
        if _match_cn_university(uni, free_text, edu_schools):
            return {"school_name": uni, "school_tier": "211"}
    for alias, full_name in ALIASES_211.items():
        if re.search(rf"(?<![\u4e00-\u9fff]){re.escape(alias)}(?![\u4e00-\u9fff])", search_haystack):
            return {"school_name": full_name, "school_tier": "211"}
    if re.search(r"(?:211\s*工程|211\s*高校|211院校)", search_haystack):
        return {"school_name": edu_schools[0] if edu_schools else "211院校", "school_tier": "211"}

    # 3. Overseas Top / QS100 check
    for uni in UNIVERSITIES_OVERSEAS_TOP:
        if uni.isascii():
            if re.search(rf"(?<![A-Za-z]){re.escape(uni.lower())}(?![A-Za-z])", hay_low):
                return {"school_name": uni, "school_tier": "海外名校"}
        elif uni in search_haystack:
            return {"school_name": uni, "school_tier": "海外名校"}

    # 4. General university extracted from education field or regex
    if edu_schools:
        return {"school_name": edu_schools[0][:40], "school_tier": "普通院校"}

    m_uni = re.search(r"([\u4e00-\u9fff]{2,14}(?:大学|学院))", (raw_text or "")[:2000])
    if m_uni:
        found = m_uni.group(1)
        if not any(bad in found for bad in ("大数据", "大模型", "某大学", "学校学院")):
            return {"school_name": found, "school_tier": "普通院校"}

    return {"school_name": "", "school_tier": "未识别"}


def normalize_skill_list(raw_skills: list[str] | str | None) -> list[str]:
    if not raw_skills:
        return []
    if isinstance(raw_skills, str):
        parts = re.split(r"[,，、;/\n]+", raw_skills)
    else:
        parts = []
        for s in raw_skills:
            parts.extend(re.split(r"[,，、;/\n]+", str(s or "")))
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        cleaned = p.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            out.append(cleaned)
    return out


def evaluate_candidate_hard_criteria(
    candidate: Any,
    *,
    min_years: float | None = None,
    max_years: float | None = None,
    min_education: str = "any",
    school_tier: str = "any",
    required_skills: list[str] | str | None = None,
    skill_match_mode: str = "all",
    min_score: float | None = None,
    location: str = "",
) -> dict[str, Any]:
    """Evaluate a Candidate ORM object against structured hard criteria.

    Returns `{passed, failed_reasons, years_experience, education_level, education_rank,
    school_name, school_tier, overall_score, missing_required_skills}`.
    """
    try:
        parsed = json.loads(candidate.parsed_json or "{}") if isinstance(candidate.parsed_json, str) else {}
    except Exception:
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}

    raw_text = str(getattr(candidate, "raw_text", "") or "")
    years = float(getattr(candidate, "years_experience", 0.0) or 0.0)
    edu_level = str(getattr(candidate, "education_level", "") or parsed.get("education_level") or "").strip()
    edu_rank = parse_education_rank(edu_level)
    if edu_rank == 0:
        # Fallback check on parsed education items
        for ed in (parsed.get("education") or []):
            if isinstance(ed, dict):
                r = parse_education_rank(str(ed.get("degree") or ""))
                edu_rank = max(edu_rank, r)
    uni_info = detect_university_info(parsed, raw_text)
    cand_school = uni_info["school_name"]
    cand_tier = uni_info["school_tier"]
    score = float(getattr(candidate, "overall_score", 0.0) or 0.0)

    failed_reasons: list[str] = []

    # 1. Experience bounds
    if min_years is not None and min_years > 0:
        if years + 1e-6 < float(min_years):
            failed_reasons.append(f"工作经验不足（{years:g}年 < 要求{float(min_years):g}年）")
    if max_years is not None and max_years > 0:
        if years - 1e-6 > float(max_years):
            failed_reasons.append(f"工作经验超出上限（{years:g}年 > 上限{float(max_years):g}年）")

    # 2. Education threshold
    req_edu_rank = parse_education_rank(min_education)
    if req_edu_rank > 0 and edu_rank < req_edu_rank:
        cur_edu_display = edu_level or "未识别学历"
        req_label = EDUCATION_LABELS.get(req_edu_rank, min_education)
        failed_reasons.append(f"学历不满足{req_label}（当前：{cur_edu_display}）")

    # 3. University tier threshold
    tier_req = (school_tier or "any").strip().lower()
    if tier_req in ("985", "project_985"):
        if cand_tier != "985":
            failed_reasons.append(f"院校不满足 985 要求（当前：{cand_school or cand_tier}）")
    elif tier_req in ("211", "985_211", "211_plus"):
        if cand_tier not in ("985", "211"):
            failed_reasons.append(f"院校不满足 985/211 要求（当前：{cand_school or cand_tier}）")
    elif tier_req in ("top_global", "985_211_overseas", "elite"):
        if cand_tier not in ("985", "211", "海外名校"):
            failed_reasons.append(f"院校不满足 985/211/海外名校要求（当前：{cand_school or cand_tier}）")

    # 4. Required skills hard check (case-insensitive substring over parsed skills + raw text)
    req_skills = normalize_skill_list(required_skills)
    missing_req_skills: list[str] = []
    if req_skills:
        skill_hay = (
            " ".join(str(s) for s in (parsed.get("skills") or [])) + "\n" + raw_text
        ).lower()
        for sk in req_skills:
            sk_low = sk.lower()
            if sk_low.isascii() and len(sk_low) <= 3:
                hit = bool(re.search(rf"(?<![a-z0-9]){re.escape(sk_low)}(?![a-z0-9])", skill_hay))
            else:
                hit = sk_low in skill_hay
            if not hit:
                missing_req_skills.append(sk)
        mode_norm = (skill_match_mode or "all").strip().lower()
        if mode_norm == "any":
            if len(missing_req_skills) == len(req_skills):
                failed_reasons.append(f"未命中任一必备技能（要求：{' / '.join(req_skills)}）")
        else:
            if missing_req_skills:
                failed_reasons.append(f"缺少必备技能：{'、'.join(missing_req_skills[:4])}")

    # 5. Minimum AI match score
    if min_score is not None and min_score > 0:
        if score + 1e-6 < float(min_score):
            failed_reasons.append(f"AI 匹配分低于门槛（{score:.1f} < {float(min_score):.1f}）")

    # 6. City / location keyword
    loc_req = (location or "").strip()
    if loc_req:
        cand_loc = str(getattr(candidate, "location", "") or parsed.get("location") or "").strip()
        loc_hay = f"{cand_loc} {raw_text[:1500]}".lower()
        loc_tokens = [t.strip().lower() for t in re.split(r"[,，、/\s]+", loc_req) if t.strip()]
        if loc_tokens and not any(tok in loc_hay for tok in loc_tokens):
            failed_reasons.append(f"意向/所在城市不匹配「{loc_req}」（当前：{cand_loc or '未写明'}）")

    return {
        "passed": len(failed_reasons) == 0,
        "failed_reasons": failed_reasons,
        "years_experience": years,
        "education_level": edu_level or "未知",
        "education_rank": edu_rank,
        "school_name": cand_school,
        "school_tier": cand_tier,
        "overall_score": round(score, 1),
        "missing_required_skills": missing_req_skills,
    }


def normalize_hard_criteria(raw: dict[str, Any] | str | None) -> dict[str, Any]:
    """Normalize a per-JD hard-criteria JSON payload into a clean canonical dict."""
    if isinstance(raw, str):
        try:
            obj = json.loads(raw or "{}")
        except Exception:
            obj = {}
    elif isinstance(raw, dict):
        obj = raw
    else:
        obj = {}
    if not isinstance(obj, dict):
        obj = {}

    def _opt_float(val: Any) -> float | None:
        if val is None or val == "":
            return None
        try:
            f = float(val)
            return round(f, 1) if f > 0 else None
        except Exception:
            return None

    min_edu = str(obj.get("min_education") or "any").strip().lower()
    if min_edu not in ("any", "college", "bachelor", "master", "phd"):
        r = parse_education_rank(min_edu)
        min_edu = {1: "college", 2: "bachelor", 3: "master", 4: "phd"}.get(r, "any")

    school_tier = str(obj.get("school_tier") or "any").strip().lower()
    if school_tier in ("985_211", "211_plus", "双一流"):
        school_tier = "211"
    elif school_tier in ("985_211_overseas", "elite", "海外名校"):
        school_tier = "top_global"
    elif school_tier not in ("any", "985", "211", "top_global"):
        school_tier = "any"

    skill_mode = str(obj.get("skill_match_mode") or "all").strip().lower()
    if skill_mode not in ("all", "any"):
        skill_mode = "all"

    return {
        "min_years": _opt_float(obj.get("min_years")),
        "max_years": _opt_float(obj.get("max_years")),
        "min_education": min_edu,
        "school_tier": school_tier,
        "required_skills": normalize_skill_list(obj.get("required_skills")),
        "skill_match_mode": skill_mode,
        "min_score": _opt_float(obj.get("min_score")),
        "location": str(obj.get("location") or "").strip()[:100],
    }


def has_active_hard_criteria(criteria: dict[str, Any] | str | None) -> bool:
    c = normalize_hard_criteria(criteria)
    return bool(
        c["min_years"] is not None
        or c["max_years"] is not None
        or c["min_education"] != "any"
        or c["school_tier"] != "any"
        or c["required_skills"]
        or c["min_score"] is not None
        or c["location"]
    )


def format_hard_criteria_summary(criteria: dict[str, Any] | str | None) -> str:
    """Format a concise Chinese 1-line summary of a JD's saved hard criteria."""
    c = normalize_hard_criteria(criteria)
    parts: list[str] = []
    if c["min_years"] is not None and c["max_years"] is not None:
        parts.append(f"经验 {c['min_years']:g}-{c['max_years']:g}年")
    elif c["min_years"] is not None:
        parts.append(f"经验 ≥{c['min_years']:g}年")
    elif c["max_years"] is not None:
        parts.append(f"经验 ≤{c['max_years']:g}年")
    if c["min_education"] != "any":
        edu_map = {"college": "大专及以上", "bachelor": "本科及以上", "master": "硕士及以上", "phd": "仅博士"}
        parts.append(edu_map.get(c["min_education"], c["min_education"]))
    if c["school_tier"] != "any":
        parts.append(SCHOOL_TIER_LABELS.get(c["school_tier"], c["school_tier"]))
    if c["required_skills"]:
        parts.append(f"必备技能：{'/'.join(c['required_skills'][:4])}")
    if c["min_score"] is not None:
        parts.append(f"匹配分 ≥{c['min_score']:.1f}")
    if c["location"]:
        parts.append(f"城市：{c['location']}")
    return " · ".join(parts)


def evaluate_candidate_against_jd_criteria(candidate: Any, jd: Any) -> dict[str, Any]:
    """Evaluate a candidate against the saved `hard_criteria_json` of their JobDescription."""
    raw = getattr(jd, "hard_criteria_json", "{}") if jd is not None else "{}"
    c = normalize_hard_criteria(raw)
    if not has_active_hard_criteria(c):
        return {"has_criteria": False, "passed": True, "failed_reasons": [], "summary": ""}
    ev = evaluate_candidate_hard_criteria(
        candidate,
        min_years=c["min_years"],
        max_years=c["max_years"],
        min_education=c["min_education"],
        school_tier=c["school_tier"],
        required_skills=c["required_skills"],
        skill_match_mode=c["skill_match_mode"],
        min_score=c["min_score"],
        location=c["location"],
    )
    return {
        "has_criteria": True,
        "passed": ev["passed"],
        "failed_reasons": ev["failed_reasons"],
        "summary": format_hard_criteria_summary(c),
        "school_name": ev["school_name"],
        "school_tier": ev["school_tier"],
    }
