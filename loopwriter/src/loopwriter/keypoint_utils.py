"""
keypoint 的解析与构建工具。

最终 keypoint 的对外格式：
    {
        "name": "论文结构完整性与学术规范",
        "criteria_description": "评估回答是否……",
        "1-2": "……", "3-4": "……", "5-6": "……", "7-8": "……", "9-10": "……"
    }
评分区间固定为 5 档、每档跨度 2 分、连续不重叠（1-2 / 3-4 / 5-6 / 7-8 / 9-10），满分 10。
"""
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# -----------------------------
# LLM 输出的正则解析器
# -----------------------------

_METRIC_RE = re.compile(
    r"""
    (?isxm)                              # i:IGNORECASE s:DOTALL x:VERBOSE m:MULTILINE
    ^\s*name\s*[:：]\s*                  # name:
    (?P<name>.+?)\s*                     # 捕获 name（非贪婪）
    (?:\r?\n)+\s*reason\s*[:：]\s*       # reason: (允许空行/缩进)
    (?P<reason>.*?)\s*                   # 捕获 reason（可多行，非贪婪）
    (?=                                  # 截断到下一个 name: 或文本结束
        (?:\r?\n)+\s*name\s*[:：]
        |
        \Z
    )
    """,
    re.IGNORECASE | re.DOTALL | re.MULTILINE | re.VERBOSE,
)

RUBRIC_DESC_PATTERN = re.compile(
    r"""
    ^\s*                      # 行首及可能的空白
    \d+\s*[-–—~]\s*\d+        # 分数区间，如 1-2 / 1–2 / 1 ~ 2
    \s*[:：]\s*               # 中英文冒号
    (?P<desc>.*?)             # 只捕获描述内容（非贪婪）
    (?=                        # 前瞻：下一个区间或文本结束
        \n\s*\d+\s*[-–—~]\s*\d+\s*[:：]
        |
        \Z
    )
    """,
    re.MULTILINE | re.DOTALL | re.VERBOSE,
)

# 评审输出解析（与 llm_reflection.py 相同的 评分:x/总分 格式）
_REVIEW_SCORE_ZH = re.compile(
    r"(?:评分|得分|分数)\s*(?:[:：=]|为|是)?\s*"
    r"(?P<score>\d+(?:\.\d+)?)\s*\D{0,30}?\s*"
    r"(?:/|／|\\)\s*\D{0,30}?\s*"
    r"(?P<total>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_REVIEW_SCORE_EN = re.compile(
    r"(?:score|rating|grade)\s*(?:[:：=]|is|was)?\s*"
    r"(?P<score>\d+(?:\.\d+)?)\s*\D{0,50}?\s*"
    r"(?:/|out\s*of)\s*\D{0,50}?\s*"
    r"(?P<total>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

# 有效性（zeta）解析：指标本身是否落地、适用、一致、可判定
_REVIEW_VALIDITY_ZH = re.compile(
    r"有效性\s*(?:[:：=]|为|是)?\s*"
    r"(?P<score>\d+(?:\.\d+)?)\s*(?:/|／)\s*(?P<total>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_REVIEW_VALIDITY_EN = re.compile(
    r"validity\s*(?:[:：=]|is|was)?\s*"
    r"(?P<score>\d+(?:\.\d+)?)\s*(?:/|out\s*of)\s*(?P<total>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

# 归因解析：response / keypoint / context（响应 / 指标 / 情境）
_REVIEW_ATTR_ZH = re.compile(r"归因\s*[:：=]\s*(?P<attr>[^\n]+)")
_REVIEW_ATTR_EN = re.compile(r"attribution\s*[:：=]\s*(?P<attr>[^\n]+)", re.IGNORECASE)


@dataclass
class SelectedCriterion:
    name: str
    criteria_description: str


def parse_metrics(text: str) -> List[Tuple[str, str]]:
    """解析候选指标（name + reason），按 name 去重。"""
    out: List[Tuple[str, str]] = []
    for m in _METRIC_RE.finditer(text or ""):
        name = m.group("name").strip()
        reason = m.group("reason").strip()
        if name:
            out.append((name, reason))
    uniq: Dict[str, str] = {}
    for n, r in out:
        if n not in uniq:
            uniq[n] = r
    return [(n, uniq[n]) for n in uniq]


def parse_selected(text: str) -> List[SelectedCriterion]:
    """解析筛选融合后的核心指标（name + criteria_description），按 name 去重。"""
    out: List[SelectedCriterion] = []
    for m in _METRIC_RE.finditer(text or ""):
        name = m.group("name").strip()
        desc = m.group("reason").strip()
        if name and desc:
            out.append(SelectedCriterion(name=name, criteria_description=desc))
    uniq: Dict[str, SelectedCriterion] = {}
    for c in out:
        if c.name not in uniq:
            uniq[c.name] = c
    return list(uniq.values())


def parse_rubric_block(text: str) -> List[str]:
    """从评分量表文本中提取每个分数区间对应的描述（不含分数本身），保持顺序。"""
    descriptions = []
    for m in RUBRIC_DESC_PATTERN.finditer(text or ""):
        desc = m.group("desc").strip()
        if desc:
            descriptions.append(desc)
    return descriptions


def renumber_bands(ranges: List[str]) -> Dict[str, str]:
    """把区间描述重编号为 1-2 / 3-4 / ...（每档 2 分、连续不重叠）。"""
    return {f"{2 * i + 1}-{2 * i + 2}": r.strip() for i, r in enumerate(ranges)}


def band_max_score(bands: Dict[str, str]) -> int:
    """从区间键（如 '9-10'）推导该 keypoint 的满分。"""
    max_score = 0
    for key in bands:
        m = re.match(r"\s*(\d+)\s*[-–—~]\s*(\d+)\s*$", key)
        if m:
            max_score = max(max_score, int(m.group(2)))
    return max_score


def build_metrics_block(metrics: List[Tuple[str, str]]) -> str:
    """给筛选融合阶段用的候选指标文本块。"""
    lines = []
    for i, (n, r) in enumerate(metrics, 1):
        lines.append(f"{i}. name: {n}\nreason: {r}")
    return "\n\n".join(lines)


def parse_review_score(text: str, lang: str = "zh") -> List[Dict[str, float]]:
    """解析评审输出中的 评分:x/总分（或 score: x/total）。"""
    pattern = _REVIEW_SCORE_ZH if lang == "zh" else _REVIEW_SCORE_EN
    items = []
    for m in pattern.finditer(text or ""):
        try:
            items.append({
                "score": float(m.group("score")),
                "total": float(m.group("total")),
            })
        except Exception:
            continue
    return items


def parse_validity_score(text: str, lang: str = "zh") -> Optional[Dict[str, float]]:
    """解析评审输出中的有效性得分（有效性:z/10 或 validity: z/10）。

    有效性衡量指标本身是否落地于 query、适用于当前情境、内部一致且可判定，
    对应论文中的 zeta_i。解析失败返回 None，由调用方决定回退策略。
    """
    pattern = _REVIEW_VALIDITY_ZH if lang == "zh" else _REVIEW_VALIDITY_EN
    m = pattern.search(text or "")
    if not m:
        return None
    try:
        return {"score": float(m.group("score")), "total": float(m.group("total"))}
    except Exception:
        return None


def parse_attribution(text: str, lang: str = "zh") -> str:
    """解析归因行：response / keypoint / context（响应 / 指标 / 情境）。"""
    pattern = _REVIEW_ATTR_ZH if lang == "zh" else _REVIEW_ATTR_EN
    m = pattern.search(text or "")
    if not m:
        return ""
    return str(m.group("attr")).strip()
