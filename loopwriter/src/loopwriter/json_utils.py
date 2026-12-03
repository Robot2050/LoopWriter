"""
健壮的 LLM 输出 JSON 解析工具。

LLM 输出常带有 markdown 代码围栏、前后解释文字等，
这里按优先级尝试：直接解析 -> 去围栏 -> 截取首个 JSON 片段 -> ast.literal_eval。
"""
import ast
import json
import re
from typing import Any, Optional


_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> Optional[Any]:
    """从 LLM 输出中尽力解析出一个 JSON 对象或数组，失败返回 None。"""
    if text is None:
        return None
    text = text.strip()
    if not text:
        return None

    # 1) 直接解析
    try:
        return json.loads(text)
    except Exception:
        pass

    # 2) 提取 markdown 代码围栏内容
    for m in _FENCE_RE.finditer(text):
        candidate = m.group(1).strip()
        try:
            return json.loads(candidate)
        except Exception:
            continue

    # 3) 截取文本中第一个平衡的 {...} 或 [...] 片段
    candidate = _first_balanced_json(text)
    if candidate is not None:
        try:
            return json.loads(candidate)
        except Exception:
            try:
                return ast.literal_eval(candidate)
            except Exception:
                pass

    # 4) 最后尝试 ast.literal_eval 全串
    try:
        return ast.literal_eval(text)
    except Exception:
        return None


def _first_balanced_json(text: str) -> Optional[str]:
    """找到文本中第一个括号平衡的 JSON 片段（对象或数组）。"""
    start = None
    open_ch = None
    for i, ch in enumerate(text):
        if ch in "{[":
            start = i
            open_ch = ch
            break
    if start is None:
        return None

    close_ch = "}" if open_ch == "{" else "]"
    depth = 0
    in_str = False
    escape = False
    for j in range(start, len(text)):
        ch = text[j]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start:j + 1]
        elif ch in "{[":
            # 另一种括号类型也计入深度，避免提前闭合
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return text[start:j + 1]
    return None


def clamp01(x: Any, default: float = 0.0) -> float:
    """把任意输入安全地折算到 [0, 1] 浮点数。"""
    try:
        v = float(x)
    except Exception:
        return default
    if v != v:  # NaN
        return default
    return max(0.0, min(1.0, v))
