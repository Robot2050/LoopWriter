"""
LoopWriter 数据结构定义。

keypoint 采用评分量表格式：
    {
        "name": "指标名称",
        "criteria_description": "该指标的评估要点与判定依据",
        "1-2": "...", "3-4": "...", "5-6": "...", "7-8": "...", "9-10": "..."
    }
评分区间固定为 5 档、每档跨度 2 分、连续不重叠，满分 x_i^max = 10（论文附录 B）。

memory 中每个条目 (k, sigma_k, H_k):
    sigma_k (support)   : 支持度得分 ∈ [0, 1]
    H_k (provenance)    : 该 keypoint 服务过的 prompt 与验证结果记录

ontology 节点保持自有格式（高维专业知识），不与 keypoint 同构：
    name / level / specification / summary / 层级边与共现依赖 / provenance，
    用于在检索命中或覆盖不足时指导 keypoint 的生成。
"""
import re
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

from .keypoint_utils import band_max_score

SCORE_BAND_KEYS = ("1-2", "3-4", "5-6", "7-8", "9-10")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _normalize_bands(bands: Any) -> Dict[str, str]:
    """把任意输入整理为 {'1-2': desc, ...} 的有序区间字典。"""
    out: Dict[str, str] = {}
    if isinstance(bands, dict):
        # 按键的起始分数排序
        def start_of(k: str) -> int:
            import re
            m = re.match(r"\s*(\d+)", str(k))
            return int(m.group(1)) if m else 0
        for k in sorted(bands.keys(), key=start_of):
            v = str(bands[k]).strip()
            if v:
                out[str(k).strip()] = v
    return out


@dataclass
class Keypoint:
    """
    keypoint（评分量表格式）：
    name + criteria_description + 评分区间描述（bands）。
    """
    name: str                                # 指标名称
    criteria_description: str                # 评估要点与判定依据
    bands: Dict[str, str] = field(default_factory=dict)  # {"1-2": ..., "3-4": ..., ...}（5 档 × 2 分，满分 10）
    grounding: str = ""                      # 来自 prompt 的证据
    source: str = "mined"                    # mined / retrieved / ontology / manual
    kid: str = ""                            # 稳定 id（memory 条目沿用）

    def __post_init__(self):
        if not self.kid:
            self.kid = _new_id("kp")
        self.bands = _normalize_bands(self.bands)

    # ---------------- 对外格式 ----------------

    def to_flat_dict(self) -> Dict[str, Any]:
        """keypoint 的对外扁平 dict（区间键与 name/criteria_description 平铺）。"""
        item: Dict[str, Any] = {
            "name": self.name,
            "criteria_description": self.criteria_description,
        }
        item.update(self.bands)
        return item

    def max_score(self) -> int:
        """该 keypoint 的满分（由区间键推导，缺省 10）。"""
        return band_max_score(self.bands) or 10

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "criteria_description": self.criteria_description,
            "bands": dict(self.bands),
            "grounding": self.grounding,
            "source": self.source,
            "kid": self.kid,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Keypoint":
        # 兼容直接输出的扁平结构：区间键与 name/criteria_description 平铺
        known = {"name", "criteria_description", "bands", "grounding",
                 "source", "kid", "specification", "criterion", "sim", "support",
                 "layer", "via_node"}
        bands = d.get("bands")
        if not bands:
            bands = {k: v for k, v in d.items()
                     if k not in known and isinstance(v, str)
                     and re.match(r"\s*\d+\s*[-–—~]\s*\d+\s*$", k)}
        return Keypoint(
            name=str(d.get("name", "")).strip(),
            criteria_description=str(
                d.get("criteria_description", d.get("criterion", d.get("specification", "")))
            ).strip(),
            bands=_normalize_bands(bands),
            grounding=str(d.get("grounding", "")).strip(),
            source=str(d.get("source", "mined")).strip() or "mined",
            kid=str(d.get("kid", "")).strip() or _new_id("kp"),
        )

    def brief(self) -> str:
        return f"[{self.name}] {self.criteria_description} (满分 {self.max_score()})"


@dataclass
class MemoryEntry:
    """Memory 条目 (k, sigma_k, H_k)；summary 为该条目内容的检索摘要。"""
    keypoint: Keypoint
    support: float = 0.5            # sigma_k ∈ [0, 1]
    usage: int = 0                  # 被部署（参与验证）的次数
    summary: str = ""               # 检索用摘要（编码对象）
    provenance: List[Dict[str, Any]] = field(default_factory=list)  # H_k
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def retrieval_text(self) -> str:
        """检索时实际被编码的文本：优先摘要，缺失时回退为内容拼接。"""
        if self.summary.strip():
            return self.summary.strip()
        kp = self.keypoint
        return f"{kp.name}\n{kp.criteria_description}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "keypoint": self.keypoint.to_dict(),
            "support": self.support,
            "usage": self.usage,
            "summary": self.summary,
            "provenance": self.provenance,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "MemoryEntry":
        return MemoryEntry(
            keypoint=Keypoint.from_dict(d.get("keypoint", {})),
            support=float(d.get("support", 0.5)),
            usage=int(d.get("usage", 0)),
            summary=str(d.get("summary", "")),
            provenance=list(d.get("provenance", [])),
            created_at=float(d.get("created_at", time.time())),
            updated_at=float(d.get("updated_at", time.time())),
        )


@dataclass
class OntologyNode:
    """
    Ontology O = (V, E) 中的节点（高维专业知识，格式独立于 keypoint）；
    summary 为该节点内容的检索摘要。
    level: domain -> category -> concept -> keypoint 四个抽象层级。
    边: children 表示 refinement 关系，dependencies 表示共现依赖关系。
    keypoints 字段保留验证来源的 keypoint（追溯用），节点本身保存高维专业知识。
    """
    name: str
    level: str = "concept"          # domain / category / concept / keypoint
    specification: str = ""         # 该概念的专业知识描述
    support: float = 0.5
    usage: int = 0
    summary: str = ""               # 检索用摘要（编码对象）
    nid: str = ""
    parent: Optional[str] = None
    children: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    keypoints: List[Dict[str, Any]] = field(default_factory=list)   # 已验证 keypoint（追溯用）
    provenance: List[Dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self):
        if not self.nid:
            self.nid = _new_id("node")

    def retrieval_text(self) -> str:
        """检索时实际被编码的文本：优先摘要，缺失时回退为内容拼接。"""
        if self.summary.strip():
            return self.summary.strip()
        return f"{self.name}\n{self.specification}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "OntologyNode":
        node = OntologyNode(
            name=str(d.get("name", "")).strip(),
            level=str(d.get("level", "concept")).strip() or "concept",
            specification=str(d.get("specification", "")).strip(),
            support=float(d.get("support", 0.5)),
            usage=int(d.get("usage", 0)),
            summary=str(d.get("summary", "")),
            nid=str(d.get("nid", "")).strip() or _new_id("node"),
            parent=d.get("parent"),
            children=list(d.get("children", [])),
            dependencies=list(d.get("dependencies", [])),
            keypoints=list(d.get("keypoints", [])),
            provenance=list(d.get("provenance", [])),
            created_at=float(d.get("created_at", time.time())),
            updated_at=float(d.get("updated_at", time.time())),
        )
        return node
