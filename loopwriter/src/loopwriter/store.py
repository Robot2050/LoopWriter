"""
持久化存储：KeypointMemory（闭环 keypoint 记忆）与 TaskOntology（任务本体）。

两层检索设计：
- 第一层：ontology 节点（每个节点带 summary 摘要，检索时编码摘要）；
- 第二层：memory keypoint 条目（每个条目带 summary 摘要，检索时编码摘要）。
两层的相似度计算共用编码器 phi（论文用 BGE-M3；默认经 build_encoder 构建，
本地模型不可用时回退 NgramEncoder）。dense 后端下对摘要做 embedding 缓存，
增删改时自动失效。

两者均提供完整的 增删改查（CRUD）动态调度 API：
  Memory : add_entry / update_entry / delete_entry / query_entries / list_entries
  Ontology: add_node / update_node / delete_node / query_nodes / list_nodes
并保留控制器运行期使用的 retrieve / update_support / revise_keypoint / prune 等操作。
所有公开方法线程安全（外层数据集并行时会被多个 worker 共享）。
"""
import json
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .encoder import BGEM3Encoder, NgramEncoder, build_encoder  # noqa: F401  (re-export)
from .schemas import Keypoint, MemoryEntry, OntologyNode

# summary 模板兜底（LLM 摘要不可用/失败时使用）
def _template_summary(name: str, description: str, extra: str = "") -> str:
    parts = [name.strip()]
    if description.strip():
        parts.append(description.strip())
    if extra.strip():
        parts.append(extra.strip())
    return "；".join(parts)[:300]


# ---------------------------------------------------------------------------
# Keypoint Memory（Section 3.3）—— 检索第二层
# ---------------------------------------------------------------------------

class KeypointMemory:
    """
    持久化 keypoint memory M。
    条目结构 (k, sigma_k, H_k) + summary 检索摘要，文件为单个 JSON。
    """

    def __init__(self, path: str, encoder=None):
        self.path = path
        self.encoder = encoder or NgramEncoder()
        self._lock = threading.RLock()
        self._entries: Dict[str, MemoryEntry] = {}       # kid -> MemoryEntry
        self._emb_cache: Dict[str, np.ndarray] = {}      # kid -> 摘要 embedding
        self._load()

    # ---------------- 持久化 ----------------

    def _load(self):
        with self._lock:
            if not os.path.exists(self.path):
                self._entries = {}
                return
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._entries = {
                    d["keypoint"]["kid"]: MemoryEntry.from_dict(d)
                    for d in data.get("entries", [])
                }
            except Exception as e:
                print(f"[Memory] 加载失败，使用空 memory: {e}", flush=True)
                self._entries = {}
            self._emb_cache = {}

    def save(self):
        with self._lock:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(
                    {"entries": [e.to_dict() for e in self._entries.values()]},
                    f, ensure_ascii=False, indent=2,
                )
            os.replace(tmp, self.path)

    # ---------------- embedding 缓存 ----------------

    def _embed_summaries(self, kids: List[str]):
        """dense 后端：批量编码缺失缓存的摘要文本。"""
        if not getattr(self.encoder, "supports_dense", False):
            return
        missing = [k for k in kids if k not in self._emb_cache and k in self._entries]
        if not missing:
            return
        texts = [self._entries[k].retrieval_text() for k in missing]
        vecs = self.encoder.embed(texts)
        for k, v in zip(missing, vecs):
            self._emb_cache[k] = v

    # ---------------- CRUD：增 ----------------

    def add_entry(self, keypoint: Keypoint, summary: str = "",
                  init_support: float = 0.5) -> MemoryEntry:
        with self._lock:
            if not summary.strip():
                summary = _template_summary(
                    keypoint.name, keypoint.criteria_description)
            entry = MemoryEntry(keypoint=keypoint, support=init_support,
                                summary=summary.strip())
            self._entries[keypoint.kid] = entry
            self._emb_cache.pop(keypoint.kid, None)
            return entry

    # 兼容旧接口
    def add(self, keypoint: Keypoint, init_support: float) -> MemoryEntry:
        return self.add_entry(keypoint, summary="", init_support=init_support)

    # ---------------- CRUD：改 ----------------

    def update_entry(self, kid: str, name: Optional[str] = None,
                     criteria_description: Optional[str] = None,
                     bands: Optional[Dict[str, str]] = None,
                     grounding: Optional[str] = None,
                     summary: Optional[str] = None,
                     support: Optional[float] = None) -> bool:
        """通用更新；内容或摘要变化时使 embedding 缓存失效。"""
        with self._lock:
            entry = self._entries.get(kid)
            if entry is None:
                return False
            kp = entry.keypoint
            content_changed = False
            if name is not None and name.strip():
                kp.name = name.strip(); content_changed = True
            if criteria_description is not None and criteria_description.strip():
                kp.criteria_description = criteria_description.strip()
                content_changed = True
            if bands:
                kp.bands = {str(k).strip(): str(v).strip() for k, v in bands.items()}
                content_changed = True
            if grounding is not None:
                kp.grounding = grounding.strip()
            if summary is not None:
                entry.summary = summary.strip(); content_changed = True
            elif content_changed:
                # 内容变了但未显式给新摘要：回退为模板摘要，避免检索到过期内容
                entry.summary = _template_summary(kp.name, kp.criteria_description)
            if support is not None:
                entry.support = max(0.0, min(1.0, float(support)))
            entry.updated_at = time.time()
            if content_changed:
                self._emb_cache.pop(kid, None)
            return True

    def revise_keypoint(self, kid: str, new_fields: Dict[str, Any]):
        """Revise：原地重写（保留 provenance），并同步刷新摘要。"""
        self.update_entry(
            kid,
            name=new_fields.get("name"),
            criteria_description=new_fields.get("criteria_description"),
            bands=new_fields.get("bands"),
            summary=new_fields.get("summary"),
        )

    def update_support(self, kid: str, v: float, lam: float,
                       provenance_item: Optional[Dict[str, Any]] = None):
        """指数滑动平均: sigma_i <- (1 - lambda) * sigma_i + lambda * zeta_i（有效性信号）"""
        with self._lock:
            entry = self._entries.get(kid)
            if entry is None:
                return
            entry.support = (1.0 - lam) * entry.support + lam * v
            entry.usage += 1
            entry.updated_at = time.time()
            if provenance_item is not None:
                entry.provenance.append(provenance_item)

    # ---------------- CRUD：删 ----------------

    def delete_entry(self, kid: str) -> bool:
        with self._lock:
            if kid in self._entries:
                del self._entries[kid]
                self._emb_cache.pop(kid, None)
                return True
            return False

    def prune(self, delta_p: float, min_usage: int) -> List[str]:
        """Prune：移除使用次数足够但 support 持续低于 delta_p 的条目。"""
        removed = []
        with self._lock:
            for kid, entry in list(self._entries.items()):
                if entry.usage >= min_usage and entry.support < delta_p:
                    removed.append(kid)
                    del self._entries[kid]
                    self._emb_cache.pop(kid, None)
        return removed

    # ---------------- CRUD：查 ----------------

    def get(self, kid: str) -> Optional[MemoryEntry]:
        with self._lock:
            return self._entries.get(kid)

    def find_by_name(self, name: str) -> Optional[MemoryEntry]:
        with self._lock:
            name = (name or "").strip().lower()
            for entry in self._entries.values():
                if entry.keypoint.name.strip().lower() == name:
                    return entry
            return None

    def list_entries(self) -> List[MemoryEntry]:
        with self._lock:
            return list(self._entries.values())

    def query_entries(self, text: Optional[str] = None, top_k: Optional[int] = None,
                      name: Optional[str] = None, min_support: Optional[float] = None,
                      threshold: float = 0.0) -> List[Tuple[MemoryEntry, float]]:
        """
        通用查询：可按 name 精确过滤 + min_support 过滤 + 按 text 摘要相似度排序。
        返回 (entry, sim) 列表（无 text 时 sim=0）。
        """
        with self._lock:
            candidates = list(self._entries.values())
            if name:
                nl = name.strip().lower()
                candidates = [e for e in candidates if nl in e.keypoint.name.strip().lower()]
            if min_support is not None:
                candidates = [e for e in candidates if e.support >= min_support]
            if not text:
                return [(e, 0.0) for e in candidates]
            return self._rank_by_text(candidates, text, top_k, threshold)

    def retrieve(self, query: str, top_m: int = 5, threshold: float = 0.2
                 ) -> List[Tuple[MemoryEntry, float]]:
        """
        Retrieve（第二层）：按任务相似度 sim(phi(q), phi(summary_k)) 排序，
        返回 top-m 且高于阈值 eta 的条目。
        """
        with self._lock:
            return self._rank_by_text(list(self._entries.values()), query,
                                      top_m, threshold)

    def _rank_by_text(self, entries: List[MemoryEntry], text: str,
                      top_k: Optional[int], threshold: float
                      ) -> List[Tuple[MemoryEntry, float]]:
        if not entries:
            return []
        if getattr(self.encoder, "supports_dense", False):
            kids = [e.keypoint.kid for e in entries]
            self._embed_summaries(kids)
            qv = self.encoder.embed([text])[0]
            mat = np.stack([self._emb_cache[k] for k in kids])
            sims = mat @ qv
            scored = [(e, float(s)) for e, s in zip(entries, sims) if float(s) >= threshold]
        else:
            scored = []
            for e in entries:
                sim = self.encoder.similarity(text, e.retrieval_text())
                if sim >= threshold:
                    scored.append((e, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        if top_k is not None:
            scored = scored[:max(0, top_k)]
        return scored

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


# ---------------------------------------------------------------------------
# Task Ontology（Section 3.4）—— 检索第一层
# ---------------------------------------------------------------------------

class TaskOntology:
    """
    任务本体 O = (V, E)。
    节点跨抽象层级（domain -> category -> concept -> keypoint），
    每个节点带 summary 检索摘要；children 边为 refinement 关系，
    dependencies 边为共现依赖关系。文件为单个 JSON。
    """

    LEVEL_ORDER = {"domain": 0, "category": 1, "concept": 2, "keypoint": 3}

    def __init__(self, path: str, encoder=None):
        self.path = path
        self.encoder = encoder or NgramEncoder()
        self._lock = threading.RLock()
        self._nodes: Dict[str, OntologyNode] = {}        # nid -> node
        self._roots: List[str] = []                      # 根层 node nid
        self._emb_cache: Dict[str, np.ndarray] = {}      # nid -> 摘要 embedding
        self._load()

    # ---------------- 持久化 ----------------

    def _load(self):
        with self._lock:
            if not os.path.exists(self.path):
                self._nodes, self._roots = {}, []
                return
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._nodes = {
                    d["nid"]: OntologyNode.from_dict(d)
                    for d in data.get("nodes", [])
                }
                self._roots = [nid for nid in data.get("roots", []) if nid in self._nodes]
            except Exception as e:
                print(f"[Ontology] 加载失败，使用空 ontology: {e}", flush=True)
                self._nodes, self._roots = {}, []
            self._emb_cache = {}

    def save(self):
        with self._lock:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "roots": self._roots,
                        "nodes": [n.to_dict() for n in self._nodes.values()],
                    },
                    f, ensure_ascii=False, indent=2,
                )
            os.replace(tmp, self.path)

    # ---------------- embedding 缓存 ----------------

    def _embed_summaries(self, nids: List[str]):
        if not getattr(self.encoder, "supports_dense", False):
            return
        missing = [n for n in nids if n not in self._emb_cache and n in self._nodes]
        if not missing:
            return
        texts = [self._nodes[n].retrieval_text() for n in missing]
        vecs = self.encoder.embed(texts)
        for n, v in zip(missing, vecs):
            self._emb_cache[n] = v

    # ---------------- CRUD：增 ----------------

    def add_node(self, node: OntologyNode, parent_nid: Optional[str] = None,
                 summary: Optional[str] = None) -> OntologyNode:
        with self._lock:
            if summary is not None:
                node.summary = summary.strip()
            if not node.summary.strip():
                node.summary = _template_summary(node.name, node.specification)
            self._nodes[node.nid] = node
            self._emb_cache.pop(node.nid, None)
            if parent_nid and parent_nid in self._nodes:
                parent = self._nodes[parent_nid]
                node.parent = parent_nid
                if node.nid not in parent.children:
                    parent.children.append(node.nid)
                parent.updated_at = time.time()
            else:
                node.parent = None
                if node.nid not in self._roots:
                    self._roots.append(node.nid)
            return node

    def attach_keypoint(self, nid: str, keypoint: Keypoint, v: float, lam: float,
                        provenance_item: Optional[Dict[str, Any]] = None):
        """把已验证 keypoint 挂到节点下，并用其验证分数更新节点 support。"""
        with self._lock:
            node = self._nodes.get(nid)
            if node is None:
                return
            node.keypoints.append(keypoint.to_dict())
            node.support = (1.0 - lam) * node.support + lam * v
            node.usage += 1
            node.updated_at = time.time()
            if provenance_item is not None:
                node.provenance.append(provenance_item)

    def detach_keypoint(self, nid: str, kid: str) -> bool:
        with self._lock:
            node = self._nodes.get(nid)
            if node is None:
                return False
            before = len(node.keypoints)
            node.keypoints = [k for k in node.keypoints if k.get("kid") != kid]
            node.updated_at = time.time()
            return len(node.keypoints) < before

    def add_dependency(self, nid_a: str, nid_b: str):
        with self._lock:
            a, b = self._nodes.get(nid_a), self._nodes.get(nid_b)
            if a is None or b is None or nid_a == nid_b:
                return
            if nid_b not in a.dependencies:
                a.dependencies.append(nid_b)
            if nid_a not in b.dependencies:
                b.dependencies.append(nid_a)

    # ---------------- CRUD：改 ----------------

    def update_node(self, nid: str, name: Optional[str] = None,
                    level: Optional[str] = None,
                    specification: Optional[str] = None,
                    summary: Optional[str] = None,
                    support: Optional[float] = None,
                    parent_nid: Optional[str] = "keep") -> bool:
        """通用更新；parent_nid="keep" 保持不变，None 提升为根，其他值改挂。"""
        with self._lock:
            node = self._nodes.get(nid)
            if node is None:
                return False
            content_changed = False
            if name is not None and name.strip():
                node.name = name.strip(); content_changed = True
            if level is not None and level.strip() in self.LEVEL_ORDER:
                node.level = level.strip()
            if specification is not None:
                node.specification = specification.strip(); content_changed = True
            if summary is not None:
                node.summary = summary.strip(); content_changed = True
            elif content_changed:
                node.summary = _template_summary(node.name, node.specification)
            if support is not None:
                node.support = max(0.0, min(1.0, float(support)))
            if parent_nid != "keep":
                self._reparent(nid, parent_nid)
            node.updated_at = time.time()
            if content_changed:
                self._emb_cache.pop(nid, None)
            return True

    def _reparent(self, nid: str, new_parent: Optional[str]):
        node = self._nodes.get(nid)
        if node is None:
            return
        old_parent = self._nodes.get(node.parent) if node.parent else None
        if old_parent and nid in old_parent.children:
            old_parent.children.remove(nid)
        if not node.parent and nid in self._roots:
            self._roots.remove(nid)
        if new_parent and new_parent in self._nodes and new_parent != nid:
            node.parent = new_parent
            if nid not in self._nodes[new_parent].children:
                self._nodes[new_parent].children.append(nid)
        else:
            node.parent = None
            if nid not in self._roots:
                self._roots.append(nid)

    # ---------------- CRUD：删 ----------------

    def delete_node(self, nid: str) -> bool:
        with self._lock:
            if nid not in self._nodes:
                return False
            self._remove_node(nid)
            return True

    def _remove_node(self, nid: str):
        node = self._nodes.get(nid)
        if node is None:
            return
        # 孩子上挂到父节点（或提升为根），避免子树丢失
        for child_id in list(node.children):
            child = self._nodes.get(child_id)
            if child is None:
                continue
            child.parent = node.parent
            if node.parent and node.parent in self._nodes:
                self._nodes[node.parent].children.append(child_id)
            elif child_id not in self._roots:
                self._roots.append(child_id)
        if node.parent and node.parent in self._nodes:
            parent = self._nodes[node.parent]
            if nid in parent.children:
                parent.children.remove(nid)
        if nid in self._roots:
            self._roots.remove(nid)
        for other in self._nodes.values():
            if nid in other.dependencies:
                other.dependencies.remove(nid)
        del self._nodes[nid]
        self._emb_cache.pop(nid, None)

    def prune_nodes(self, delta_o: float, min_usage: int) -> List[str]:
        """Prune：移除 support 长期低于阈值的节点。"""
        removed = []
        with self._lock:
            for nid, node in list(self._nodes.items()):
                if node.usage >= min_usage and node.support < delta_o:
                    self._remove_node(nid)
                    removed.append(nid)
        return removed

    # ---------------- CRUD：查 ----------------

    def get(self, nid: str) -> Optional[OntologyNode]:
        with self._lock:
            return self._nodes.get(nid)

    def list_nodes(self) -> List[OntologyNode]:
        with self._lock:
            return list(self._nodes.values())

    def query_nodes(self, text: Optional[str] = None, top_k: Optional[int] = None,
                    level: Optional[str] = None, threshold: float = 0.0
                    ) -> List[Tuple[OntologyNode, float]]:
        """通用查询：可按 level 过滤 + 按 text 摘要相似度排序。"""
        with self._lock:
            candidates = list(self._nodes.values())
            if level:
                candidates = [n for n in candidates if n.level == level]
            if not text:
                return [(n, 0.0) for n in candidates]
            if getattr(self.encoder, "supports_dense", False):
                nids = [n.nid for n in candidates]
                self._embed_summaries(nids)
                qv = self.encoder.embed([text])[0]
                mat = np.stack([self._emb_cache[n] for n in nids])
                sims = mat @ qv
                scored = [(n, float(s)) for n, s in zip(candidates, sims)
                          if float(s) >= threshold]
            else:
                scored = []
                for n in candidates:
                    sim = self.encoder.similarity(text, n.retrieval_text())
                    if sim >= threshold:
                        scored.append((n, sim))
            scored.sort(key=lambda x: x[1], reverse=True)
            if top_k is not None:
                scored = scored[:max(0, top_k)]
            return scored

    # ---------------- 演化算子 ----------------

    def merge_nodes(self, node_ids: List[str], merged_name: str,
                    merged_specification: str,
                    merged_summary: str = "") -> Optional[OntologyNode]:
        """Merge：把多个节点合并为一个新节点，原子节点的 keypoints/provenance 全部迁移。"""
        with self._lock:
            ids = [i for i in node_ids if i in self._nodes]
            if len(ids) < 2:
                return None
            support_sum, usage_sum, keypoints, provenance = 0.0, 0, [], []
            for nid in ids:
                n = self._nodes[nid]
                support_sum += n.support * max(1, n.usage)
                usage_sum += max(1, n.usage)
                keypoints.extend(n.keypoints)
                provenance.extend(n.provenance)
            merged = OntologyNode(
                name=merged_name,
                level=self._nodes[ids[0]].level,
                specification=merged_specification,
                support=support_sum / usage_sum if usage_sum else 0.5,
                usage=usage_sum,
                summary=merged_summary,
                keypoints=keypoints,
                provenance=provenance,
            )
            parent_nid = self._nodes[ids[0]].parent
            self.add_node(merged, parent_nid)
            for nid in ids:
                for child_id in list(self._nodes[nid].children):
                    if child_id in self._nodes and child_id != merged.nid:
                        self._nodes[child_id].parent = merged.nid
                        if child_id not in merged.children:
                            merged.children.append(child_id)
            for nid in ids:
                self._remove_node(nid)
            return merged

    def split_node(self, nid: str, children_specs: List[Dict[str, str]]) -> List[OntologyNode]:
        """Split：把负担过重的节点拆分为多个子节点，keypoints 保留在父节点供追溯。"""
        new_nodes = []
        with self._lock:
            node = self._nodes.get(nid)
            if node is None or not children_specs:
                return new_nodes
            child_level = {
                "domain": "category", "category": "concept",
                "concept": "keypoint", "keypoint": "keypoint",
            }.get(node.level, "concept")
            for spec in children_specs:
                child = OntologyNode(
                    name=spec.get("name", "").strip() or node.name,
                    level=child_level,
                    specification=spec.get("specification", "").strip(),
                    support=node.support,
                    summary=spec.get("summary", "").strip(),
                )
                self.add_node(child, nid)
                new_nodes.append(child)
            node.updated_at = time.time()
        return new_nodes

    # ---------------- 摘要（供 LLM 定位/维护使用） ----------------

    def summary_text(self, max_nodes: int = 60) -> str:
        """生成缩进树文本摘要；节点过多时按 usage+support 截断。"""
        with self._lock:
            if not self._nodes:
                return "(empty ontology)"

            if len(self._nodes) > max_nodes:
                ranked = sorted(
                    self._nodes.values(),
                    key=lambda n: (n.usage, n.support),
                    reverse=True,
                )[:max_nodes]
                keep = {n.nid for n in ranked}
                for n in ranked:
                    p = n.parent
                    while p and p in self._nodes and p not in keep:
                        keep.add(p)
                        p = self._nodes[p].parent
            else:
                keep = set(self._nodes.keys())

            lines: List[str] = []

            def walk(nid: str, depth: int):
                node = self._nodes.get(nid)
                if node is None or nid not in keep:
                    return
                indent = "  " * depth
                spec = node.specification.replace("\n", " ")[:120]
                lines.append(
                    f"{indent}- [{node.level}] {node.name} "
                    f"(nid={node.nid}, support={node.support:.2f}, usage={node.usage})"
                    + (f" :: {spec}" if spec else "")
                )
                for child_id in node.children:
                    walk(child_id, depth + 1)

            for root_id in self._roots:
                walk(root_id, 0)
            walked = set()
            for ln in lines:
                m = re.search(r"nid=(\S+?)\)", ln)
                if m:
                    walked.add(m.group(1))
            for nid in keep - walked:
                node = self._nodes.get(nid)
                if node is not None:
                    lines.append(
                        f"- [{node.level}] {node.name} "
                        f"(nid={node.nid}, support={node.support:.2f}, usage={node.usage})"
                    )
            return "\n".join(lines) if lines else "(empty ontology)"

    def __len__(self) -> int:
        with self._lock:
            return len(self._nodes)
