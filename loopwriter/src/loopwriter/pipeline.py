"""
LoopWriter 闭环主流程（keypoint 采用评分量表格式）。

对单个写作 query 的处理步骤：
  1. Retrieve（两层检索）:
       第一层 ontology  —— 按 query 与节点【检索摘要】的相似度定位高维专业知识概念，
                          作为专家知识注入指标生成与缺失构建环节；
       第二层 memory    —— 按 query 与条目【检索摘要】的相似度取 top-m 已验证 keypoint
  2. 指标生成（METRIC_GEN）  : 生成 15~20 条候选指标（name + reason），
                              可注入第一层检索到的专业知识
  3. 筛选融合（SELECT_AND_DESC）: 压缩为 5~8 条核心指标（name + criteria_description）
  4. 量表生成（RUBRIC_GEN）  : 逐指标生成 5 个评分区间（每档 2 分，满分 10）—— 内层可串行/并行
  5. Consolidate            : 检索 + 新挖掘合并为工作集 K_hat(q)
                              （优先级：query 显式约束 > query 隐含要求 > 检索知识）
  6. Coverage 检查           : 覆盖度低于 tau_cov 时用 ontology 专业知识重新解读 query、
                              构建缺失指标（同样走量表生成）并细化写作计划
  7. Generate               : y ~ pi(. | x_q)，x_q = [q; K_hat(q)]
  8. Evaluate               : 联合验证（joint verification，一次调用）—— 逐 keypoint
                              双通道评审（满意度 chi + 有效性 zeta + 归因诊断 h）
  9. Update memory          : 新条目生成检索摘要入库；support 以有效性 zeta 指数
                              滑动平均更新；有效性低且诊断归因于指标本身的条目
                              revise（重写描述并重新生成量表）；prune 弱条目
 10. Ontology evolution     : 已验证 keypoint 的知识经 extend 提炼进 ontology（高维概念），
                              定期执行 merge/split/prune 维护
（9、10 仅在 enable_state_update=True 时执行；基准评测时冻结状态以杜绝测试间信息泄漏）
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.llm import Agent

from .keypoint_utils import (
    SelectedCriterion,
    build_metrics_block,
    parse_attribution,
    parse_metrics,
    parse_review_score,
    parse_rubric_block,
    parse_selected,
    parse_validity_score,
    renumber_bands,
)
from .json_utils import clamp01, extract_json
from .prompts import (
    consolidate_prompt,
    coverage_prompt,
    evaluation_joint_prompt,
    evaluation_prompt,
    metric_gen_prompt,
    ontology_construct_prompt,
    ontology_extend_prompt,
    ontology_locate_prompt,
    ontology_maintenance_prompt,
    revise_prompt,
    rubric_gen_prompt,
    select_and_desc_prompt,
    summary_batch_prompt,
    writer_prompt,
    writing_plan_prompt,
)
from .schemas import Keypoint, OntologyNode
from .store import KeypointMemory, TaskOntology, _template_summary


@dataclass
class LoopWriterConfig:
    """流程超参数。"""
    lang: str = "zh"                       # prompt 模板语言: zh / en
    # 编码器 phi
    encoder_backend: str = "auto"          # auto / bge / ngram
    encoder_path: str = r"D:\alunwen4\models\bge-m3"
    encoder_device: str = "cpu"
    # 两层检索
    retrieve_top_m: int = 5                # m: 第二层 memory 检索条数（也是合并后上限）
    sim_threshold: float = 0.15            # eta: memory 层相似度阈值
    ont_retrieve_top_k: int = 3            # 第一层 ontology 节点检索条数
    ont_sim_threshold: float = 0.30        # 第一层相似度阈值
    use_memory: bool = True                # False = 消融 memory
    # keypoint 挖掘
    min_selected: int = 5                  # 筛选融合后核心指标下限（论文：5~8 条）
    max_selected: int = 8                  # 筛选融合后核心指标上限
    rubric_bands: int = 5                  # 单个指标评分区间数（论文：5 档 × 2 分，满分 10）
    # ontology
    use_ontology: bool = True              # False = 消融 ontology
    tau_cov: float = 0.75                  # tau_cov: 覆盖度阈值
    validate_threshold: float = 0.7        # keypoint 有效性验证通过阈值（知识进入 ontology）
    maintenance_interval: int = 5          # 每处理多少个 query 做一次 merge/split/prune 维护
    ont_delta_prune: float = 0.35          # ontology prune support 阈值
    ont_min_usage: int = 3                 # ontology prune 最小使用次数
    # memory update
    lam: float = 0.4                       # lambda: 指数滑动平均系数
    init_support: float = 0.5              # 新条目初始 support
    revise_threshold: float = 0.5          # 有效性得分低于该值触发 revise
    delta_prune: float = 0.3               # delta_p: memory prune support 阈值
    min_usage: int = 3                     # memory prune 最小使用次数
    # 检索摘要
    summary_llm: bool = True               # 用 LLM 生成检索摘要（失败回退模板摘要）
    # 状态更新（论文附录 State Isolation：基准评测时冻结 memory/ontology，只读不写）
    enable_state_update: bool = True       # False = 冻结状态（跳过 memory/ontology 更新）
    # 生成 / 评估
    temperature: float = 0.7               # 分析类调用（挖掘 / 验证等）
    top_p: float = 0.8                     # 分析类调用
    max_length: int = 24576                # 分析类调用最大生成长度
    writer_temperature: float = 0.7        # writer 响应生成
    writer_top_p: float = 1.0              # writer 响应生成（论文：top-p 1.0）
    writer_system: str = "You are a helpful assistant."
    evaluator_system: str = "You are a helpful assistant."
    analyst_system: str = "You are a helpful assistant."
    # 内层并行（量表生成 / extend / 评审回退）
    inner_workers: int = 4                 # 1 = 内层全部串行；>1 = 内层并行（论文：4 workers）
    # 其他
    call_sleep: float = 0.0                # 每次 LLM 调用后的休眠秒数（限流用）
    verbose: bool = False


class LoopWriter:
    """
    LoopWriter 闭环框架。

    memory / ontology 为共享持久化存储（线程安全），
    外层串行或并行处理多个 query 时，所有 worker 共享同一份记忆与本体，
    从而实现跨任务的知识积累；两个存储共享同一个编码器 phi。
    """

    def __init__(self, config: LoopWriterConfig,
                 memory: Optional[KeypointMemory] = None,
                 ontology: Optional[TaskOntology] = None,
                 encoder=None):
        self.cfg = config
        self.memory = memory
        self.ontology = ontology
        # 统一两个存储的编码器（两层检索共用 phi）
        if encoder is not None:
            if self.memory is not None:
                self.memory.encoder = encoder
            if self.ontology is not None:
                self.ontology.encoder = encoder
        self._state_lock = threading.Lock()
        self._processed_since_maintenance = 0

    # ------------------------------------------------------------------
    # 基础工具
    # ------------------------------------------------------------------

    def _call_agent(self, prompt: str, system: Optional[str] = None,
                    max_length: Optional[int] = None,
                    top_p: Optional[float] = None,
                    temperature: Optional[float] = None) -> str:
        """统一的 LLM 调用入口，失败抛异常。"""
        agent = Agent(system or self.cfg.analyst_system)
        response, success = agent.run(
            prompt,
            top_p=top_p if top_p is not None else self.cfg.top_p,
            temperature=temperature if temperature is not None else self.cfg.temperature,
            max_length=max_length or self.cfg.max_length,
        )
        if not success:
            raise RuntimeError("LLM agent call failed after retries.")
        if self.cfg.call_sleep > 0:
            time.sleep(self.cfg.call_sleep)
        return response

    def _map(self, fn, items: List[Any], desc: str = "") -> List[Any]:
        """
        内层串行/并行执行器：
        inner_workers <= 1 时串行；>1 时用线程池并行，保持结果顺序与输入一致。
        """
        if not items:
            return []
        if self.cfg.inner_workers <= 1 or len(items) == 1:
            return [fn(item) for item in items]
        results: List[Any] = [None] * len(items)
        with ThreadPoolExecutor(max_workers=min(self.cfg.inner_workers, len(items))) as executor:
            future_to_idx = {executor.submit(fn, item): i for i, item in enumerate(items)}
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()
        return results

    def _log(self, msg: str):
        if self.cfg.verbose:
            print(f"[LoopWriter] {msg}", flush=True)

    # ------------------------------------------------------------------
    # 主入口：单个 query 的完整闭环
    # ------------------------------------------------------------------

    def run(self, query: str, index: Any = None) -> Dict[str, Any]:
        cfg = self.cfg
        t0 = time.time()
        trace: Dict[str, Any] = {"index": index, "query": query}

        # 1. Retrieve（两层检索：ontology 专业知识层 + keypoint 记忆层） ----
        ont_expertise, retrieved_kps = self._retrieve_two_layer(query)
        trace["ontology_expertise"] = ont_expertise
        trace["retrieved"] = retrieved_kps
        self._log(
            f"two-layer retrieve: {len(ont_expertise)} ontology concepts, "
            f"{len(retrieved_kps)} memory keypoints"
        )

        # 2. 指标生成（15~20 条候选，注入 ontology 专业知识） --------------
        candidates = self._generate_metrics(query, ont_expertise)
        trace["num_candidates"] = len(candidates)
        self._log(f"metric gen: {len(candidates)} candidates")

        # 3. 筛选融合（5~8 条核心指标） ------------------------------------
        selected = self._select_and_fuse(query, candidates)
        trace["selected_criteria"] = [
            {"name": c.name, "criteria_description": c.criteria_description}
            for c in selected
        ]
        self._log(f"select & fuse: {len(selected)} core criteria")

        # 4. 量表生成（逐指标评分区间，内层并行） ---------------------------
        mined_kps = self._generate_rubrics(query, selected, source="mined")
        trace["mined_keypoints"] = [kp.to_dict() for kp in mined_kps]
        self._log(f"rubric gen: {len(mined_kps)} keypoints")

        # 5. Consolidate（合并为工作集 K_hat(q)） --------------------------
        working_kps = self._consolidate(query, retrieved_kps, mined_kps)
        trace["working_keypoints_after_consolidate"] = [kp.to_dict() for kp in working_kps]

        # 6. Coverage 检查 + ontology 补偿 ---------------------------------
        plan = ""
        coverage_info = {"coverage": 1.0, "uncovered_aspects": []}
        ontology_triggered = False
        if cfg.use_ontology and self.ontology is not None:
            coverage_info = self._check_coverage(query, working_kps)
            if coverage_info["coverage"] < cfg.tau_cov:
                ontology_triggered = True
                self._log(
                    f"coverage {coverage_info['coverage']:.2f} < tau_cov "
                    f"{cfg.tau_cov}, ontology triggered"
                )
                extra_kps, plan = self._ontology_guidance(
                    query, coverage_info["uncovered_aspects"], working_kps,
                    ont_expertise,
                )
                working_kps = working_kps + extra_kps
        trace["coverage"] = coverage_info
        trace["ontology_triggered"] = ontology_triggered
        trace["writing_plan"] = plan
        trace["working_keypoints"] = [kp.to_dict() for kp in working_kps]
        # keypoints 对外格式：扁平结构（区间键平铺）
        trace["keypoints"] = [kp.to_flat_dict() for kp in working_kps]

        # 7. Generate ------------------------------------------------------
        response = self._generate(query, working_kps, plan)
        trace["response"] = response
        self._log(f"generation: {len(response)} chars")

        # 8. Evaluate（joint verification：一次调用联合评审，逐 keypoint 解析）
        scores = self._evaluate(query, response, working_kps)
        trace["scores"] = scores
        if self.cfg.verbose:
            mean_x = sum(s["x"] for s in scores) / len(scores) if scores else 0.0
            mean_z = sum(s["z"] for s in scores) / len(scores) if scores else 0.0
            self._log(f"evaluation: mean chi = {mean_x:.3f}, mean zeta = {mean_z:.3f}")

        # support 加权满意度（诊断量）
        reward = self._support_weighted_satisfaction(working_kps, scores)
        trace["support_weighted_satisfaction"] = reward

        # 9. Update memory（摘要入库 / support 更新 / revise / prune） ------
        # 10. Ontology evolution（extend + 定期维护） -----------------------
        # 论文附录 State Isolation：基准评测时状态冻结（只读不写），
        # 防止测试样本间的信息泄漏；训练 / 在线运行时开启更新。
        if cfg.enable_state_update:
            update_info = self._update_memory(query, index, working_kps, scores)
            evolution_info = self._evolve_ontology(query, index, working_kps, scores)
        else:
            update_info = {"updated": 0, "added": 0, "revised": 0, "pruned": 0,
                           "frozen": True}
            evolution_info = {"extended": 0, "maintenance": None, "frozen": True}
        trace["memory_update"] = update_info
        trace["ontology_evolution"] = evolution_info

        trace["elapsed_seconds"] = round(time.time() - t0, 2)
        trace["final_response"] = response
        return trace

    # ------------------------------------------------------------------
    # Stage 1: 两层检索
    # ------------------------------------------------------------------

    def _retrieve_two_layer(self, query: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        第一层：ontology 节点按检索摘要做相似度定位，返回高维专业知识概念
               （用于指导指标生成与缺失构建，而非直接作为 keypoint）；
        第二层：memory 条目按检索摘要做相似度检索，返回已验证 keypoint。
        """
        cfg = self.cfg
        expertise: List[Dict[str, Any]] = []
        retrieved: List[Dict[str, Any]] = []

        # ---- 第一层：ontology 专业知识 ----
        if cfg.use_ontology and self.ontology is not None and len(self.ontology) > 0:
            node_hits = self.ontology.query_nodes(
                query, top_k=cfg.ont_retrieve_top_k, threshold=cfg.ont_sim_threshold,
            )
            for node, sim in node_hits:
                expertise.append({
                    "nid": node.nid,
                    "name": node.name,
                    "level": node.level,
                    "specification": node.specification,
                    "sim": round(sim, 4),
                    "support": node.support,
                })

        # ---- 第二层：memory keypoint ----
        if cfg.use_memory and self.memory is not None and len(self.memory) > 0:
            entry_hits = self.memory.retrieve(
                query, top_m=cfg.retrieve_top_m, threshold=cfg.sim_threshold,
            )
            for entry, sim in entry_hits:
                kp = Keypoint.from_dict(entry.keypoint.to_dict())
                kp.source = "retrieved"
                retrieved.append({
                    **kp.to_dict(),
                    "sim": round(sim, 4),
                    "support": entry.support,
                    "layer": "memory",
                })
        return expertise, retrieved

    def _expertise_texts(self, ont_expertise: List[Dict[str, Any]]) -> List[str]:
        """把第一层检索到的节点整理为可注入 prompt 的专业知识文本。"""
        out = []
        for e in ont_expertise:
            if e.get("specification"):
                out.append(f"{e['name']}: {e['specification']}")
            elif e.get("name"):
                out.append(e["name"])
        return out

    # ------------------------------------------------------------------
    # Stage 2: 指标生成（METRIC_GEN，可注入 ontology 专业知识）
    # ------------------------------------------------------------------

    def _generate_metrics(self, query: str,
                          ont_expertise: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
        cfg = self.cfg
        expertise = self._expertise_texts(ont_expertise)
        prompt = metric_gen_prompt(cfg.lang, query, expertise=expertise)
        try:
            text = self._call_agent(prompt)
        except Exception as e:
            self._log(f"metric gen failed: {e}")
            return []
        return parse_metrics(text)

    # ------------------------------------------------------------------
    # Stage 3: 筛选融合（SELECT_AND_DESC）
    # ------------------------------------------------------------------

    def _select_and_fuse(self, query: str,
                         candidates: List[Tuple[str, str]]) -> List[SelectedCriterion]:
        cfg = self.cfg
        if not candidates:
            return []
        metrics_block = build_metrics_block(candidates)
        prompt = select_and_desc_prompt(cfg.lang, query, metrics_block)
        selected: List[SelectedCriterion] = []
        try:
            text = self._call_agent(prompt)
            selected = parse_selected(text)
        except Exception as e:
            self._log(f"select & fuse failed: {e}")

        # 边界处理：不足 min_selected 则用去重候选补足，超出 max_selected 则截断
        if len(selected) < cfg.min_selected:
            existing = {c.name for c in selected}
            for n, r in candidates:
                if len(selected) >= cfg.min_selected:
                    break
                if n not in existing:
                    selected.append(SelectedCriterion(name=n, criteria_description=r))
                    existing.add(n)
        return selected[: cfg.max_selected]

    # ------------------------------------------------------------------
    # Stage 4: 量表生成（RUBRIC_GEN，逐指标内层并行）
    # ------------------------------------------------------------------

    def _generate_rubrics(self, query: str, criteria: List[SelectedCriterion],
                          source: str = "mined",
                          grounding: str = "") -> List[Keypoint]:
        cfg = self.cfg

        def one_criterion(c: SelectedCriterion) -> Optional[Keypoint]:
            try:
                text = self._call_agent(
                    rubric_gen_prompt(cfg.lang, query, c.name, c.criteria_description)
                )
            except Exception as e:
                self._log(f"rubric gen failed for {c.name}: {e}")
                return None
            ranges = parse_rubric_block(text)
            # 论文量表契约：恰好 5 个连续 2 分区间（1-2 ... 9-10），满分 10；
            # 少于 rubric_bands 档视为解析失败，多于则截断到前 5 档
            if len(ranges) < cfg.rubric_bands:
                return None
            bands = renumber_bands(ranges[: cfg.rubric_bands])
            return Keypoint(
                name=c.name,
                criteria_description=c.criteria_description,
                bands=bands,
                grounding=grounding,
                source=source,
            )

        results = self._map(one_criterion, criteria, desc="rubric_gen")
        return [kp for kp in results if kp is not None]

    # ------------------------------------------------------------------
    # Stage 5: Consolidate
    # ------------------------------------------------------------------

    def _consolidate(self, query: str, retrieved_kps: List[Dict[str, Any]],
                     mined_kps: List[Keypoint]) -> List[Keypoint]:
        cfg = self.cfg
        if not retrieved_kps:
            return mined_kps
        if not mined_kps and retrieved_kps:
            return [self._kp_from_retrieved(d) for d in retrieved_kps]

        retrieved_payload = [
            {**(d["keypoint"] if "keypoint" in d else Keypoint.from_dict(d).to_dict()),
             "support": d.get("support", cfg.init_support), "sim": d.get("sim")}
            for d in retrieved_kps
        ]
        prompt = consolidate_prompt(
            cfg.lang, query, retrieved_payload,
            [kp.to_flat_dict() | {"grounding": kp.grounding} for kp in mined_kps],
        )
        data = None
        try:
            text = self._call_agent(prompt)
            data = extract_json(text)
        except Exception as e:
            self._log(f"consolidate failed: {e}")

        merged: List[Keypoint] = []
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("name") and item.get("criteria_description"):
                    kp = Keypoint.from_dict(item)
                    # 与 memory 中已有条目同名（语义等价）时沿用的 kid 与
                    # support 轨迹，实现论文中的 consolidate（合并等价条目），
                    # 无论该版本标注为 retrieved 还是 mined
                    if self.memory is not None:
                        old = self.memory.find_by_name(kp.name)
                        if old is not None:
                            kp.kid = old.keypoint.kid
                        elif kp.source == "retrieved":
                            kp.kid = str(item.get("kid", kp.kid))
                    merged.append(kp)

        if merged:
            return merged

        # 回退：名称级去重。冲突优先级（论文）：query 证据（新挖掘）>
        # 检索知识；同源重复时保留 support 更高者。保留新挖掘版本时
        # 沿用检索条目的 kid，使验证证据合并到同一 memory 条目上。
        by_name: Dict[str, Keypoint] = {}
        support_of = {d["name"].strip().lower(): d.get("support", 0.5) for d in retrieved_kps}
        for kp in [self._kp_from_retrieved(d) for d in retrieved_kps] + mined_kps:
            key = kp.name.strip().lower()
            if key not in by_name:
                by_name[key] = kp
            else:
                old, new = by_name[key], kp
                if old.source == "retrieved" and new.source != "retrieved":
                    new.kid = old.kid      # 证据并入同一 memory 条目
                    by_name[key] = new
                elif old.source != "retrieved" and new.source == "retrieved":
                    pass                   # prompt 证据优先，保留新挖掘版本
                else:
                    old_s = support_of.get(old.name.strip().lower(), cfg.init_support)
                    new_s = support_of.get(new.name.strip().lower(), cfg.init_support)
                    if new_s > old_s:
                        by_name[key] = new
        return list(by_name.values())

    def _kp_from_retrieved(self, d: Dict[str, Any]) -> Keypoint:
        kp = Keypoint.from_dict(d)
        kp.source = "retrieved"
        if self.memory is not None:
            old = self.memory.get(kp.kid) or self.memory.find_by_name(kp.name)
            if old is not None:
                kp.kid = old.keypoint.kid
        return kp

    # ------------------------------------------------------------------
    # Stage 6: Coverage 检查 + Ontology 引导（指导生成缺失 keypoint）
    # ------------------------------------------------------------------

    def _check_coverage(self, query: str, working_kps: List[Keypoint]) -> Dict[str, Any]:
        cfg = self.cfg
        if not working_kps:
            return {"coverage": 0.0, "uncovered_aspects": ["all aspects uncovered"]}
        prompt = coverage_prompt(cfg.lang, query,
                                 [kp.to_flat_dict() for kp in working_kps])
        try:
            text = self._call_agent(prompt)
            data = extract_json(text)
        except Exception as e:
            self._log(f"coverage check failed: {e}")
            data = None
        if isinstance(data, dict) and "coverage" in data:
            uncovered = data.get("uncovered_aspects", [])
            if not isinstance(uncovered, list):
                uncovered = [str(uncovered)]
            return {
                "coverage": clamp01(data.get("coverage"), default=1.0),
                "uncovered_aspects": [str(a) for a in uncovered],
            }
        # 解析失败时保守处理：不触发 ontology，避免无限补偿
        return {"coverage": 1.0, "uncovered_aspects": []}

    def _ontology_guidance(self, query: str, uncovered_aspects: List[str],
                           working_kps: List[Keypoint],
                           ont_expertise: List[Dict[str, Any]]
                           ) -> Tuple[List[Keypoint], str]:
        """
        ontology 的高维专业知识在覆盖不足时指导生成缺失 keypoint：
        定位概念 -> 重新解读 query -> 构建缺失指标（name + reason）
        -> 统一走量表生成补齐评分区间 -> 细化写作计划。
        """
        cfg = self.cfg
        summary = self.ontology.summary_text()
        if summary == "(empty ontology)" and not uncovered_aspects:
            return [], ""

        # 定位 + 读取概念（LLM 沿树导航 + 第一层检索结果合并）
        relevant_concepts: List[str] = self._expertise_texts(ont_expertise)
        try:
            text = self._call_agent(ontology_locate_prompt(cfg.lang, query, summary))
            data = extract_json(text)
            if isinstance(data, dict):
                concepts = data.get("relevant_concepts", [])
                if isinstance(concepts, list):
                    for c in concepts:
                        c = str(c)
                        if c not in relevant_concepts:
                            relevant_concepts.append(c)
        except Exception as e:
            self._log(f"ontology locate failed: {e}")

        # 构建缺失指标（name + reason），再走量表生成
        extra_kps: List[Keypoint] = []
        try:
            text = self._call_agent(
                ontology_construct_prompt(cfg.lang, query, uncovered_aspects, relevant_concepts)
            )
            constructed = [
                SelectedCriterion(name=n, criteria_description=r)
                for n, r in parse_metrics(text)
            ]
            extra_kps = self._generate_rubrics(
                query, constructed, source="ontology",
                grounding="ontology concepts: " + "; ".join(relevant_concepts[:3]),
            )
        except Exception as e:
            self._log(f"ontology construct failed: {e}")

        # 细化写作计划
        plan = ""
        all_kps = working_kps + extra_kps
        if all_kps:
            try:
                plan = self._call_agent(
                    writing_plan_prompt(cfg.lang, query,
                                        [kp.to_flat_dict() for kp in all_kps],
                                        relevant_concepts),
                    max_length=2048,
                ).strip()
            except Exception as e:
                self._log(f"writing plan failed: {e}")
        return extra_kps, plan

    # ------------------------------------------------------------------
    # Stage 7: Generate
    # ------------------------------------------------------------------

    def _generate(self, query: str, working_kps: List[Keypoint], plan: str) -> str:
        cfg = self.cfg
        prompt = writer_prompt(
            cfg.lang, query, [kp.to_dict() for kp in working_kps], plan=plan,
        )
        # writer 解码配置独立于分析类调用（论文：temperature 0.7, top-p 1.0）
        return self._call_agent(prompt, system=cfg.writer_system,
                                temperature=cfg.writer_temperature,
                                top_p=cfg.writer_top_p)

    # ------------------------------------------------------------------
    # Stage 8: Evaluate（联合验证：一次调用对整个工作集联合评审，
    # 逐 keypoint 解析 nu_i = (chi_i, zeta_i, h_i)；无法解析的条目逐条补评）
    # ------------------------------------------------------------------

    def _evaluate(self, query: str, response: str,
                  working_kps: List[Keypoint]) -> List[Dict[str, Any]]:
        """双通道验证：逐 keypoint 返回 nu_i = (chi_i, zeta_i, h_i)。

        chi_i 为量表满意度（x_i/x_i^max），zeta_i 为指标有效性
        （落地、适用、一致、可判定），h_i 为归因诊断
        （response / keypoint / context + 证据与修改建议）。
        与论文一致，验证为对整个工作集的 joint verification（一次调用）；
        联合输出中缺失或无法解析的 keypoint 回退为逐条评审。
        有效性缺失时回退为满意度（退化为单通道行为）。
        """
        if not working_kps:
            return []
        results = self._evaluate_joint(query, response, working_kps)
        missing = [i for i, r in enumerate(results) if r is None]
        if missing:
            self._log(f"joint evaluation incomplete for {len(missing)} keypoints, "
                      f"fallback to per-keypoint evaluation")
            filled = self._map(
                lambda i: self._evaluate_one(query, response, working_kps[i]),
                missing, desc="evaluation_fallback",
            )
            for i, r in zip(missing, filled):
                results[i] = r
        return results

    def _evaluate_joint(self, query: str, response: str,
                        working_kps: List[Keypoint]) -> List[Optional[Dict[str, Any]]]:
        """Joint verification：对整个工作集一次评审，按 name 对齐解析结果。"""
        cfg = self.cfg
        try:
            text = self._call_agent(
                evaluation_joint_prompt(
                    cfg.lang, query, response,
                    [kp.to_flat_dict() for kp in working_kps],
                ),
                system=cfg.evaluator_system,
            )
            data = extract_json(text)
        except Exception as e:
            self._log(f"joint evaluation failed: {e}")
            return [None] * len(working_kps)
        if not isinstance(data, list):
            return [None] * len(working_kps)

        by_name: Dict[str, Dict[str, Any]] = {}
        for item in data:
            if isinstance(item, dict) and item.get("name"):
                by_name[str(item["name"]).strip().lower()] = item

        results: List[Optional[Dict[str, Any]]] = []
        for kp in working_kps:
            item = by_name.get(kp.name.strip().lower())
            if item is None:
                results.append(None)
                continue
            try:
                score = float(item.get("score"))
                total = float(item.get("total", kp.max_score())) or float(kp.max_score())
            except Exception:
                results.append(None)
                continue
            chi = clamp01(score / total, default=0.0) if total > 0 else 0.0
            zeta: Optional[float] = None
            if item.get("validity") is not None:
                try:
                    zv = float(item["validity"])
                    zeta = clamp01(zv if zv <= 1.0 else zv / 10.0)
                except Exception:
                    zeta = None
            if zeta is None:
                zeta = chi
            results.append({
                "kid": kp.kid, "name": kp.name,
                "score": score, "total": total,
                "x": chi, "z": zeta,
                "attribution": str(item.get("attribution", "")).strip(),
                "comment": str(item.get("diagnosis", "")).strip(),
            })
        return results

    def _evaluate_one(self, query: str, response: str, kp: Keypoint) -> Dict[str, Any]:
        """单条评审（联合验证的回退路径）：输出 评分:x/满分 格式，正则解析。"""
        cfg = self.cfg
        max_score = kp.max_score()
        prompt = evaluation_prompt(
            cfg.lang, query, response, kp.to_flat_dict(), max_score,
        )
        score, total, comment = 0.0, float(max_score), ""
        zeta: Optional[float] = None
        attribution = ""
        try:
            text = self._call_agent(prompt, system=cfg.evaluator_system)
            comment = text.strip()
            parsed = parse_review_score(text, lang=cfg.lang)
            if parsed:
                # 取第一个合法评分
                for item in parsed:
                    if item["total"] > 0 and 0 <= item["score"] <= item["total"]:
                        score, total = item["score"], item["total"]
                        break
            else:
                # 回退：JSON 解析
                data = extract_json(text)
                if isinstance(data, dict) and "score" in data:
                    score = float(data["score"])
                    total = float(data.get("total", max_score)) or float(max_score)
                    if "validity" in data:
                        try:
                            zv = float(data["validity"])
                            zeta = clamp01(zv if zv <= 1.0 else zv / 10.0)
                        except Exception:
                            zeta = None
            vparsed = parse_validity_score(text, lang=cfg.lang)
            if (vparsed and vparsed["total"] > 0
                    and 0 <= vparsed["score"] <= vparsed["total"]):
                zeta = clamp01(vparsed["score"] / vparsed["total"])
            attribution = parse_attribution(text, lang=cfg.lang)
        except Exception as e:
            self._log(f"evaluation failed for {kp.name}: {e}")
        chi = clamp01(score / total, default=0.0) if total > 0 else 0.0
        # 有效性缺省时回退为满意度，退化为单通道行为
        if zeta is None:
            zeta = chi
        return {
            "kid": kp.kid, "name": kp.name,
            "score": score, "total": total,
            "x": chi, "z": zeta,
            "attribution": attribution,
            "comment": comment,
        }

    def _support_weighted_satisfaction(self, working_kps: List[Keypoint],
                                       scores: List[Dict[str, Any]]) -> float:
        """r(q, y) = sum(s_i * chi_i) / sum(s_i)，仅聚合已验证 keypoint。

        与论文一致：provisional keypoint（尚未入库且本轮有效性未达标）
        不参与奖励；本轮有效性 zeta_i 达到 validate_threshold 的临时
        keypoint 视为已验证，以初始 reliability 计入。
        """
        if not scores:
            return 0.0
        cfg = self.cfg
        num, den = 0.0, 0.0
        for kp, s in zip(working_kps, scores):
            entry = None
            if self.memory is not None:
                entry = self.memory.get(kp.kid) or self.memory.find_by_name(kp.name)
            if entry is not None:
                sigma = entry.support
            elif s["z"] >= cfg.validate_threshold:
                # 本轮验证通过的临时 keypoint，以初始 reliability 计入
                sigma = cfg.init_support
            else:
                # provisional：验证证据不足，排除出奖励
                continue
            num += sigma * s["x"]
            den += sigma
        return num / den if den > 0 else 0.0

    # ------------------------------------------------------------------
    # 检索摘要生成（一次 LLM 调用批量完成，失败逐条回退模板摘要）
    # ------------------------------------------------------------------

    def _generate_summaries(self, items: List[Dict[str, Any]]) -> List[str]:
        """
        items: [{"name":..., "criteria_description":...} 或 {"name":..., "specification":...}]
        返回与输入等长的摘要列表。
        """
        if not items:
            return []
        fallback = [
            _template_summary(
                it.get("name", ""),
                it.get("criteria_description", it.get("specification", "")),
            )
            for it in items
        ]
        if not self.cfg.summary_llm:
            return fallback
        payload = [dict(it, index=i) for i, it in enumerate(items)]
        try:
            text = self._call_agent(summary_batch_prompt(self.cfg.lang, payload),
                                    max_length=4096)
            data = extract_json(text)
            if isinstance(data, list):
                by_idx = {}
                for item in data:
                    if isinstance(item, dict) and "index" in item and item.get("summary"):
                        try:
                            by_idx[int(item["index"])] = str(item["summary"]).strip()
                        except Exception:
                            continue
                return [by_idx.get(i) or fallback[i] for i in range(len(items))]
        except Exception as e:
            self._log(f"summary generation failed, fallback to template: {e}")
        return fallback

    # ------------------------------------------------------------------
    # Stage 9: Memory 更新（摘要入库 + support 指数滑动 + revise + prune）
    # ------------------------------------------------------------------

    def _update_memory(self, query: str, index: Any, working_kps: List[Keypoint],
                       scores: List[Dict[str, Any]]) -> Dict[str, Any]:
        cfg = self.cfg
        if not cfg.use_memory or self.memory is None:
            return {"updated": 0, "added": 0, "revised": 0, "pruned": 0}

        score_by_kid = {s["kid"]: s for s in scores}
        updated = added = revised = 0

        # 先确定哪些 keypoint 是新入库的，批量生成检索摘要（一次 LLM 调用）
        new_kps: List[Keypoint] = []
        for kp in working_kps:
            if kp.kid not in score_by_kid:
                continue
            entry = self.memory.get(kp.kid) or self.memory.find_by_name(kp.name)
            if entry is None:
                new_kps.append(kp)
        summaries = self._generate_summaries([kp.to_dict() for kp in new_kps])
        summary_by_kid = {kp.kid: s for kp, s in zip(new_kps, summaries)}

        for kp in working_kps:
            s = score_by_kid.get(kp.kid)
            if s is None:
                continue
            z = s["z"]
            entry = self.memory.get(kp.kid) or self.memory.find_by_name(kp.name)
            provenance_item = {
                "index": index, "query": query[:500],
                "score": s["x"], "validity": z,
                "attribution": s.get("attribution", ""),
                "raw_score": f"{s['score']}/{s['total']}",
                "time": time.time(),
            }
            if entry is None:
                # 增：新 keypoint 携带检索摘要入库；初始 support 经一次 EWMA 校准
                entry = self.memory.add_entry(
                    kp, summary=summary_by_kid.get(kp.kid, ""),
                    init_support=cfg.init_support,
                )
                added += 1
            else:
                kp.kid = entry.keypoint.kid
            # reliability 由有效性信号驱动：s_i <- (1-lam) s_i + lam zeta_i
            self.memory.update_support(kp.kid, z, cfg.lam, provenance_item)
            updated += 1

            # 改：Revise——有效性低（zeta < 0.5）且诊断归因于指标本身
            # （keypoint：落地/一致/可判定问题；context：情境适用性问题）时
            # 原地重写；归因于 response 的条目说明指标有效但未满足，不 revise
            if z < cfg.revise_threshold and not self._attributed_to_response(s):
                if self._revise_one(query, kp, s):
                    revised += 1

        # 删：Prune——使用足够但 support 持续低迷的条目移除
        pruned = self.memory.prune(cfg.delta_prune, cfg.min_usage)
        self.memory.save()
        return {"updated": updated, "added": added, "revised": revised, "pruned": len(pruned)}

    @staticmethod
    def _attributed_to_response(s: Dict[str, Any]) -> bool:
        """诊断是否把缺陷归因于 response（回答未满足有效要求）。

        论文：低 chi 配高 zeta 说明回答未实现有效要求，指标应保留权重并
        继续向 writer 提供纠正信号，不触发 revise。归因缺失时保守处理，
        不排除 revise。
        """
        attr = (s.get("attribution") or "").strip().lower()
        if not attr:
            return False
        response_marks = ("响应", "回答", "response", "answer")
        keypoint_marks = ("指标", "情境", "keypoint", "context", "metric")
        if any(m in attr for m in keypoint_marks):
            return False
        return any(m in attr for m in response_marks)

    def _revise_one(self, query: str, kp: Keypoint, s: Dict[str, Any]) -> bool:
        """Revise 单个条目：LLM 依据归因诊断重写 name/criteria_description，并重新生成评分量表。"""
        cfg = self.cfg
        try:
            text = self._call_agent(
                revise_prompt(cfg.lang, query, kp.to_flat_dict(),
                              s["z"] * 10.0, 10, s.get("comment", ""))
            )
            data = extract_json(text)
        except Exception as e:
            self._log(f"revise failed for {kp.name}: {e}")
            return False
        if not (isinstance(data, dict) and data.get("criteria_description")):
            return False
        new_name = str(data.get("name") or kp.name).strip()
        new_desc = str(data["criteria_description"]).strip()
        # 描述变更后重新生成评分量表，保持 keypoint 格式完整（5 档 × 2 分）
        new_bands: Dict[str, str] = {}
        try:
            rubric_text = self._call_agent(
                rubric_gen_prompt(cfg.lang, query, new_name, new_desc)
            )
            ranges = parse_rubric_block(rubric_text)
            if len(ranges) >= cfg.rubric_bands:
                new_bands = renumber_bands(ranges[: cfg.rubric_bands])
        except Exception as e:
            self._log(f"revise rubric regen failed for {kp.name}: {e}")
        # 内容变更后同步刷新检索摘要（论文：revision 后刷新摘要）
        try:
            new_summary = self._generate_summaries([{
                "name": new_name, "criteria_description": new_desc,
            }])[0]
        except Exception:
            new_summary = None
        self.memory.revise_keypoint(kp.kid, {
            "name": new_name,
            "criteria_description": new_desc,
            "bands": new_bands or None,
            "summary": new_summary,
        })
        return True

    # ------------------------------------------------------------------
    # Stage 10: Ontology evolution（extend + 定期 merge/split/prune）
    # ------------------------------------------------------------------

    def _evolve_ontology(self, query: str, index: Any, working_kps: List[Keypoint],
                         scores: List[Dict[str, Any]]) -> Dict[str, Any]:
        cfg = self.cfg
        if not cfg.use_ontology or self.ontology is None:
            return {"extended": 0, "maintenance": None}

        score_by_kid = {s["kid"]: s for s in scores}

        # 收集验证通过的 keypoint（有效性 zeta_i 达标），extend 决策之间
        # 互相独立 -> 内层并行执行
        validated = [
            (kp, score_by_kid[kp.kid]["z"])
            for kp in working_kps
            if kp.kid in score_by_kid and score_by_kid[kp.kid]["z"] >= cfg.validate_threshold
        ]

        def one_extend(item):
            kp, v = item
            try:
                self._extend_ontology(kp, v, query, index)
                return True
            except Exception as e:
                self._log(f"ontology extend failed for {kp.name}: {e}")
                return False

        extended = sum(1 for ok in self._map(one_extend, validated, desc="extend") if ok)

        maintenance_info = None
        with self._state_lock:
            self._processed_since_maintenance += 1
            due = self._processed_since_maintenance >= cfg.maintenance_interval
            if due:
                self._processed_since_maintenance = 0
        if due and len(self.ontology) > 0:
            maintenance_info = self._ontology_maintenance()

        self.ontology.save()
        return {"extended": extended, "maintenance": maintenance_info}

    def _extend_ontology(self, kp: Keypoint, z: float, query: str, index: Any):
        """Extend 算子：把已验证 keypoint 的知识提炼为高维概念节点（保持本体自有格式）。

        z 为该 keypoint 的有效性得分 zeta_i，用于节点 reliability 的
        指数滑动平均与 provenance 记录。
        """
        cfg = self.cfg
        summary = self.ontology.summary_text()
        text = self._call_agent(
            ontology_extend_prompt(cfg.lang, kp.to_flat_dict(), summary)
        )
        data = extract_json(text)
        provenance_item = {"index": index, "query": query[:500], "score": z, "time": time.time()}

        parent_nid = None
        if isinstance(data, dict):
            parent_nid = data.get("parent_nid")
            if parent_nid and self.ontology.get(parent_nid) is None:
                parent_nid = None
            if data.get("action") == "new_node":
                spec = data.get("new_node") or {}
                node_name = str(spec.get("name") or kp.name).strip()
                node_spec = str(spec.get("specification") or kp.criteria_description).strip()
                # 新节点检索摘要（一次单条 LLM 摘要，失败回退模板）
                node_summary = self._generate_summaries([{
                    "name": node_name, "specification": node_spec,
                }])[0]
                node = OntologyNode(
                    name=node_name,
                    level=str(spec.get("level") or "concept").strip(),
                    specification=node_spec,
                    support=cfg.init_support,
                    summary=node_summary,
                )
                self.ontology.add_node(node, parent_nid)
                parent_nid = node.nid
            for dep in (data.get("dependency_node_ids") or []):
                if parent_nid:
                    self.ontology.add_dependency(parent_nid, dep)

        if parent_nid is None:
            # 回退：LLM 未给出有效决策时按摘要语义找最近节点，否则开新根节点
            parent_nid = self._nearest_node(kp)
            if parent_nid is None:
                node_summary = _template_summary(kp.name, kp.criteria_description)
                node = OntologyNode(
                    name=kp.name, level="concept",
                    specification=kp.criteria_description, support=cfg.init_support,
                    summary=node_summary,
                )
                self.ontology.add_node(node, None)
                parent_nid = node.nid

        # 挂载验证来源（追溯用），并以有效性得分更新节点 support
        self.ontology.attach_keypoint(parent_nid, kp, z, cfg.lam, provenance_item)

    def _nearest_node(self, kp: Keypoint) -> Optional[str]:
        """回退用的最近节点查找（按检索摘要做语义匹配）。"""
        if self.ontology is None or len(self.ontology) == 0:
            return None
        kp_text = f"{kp.name}\n{kp.criteria_description}"
        hits = self.ontology.query_nodes(kp_text, top_k=1, threshold=0.3)
        return hits[0][0].nid if hits else None

    def _ontology_maintenance(self) -> Dict[str, Any]:
        """定期维护：LLM 决策 merge/split，程序化 prune。"""
        cfg = self.cfg
        summary = self.ontology.summary_text()
        merges_done = splits_done = 0
        try:
            text = self._call_agent(ontology_maintenance_prompt(cfg.lang, summary))
            data = extract_json(text)
            if isinstance(data, dict):
                for mg in (data.get("merges") or []):
                    ids = mg.get("node_ids") or []
                    if self.ontology.merge_nodes(
                        ids,
                        str(mg.get("merged_name", "")).strip() or "merged",
                        str(mg.get("merged_specification", "")).strip(),
                    ) is not None:
                        merges_done += 1
                for sp in (data.get("splits") or []):
                    nid = sp.get("node_id")
                    children = sp.get("children") or []
                    if nid and children:
                        splits_done += len(self.ontology.split_node(nid, children))
        except Exception as e:
            self._log(f"ontology maintenance failed: {e}")
        pruned = self.ontology.prune_nodes(cfg.ont_delta_prune, cfg.ont_min_usage)
        return {"merges": merges_done, "splits": splits_done, "pruned": len(pruned)}
