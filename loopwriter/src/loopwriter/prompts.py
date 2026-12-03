"""
LoopWriter 各阶段的 prompt 模板（中英文双语）。

keypoint 挖掘分为三个阶段：
  1) METRIC_GEN      : 生成 15~20 条候选指标（name + reason）
  2) SELECT_AND_DESC : 筛选融合为 5~8 条核心指标（name + criteria_description）
  3) RUBRIC_GEN      : 逐指标生成 5 个评分区间（每档 2 分，满分 10）
最终 keypoint 格式：{name, criteria_description, "1-2":..., "3-4":..., ..., "9-10":...}

ontology 保持高维专业知识格式，在检索命中或覆盖不足时作为专家知识上下文，
指导上述流程更快更好地生成所需 keypoint。
"""
import json
from typing import Any, Dict, List


# ---------------------------------------------------------------------------
# Stage 1: 候选指标生成（METRIC_GEN_PROMPT）
#   可注入 ontology 专业知识（expertise_block），指导生成更贴合的指标
# ---------------------------------------------------------------------------

def metric_gen_prompt(lang: str, query: str, expertise: List[str] = None) -> str:
    expertise = [e for e in (expertise or []) if e and e.strip()]
    if lang == "zh":
        expertise_block = ""
        if expertise:
            expertise_block = f"""
【可参考的领域专业知识（来自任务本体积累，仅用于启发，不要照抄为指标）】
{chr(10).join('- ' + e for e in expertise)}
"""
        return f"""你将作为“创意文本写作任务”的评估指标生成器。
给定一个用户请求 query，请生成尽量全面、可操作且可区分的评估指标清单。每条指标必须包含：
- name：指标名称（简洁、明确、可归类，例如论文大纲生成任务中的“论文结构完整性与学术规范”、“机器学习算法创新性”等）
- reason：该指标评什么、为什么重要、如何体现（尽量给出可观测、可判定的检查点）
{expertise_block}
核心原则：
1) 指标必须充分贴合该 query 的具体主题、体裁、受众、语气风格、场景设定等；不得只给“通用写作模板式指标”。
   - 至少生成一半的“题目特异指标”（只对该题目或非常相近题目有意义），明确评估是否抓住该题目独有的主题要点、立意角度、关键信息与隐含要求等。
2) 通用性与特异性平衡：其余指标可覆盖语言表达、结构组织等更通用的写作质量维度，但必须与该 query 的任务目标关联起来。
3) 可评估性：所有指标必须可用于人工或自动评估，避免空泛词（如“很好/一般/有趣”）作为依据。
4) 可区分：输出 15~20 条，避免同义重复与高度重叠；每条指标应聚焦一个清晰可区分的评价点。
5) 输出格式约束：只输出规定结构的文本，不要任何解释、标题、编号、项目符号或前后缀；每条指标严格两行，顺序固定为 name 然后 reason。

严格输出格式（重复多组，不同组使用两个换行区分）：
name: <指标名>
reason: <为什么该指标重要/评什么等>


用户请求 query：
{query}
"""
    expertise_block = ""
    if expertise:
        expertise_block = f"""
[Reference domain expertise (accumulated in the task ontology; use only for inspiration, do not copy as metrics)]
{chr(10).join('- ' + e for e in expertise)}
"""
    return f"""You are an evaluation-metric generator for creative text-writing tasks.
Given a user request query, generate a comprehensive, operational and distinguishable list of evaluation metrics. Each metric must contain:
- name: the metric name (concise, clear, classifiable)
- reason: what this metric evaluates, why it matters, and how it manifests (give observable, decidable checkpoints)
{expertise_block}
Core principles:
1) Metrics must fit the query's specific topic, genre, audience, tone and scenario; no generic one-size-fits-all writing metrics.
   - At least half must be "topic-specific metrics" (meaningful only for this or very similar tasks), evaluating whether the response captures the task's unique theme, angle, key information and implicit requirements.
2) Balance generality and specificity: the rest may cover general writing-quality dimensions such as language and organization, but must be tied to this query's task goal.
3) Evaluability: every metric must be usable for human or automatic evaluation; avoid vague words (e.g. "good/average/interesting") as criteria.
4) Distinguishable: output 15-20 metrics, avoid synonymous duplicates and heavy overlap; each metric focuses on one clearly distinguishable evaluation point.
5) Output format constraint: output only the prescribed structure, no explanations, titles, numbering, bullets or affixes; exactly two lines per metric, in the fixed order name then reason.

Strict output format (repeat groups, separated by two newlines):
name: <metric name>
reason: <why this metric matters / what it evaluates>


User request query:
{query}
"""


# ---------------------------------------------------------------------------
# Stage 2: 筛选与融合（SELECT_AND_DESC_PROMPT）
# ---------------------------------------------------------------------------

def select_and_desc_prompt(lang: str, query: str, metrics_block: str) -> str:
    if lang == "zh":
        return f"""你将作为评估指标的筛选与融合器。
输入是一组候选评估指标（name 以及对应的 reason）和用户请求 query，你的任务是筛选并整理出最终可用的核心评估指标集合。

输入字段说明：
- name：指标名称（简洁、明确、可归类）
- reason：该指标评什么、为什么重要、如何体现（尽量给出可观测、可判定的检查点）

工作要求：
1) 指标筛选与保留规则
- 若某个候选指标本身已经语义完整、评估边界清晰、且对当前 query 具有明确独特价值，则应**直接保留其核心含义**（可对 name 和 reason 进行优化，但不得引入新的评估点）。
- 若多个指标在评估对象、判定标准或关注重点上较为相近，可抽象为一个更高质量、更稳定的评估维度，则应**进行融合**，形成一个更通用但不空泛的新指标。

2) 融合原则（当需要融合时）
- 融合后的指标必须覆盖原有指标的关键信息，但避免简单拼接或堆砌概念。
- 融合后的 name 应简洁、概括性强，避免冗长复合名词。
- 融合后的 reason 应体现“融合后的统一评估逻辑”，而非逐条罗列原指标。

3) 最终指标必须充分贴合该 query 的具体主题、体裁、受众、语气风格、场景设定等；不得只给“通用写作模板式指标”。
   - 至少生成一半的“题目特异指标”（只对该题目或非常相近题目有意义），明确评估是否抓住该题目独有的主题要点、立意角度、关键信息与隐含要求等。

4) 通用性与特异性平衡：其余指标可覆盖语言表达、结构组织等更通用的写作质量维度，但必须与该 query 的任务目标关联起来。

5) 可评估性：所有指标必须可用于人工或自动评估，避免空泛词（如“很好/一般/有趣”）作为依据。

6) 可区分：输出 5~8 条，避免同义重复与高度重叠；每条指标应聚焦一个清晰可区分的评价点，覆盖核心质量维度。

7) 输出格式约束：只输出规定结构的文本，不要任何解释、标题、编号、项目符号或前后缀；每条指标严格两行，顺序固定为 name 然后 reason。

严格输出格式（重复多组，不同组使用两个换行区分）：
name: <指标名>
reason: <为什么该指标重要/评什么等>


候选指标如下：
{metrics_block}


用户请求 query：
{query}
"""
    return f"""You are a selector and fuser of evaluation metrics.
The input is a set of candidate evaluation metrics (name and reason) and a user request query. Your task is to select and consolidate the final core evaluation-metric set.

Input field description:
- name: the metric name (concise, clear, classifiable)
- reason: what the metric evaluates, why it matters, how it manifests (observable, decidable checkpoints)

Requirements:
1) Selection and retention rules
- If a candidate metric is already semantically complete, has clear evaluation boundaries, and has clear unique value for the current query, **retain its core meaning directly** (you may polish name and reason, but must not introduce new evaluation points).
- If several metrics are similar in evaluation target, decision standard or focus, and can be abstracted into a higher-quality, more stable evaluation dimension, **fuse them** into one more general but non-vague metric.

2) Fusion principles (when fusing)
- The fused metric must cover the key information of the originals, but avoid simple concatenation or concept stacking.
- The fused name should be concise and general; avoid lengthy compound nouns.
- The fused reason should reflect the "unified evaluation logic after fusion", not list the original metrics one by one.

3) The final metrics must fit the query's specific topic, genre, audience, tone and scenario; no generic template metrics.
   - At least half must be "topic-specific metrics" evaluating whether the response captures the task's unique theme, angle, key information and implicit requirements.

4) Balance generality and specificity: the rest may cover general dimensions such as language and organization, but must be tied to this query's task goal.

5) Evaluability: every metric must be usable for human or automatic evaluation; avoid vague words as criteria.

6) Distinguishable: output 5-8 metrics, avoid duplicates and heavy overlap; each focuses on one clearly distinguishable point covering the core quality dimensions.

7) Output format constraint: output only the prescribed structure, no explanations, titles, numbering, bullets or affixes; exactly two lines per metric, in the fixed order name then reason.

Strict output format (repeat groups, separated by two newlines):
name: <metric name>
reason: <why this metric matters / what it evaluates>


Candidate metrics:
{metrics_block}


User request query:
{query}
"""


# ---------------------------------------------------------------------------
# Stage 3: 评分量表生成（RUBRIC_GEN_PROMPT，内层并行）
#   论文附录：10 分制量表，5 个连续 2 分区间（1-2/3-4/5-6/7-8/9-10），满分固定为 10
# ---------------------------------------------------------------------------

def rubric_gen_prompt(lang: str, query: str, name: str, criteria_description: str) -> str:
    if lang == "zh":
        return f"""你将作为评估指标的评分量表生成器。
请针对给定的评估指标 name 和对应的描述 criteria_description，构建尽可能全面、可操作、可区分的打分梯度描述，用于对模型回答用户请求的输出进行一致性评分。

输入字段说明：
- name：评估维度/指标名称，表示需要被评价的核心能力或属性。
- criteria_description：该指标的评估要点与判定依据。

输入：
- name: {name}
- criteria_description: {criteria_description}

生成要求：
1) 生成且仅生成 5 个评分区间：1-2、3-4、5-6、7-8、9-10，满分为 10 分；覆盖从“明显不满足”到“充分满足/卓越”的完整表现谱系，梯度细致且区分明确。
2) 每个区间恰好跨度 2 分，区间连续、不重叠、严格递增。
3) 每个区间的描述应当：
   - 与 criteria_description 保持整体保持一致性；
   - 使用可观测、可验证的表述（避免空泛词，如“很好/一般”），尽量给出判定要点或典型特征；
   - 保持同一维度下各区间描述在“覆盖范围、细节深度、约束严格性”上的递进关系；
   - 边界明确：避免相邻区间描述含糊重叠，保证评审者能够稳定区分。
4) 仅输出评分区间及描述，不要输出任何解释、标题、前后缀或额外符号。

输出格式（严格遵守，恰好 5 行，每行一个区间）：
1-2: ...
3-4: ...
5-6: ...
7-8: ...
9-10: ...


用户请求 query（用于理解任务语境与题目特异要求，不要在输出中复述 query）：
{query}
"""
    return f"""You are a scoring-rubric generator for evaluation metrics.
For the given metric name and its criteria_description, build a comprehensive, operational and distinguishable scoring-scale description for consistently scoring model responses to the user request.

Input field description:
- name: the evaluation dimension/metric name, the core ability or attribute to be evaluated.
- criteria_description: the evaluation points and decision basis of this metric.

Input:
- name: {name}
- criteria_description: {criteria_description}

Generation requirements:
1) Generate exactly 5 score ranges: 1-2, 3-4, 5-6, 7-8, 9-10, with a fixed maximum score of 10; cover the full performance spectrum from "clearly unsatisfied" to "fully satisfied/excellent", with fine and clearly distinguishable gradations.
2) Every range spans exactly 2 points, and ranges must be continuous, non-overlapping and strictly increasing.
3) Each range description should:
   - stay consistent with criteria_description overall;
   - use observable, verifiable wording (avoid vague words like "good/average"), giving decision points or typical features;
   - maintain a progression in coverage, detail depth and constraint strictness across ranges of the same dimension;
   - have clear boundaries: avoid ambiguous overlap between adjacent ranges so reviewers can distinguish them stably.
4) Output only the score ranges and descriptions; no explanations, titles, affixes or extra symbols.

Output format (strictly follow, exactly 5 lines, one range per line):
1-2: ...
3-4: ...
5-6: ...
7-8: ...
9-10: ...


User request query (for understanding task context and topic-specific requirements; do not restate the query in your output):
{query}
"""


# ---------------------------------------------------------------------------
# Consolidate：检索到的 + 新挖掘的 keypoint 合并为工作集（keypoint 格式）
# ---------------------------------------------------------------------------

def consolidate_prompt(lang: str, query: str,
                       retrieved: List[Dict[str, Any]],
                       mined: List[Dict[str, Any]]) -> str:
    retrieved_str = json.dumps(retrieved, ensure_ascii=False, indent=2)
    mined_str = json.dumps(mined, ensure_ascii=False, indent=2)
    if lang == "zh":
        return f"""你是一名评估指标整合专家。针对下面的写作 query，现有两批 keypoint（评估指标）：一批来自历史任务记忆检索（带 support 支持度），一批是本次新生成的。请把它们合并成一个统一的工作集。

【写作 query】
{query}

【检索到的历史指标（含 support）】
{retrieved_str}

【本次新生成的指标】
{mined_str}

【合并准则】
- 固定优先级：query 中明确提出的约束 > 由 query 推导出的隐含要求（本次新生成）> 检索到的历史知识；冲突时一律以 query 证据为准，不得让历史指标削弱对明确指令的保真度；
- 统一重复项：评估对象与判定标准语义相同的指标只保留一个（含其评分区间）；同一优先级内部重复时优先保留 support 更高的版本；
- 历史指标只有在与当前 query 的任务目标真正相关、且不与 query 证据冲突时才可保留，用于补全欠规格化的要求，不得强行注入；
- 不遗漏对当前 query 重要的新指标；
- 每条输出指标标注来源：retrieved / mined。

【输出格式】只输出一个 JSON 数组，每个元素保持 keypoint 格式：
{{"name": "...", "criteria_description": "...", "bands": {{"1-2": "...", "3-4": "...", "...": "..."}}, "grounding": "<query 中的依据>", "source": "retrieved 或 mined"}}
不要输出任何其他内容。"""
    return f"""You are an expert integrator of evaluation metrics. For the writing query below, two batches of keypoints (evaluation metrics) are available: one retrieved from the memory of earlier tasks (with support scores), one newly generated. Merge them into a unified working set.

[Writing Query]
{query}

[Retrieved Historical Metrics (with support)]
{retrieved_str}

[Newly Generated Metrics]
{mined_str}

[Merging Rules]
- Fixed precedence: constraints explicitly stated in the query > requirements implied by the query (newly generated) > retrieved historical knowledge; in any conflict, prompt evidence always wins, and historical metrics must never weaken fidelity to stated instructions;
- Unify duplicates: keep only one of the metrics whose evaluation target and decision standard are semantically identical (including its scoring bands); within the same precedence level, prefer the version with higher support;
- Keep a historical metric only when it is genuinely relevant to this query's task goal and does not conflict with prompt evidence, so that memory completes an underspecified task; do not force-inject it;
- Do not drop newly generated metrics that are important to this query;
- Mark the source of each output metric: retrieved / mined.

[Output Format] Output only a JSON array, each element keeping the keypoint format:
{{"name": "...", "criteria_description": "...", "bands": {{"1-2": "...", "3-4": "...", "...": "..."}}, "grounding": "<evidence in the query>", "source": "retrieved or mined"}}
Do not output anything else."""


# ---------------------------------------------------------------------------
# Coverage 检查：判断工作集是否让 query 欠规格化
# ---------------------------------------------------------------------------

def coverage_prompt(lang: str, query: str, keypoints: List[Dict[str, Any]]) -> str:
    kp_str = json.dumps(keypoints, ensure_ascii=False, indent=2)
    if lang == "zh":
        return f"""你是一名严谨的写作需求评估专家。请判断下面的评估指标工作集对给定写作 query 的覆盖程度。

【写作 query】
{query}

【当前评估指标工作集】
{kp_str}

【评估要求】
- 先列出该 query 的显著要求方面（主题立意、体裁格式、受众语气、内容要点、风格约束等）；
- 估计其中被至少一个指标覆盖的比例，即 coverage ∈ [0, 1]；
- 列出未被覆盖的方面（若有）。

【输出格式】只输出一个 JSON 对象：
{{"coverage": <0 到 1 的小数>, "uncovered_aspects": ["<未覆盖方面>", ...]}}
不要输出任何其他内容。"""
    return f"""You are a rigorous writing-requirement assessor. Judge how completely the evaluation-metric working set below covers the given writing query.

[Writing Query]
{query}

[Current Evaluation-Metric Working Set]
{kp_str}

[Assessment Rules]
- First identify the salient requirement aspects of the query (theme, genre/format, audience/tone, content points, style constraints, etc.);
- Estimate the fraction addressed by at least one metric, i.e. coverage in [0, 1];
- List the uncovered aspects (if any).

[Output Format] Output only a JSON object:
{{"coverage": <a decimal between 0 and 1>, "uncovered_aspects": ["<uncovered aspect>", ...]}}
Do not output anything else."""


# ---------------------------------------------------------------------------
# Ontology：定位 query 并构建缺失指标（先给 name+criteria_description，再统一走量表）
# ---------------------------------------------------------------------------

def ontology_locate_prompt(lang: str, query: str, ontology_summary: str) -> str:
    if lang == "zh":
        return f"""你是一名写作任务本体（ontology）导航专家。下面是一个按抽象层级组织的写作要求知识本体（domain -> category -> concept）。请为这个写作 query 找到它在本体中最相关的位置，并读出可复用的专业知识。

【写作 query】
{query}

【任务本体】
{ontology_summary}

【输出格式】只输出一个 JSON 对象：
{{"path_node_ids": ["<从根到叶最相关的节点 nid 序列>"], "relevant_concepts": ["<沿路径读出的、与该 query 相关的专业知识概念>", ...]}}
如果本体与 query 完全无关，path_node_ids 输出空数组。不要输出任何其他内容。"""
    return f"""You are an expert navigator of a writing-task ontology. Below is a task ontology of writing requirements organized across abstraction levels (domain -> category -> concept). Locate the most relevant position of this writing query in the ontology and read off the reusable expertise.

[Writing Query]
{query}

[Task Ontology]
{ontology_summary}

[Output Format] Output only a JSON object:
{{"path_node_ids": ["<sequence of most relevant node nids from root to leaf>"], "relevant_concepts": ["<expertise concepts read off along the path that are relevant to the query>", ...]}}
If the ontology is completely irrelevant to the query, output an empty path_node_ids array. Do not output anything else."""


def ontology_construct_prompt(lang: str, query: str,
                              uncovered_aspects: List[str],
                              relevant_concepts: List[str]) -> str:
    aspects_str = json.dumps(uncovered_aspects, ensure_ascii=False)
    concepts_str = json.dumps(relevant_concepts, ensure_ascii=False, indent=2)
    if lang == "zh":
        return f"""你将作为评估指标生成器。当前评估指标工作集未能覆盖下面写作 query 的某些要求方面。请借助任务本体中积累的结构化专业知识，重新解读该 query，并为每个未覆盖方面构建缺失的评估指标（name + reason）。

【写作 query】
{query}

【未覆盖的要求方面】
{aspects_str}

【本体中相关的专业知识（积累的领域知识）】
{concepts_str}

【构建要求】
- 在上述专业知识的指导下重新解读 query；
- 为每个未覆盖方面构建一条指标，指标必须可用于人工或自动评估，避免空泛词；
- reason 说明该指标评什么、为什么重要、如何体现（给出可观测、可判定的检查点）；
- 只输出规定结构的文本，每条指标严格两行，顺序固定为 name 然后 reason。

严格输出格式（重复多组，不同组使用两个换行区分）：
name: <指标名>
reason: <为什么该指标重要/评什么等>"""
    return f"""You are an evaluation-metric generator. The current evaluation-metric working set leaves the writing query below under-specified. Using the structured expertise accumulated in the task ontology, reinterpret the query and construct the missing evaluation metrics (name + reason) for the uncovered aspects.

[Writing Query]
{query}

[Uncovered Requirement Aspects]
{aspects_str}

[Relevant Expertise from the Ontology (accumulated domain knowledge)]
{concepts_str}

[Construction Rules]
- Reinterpret the query under the expertise above;
- Construct one metric per uncovered aspect; every metric must be usable for human or automatic evaluation, avoid vague words;
- reason explains what the metric evaluates, why it matters, and how it manifests (observable, decidable checkpoints);
- Output only the prescribed structure, exactly two lines per metric, in the fixed order name then reason.

Strict output format (repeat groups, separated by two newlines):
name: <metric name>
reason: <why this metric matters / what it evaluates>"""


def writing_plan_prompt(lang: str, query: str, keypoints: List[Dict[str, Any]],
                        relevant_concepts: List[str]) -> str:
    kp_str = json.dumps(keypoints, ensure_ascii=False, indent=2)
    concepts_str = json.dumps(relevant_concepts, ensure_ascii=False)
    if lang == "zh":
        return f"""你是一名专业的写作规划专家。请根据写作 query、评估指标工作集以及本体中相关的专业知识，细化一份简明的写作计划（200 字以内），说明文章将如何逐条满足这些指标。

【写作 query】
{query}

【评估指标工作集】
{kp_str}

【本体相关概念】
{concepts_str}

【输出格式】直接输出写作计划正文，不要输出任何额外说明。"""
    return f"""You are an expert writing planner. Based on the writing query, the evaluation-metric working set, and the relevant expertise from the ontology, refine a concise writing plan (under 200 words) explaining how the text will satisfy each metric.

[Writing Query]
{query}

[Evaluation-Metric Working Set]
{kp_str}

[Relevant Ontology Concepts]
{concepts_str}

[Output Format] Output the writing plan directly, without any extra commentary."""


# ---------------------------------------------------------------------------
# Writer：以 [q; K_hat(q)] 为条件生成（K_hat 为 keypoint/评估指标）
# ---------------------------------------------------------------------------

def writer_prompt(lang: str, query: str, keypoints: List[Dict[str, Any]],
                  plan: str = "") -> str:
    # writer 与其他组件消费同一份完整 keypoint 记录（name + criteria_description + 全部评分区间）
    if keypoints:
        import re as _re
        def _band_start(k: str) -> int:
            m = _re.match(r"\s*(\d+)", str(k))
            return int(m.group(1)) if m else 0
        kp_lines = []
        for i, kp in enumerate(keypoints, 1):
            band_lines = ""
            bands = kp.get("bands") or {}
            if not bands:
                # 兼容扁平结构（区间键与 name/criteria_description 平铺）
                bands = {k: v for k, v in kp.items()
                         if _re.match(r"\s*\d+\s*[-–—~]\s*\d+\s*$", str(k))}
            if bands:
                band_lines = "\n" + "\n".join(
                    f"   - {bk}: {bands[bk]}"
                    for bk in sorted(bands.keys(), key=_band_start)
                )
            kp_lines.append(
                f"{i}. {kp.get('name', '')}\n"
                f"   - 评估要点: {kp.get('criteria_description', '')}"
                f"{band_lines}"
            )
        kp_str = "\n".join(kp_lines)
    else:
        kp_str = "(none)"
    plan_block = f"\n【写作计划】\n{plan}\n" if plan else ""
    if lang == "zh":
        return f"""你是一名专业的中文写作助手。请先仔细阅读下面的写作需求和对应的评估指标，再输出最终成文。你的回答必须逐条达到这些指标的最高档标准。

【写作需求】
{query}
{plan_block}
【必须达成的评估指标】
{kp_str}

【写作要求】
- 写作过程中逐条对照指标的评估要点与满分标准做决策；
- 只输出最终成文内容，不要输出任何对指标的复述或解释。"""
    return f"""You are a professional writing assistant. First read the writing request and its evaluation metrics below carefully, then produce the final text. Your response must reach the top band of every metric.

[Writing Request]
{query}
{plan_block}
[Evaluation Metrics to Satisfy]
{kp_str}

[Writing Rules]
- Make composition decisions by following each metric's evaluation points and top-band standard;
- Output only the final text; do not restate or explain the metrics."""


# ---------------------------------------------------------------------------
# Evaluator（联合验证）：一次调用对整个工作集 K_hat(q) 联合评审，
# 输出每个 keypoint 的 (chi_i, zeta_i, h_i) 记录（论文 Algorithm 1 第 12 行
# 与附录 Stage Budget：joint verification 为一次调用）
# ---------------------------------------------------------------------------

def evaluation_joint_prompt(lang: str, query: str, response: str,
                            keypoints: List[Dict[str, Any]]) -> str:
    items_str = json.dumps(keypoints, ensure_ascii=False, indent=2)
    if lang == "zh":
        return f"""你是一名严谨的学术评审专家，需要根据给定的评估指标工作集及其评分量表，对一份模型生成的回答进行逐指标的双通道联合评审。

【任务说明】
每个评估指标包含：
- name：指标名称；
- criteria_description：该指标的评估要点与判定依据；
- 评分区间（1-2、3-4、5-6、7-8、9-10）：每个区间对应的表现描述，满分为 10 分。

对每一个指标，你必须分别给出两个相互独立的判断：
1. 满意度（score）：先判断回答的表现落在哪个评分区间，再在区间内给出具体分数（0 到 10）。该分数只衡量回答是否满足该指标，不评价指标本身的好坏。
2. 有效性（validity）：评估该指标本身是否落地于 query（有明确证据支持）、适用于当前情境、内部一致且可判定（能依据可观测文本证据打分）。0 到 10 分。
3. 归因与诊断（attribution + diagnosis）：若表现不佳，判断责任在回答未满足要求（response）、指标定义含糊或不可判定（keypoint）、还是指标不适用于当前情境（context），并引用具体文本证据，给出修改建议。

【输出格式】只输出一个 JSON 数组，每个元素对应一个指标，顺序与输入一致：
[{{"name": "<与指标中 name 完全一致>", "score": <0到10的得分>, "total": 10, "validity": <0到10的得分>, "attribution": "response 或 keypoint 或 context", "diagnosis": "<证据归因与修改建议>"}}]
不要输出任何其他内容。

【用户请求 query】
{query}

【待评估的模型回答】
{response}

【评估指标工作集】
{items_str}
"""
    return f"""You are a rigorous academic reviewer who must conduct a joint two-channel review of a model-generated answer against every metric in the evaluation-metric working set below.

[Task Description]
Each evaluation metric contains:
- name: the metric name;
- criteria_description: the evaluation points and decision basis;
- scoring ranges (1-2, 3-4, 5-6, 7-8, 9-10): the performance description of each range, with a maximum score of 10.

For each metric you must give two independent judgments:
1. Satisfaction (score): first decide which scoring range the response falls into, then give a concrete score within that range (0 to 10). This score measures only whether the response satisfies the metric, not whether the metric itself is good.
2. Validity (validity): assess whether the metric itself is grounded in the query (supported by explicit evidence), applicable to the current context, internally consistent, and operationally decidable from observable textual evidence (0 to 10).
3. Attribution and diagnosis (attribution + diagnosis): if performance is poor, decide whether the deficiency lies in the response failing a valid requirement (response), in the metric being vague or undecidable (keypoint), or in the metric being inapplicable to the current context (context); cite concrete textual evidence and propose a correction.

[Output Format] Output only a JSON array, one element per metric, in the same order as the input:
[{{"name": "<exactly the same as the metric name>", "score": <score from 0 to 10>, "total": 10, "validity": <score from 0 to 10>, "attribution": "response or keypoint or context", "diagnosis": "<evidence, attribution reasoning, and proposed correction>"}}]
Do not output anything else.

[User Request Query]
{query}

[Model Answer to Be Evaluated]
{response}

[Evaluation-Metric Working Set]
{items_str}
"""


# ---------------------------------------------------------------------------
# Evaluator（单条回退）：逐 keypoint 评分（输出 评分:x/满分 + 评价，正则解析），
# 仅在联合验证输出无法解析时作为兜底使用
# ---------------------------------------------------------------------------

def evaluation_prompt(lang: str, query: str, response: str,
                      keypoint: Dict[str, Any], max_score: int) -> str:
    item_str = json.dumps(keypoint, ensure_ascii=False, indent=2)
    if lang == "zh":
        return f"""你是一名严谨的学术评审专家，需要根据给定的评估指标及其评分量表，对一份模型生成的回答进行双通道评审。

【任务说明】
评估指标包含：
- name：指标名称；
- criteria_description：该指标的评估要点与判定依据；
- 评分区间（如 1-2、3-4 …）：每个区间对应的表现描述。

你需要分别给出两个相互独立的判断：
1. 满意度：先判断回答的表现落在哪个评分区间，再在区间内给出具体分数（满分为 {max_score} 分）。该分数只衡量回答是否满足该指标，不评价指标本身的好坏。
2. 有效性：评估该指标本身是否落地于 query（有明确证据支持）、适用于当前情境、内部一致且可判定（能依据可观测文本证据打分）。满分 10 分。
3. 归因与诊断：若表现不佳，判断责任在回答未满足要求（响应）、指标定义含糊或不可判定（指标）、还是指标不适用于当前情境（情境），并引用具体文本证据，给出修改建议。

【输出格式】严格输出以下五行，不要输出任何其他内容：
name：<与指标中 name 完全一致>
评分：<得分>/{max_score}
有效性：<0到10的得分>/10
归因：响应 或 指标 或 情境
诊断：<证据归因与修改建议，需引用回答或 query 中的具体文本证据>

【用户请求 query】
{query}

【待评估的模型回答】
{response}

【评估指标】
{item_str}
"""
    return f"""You are a rigorous academic reviewer who must conduct a two-channel review of a model-generated answer against the given evaluation metric and its scoring rubric.

[Task Description]
The evaluation metric contains:
- name: the metric name;
- criteria_description: the evaluation points and decision basis;
- scoring ranges (e.g. 1-2, 3-4 ...): the performance description of each range.

You must give two independent judgments:
1. Satisfaction: first decide which scoring range the response falls into, then give a concrete score within that range (maximum {max_score}). This score measures only whether the response satisfies the metric, not whether the metric itself is good.
2. Validity: assess whether the metric itself is grounded in the query (supported by explicit evidence), applicable to the current context, internally consistent, and operationally decidable from observable textual evidence. Maximum 10.
3. Attribution and diagnosis: if performance is poor, decide whether the deficiency lies in the response failing a valid requirement (response), in the metric being vague or undecidable (keypoint), or in the metric being inapplicable to the current context (context); cite concrete textual evidence and propose a correction.

[Output Format] Strictly output the following five lines and nothing else:
name: <exactly the same as the metric name>
score: <score>/{max_score}
validity: <score from 0 to 10>/10
attribution: response or keypoint or context
diagnosis: <evidence, attribution reasoning, and proposed correction, citing concrete text from the response or the query>

[User Request Query]
{query}

[Model Answer to Be Evaluated]
{response}

[Evaluation Metric]
{item_str}
"""


# ---------------------------------------------------------------------------
# Revise：重写验证表现不佳的 keypoint（保持 keypoint 格式）
# ---------------------------------------------------------------------------

def revise_prompt(lang: str, query: str, keypoint: Dict[str, Any],
                  validity: float, max_validity: int, reason: str) -> str:
    item_str = json.dumps(keypoint, ensure_ascii=False, indent=2)
    if lang == "zh":
        return f"""你是一名评估指标优化专家。下面这条评估指标在评审中被判定有效性不足（有效性得分仅 {validity:.1f}/{max_validity}），说明它可能缺乏 query 证据支撑、不适用于当前情境、含糊或不可判定。请将其原地重写为一个更清晰、更可判定的版本。

【写作 query】
{query}

【原指标】
{item_str}

【评审反馈】{reason}

【重写要求】
- 保持该指标针对的核心评估点（name 可微调但语义不变）；
- criteria_description 必须给出可观测、可判定的检查点；
- 只输出一个 JSON 对象，不要输出任何其他内容：
{{"name": "...", "criteria_description": "..."}}"""
    return f"""You are an optimization expert for evaluation metrics. The metric below was judged to have low validity in review (validity score only {validity:.1f}/{max_validity}), suggesting it lacks grounding in the query, is inapplicable to the current context, or is vague and undecidable. Rewrite it in place into a clearer, more decidable version.

[Writing Query]
{query}

[Original Metric]
{item_str}

[Review Feedback] {reason}

[Rewriting Rules]
- Preserve the core evaluation point the metric addresses (the name may be slightly adjusted but its semantics must not change);
- criteria_description must give observable, decidable checkpoints;
- Output only one JSON object and nothing else:
{{"name": "...", "criteria_description": "..."}}"""


# ---------------------------------------------------------------------------
# Ontology evolution: extend / merge / split（节点保持高维专业知识格式）
# ---------------------------------------------------------------------------

def ontology_extend_prompt(lang: str, keypoint: Dict[str, Any],
                           ontology_summary: str) -> str:
    kp_str = json.dumps(keypoint, ensure_ascii=False, indent=2)
    if lang == "zh":
        return f"""你是一名写作任务本体维护专家。一条刚通过验证的评估指标所蕴含的写作知识，需要被提炼整合进下面的任务本体（extend 算子）。本体节点保存的是高维度专业知识（某类写作任务的要求概念），而不是单个指标本身。

【已验证的评估指标】
{kp_str}

【当前任务本体】
{ontology_summary}

【决策要求】
- 若存在语义上最接近的节点，将知识提炼到该节点下（action="attach"）；
- 若没有合适的父节点，则开启一个新节点（action="new_node"），给出新节点的 name、level（domain/category/concept）、specification（用 1~2 句话概括该类写作任务的专业知识），以及它的父节点 nid（无合适父节点时 parent_nid 为 null，表示挂到根层）；
- 若发现与该知识系统性共现的其他节点，可给出 dependency_node_ids。

【输出格式】只输出一个 JSON 对象：
{{"action": "attach 或 new_node", "parent_nid": "<nid 或 null>", "new_node": {{"name": "...", "level": "...", "specification": "..."}} 或 null, "dependency_node_ids": ["..."]}}
不要输出任何其他内容。"""
    return f"""You are a maintainer of a writing-task ontology. The writing knowledge embodied in a newly validated evaluation metric must be distilled and consolidated into the task ontology below (the extend operator). Ontology nodes store high-level professional knowledge (requirement concepts for kinds of writing tasks), not individual metrics themselves.

[Validated Evaluation Metric]
{kp_str}

[Current Task Ontology]
{ontology_summary}

[Decision Rules]
- If a semantically nearest node exists, distill the knowledge under it (action="attach");
- If no suitable parent exists, open a new node (action="new_node") with its name, level (domain/category/concept), specification (1-2 sentences summarizing the professional knowledge of this kind of writing task), and parent_nid (null to attach at the root level);
- If other nodes systematically co-occur with this knowledge, list them in dependency_node_ids.

[Output Format] Output only a JSON object:
{{"action": "attach or new_node", "parent_nid": "<nid or null>", "new_node": {{"name": "...", "level": "...", "specification": "..."}} or null, "dependency_node_ids": ["..."]}}
Do not output anything else."""


def ontology_maintenance_prompt(lang: str, ontology_summary: str) -> str:
    if lang == "zh":
        return f"""你是一名写作任务本体维护专家。请检查下面的任务本体，给出 merge 与 split 演化决策。

【当前任务本体】
{ontology_summary}

【决策要求】
- merge：知识已收敛（语义相同）的节点应对它们合并，给出每组要合并的 nid 列表及合并后的 name/specification；
- split：知识系统性发散、负担过重的节点应拆分，给出该节点 nid 及拆分出的各子节点 name/specification；
- 没有需要 merge/split 的对象时输出空数组，不要强行操作。

【输出格式】只输出一个 JSON 对象：
{{"merges": [{{"node_ids": ["..."], "merged_name": "...", "merged_specification": "..."}}],
  "splits": [{{"node_id": "...", "children": [{{"name": "...", "specification": "..."}}]}}]}}
不要输出任何其他内容。"""
    return f"""You are a maintainer of a writing-task ontology. Inspect the task ontology below and propose merge and split evolution decisions.

[Current Task Ontology]
{ontology_summary}

[Decision Rules]
- merge: nodes whose knowledge has converged (semantically identical) should be unified; give each group of nids together with the merged name/specification;
- split: an overloaded node whose knowledge systematically diverges should be differentiated; give its nid and the name/specification of each resulting child;
- If nothing needs merging or splitting, output empty arrays; do not force operations.

[Output Format] Output only a JSON object:
{{"merges": [{{"node_ids": ["..."], "merged_name": "...", "merged_specification": "..."}}],
  "splits": [{{"node_id": "...", "children": [{{"name": "...", "specification": "..."}}]}}]}}
Do not output anything else."""


# ---------------------------------------------------------------------------
# 检索摘要生成：为存储内容（keypoint / ontology 节点）生成检索用摘要
# ---------------------------------------------------------------------------

def summary_batch_prompt(lang: str, items: List[Dict[str, Any]]) -> str:
    """批量为 keypoint/节点生成检索摘要，一次调用完成，按 index 对齐输出。"""
    items_str = json.dumps(items, ensure_ascii=False, indent=2)
    if lang == "zh":
        return f"""你是一名检索索引专家。下面是一批写作评估指标或任务本体节点。请为每一条生成一段**检索摘要**：用 1~2 句话概括这条内容适用于什么写作任务、针对什么需求，使摘要包含丰富的任务场景与需求语义信息，便于将来按新写作 query 的相似度检索到它。

【条目列表】
{items_str}

【要求】
- 摘要描述的是"这条内容适用于哪类任务/场景/需求"，而不是复述字段原文；
- 每条摘要 60 字以内；
- 必须按输入顺序逐条输出，index 与输入一一对应。

【输出格式】只输出一个 JSON 数组，每个元素为：
{{"index": <输入条目的 index>, "summary": "<检索摘要>"}}
不要输出任何其他内容。"""
    return f"""You are a retrieval-indexing expert. Below is a batch of writing evaluation metrics or task-ontology nodes. Write a retrieval summary for each: 1-2 sentences describing what kinds of writing tasks and needs this entry applies to, so that the summary carries rich task-scenario semantics and can be retrieved by similarity against future writing queries.

[Entries]
{items_str}

[Rules]
- The summary describes "what kinds of tasks/scenarios/needs this entry applies to", not a restatement of the raw fields;
- Each summary must be under 40 words;
- Output one element per input entry, with index aligned to the input.

[Output Format] Output only a JSON array, each element being:
{{"index": <index of the input entry>, "summary": "<retrieval summary>"}}
Do not output anything else."""
