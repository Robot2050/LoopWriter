# -*- coding: utf-8 -*-
"""离线端到端冒烟测试：mock LLM Agent，验证 LoopWriter 完整闭环可运行。

不访问网络，覆盖：两层检索 -> 挖掘(15~20候选/5~8核心) -> 量表(5档x2分)
-> consolidate -> coverage + ontology 补偿 -> writer -> 联合验证
-> memory 更新(EWMA/revise/prune) -> ontology extend/maintenance，
以及 freeze_state（基准评测状态冻结）模式。
"""
import json
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.llm.llm_api import Agent
from src.loopwriter import (
    KeypointMemory, LoopWriter, LoopWriterConfig, TaskOntology, NgramEncoder,
)
from src.loopwriter.schemas import Keypoint

BAND_TEXT = "1-2: 完全不满足\n3-4: 部分满足\n5-6: 基本满足\n7-8: 较好满足\n9-10: 充分满足"


def _metric_pairs(n, prefix="指标"):
    return "\n\n".join(f"name: {prefix}{i}\nreason: 检查点{i}" for i in range(1, n + 1))


def mock_run(self, prompt, top_p=0.8, temperature=0.7, max_length=24576, max_try=5):
    p = prompt
    if "评估指标优化专家" in p:  # revise
        return json.dumps({"name": "修订指标", "criteria_description": "可判定的修订描述"},
                          ensure_ascii=False), True
    if "检索索引专家" in p:  # summary batch
        m = re.search(r"【条目列表】\n(\[.*?\])\n", p, re.DOTALL)
        items = json.loads(m.group(1)) if m else []
        return json.dumps([{"index": it.get("index", i), "summary": f"适用于相关写作任务的摘要{i}"}
                           for i, it in enumerate(items)], ensure_ascii=False), True
    if "extend 算子" in p:  # ontology extend
        return json.dumps({
            "action": "new_node", "parent_nid": None,
            "new_node": {"name": "应用文写作要求", "level": "domain",
                         "specification": "应用文写作的通用要求概念"},
            "dependency_node_ids": []}, ensure_ascii=False), True
    if "merge 与 split 演化决策" in p:  # ontology maintenance
        return json.dumps({"merges": [], "splits": []}, ensure_ascii=False), True
    if "本体导航专家" in p:  # ontology locate
        return json.dumps({"path_node_ids": [], "relevant_concepts": ["读者适配"]},
                          ensure_ascii=False), True
    if "未覆盖的要求方面" in p:  # ontology construct（先于 metric_gen 判断）
        return _metric_pairs(2, "补偿指标"), True
    if "筛选与融合器" in p:  # select and desc
        return _metric_pairs(6, "核心指标"), True
    if "评分量表生成器" in p:  # rubric gen
        return BAND_TEXT, True
    if "覆盖程度" in p:  # coverage
        if "触发补偿" in p:
            return json.dumps({"coverage": 0.5, "uncovered_aspects": ["受众语气"]},
                              ensure_ascii=False), True
        return json.dumps({"coverage": 0.9, "uncovered_aspects": []},
                          ensure_ascii=False), True
    if "写作规划专家" in p:  # writing plan
        return "第一段引出主题，第二段展开，第三段行动号召。", True
    if "双通道联合评审" in p:  # joint verification
        seg = p.split("【评估指标工作集】")[-1]
        names = re.findall(r'"name"\s*:\s*"([^"]+)"', seg)
        return json.dumps([
            {"name": n, "score": 8, "total": 10, "validity": 9,
             "attribution": "response", "diagnosis": "证据与建议"}
            for n in names], ensure_ascii=False), True
    if "学术评审专家" in p:  # per-keypoint fallback evaluation
        return "name: x\n评分：8/10\n有效性：9/10\n归因：响应\n诊断：证据", True
    if "评估指标整合专家" in p:  # consolidate -> 返回空数组走回退去重
        return "[]", True
    if "专业的中文写作助手" in p:  # writer
        return "这是一篇根据评估指标写成的完整文章。", True
    if "评估指标生成器" in p:  # metric gen
        return _metric_pairs(16), True
    raise AssertionError(f"mock 未识别的 prompt: {p[:120]}")


def main():
    Agent.run = mock_run
    tmpdir = tempfile.mkdtemp(prefix="loopwriter_offline_")
    try:
        encoder = NgramEncoder()
        memory = KeypointMemory(os.path.join(tmpdir, "memory.json"), encoder=encoder)
        ontology = TaskOntology(os.path.join(tmpdir, "ontology.json"), encoder=encoder)

        cfg = LoopWriterConfig(lang="zh", inner_workers=4, maintenance_interval=2)
        pipeline = LoopWriter(cfg, memory=memory, ontology=ontology, encoder=encoder)

        # ---- query 1：coverage=0.9，不触发 ontology 补偿 ----
        trace1 = pipeline.run("请写一份节约用水倡议书，800字左右。", index=0)
        assert trace1["ontology_triggered"] is False
        kps = trace1["keypoints"]
        assert 5 <= len(kps) <= 8, f"工作集大小应为 5~8，实际 {len(kps)}"
        for item in kps:
            band_keys = [k for k in item if k not in ("name", "criteria_description")]
            assert band_keys == ["1-2", "3-4", "5-6", "7-8", "9-10"], \
                f"量表应为固定 5 档，实际 {band_keys}"
        scores = trace1["scores"]
        assert len(scores) == len(kps)
        for s in scores:
            assert abs(s["x"] - 0.8) < 1e-6 and abs(s["z"] - 0.9) < 1e-6, "联合验证解析失败"
            assert s["attribution"] == "response"
        # 新条目入库：support 经一次 EWMA(0.4) 校准 = 0.5*0.6 + 0.9*0.4 = 0.66
        assert len(memory) == len(kps)
        for e in memory.list_entries():
            assert abs(e.support - 0.66) < 1e-6, f"EWMA support 错误: {e.support}"
            assert e.usage == 1 and e.summary, "摘要 / usage 记录缺失"
        # ontology extend：validity 0.9 >= 0.7，每个 keypoint 一次 extend
        assert len(ontology) > 0, "ontology 应有节点"
        assert trace1["support_weighted_satisfaction"] > 0

        # ---- query 2：coverage=0.5，触发 ontology 补偿 + 定期维护 ----
        trace2 = pipeline.run("触发补偿：写一篇环保宣传稿。", index=1)
        assert trace2["ontology_triggered"] is True
        assert trace2["writing_plan"], "应生成写作计划"
        kps2 = trace2["keypoints"]
        assert len(kps2) > len(trace2["working_keypoints_after_consolidate"]), \
            "补偿后工作集应增大"
        ev = trace2["ontology_evolution"]
        assert ev["maintenance"] is not None, "第 2 个 query 应触发定期维护"

        # ---- freeze_state：状态冻结，只读不写 ----
        m_before = len(memory)
        o_before = len(ontology)
        mem_snapshot = [e.support for e in memory.list_entries()]
        cfg2 = LoopWriterConfig(lang="zh", enable_state_update=False)
        pipeline2 = LoopWriter(cfg2, memory=memory, ontology=ontology, encoder=encoder)
        trace3 = pipeline2.run("请写一份垃圾分类倡议书。", index=2)
        assert trace3["memory_update"].get("frozen") is True
        assert len(memory) == m_before and len(ontology) == o_before, "冻结模式下状态被修改"
        assert [e.support for e in memory.list_entries()] == mem_snapshot
        assert len(trace3["scores"]) == len(trace3["keypoints"]), "冻结模式仍应检索/挖掘/验证"

        # ---- 持久化 ----
        memory.save(); ontology.save()
        memory2 = KeypointMemory(os.path.join(tmpdir, "memory.json"), encoder=encoder)
        ontology2 = TaskOntology(os.path.join(tmpdir, "ontology.json"), encoder=encoder)
        assert len(memory2) == len(memory) and len(ontology2) == len(ontology)

        print("[PASS] 离线端到端闭环（挖掘/检索/补偿/生成/联合验证/记忆更新/本体演化/状态冻结）全部通过 ✔")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
