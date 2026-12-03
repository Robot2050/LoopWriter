# -*- coding: utf-8 -*-
"""
真实 BGE-M3 两层检索测试（不调用 LLM API）。

使用本地 BGE-M3 模型作为共享编码器 phi，
向 memory / ontology 写入带检索摘要的种子条目（keypoint 为评分量表格式：
{name, criteria_description, "1-2":..., ...}；ontology 节点为高维专业知识格式），验证：
  1. 第二层 memory 检索：按摘要相似度命中相关 keypoint，排序合理；
  2. 第一层 ontology 检索：按摘要相似度定位相关专业知识节点；
  3. 两层结果结构正确（第一层为专业知识概念，第二层为已验证 keypoint）；
  4. CRUD 动态调度（增/删/改/查）后 embedding 缓存正确失效；
  5. 持久化重载后检索结果一致；
  6. keypoint 解析器（指标/量表/评分）行为正确。

运行（需要 torch + sentence-transformers）
"""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.loopwriter import (
    KeypointMemory,
    LoopWriter,
    LoopWriterConfig,
    OntologyNode,
    TaskOntology,
    build_encoder,
    parse_metrics,
    parse_review_score,
    parse_rubric_block,
    renumber_bands,
)
from src.loopwriter.schemas import Keypoint

BGE_PATH = r""


def make_kp(name, desc, grounding=""):
    """构造一个评分量表格式的 keypoint。"""
    return Keypoint(
        name=name,
        criteria_description=desc,
        bands={
            "1-2": "基本不满足，未体现该指标要求",
            "3-4": "部分满足但存在明显缺陷",
            "5-6": "基本满足，质量一般",
            "7-8": "较好地满足，仅有少量不足",
            "9-10": "充分满足，表现卓越",
        },
        grounding=grounding,
        source="manual",
    )


def seed_memory(memory: KeypointMemory):
    seeds = [
        (make_kp("倡议书的行动号召",
                 "评估倡议书结尾是否向读者发出明确、具体、可执行的行动号召，以及行动建议是否具体可操作"),
         "适用于倡议书、公开信、宣传动员类写作任务，要求结尾具有号召力与具体行动建议"),
        (make_kp("营销文案的记忆点",
                 "评估营销文案是否提炼出简洁有力的核心卖点口号，以及该口号是否在文案中得到有效强化"),
         "适用于产品推广、广告文案、社交媒体传播类写作任务，强调卖点提炼与口号记忆点"),
        (make_kp("议论文的论据支撑",
                 "评估议论文每个分论点是否配备至少一个事实或道理论据，以及论据与论点的逻辑相关性"),
         "适用于议论文、评论、论述类写作任务，强调论点与论据的充分性和逻辑性"),
    ]
    entries = []
    for kp, summary in seeds:
        entries.append(memory.add_entry(kp, summary=summary, init_support=0.8))
    memory.save()
    return entries


def seed_ontology(ontology: TaskOntology, memory_entries):
    """构建一个小的两层本体：应用文写作 -> 倡议书写作（高维专业知识节点）。"""
    root = ontology.add_node(
        OntologyNode(name="应用文写作要求", level="domain",
                     specification="应用文（倡议书/报告/通知等）的通用写作要求"),
        summary="应用文写作任务的通用要求，覆盖倡议书、工作总结、报告、通知等实用文体")
    child = ontology.add_node(
        OntologyNode(name="倡议书写作要求", level="concept",
                     specification="倡议书类文本的读者适配、情感真诚与行动号召要求"),
        parent_nid=root.nid,
        summary="倡议书写作任务的要求，包括面向读者的诚恳语气、条理清晰与结尾行动号召")
    # 验证来源挂载（追溯用）
    ontology.attach_keypoint(child.nid, memory_entries[0].keypoint, v=0.9, lam=0.4,
                             provenance_item={"index": "seed"})
    ontology.save()
    return root, child


def test_keypoint_parsers():
    """keypoint 格式解析器行为验证。"""
    metrics_text = """name: 主题契合度
reason: 评估是否紧扣题目主题展开

name: 结构完整性
reason: 评估文章结构是否完整清晰
"""
    metrics = parse_metrics(metrics_text)
    assert len(metrics) == 2 and metrics[0][0] == "主题契合度"

    rubric_text = """1-2: 完全偏离主题
3-4: 部分涉及主题但大量跑题
5-6: 基本扣题但深度不足
7-8: 紧扣主题且内容充实
9-10: 立意深刻，完美契合主题
"""
    ranges = parse_rubric_block(rubric_text)
    assert len(ranges) == 5
    bands = renumber_bands(ranges)
    assert list(bands.keys()) == ["1-2", "3-4", "5-6", "7-8", "9-10"]

    kp = make_kp("测试指标", "测试描述")
    item = kp.to_flat_dict()
    assert item["name"] == "测试指标" and "9-10" in item and "bands" not in item
    assert kp.max_score() == 10
    # 从扁平输出结构还原（区间键与 name/criteria_description 平铺）
    kp2 = Keypoint.from_dict(item)
    assert kp2.name == kp.name and kp2.bands == kp.bands

    review_text = "name: 测试指标\n评分：8/10\n评价和改进建议：整体扣题，但论据不足"
    scores = parse_review_score(review_text, lang="zh")
    assert scores and scores[0]["score"] == 8 and scores[0]["total"] == 10
    print("[PASS] keypoint 解析器（指标/量表/评分）")


def main():
    tmpdir = tempfile.mkdtemp(prefix="loopwriter_bge_")
    try:
        test_keypoint_parsers()

        print("=" * 60)
        print("加载 BGE-M3 ...")
        encoder = build_encoder(backend="bge", model_path=BGE_PATH, device="cpu")

        memory = KeypointMemory(os.path.join(tmpdir, "memory.json"), encoder=encoder)
        ontology = TaskOntology(os.path.join(tmpdir, "ontology.json"), encoder=encoder)
        entries = seed_memory(memory)
        root, child = seed_ontology(ontology, entries)

        q1 = "请为学校学生会写一份面向全校师生的“节约用水”倡议书，要求语言诚恳、条理清晰，包含具体可行的节水建议，800字左右。"
        q2 = "请以“人工智能时代的终身学习”为题写一篇议论文，要求论点明确、论据充分、结构完整，适合高中生阅读，1000字左右。"

        # ---------- 第二层：memory 检索 ----------
        hits1 = memory.retrieve(q1, top_m=3, threshold=0.0)
        print("\n[第二层 memory 检索] 倡议书 query 命中：")
        for e, sim in hits1:
            print(f"  sim={sim:.4f}  {e.keypoint.name}")
        assert hits1[0][0].keypoint.name == "倡议书的行动号召", "倡议书 query 应最命中倡议书条目"

        hits2 = memory.retrieve(q2, top_m=3, threshold=0.0)
        print("\n[第二层 memory 检索] 议论文 query 命中：")
        for e, sim in hits2:
            print(f"  sim={sim:.4f}  {e.keypoint.name}")
        assert hits2[0][0].keypoint.name == "议论文的论据支撑", "议论文 query 应最命中议论文条目"

        # ---------- 第一层：ontology 检索（高维专业知识） ----------
        node_hits = ontology.query_nodes(q1, top_k=2, threshold=0.0)
        print("\n[第一层 ontology 检索] 倡议书 query 命中节点：")
        for n, sim in node_hits:
            print(f"  sim={sim:.4f}  [{n.level}] {n.name}")
        assert node_hits[0][0].name == "倡议书写作要求", "第一层应定位到倡议书概念节点"

        # ---------- 两层合并（走 pipeline 的 _retrieve_two_layer） ----------
        cfg = LoopWriterConfig(lang="zh", ont_sim_threshold=0.3, sim_threshold=0.15,
                               summary_llm=False)
        pipeline = LoopWriter(cfg, memory=memory, ontology=ontology, encoder=encoder)
        expertise, retrieved = pipeline._retrieve_two_layer(q1)
        print("\n[第一层：ontology 专业知识]：")
        for e in expertise:
            print(f"  sim={e['sim']:.4f} [{e['level']}] {e['name']}: {e['specification'][:40]}")
        print("[第二层：memory keypoints]：")
        for kp in retrieved:
            print(f"  sim={kp['sim']:.4f} support={kp['support']:.2f}  {kp['name']}")
        assert expertise and expertise[0]["name"] == "倡议书写作要求", "第一层应返回专业知识概念"
        assert retrieved and all("bands" in kp and kp["bands"] for kp in retrieved), \
            "第二层 keypoint 应携带评分区间（评分量表格式）"
        # 注入指标生成的专业知识文本
        expertise_texts = pipeline._expertise_texts(expertise)
        assert any("倡议书" in t for t in expertise_texts)

        # ---------- CRUD 动态调度 ----------
        # 查
        q_hits = memory.query_entries(text="社交媒体广告文案", top_k=1)
        assert q_hits and q_hits[0][0].keypoint.name == "营销文案的记忆点"
        # 改：更新描述后摘要自动刷新，缓存失效
        kp3 = entries[2].keypoint
        memory.update_entry(kp3.kid,
                            criteria_description="评估议论文每个分论点是否配备至少两个不同类型的论据")
        e_after = memory.get(kp3.kid)
        assert "两个不同类型" in e_after.summary, "更新后摘要应同步刷新"
        hits3 = memory.retrieve("写评论文章需要充分的论据", top_m=3, threshold=0.0)
        assert any(h[0].keypoint.kid == kp3.kid for h in hits3)
        # 增：ontology 新节点
        new_node = ontology.add_node(
            OntologyNode(name="工作总结写作要求", level="concept",
                         specification="总结报告的成绩/不足/计划三段式结构要求"),
            parent_nid=root.nid)
        assert ontology.get(new_node.nid) is not None
        # 删：删除 ontology 子节点与 memory 条目后不可再被检索到
        ontology.delete_node(child.nid)
        assert ontology.get(child.nid) is None
        assert ontology.get(root.nid) is not None, "父节点应保留"
        memory.delete_entry(entries[1].keypoint.kid)
        assert memory.get(entries[1].keypoint.kid) is None
        hits4 = memory.retrieve("产品推广口号", top_m=5, threshold=0.0)
        assert all(h[0].keypoint.name != "营销文案的记忆点" for h in hits4), "已删除条目不应再被检索到"
        memory.save(); ontology.save()

        # ---------- 持久化重载一致性 ----------
        memory2 = KeypointMemory(os.path.join(tmpdir, "memory.json"), encoder=encoder)
        ontology2 = TaskOntology(os.path.join(tmpdir, "ontology.json"), encoder=encoder)
        assert len(memory2) == 2 and len(ontology2) == 2
        hits5 = memory2.retrieve(q1, top_m=2, threshold=0.0)
        assert hits5[0][0].keypoint.name == "倡议书的行动号召", "重载后检索结果应一致"
        # 重载后 bands 仍完整
        assert hits5[0][0].keypoint.bands.get("9-10"), "重载后评分区间应保留"
        node_hits2 = ontology2.query_nodes(q1, top_k=1, threshold=0.0)
        assert node_hits2[0][0].name == "应用文写作要求", "重载后第一层检索应一致"

        print("\n全部真实 BGE-M3 两层检索 + CRUD + keypoint 解析测试通过 ✔")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
