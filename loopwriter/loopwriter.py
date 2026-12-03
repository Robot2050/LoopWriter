# -*- coding: utf-8 -*-
"""
LoopWriter: Closed-Loop Task Reframing 运行入口。

keypoint 采用评分量表格式：
    {"name": ..., "criteria_description": ..., "1-2": ..., "3-4": ..., ...}

============================================================
一、运行闭环流程（默认子命令 run，可省略）
============================================================
单个用户问题：
    python loopwriter.py --query "帮我写一份面向中学生的低碳生活倡议书，800字左右"

数据集批量（JSONL，每条含 query/question/prompt 字段，index 可选）：
    # 外层串行 + 内层并行
    python loopwriter.py --query_file data/sample_queries.jsonl \
        --output_folder runs/exp1 --num_workers 1 --inner_workers 4 --resume
    # 外层并行 + 内层并行
    python loopwriter.py --query_file data/sample_queries.jsonl \
        --output_folder runs/exp1 --num_workers 3 --inner_workers 4 --resume

============================================================
二、存储管理（manage 子命令：对 memory / ontology 增删改查）
============================================================
    python loopwriter.py manage memory   list     --output_folder runs/exp1
    python loopwriter.py manage memory   query    --text "倡议书" --top_k 5
    python loopwriter.py manage memory   add      --name ... --criteria_description ... [--bands '{...}']
    python loopwriter.py manage memory   update   --kid ... [--criteria_description ...] [--regen_summary]
    python loopwriter.py manage memory   delete   --kid ...
    python loopwriter.py manage ontology list
    python loopwriter.py manage ontology query    --text "应用文写作" --top_k 3
    python loopwriter.py manage ontology add      --name ... --level concept [--specification ...] [--parent_nid ...]
    python loopwriter.py manage ontology update   --nid ... [--specification ...] [--regen_summary]
    python loopwriter.py manage ontology delete   --nid ...

输出（output_folder 下）：
    success_record.jsonl : 每条 query 的完整闭环轨迹（含 keypoints 工作集）
    eval_data.jsonl      : {index, response}，供下游评测使用
    error_record.jsonl   : 失败样本
    memory.json          : 持久化 keypoint memory（含检索摘要）
    ontology.json        : 持久化任务本体（高维专业知识，含检索摘要）
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# 保证可以从任意工作目录运行：把 code/ 目录加入 sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from tqdm import tqdm
except ImportError:  # 环境未安装 tqdm 时降级为简单迭代
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []

from src.loopwriter import (
    KeypointMemory,
    LoopWriter,
    LoopWriterConfig,
    OntologyNode,
    TaskOntology,
    build_encoder,
)
from src.loopwriter.schemas import Keypoint

save_lock = threading.Lock()  # 保护 save_output 的并发写文件


def save_output(output, file_name):
    """以 JSONL 形式追加保存记录。"""
    os.makedirs(os.path.dirname(os.path.abspath(file_name)), exist_ok=True)
    with open(file_name, 'a', encoding='utf-8') as f:
        for record in output:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')


def load_file(file_name):
    """加载 JSONL 数据集；自动补 index，并兼容 query/question/prompt 字段。"""
    contents = []
    with open(file_name, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "index" not in record:
                record["index"] = i
            if "query" not in record:
                for alt in ("question", "prompt", "instruction"):
                    if alt in record:
                        record["query"] = record[alt]
                        break
            if "query" not in record:
                raise ValueError(f"第 {i} 行缺少 query/question/prompt 字段")
            contents.append(record)
    return contents, len(contents)


def load_done_indices(file_name):
    """读取已成功样本的 index 集合，用于断点续跑。"""
    done = set()
    if os.path.exists(file_name):
        with open(file_name, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    done.add(json.loads(line)["index"])
                except Exception:
                    continue
    return done


def build_config(args) -> LoopWriterConfig:
    return LoopWriterConfig(
        lang=args.lang,
        encoder_backend=args.encoder_backend,
        encoder_path=args.encoder_path,
        encoder_device=args.encoder_device,
        retrieve_top_m=args.retrieve_top_m,
        sim_threshold=args.sim_threshold,
        ont_retrieve_top_k=args.ont_retrieve_top_k,
        ont_sim_threshold=args.ont_sim_threshold,
        use_memory=not args.no_memory,
        min_selected=args.min_selected,
        max_selected=args.max_selected,
        rubric_bands=args.rubric_bands,
        use_ontology=not args.no_ontology,
        tau_cov=args.tau_cov,
        validate_threshold=args.validate_threshold,
        maintenance_interval=args.maintenance_interval,
        lam=args.lam,
        init_support=args.init_support,
        revise_threshold=args.revise_threshold,
        delta_prune=args.delta_prune,
        min_usage=args.min_usage,
        summary_llm=not args.no_summary_llm,
        enable_state_update=not args.freeze_state,
        temperature=args.temperature,
        top_p=args.top_p,
        max_length=args.max_length,
        writer_temperature=args.writer_temperature,
        writer_top_p=args.writer_top_p,
        inner_workers=args.inner_workers,
        call_sleep=args.call_sleep,
        verbose=args.verbose,
    )


def build_encoder_for(args, config: LoopWriterConfig):
    """按配置构建共享编码器 phi（两层检索共用）。"""
    return build_encoder(
        backend=config.encoder_backend,
        model_path=config.encoder_path,
        device=config.encoder_device,
    )


def build_stores(args, config: LoopWriterConfig, encoder=None):
    """构建共享的 memory / ontology。"""
    os.makedirs(args.output_folder, exist_ok=True)
    memory = None
    ontology = None
    if config.use_memory:
        memory = KeypointMemory(os.path.join(args.output_folder, "memory.json"),
                                encoder=encoder)
    if config.use_ontology:
        ontology = TaskOntology(os.path.join(args.output_folder, "ontology.json"),
                                encoder=encoder)
    return memory, ontology


def build_pipeline(args, config: LoopWriterConfig) -> LoopWriter:
    encoder = build_encoder_for(args, config)
    memory, ontology = build_stores(args, config, encoder=encoder)
    return LoopWriter(config, memory=memory, ontology=ontology, encoder=encoder)


# ==========================================================================
# 闭环运行
# ==========================================================================

def process_one_content(content, pipeline: LoopWriter, args):
    """处理单条样本，内部异常已被捕获并记录。"""
    index = content["index"]
    query = content["query"]
    try:
        trace = pipeline.run(query, index=index)

        success_record = {
            "index": index,
            "query": query,
            "keypoints": trace.get("keypoints", []),
            "trace": trace,
        }
        eval_data = {
            "index": index,
            "response": trace["final_response"],
        }
        with save_lock:
            save_output([success_record], f"{args.output_folder}/success_record.jsonl")
            save_output([eval_data], f"{args.output_folder}/eval_data.jsonl")

        return {
            "index": index,
            "status": "success",
            "satisfaction": trace.get("support_weighted_satisfaction"),
            "num_keypoints": len(trace.get("working_keypoints", [])),
            "num_retrieved": len(trace.get("retrieved", [])),
            "ontology_triggered": trace.get("ontology_triggered"),
        }

    except Exception as e:
        error_record = dict(content)
        error_record["error"] = repr(e)
        with save_lock:
            save_output([error_record], f"{args.output_folder}/error_record.jsonl")
        print(f"index {index} 运行过程中发生异常，已记录: {e}", flush=True)
        return {"index": index, "status": "error"}


def run_single_query(args, config: LoopWriterConfig):
    """单个用户问题：跑一次完整闭环并打印结果。"""
    pipeline = build_pipeline(args, config)
    trace = pipeline.run(args.query, index=0)

    print("\n===== 第一层检索：ontology 专业知识 =====")
    for e in trace.get("ontology_expertise", []):
        print(f"- sim={e.get('sim')} [{e.get('level')}] {e.get('name')}")

    print("\n===== 第二层检索：memory keypoints =====")
    for kp in trace.get("retrieved", []):
        print(f"- sim={kp.get('sim')} support={kp.get('support'):.2f} {kp.get('name')}")

    print("\n===== 工作集 keypoints (K_hat(q)) =====")
    for i, item in enumerate(trace.get("keypoints", []), 1):
        print(f"{i}. {item.get('name', '')}")
        print(f"   criteria_description: {item.get('criteria_description', '')[:120]}")
        band_keys = [k for k in item.keys() if k not in ("name", "criteria_description")]
        print(f"   bands: {band_keys}")

    print(f"\n===== 覆盖度 =====")
    print(json.dumps(trace.get("coverage", {}), ensure_ascii=False))
    print(f"ontology_triggered: {trace.get('ontology_triggered')}")

    print(f"\n===== 逐 keypoint 双通道评审 =====")
    for s in trace.get("scores", []):
        print(f"- {s['name']}: {s['score']}/{s['total']} (chi={s['x']:.2f}, zeta={s['z']:.2f})")
        if s.get("attribution"):
            print(f"    归因: {s['attribution']}")
        print(f"    {s.get('comment', '')[:100]}")
    print(f"support-weighted satisfaction: {trace.get('support_weighted_satisfaction'):.4f}")

    print("\n===== 最终成文 =====")
    print(trace["final_response"])

    with save_lock:
        save_output([{"index": 0, "query": args.query,
                      "keypoints": trace.get("keypoints", []), "trace": trace}],
                    f"{args.output_folder}/success_record.jsonl")
        save_output([{"index": 0, "response": trace["final_response"]}],
                    f"{args.output_folder}/eval_data.jsonl")
    print(f"\n结果已保存到 {args.output_folder}/")


def run_dataset(args, config: LoopWriterConfig):
    """数据集批量：外层可串行（num_workers=1）或并行（num_workers>1）。"""
    contents, input_cnt = load_file(args.query_file)
    print(f"共加载 {input_cnt} 条记录", flush=True)

    if args.resume:
        done = load_done_indices(f"{args.output_folder}/success_record.jsonl")
        before = len(contents)
        contents = [c for c in contents if c["index"] not in done]
        print(f"断点续跑：已完成 {before - len(contents)} 条，剩余 {len(contents)} 条", flush=True)

    if not contents:
        print("没有需要处理的记录。")
        return

    pipeline = build_pipeline(args, config)

    if args.num_workers <= 1:
        # 外层串行
        for content in tqdm(contents, desc="Processing(serial)", unit="task"):
            result_info = process_one_content(content, pipeline, args)
            print({k: v for k, v in result_info.items()}, flush=True)
    else:
        # 外层并行（memory/ontology 线程安全共享）
        print(f"使用外层并行线程数: {args.num_workers}", flush=True)
        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            future_to_index = {
                executor.submit(process_one_content, content, pipeline, args): content["index"]
                for content in contents
            }
            for future in tqdm(
                as_completed(future_to_index),
                total=len(future_to_index),
                desc="Processing(parallel)",
                unit="task",
            ):
                result_info = future.result()
                print({k: v for k, v in result_info.items()}, flush=True)

    if pipeline.memory is not None:
        pipeline.memory.save()
    if pipeline.ontology is not None:
        pipeline.ontology.save()
    print(f"memory 条目数: {len(pipeline.memory) if pipeline.memory else 0}, "
          f"ontology 节点数: {len(pipeline.ontology) if pipeline.ontology else 0}", flush=True)


# ==========================================================================
# 存储管理：manage 子命令（增删改查动态调度）
# ==========================================================================

def _regen_summaries_if_needed(config, items):
    """用 LoopWriter 的批量摘要能力为管理操作重新生成摘要。"""
    lw = LoopWriter(config)  # 仅复用其 _generate_summaries（不挂存储）
    return lw._generate_summaries(items)


def _parse_bands_arg(bands_json):
    if not bands_json:
        return {}
    try:
        data = json.loads(bands_json)
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except Exception as e:
        print(f"--bands JSON 解析失败，已忽略: {e}")
    return {}


def manage_memory(args, config: LoopWriterConfig):
    encoder = build_encoder_for(args, config)
    memory = KeypointMemory(os.path.join(args.output_folder, "memory.json"),
                            encoder=encoder)
    op = args.operation

    if op == "list":
        entries = memory.list_entries()
        print(f"共 {len(entries)} 条 memory 条目：")
        for e in entries:
            kp = e.keypoint
            print(f"- kid={kp.kid} | support={e.support:.2f} | usage={e.usage} | {kp.name}")
            print(f"    desc: {kp.criteria_description[:100]}")
            print(f"    bands: {list(kp.bands.keys())}")
            print(f"    summary: {e.summary[:100]}")
        return

    if op == "query":
        hits = memory.query_entries(text=args.text, top_k=args.top_k,
                                    name=args.name, min_support=args.min_support,
                                    threshold=0.0)
        print(f"命中 {len(hits)} 条：")
        for e, sim in hits:
            print(f"- sim={sim:.4f} | kid={e.keypoint.kid} | support={e.support:.2f} | {e.keypoint.name}")
            print(f"    summary: {e.summary[:120]}")
        return

    if op == "add":
        kp = Keypoint(name=args.name,
                      criteria_description=args.criteria_description,
                      bands=_parse_bands_arg(args.bands),
                      grounding=args.grounding or "",
                      source="manual")
        summary = args.summary or ""
        if not summary and args.regen_summary:
            summary = _regen_summaries_if_needed(config, [kp.to_dict()])[0]
        entry = memory.add_entry(kp, summary=summary, init_support=args.support)
        memory.save()
        print(f"已添加 kid={entry.keypoint.kid} | summary={entry.summary[:120]}")
        return

    if op == "update":
        summary = args.summary
        bands = _parse_bands_arg(args.bands) or None
        if args.regen_summary:
            entry = memory.get(args.kid)
            if entry is None:
                print(f"未找到 kid={args.kid}")
                return
            kp_dict = entry.keypoint.to_dict()
            if args.name:
                kp_dict["name"] = args.name
            if args.criteria_description:
                kp_dict["criteria_description"] = args.criteria_description
            summary = _regen_summaries_if_needed(config, [kp_dict])[0]
        ok = memory.update_entry(args.kid, name=args.name,
                                 criteria_description=args.criteria_description,
                                 bands=bands,
                                 grounding=args.grounding,
                                 summary=summary, support=args.support)
        memory.save()
        print("已更新" if ok else f"未找到 kid={args.kid}")
        return

    if op == "delete":
        ok = memory.delete_entry(args.kid)
        memory.save()
        print("已删除" if ok else f"未找到 kid={args.kid}")
        return


def manage_ontology(args, config: LoopWriterConfig):
    encoder = build_encoder_for(args, config)
    ontology = TaskOntology(os.path.join(args.output_folder, "ontology.json"),
                            encoder=encoder)
    op = args.operation

    if op == "list":
        print(f"共 {len(ontology)} 个节点：")
        print(ontology.summary_text(max_nodes=10**9))
        return

    if op == "query":
        hits = ontology.query_nodes(text=args.text, top_k=args.top_k,
                                    level=args.level, threshold=0.0)
        print(f"命中 {len(hits)} 个节点：")
        for n, sim in hits:
            print(f"- sim={sim:.4f} | nid={n.nid} | [{n.level}] {n.name} "
                  f"| support={n.support:.2f} | keypoints={len(n.keypoints)}")
            print(f"    summary: {n.summary[:120]}")
        return

    if op == "add":
        node = OntologyNode(name=args.name, level=args.level,
                            specification=args.specification or "",
                            support=args.support)
        summary = args.summary or ""
        if not summary and args.regen_summary:
            summary = _regen_summaries_if_needed(config, [{
                "name": node.name, "specification": node.specification,
            }])[0]
        node = ontology.add_node(node, parent_nid=args.parent_nid, summary=summary or None)
        ontology.save()
        print(f"已添加 nid={node.nid} | summary={node.summary[:120]}")
        return

    if op == "update":
        summary = args.summary
        if args.regen_summary:
            node = ontology.get(args.nid)
            if node is None:
                print(f"未找到 nid={args.nid}")
                return
            summary = _regen_summaries_if_needed(config, [{
                "name": args.name or node.name,
                "specification": args.specification or node.specification,
            }])[0]
        ok = ontology.update_node(args.nid, name=args.name, level=args.level,
                                  specification=args.specification,
                                  summary=summary, support=args.support,
                                  parent_nid=args.parent_nid if args.parent_nid else "keep")
        ontology.save()
        print("已更新" if ok else f"未找到 nid={args.nid}")
        return

    if op == "delete":
        ok = ontology.delete_node(args.nid)
        ontology.save()
        print("已删除" if ok else f"未找到 nid={args.nid}")
        return


def run_manage(args):
    config = build_config(args)
    if args.store == "memory":
        manage_memory(args, config)
    else:
        manage_ontology(args, config)


# ==========================================================================
# 参数解析
# ==========================================================================

def build_run_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LoopWriter: Closed-Loop Task Reframing")

    # 输入：单问题 或 数据集文件（二选一）
    parser.add_argument("--query", type=str, default=None,
                        help="单个用户写作问题（直接传字符串）")
    parser.add_argument("--query_file", type=str, default=None,
                        help="数据集 JSONL 路径，每条含 query/question/prompt 字段")
    parser.add_argument("--output_folder", type=str, default="loopwriter_output",
                        help="输出目录（结果 + memory.json + ontology.json）")
    parser.add_argument("--lang", type=str, default="zh", choices=["zh", "en"],
                        help="流程 prompt 模板语言")
    parser.add_argument("--resume", action="store_true",
                        help="断点续跑：跳过 success_record.jsonl 中已完成的 index")

    # 外层并行（数据集级）
    parser.add_argument("--num_workers", type=int, default=1,
                        help="外层线程数：1=串行跑数据集，>1=并行跑数据集")
    # 内层并行（量表生成 / ontology extend / 评审回退）
    parser.add_argument("--inner_workers", type=int, default=4,
                        help="内层线程数：1=内层全部串行，>1=内层并行")

    # 编码器 phi（两层检索共用）
    parser.add_argument("--encoder_backend", type=str, default="auto",
                        choices=["auto", "bge", "ngram"],
                        help="检索编码器：auto=优先BGE-M3失败回退ngram；bge=强制BGE-M3；ngram=兜底")
    parser.add_argument("--encoder_path", type=str, default=r"D:\alunwen4\models\bge-m3",
                        help="本地 BGE-M3 模型路径")
    parser.add_argument("--encoder_device", type=str, default="cpu",
                        help="编码器运行设备，如 cpu / cuda")

    # 两层检索
    parser.add_argument("--retrieve_top_m", type=int, default=5,
                        help="第二层 memory 检索条数")
    parser.add_argument("--sim_threshold", type=float, default=0.15,
                        help="第二层相似度阈值 eta")
    parser.add_argument("--ont_retrieve_top_k", type=int, default=3,
                        help="第一层 ontology 节点检索条数")
    parser.add_argument("--ont_sim_threshold", type=float, default=0.30,
                        help="第一层相似度阈值")

    # 框架开关（对应消融）
    parser.add_argument("--no_memory", action="store_true", help="关闭 keypoint memory（消融）")
    parser.add_argument("--no_ontology", action="store_true", help="关闭 ontology（消融）")

    # 摘要
    parser.add_argument("--no_summary_llm", action="store_true",
                        help="不用 LLM 生成检索摘要，直接用模板摘要（省调用）")

    # keypoint 挖掘
    parser.add_argument("--min_selected", type=int, default=5,
                        help="筛选融合后核心 keypoint 下限（论文：5~8 条）")
    parser.add_argument("--max_selected", type=int, default=8,
                        help="筛选融合后核心 keypoint 上限")
    parser.add_argument("--rubric_bands", type=int, default=5,
                        help="单 keypoint 评分区间数（论文：5 档 × 2 分，满分 10）")
    # ontology
    parser.add_argument("--tau_cov", type=float, default=0.75)
    parser.add_argument("--validate_threshold", type=float, default=0.7)
    parser.add_argument("--maintenance_interval", type=int, default=5)
    # memory update
    parser.add_argument("--lam", type=float, default=0.4)
    parser.add_argument("--init_support", type=float, default=0.5)
    parser.add_argument("--revise_threshold", type=float, default=0.5)
    parser.add_argument("--delta_prune", type=float, default=0.3)
    parser.add_argument("--min_usage", type=int, default=3)
    # 状态更新（论文附录 State Isolation：基准评测时冻结 memory/ontology）
    parser.add_argument("--freeze_state", action="store_true",
                        help="冻结 memory/ontology（只读不写），用于基准评测防止测试间信息泄漏")
    # 生成
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="分析类调用温度（挖掘 / 验证等）")
    parser.add_argument("--top_p", type=float, default=0.8,
                        help="分析类调用 top-p")
    parser.add_argument("--max_length", type=int, default=24576,
                        help="分析类调用最大生成长度")
    parser.add_argument("--writer_temperature", type=float, default=0.7,
                        help="writer 响应生成温度")
    parser.add_argument("--writer_top_p", type=float, default=1.0,
                        help="writer 响应生成 top-p（论文：1.0）")
    # 其他
    parser.add_argument("--call_sleep", type=float, default=0.0,
                        help="每次 LLM 调用后的休眠秒数（限流）")
    parser.add_argument("--verbose", action="store_true", help="打印各阶段进度")
    return parser


def build_manage_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loopwriter.py manage",
        description="LoopWriter 存储管理：对 memory / ontology 进行增删改查动态调度")
    parser.add_argument("store", choices=["memory", "ontology"], help="管理的存储")
    parser.add_argument("operation", choices=["list", "query", "add", "update", "delete"],
                        help="操作类型")
    parser.add_argument("--output_folder", type=str, default="loopwriter_output")
    parser.add_argument("--lang", type=str, default="zh", choices=["zh", "en"])
    # 编码器
    parser.add_argument("--encoder_backend", type=str, default="auto",
                        choices=["auto", "bge", "ngram"])
    parser.add_argument("--encoder_path", type=str, default=r"D:\alunwen4\models\bge-m3")
    parser.add_argument("--encoder_device", type=str, default="cpu")
    # query 参数
    parser.add_argument("--text", type=str, default=None, help="检索文本（query 操作）")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--min_support", type=float, default=None)
    # add / update 通用参数
    parser.add_argument("--kid", type=str, default=None, help="memory 条目 id")
    parser.add_argument("--nid", type=str, default=None, help="ontology 节点 id")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--criteria_description", type=str, default=None,
                        help="（memory）指标的评估要点与判定依据")
    parser.add_argument("--bands", type=str, default=None,
                        help='（memory）评分区间 JSON，如 {"1-2":"...","3-4":"..."}')
    parser.add_argument("--specification", type=str, default=None,
                        help="（ontology）节点的专业知识描述")
    parser.add_argument("--grounding", type=str, default=None, help="（memory）query 证据")
    parser.add_argument("--summary", type=str, default=None, help="检索摘要（缺省自动生成模板摘要）")
    parser.add_argument("--regen_summary", action="store_true",
                        help="用 LLM 重新生成检索摘要")
    parser.add_argument("--support", type=float, default=0.5)
    parser.add_argument("--level", type=str, default=None,
                        choices=["domain", "category", "concept", "keypoint"],
                        help="（ontology）节点层级")
    parser.add_argument("--parent_nid", type=str, default=None,
                        help="（ontology）父节点 nid；update 时省略则保持原挂载")
    return parser


def _validate_manage_args(args):
    if args.operation == "query" and not args.text and not args.name:
        raise SystemExit("query 操作需要 --text（或 memory 可用 --name 过滤）")
    if args.operation == "add":
        if args.store == "memory" and not (args.name and args.criteria_description):
            raise SystemExit("memory add 需要 --name --criteria_description [--bands]")
        if args.store == "ontology" and not (args.name and args.level):
            raise SystemExit("ontology add 需要 --name --level [--specification] [--parent_nid]")
    if args.operation in ("update", "delete"):
        if args.store == "memory" and not args.kid:
            raise SystemExit(f"memory {args.operation} 需要 --kid")
        if args.store == "ontology" and not args.nid:
            raise SystemExit(f"ontology {args.operation} 需要 --nid")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "manage":
        manage_args = build_manage_parser().parse_args(sys.argv[2:])
        _validate_manage_args(manage_args)
        # manage 只需要 build_config 用到的字段；缺失的运行字段补默认值
        for field_name, default in [
            ("query", None), ("query_file", None), ("resume", False),
            ("num_workers", 1), ("inner_workers", 4),
            ("retrieve_top_m", 5), ("sim_threshold", 0.15),
            ("ont_retrieve_top_k", 3), ("ont_sim_threshold", 0.30),
            ("no_memory", False), ("no_ontology", False), ("no_summary_llm", False),
            ("min_selected", 5), ("max_selected", 8), ("rubric_bands", 5),
            ("tau_cov", 0.75), ("validate_threshold", 0.7), ("maintenance_interval", 5),
            ("lam", 0.4), ("init_support", 0.5), ("revise_threshold", 0.5),
            ("delta_prune", 0.3), ("min_usage", 3), ("freeze_state", False),
            ("temperature", 0.7), ("top_p", 0.8), ("max_length", 24576),
            ("writer_temperature", 0.7), ("writer_top_p", 1.0),
            ("call_sleep", 0.0), ("verbose", False),
        ]:
            if not hasattr(manage_args, field_name):
                setattr(manage_args, field_name, default)
        run_manage(manage_args)
    else:
        run_args = build_run_parser().parse_args()
        if not run_args.query and not run_args.query_file:
            build_run_parser().error("必须提供 --query（单问题）或 --query_file（数据集）其中之一")
        run_config = build_config(run_args)
        if run_args.query:
            run_single_query(run_args, run_config)
        else:
            run_dataset(run_args, run_config)

# 示例见文件头部 docstring。
