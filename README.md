<div align=center>
  <h1>LoopWriter</h1>
  <p><strong>Closed-Loop Requirement Learning for Generative Writing via Keypoint Mining and Ontology Evolution</strong></p>
  <p>
    <img src=https://img.shields.io/badge/AAAI-2027-7A5AF8 alt=AAAI2027>
    <img src=https://img.shields.io/badge/Python-3.10%2B-3776AB alt=Python>
    <img src=https://img.shields.io/badge/License-Apache%202.0-2EA44F alt=License>
  </p>
</div>

## 📖 Overview

LoopWriter formulates generative writing as requirement learning at two coupled levels. Instance keypoints describe the objectives and constraints of an individual prompt, while meta keypoints organize recurring requirements into a task ontology. A verification process assesses both response quality and keypoint validity, then uses the resulting evidence to revise the memory and ontology available to later tasks.

The repository contains the closed-loop pipeline, persistent keypoint memory, task ontology, bilingual prompt templates, retrieval backends, and WritingBench evaluation utilities. The paper also introduces LoopWriter-4B, a keypoint-conditioned writer initialized from Qwen3-4B and optimized through supervised initialization followed by reinforcement learning with reliability-weighted keypoint rewards.

## 🎯 Who Should Pay Attention to Our Work?

- **Generative writing and long-form generation.** LoopWriter makes implicit writing requirements explicit and grounds them in observable textual criteria.
- **Controllable text generation.** The working keypoint set provides structured guidance that can be inspected, revised, and transferred across responder models.
- **Agent memory and continual learning.** Verification evidence updates persistent requirements and their semantic relations rather than only revising the current response.
- **Evaluation and reward modeling.** Response satisfaction and requirement validity are assessed separately, enabling requirement-level diagnosis and reliability-weighted optimization.

## ✨ Core Contributions

1. **Two-level requirement representation.** Instance keypoints preserve prompt-specific grounding. Meta keypoints consolidate validated regularities into a task ontology with refinement and dependency relations.
2. **Closed-loop requirement learning.** Keypoint mining, two-layer retrieval, requirement composition, coverage completion, generation, and joint verification form a single operational pipeline. Memory revision and ontology evolution accumulate evidence across tasks.
3. **Reliability-weighted writer optimization.** LoopWriter-4B learns from the same requirement representation used during inference. Validated keypoints contribute to a decomposed reward weighted by accumulated reliability, and GSPO optimizes sequence-level writing behavior.
4. **Comprehensive empirical analysis.** Experiments cover WritingBench and HelloBench, component ablations, independent evaluators, decoding sensitivity, and transfer to DeepSeek-V3.2-Exp and Kimi-K2.6.

## 🔄 How LoopWriter Works

| Stage | Operation | Result |
|---|---|---|
| 1. Retrieve | Search ontology nodes and memory entries through summary embeddings | Abstract task knowledge and validated instance keypoints |
| 2. Mine | Enumerate 15 to 20 candidates and consolidate them into 5 to 8 core criteria | Prompt-grounded requirements with limited redundancy |
| 3. Operationalize | Construct five contiguous scoring bands for each retained criterion | Verifiable keypoints on a ten-point scale |
| 4. Compose | Reconcile mined and retrieved keypoints | A working set that prioritizes explicit constraints, prompt-supported implications, and retrieved knowledge in that order |
| 5. Complete | Assess requirement coverage and consult the ontology when coverage falls below 0.75 | Additional keypoints and a refined writing plan |
| 6. Generate | Condition the writer on the prompt and working keypoint set | Candidate response |
| 7. Verify | Evaluate satisfaction, validity, and deficiency attribution for every keypoint | Structured evidence for learning and revision |
| 8. Update | Revise memory and evolve the ontology when state updates are enabled | Reusable requirement knowledge for subsequent tasks |

Open, axial, and selective coding provide the procedural template for candidate enumeration, relation-aware consolidation, and operationalization. Each external keypoint contains a name, a criteria description, and five scoring bands covering 1-2, 3-4, 5-6, 7-8, and 9-10. Memory entries additionally retain a stable identifier, source, reliability estimate, retrieval summary, usage count, and provenance.

Verification distinguishes two signals. Satisfaction measures how well the response realizes a keypoint. Validity measures whether the keypoint is grounded, applicable, internally consistent, and decidable. Reliability accumulates validity evidence through

$$
s_i \leftarrow (1 - \lambda)s_i + \lambda \zeta_i
$$

For writer optimization, the reward aggregates satisfaction over validated keypoints:

$$
r(q, y) =
\frac{\sum_{k_i \in \mathcal{K}^{\mathrm{val}}(q)} s_i \chi_i(y, q)}
{\sum_{k_i \in \mathcal{K}^{\mathrm{val}}(q)} s_i}
$$

A valid but unmet requirement therefore remains a corrective signal for the writer, while weakly grounded or ill-defined requirements can be revised or pruned.

## 📊 Results

LoopWriter-4B achieves the highest overall scores among the evaluated systems, reaching 0.871 on WritingBench and 0.749 on HelloBench. On WritingBench, it improves performance by 0.190 over its Qwen3-4B backbone and by 0.069 over LongWriter-Zero-32B. Ablation results support the contributions of both keypoint guidance and ontology evolution. The learned guidance also transfers across responder models and performs comparably to human-curated criteria, with consistent rankings across model-based and human evaluation.

## 🚀 Getting Started

### 1. Installation

```bash
git clone https://github.com/Robot2050/LoopWriter.git
cd LoopWriter
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy openai requests tqdm
```

Install the local BGE-M3 retrieval backend:

```bash
python -m pip install torch sentence-transformers
```

Install the additional packages used by the WritingBench evaluation scripts:

```bash
python -m pip install jsonlines pandas openpyxl vllm transformers
```

### 2. Configure Model Access

Set `model`, `base_url`, and `api_key` in `loopwriter/src/llm/llm_api.py`. The pipeline uses this OpenAI-compatible chat completions interface for analysis, writing, and verification calls.

The paper uses Qwen3-32B in reasoning mode for keypoint mining, verification, and ontology evolution. LoopWriter-4B serves as the writer, and BGE-M3 provides local summary embeddings. Pass the local BGE-M3 directory through `--encoder_path` and select `--encoder_backend bge` for paper-consistent retrieval.

### 3. Run the Closed-Loop Pipeline

From the repository root:

```bash
cd loopwriter
python loopwriter.py \
  --query_file data/sample_queries.jsonl \
  --output_folder runs/sample \
  --encoder_backend bge \
  --encoder_path /path/to/bge-m3 \
  --encoder_device cuda \
  --num_workers 1 \
  --inner_workers 4 \
  --resume
```

Each input line must contain an `index` and a `query`. The loader also accepts `question`, `prompt`, or `instruction` as the input field and assigns a missing `index` automatically. Set `--lang en` to use the English prompt templates.

For benchmark evaluation, add `--freeze_state`:

```bash
python loopwriter.py \
  --query_file data/sample_queries.jsonl \
  --output_folder runs/frozen \
  --encoder_backend bge \
  --encoder_path /path/to/bge-m3 \
  --freeze_state \
  --resume
```

This mode retains retrieval, mining, completion, generation, and verification while keeping memory and ontology unchanged across test instances.

### 4. Inspect Outputs

| File | Content |
|---|---|
| `success_record.jsonl` | Complete trace, working keypoints, scores, state updates, and final response |
| `eval_data.jsonl` | Sample index and response for downstream evaluation |
| `error_record.jsonl` | Inputs and exceptions for failed samples |
| `memory.json` | Persistent keypoints, reliability estimates, summaries, and provenance |
| `ontology.json` | Ontology nodes, typed relations, supporting keypoints, and provenance |

The command-line interface also supports direct inspection and editing of both stores:

```bash
python loopwriter.py manage memory list --output_folder runs/sample
python loopwriter.py manage memory query --text 倡议书 --top_k 5 --output_folder runs/sample
python loopwriter.py manage ontology list --output_folder runs/sample
python loopwriter.py manage ontology query --text 应用文写作 --top_k 3 --output_folder runs/sample
```

## 🧪 WritingBench Evaluation

Place the WritingBench critic model in `WritingBench-Critic-Model-Qwen-7B`, or update the model path in `evaluator/critic.py`. Run the following commands from the repository root:

```bash
mkdir -p eval_responses output
python evaluate_benchmark.py \
  --evaluator critic \
  --query_criteria_file benchmark_query/benchmark_all.jsonl \
  --input_file loopwriter/runs/frozen/eval_data.jsonl \
  --output_file eval_responses/loopwriter.jsonl

python calculate_scores.py \
  --score_dir eval_responses \
  --benchmark_file benchmark_query/benchmark_all.jsonl \
  --requirement_dir benchmark_query/requirement \
  --output_excel output/writingbench_scores.xlsx
```

The evaluator scores each request-specific criterion from 1 to 10. The aggregation script preserves this scale in its Excel output. Divide the scores by 10 to obtain the normalized values reported in the paper. Domain summaries and the R and C metrics for style, format, and length are computed from the same per-criterion outputs.

## ⚙️ Default Configuration

| Component | Parameter | Default |
|---|---|---:|
| Memory retrieval | Entries and similarity threshold | 5 and 0.15 |
| Ontology retrieval | Nodes and similarity threshold | 3 and 0.30 |
| Keypoint mining | Core criteria | 5 to 8 |
| Rubric construction | Bands per keypoint | 5 |
| Coverage completion | Trigger threshold | 0.75 |
| Memory update | EWMA coefficient | 0.4 |
| Memory update | Initial reliability | 0.5 |
| Memory revision | Validity trigger | Below 0.5 |
| Memory pruning | Reliability and minimum usage | 0.3 and 3 |
| Ontology extension | Minimum validity | 0.7 |
| Ontology maintenance | Prompt interval | 5 |
| Ontology pruning | Reliability and minimum usage | 0.35 and 3 |
| Analysis calls | Temperature and top-p | 0.7 and 0.8 |
| Writer calls | Temperature and top-p | 0.7 and 1.0 |
| Parallel execution | Inner workers | 4 |

## 🗂️ Repository Layout

| Path | Purpose |
|---|---|
| `loopwriter/loopwriter.py` | Command-line entry point, batch execution, resume support, and store management |
| `loopwriter/src/loopwriter/pipeline.py` | Closed-loop controller and all processing stages |
| `loopwriter/src/loopwriter/prompts.py` | Chinese and English prompt templates |
| `loopwriter/src/loopwriter/schemas.py` | Keypoint, memory entry, and ontology node schemas |
| `loopwriter/src/loopwriter/store.py` | Persistent stores, retrieval, revision, and structural operators |
| `loopwriter/src/loopwriter/encoder.py` | BGE-M3 and character n-gram encoders |
| `benchmark_query` | WritingBench requests, criteria, domains, and requirement subsets |
| `evaluate_benchmark.py` | Request-specific criterion evaluation |
| `calculate_scores.py` | Overall, domain, and requirement-level aggregation |

## ✅ Tests

Run the offline end-to-end test:

```bash
python loopwriter/test_offline_pipeline.py
```

The test replaces model calls with deterministic stubs and covers mining, rubric construction, retrieval, ontology completion, generation, joint verification, memory updates, ontology evolution, persistence, and frozen-state evaluation.

For the retrieval integration test, set `BGE_PATH` in `loopwriter/test_real_retrieval.py` to a local BGE-M3 directory, then run:

```bash
python loopwriter/test_real_retrieval.py
```

This test covers two-layer retrieval, parser behavior, store editing, embedding-cache invalidation, and persistence.


## 📄 License

LoopWriter is released under the [Apache License 2.0](LICENSE).
