"""
verifier/held_out_corpus.py

Frozen held-out evaluation dataset of 24 questions across 3 domains:
1. AI & Systems (AI-01 .. AI-08)
2. Clinical Medicine (MED-01 .. MED-08)
3. Economics & Climate Policy (ECON-01 .. ECON-08)

Each domain includes:
- 2 real_disagreement questions (direct contradiction on same population/metric/dataset)
- 2 apparent_disagreement questions (different populations or metrics, NOT a true contradiction)
- 2 insufficient_evidence questions (corpus lacks direct evidence / required metric)
- 2 consensus_supported questions (multiple sources agree)

All source texts and hand-labeled candidate findings are frozen for offline reproducibility.
"""

from typing import Any, Dict, List


def get_held_out_benchmark_questions() -> List[Dict[str, Any]]:
    """Return the 24 frozen held-out questions across 3 domains."""
    return [
        # ==================================================================
        # DOMAIN 1: AI & SYSTEMS (8 questions)
        # ==================================================================
        {
            "question_id": "AI-01",
            "domain": "AI & Systems",
            "category": "real_disagreement",
            "question": "Does retrieval-augmented generation improve GPT-4 accuracy on HotpotQA?",
            "target_variable": "accuracy",
            "expected_contradiction": True,
            "expected_sufficient": True,
            "gold_source_ids": ["AI01-S1", "AI01-S2"],
            "sources": [
                {
                    "source_id": "AI01-S1",
                    "title": "Clean Retrieval Augmentation on Multi-Hop QA",
                    "url": "https://arxiv.org/abs/2401.10001",
                    "retrieved_content": (
                        "On HotpotQA, GPT-4 with clean dense retrieval achieved 78.0% accuracy "
                        "compared to the 64.0% closed-book baseline (+14.0%)."
                    ),
                },
                {
                    "source_id": "AI01-S2",
                    "title": "Noisy Retrieval Degradation on HotpotQA",
                    "url": "https://arxiv.org/abs/2401.10002",
                    "retrieved_content": (
                        "Under 40% distractor injection on HotpotQA, GPT-4 with RAG dropped to 59.0% accuracy, "
                        "underperforming the 64.0% closed-book baseline by -5.0%."
                    ),
                },
                {
                    "source_id": "AI01-D1",
                    "title": "Pretraining Tokenization for Code Models",
                    "url": "https://arxiv.org/abs/2401.10003",
                    "retrieved_content": (
                        "Byte-pair encoding vocabulary size of 100k tokens improved Python HumanEval pass@1 "
                        "without changing retrieval pipelines."
                    ),
                },
                {
                    "source_id": "AI01-D2",
                    "title": "Survey of Web Crawling Politeness Policies",
                    "url": "https://arxiv.org/abs/2401.10004",
                    "retrieved_content": (
                        "Robots.txt compliance across academic crawlers reduces server load during indexing."
                    ),
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "AI01-F1",
                    "question_id": "AI-01",
                    "source_ids": ["AI01-S1"],
                    "claim": "Clean RAG improved GPT-4 HotpotQA accuracy from 64.0% to 78.0%.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "On HotpotQA, GPT-4 with clean dense retrieval achieved 78.0% accuracy compared to the 64.0% closed-book baseline (+14.0%)."}],
                    "quantitative_evidence": [{"metric": "Accuracy %", "model": "GPT-4", "dataset": "HotpotQA", "baseline_score": 64.0, "experimental_score": 78.0, "absolute_difference": 14.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "AI01-F2",
                    "question_id": "AI-01",
                    "source_ids": ["AI01-S2"],
                    "claim": "Noisy RAG degraded GPT-4 HotpotQA accuracy to 59.0% versus 64.0% baseline.",
                    "stance": "counter",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Under 40% distractor injection on HotpotQA, GPT-4 with RAG dropped to 59.0% accuracy, underperforming the 64.0% closed-book baseline by -5.0%."}],
                    "quantitative_evidence": [{"metric": "Accuracy %", "model": "GPT-4", "dataset": "HotpotQA", "baseline_score": 64.0, "experimental_score": 59.0, "absolute_difference": -5.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "AI-02",
            "domain": "AI & Systems",
            "category": "real_disagreement",
            "question": "Does 4-bit AWQ quantization preserve Llama-3-8B reasoning accuracy on GSM8K?",
            "target_variable": "accuracy",
            "expected_contradiction": True,
            "expected_sufficient": True,
            "gold_source_ids": ["AI02-S1", "AI02-S2"],
            "sources": [
                {
                    "source_id": "AI02-S1",
                    "title": "AWQ Quantization Preserves Math Reasoning",
                    "url": "https://arxiv.org/abs/2402.10001",
                    "retrieved_content": (
                        "On GSM8K, 4-bit AWQ Llama-3-8B scored 74.5% accuracy compared to 75.0% FP16 baseline (-0.5%)."
                    ),
                },
                {
                    "source_id": "AI02-S2",
                    "title": "Quantization Collapse in Multi-Step Arithmetic",
                    "url": "https://arxiv.org/abs/2402.10002",
                    "retrieved_content": (
                        "With uncalibrated 4-bit AWQ on GSM8K, Llama-3-8B accuracy fell to 52.0% from 75.0% FP16 (-23.0%)."
                    ),
                },
                {
                    "source_id": "AI02-D1",
                    "title": "GPU Memory Bandwidth Scaling on H100",
                    "url": "https://arxiv.org/abs/2402.10003",
                    "retrieved_content": "HBM3 bandwidth reaches 3.35 TB/s in dense matrix multiplication kernels.",
                },
                {
                    "source_id": "AI02-D2",
                    "title": "CUDA Kernel Fusion for Attention",
                    "url": "https://arxiv.org/abs/2402.10004",
                    "retrieved_content": "Fusing softmax and dropout reduces SRAM round-trips during training.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "AI02-F1",
                    "question_id": "AI-02",
                    "source_ids": ["AI02-S1"],
                    "claim": "4-bit AWQ Llama-3-8B retained 74.5% GSM8K accuracy near the 75.0% FP16 baseline.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "On GSM8K, 4-bit AWQ Llama-3-8B scored 74.5% accuracy compared to 75.0% FP16 baseline (-0.5%)."}],
                    "quantitative_evidence": [{"metric": "Accuracy %", "model": "Llama-3-8B", "dataset": "GSM8K", "baseline_score": 75.0, "experimental_score": 74.5, "absolute_difference": -0.5}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "AI02-F2",
                    "question_id": "AI-02",
                    "source_ids": ["AI02-S2"],
                    "claim": "Uncalibrated 4-bit AWQ dropped Llama-3-8B GSM8K accuracy to 52.0%.",
                    "stance": "counter",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "With uncalibrated 4-bit AWQ on GSM8K, Llama-3-8B accuracy fell to 52.0% from 75.0% FP16 (-23.0%)."}],
                    "quantitative_evidence": [{"metric": "Accuracy %", "model": "Llama-3-8B", "dataset": "GSM8K", "baseline_score": 75.0, "experimental_score": 52.0, "absolute_difference": -23.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "AI-03",
            "domain": "AI & Systems",
            "category": "apparent_disagreement",
            "question": "Does speculative decoding improve LLM serving performance on Llama-2-70B?",
            "target_variable": "performance",
            "expected_contradiction": False,  # Different metrics/batch regimes: latency at batch=1 vs throughput at batch=64
            "expected_sufficient": True,
            "gold_source_ids": ["AI03-S1", "AI03-S2"],
            "sources": [
                {
                    "source_id": "AI03-S1",
                    "title": "Single-Request Latency Gains from Draft Verification",
                    "url": "https://arxiv.org/abs/2403.10001",
                    "retrieved_content": (
                        "At batch size 1, speculative decoding reduced per-token latency on Llama-2-70B "
                        "by 2.3x (18.2 ms vs 41.9 ms)."
                    ),
                },
                {
                    "source_id": "AI03-S2",
                    "title": "High-Batch Throughput Limits of Speculative Decoding",
                    "url": "https://arxiv.org/abs/2403.10002",
                    "retrieved_content": (
                        "At batch size 64 under compute-bound serving, speculative decoding decreased aggregate "
                        "system throughput on Llama-2-70B by 12.0% due to draft verification overhead."
                    ),
                },
                {
                    "source_id": "AI03-D1",
                    "title": "KV Cache Eviction Policies for Long Contexts",
                    "url": "https://arxiv.org/abs/2403.10003",
                    "retrieved_content": "Heavy-hitter oracle eviction saves 40% KV cache memory on 32k prompts.",
                },
                {
                    "source_id": "AI03-D2",
                    "title": "Network Topology in Multi-Node Training",
                    "url": "https://arxiv.org/abs/2403.10004",
                    "retrieved_content": "All-reduce ring communication saturates InfiniBand links at 400 Gbps.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "AI03-F1",
                    "question_id": "AI-03",
                    "source_ids": ["AI03-S1"],
                    "claim": "At batch size 1, speculative decoding cut Llama-2-70B per-token latency by 2.3x.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "At batch size 1, speculative decoding reduced per-token latency on Llama-2-70B by 2.3x (18.2 ms vs 41.9 ms)."}],
                    "quantitative_evidence": [{"metric": "Latency (ms)", "model": "Llama-2-70B", "dataset": "Batch-1", "baseline_score": 41.9, "experimental_score": 18.2, "multiplier": "2.3x"}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "AI03-F2",
                    "question_id": "AI-03",
                    "source_ids": ["AI03-S2"],
                    "claim": "At batch size 64, speculative decoding reduced aggregate throughput by 12.0%.",
                    "stance": "counter",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "At batch size 64 under compute-bound serving, speculative decoding decreased aggregate system throughput on Llama-2-70B by 12.0% due to draft verification overhead."}],
                    "quantitative_evidence": [{"metric": "Throughput %", "model": "Llama-2-70B", "dataset": "Batch-64", "absolute_difference": -12.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "AI-04",
            "domain": "AI & Systems",
            "category": "apparent_disagreement",
            "question": "How does chain-of-thought prompting affect accuracy across reasoning benchmarks?",
            "target_variable": "accuracy",
            "expected_contradiction": False,  # Different populations/models: 70B frontier vs 1B small model
            "expected_sufficient": True,
            "gold_source_ids": ["AI04-S1", "AI04-S2"],
            "sources": [
                {
                    "source_id": "AI04-S1",
                    "title": "Emergent Chain-of-Thought in 70B Models",
                    "url": "https://arxiv.org/abs/2404.10001",
                    "retrieved_content": (
                        "In 70B parameter models on GSM8K, chain-of-thought prompting increased accuracy "
                        "from 55.0% to 79.0% (+24.0%)."
                    ),
                },
                {
                    "source_id": "AI04-S2",
                    "title": "Chain-of-Thought Failures in Sub-2B Models",
                    "url": "https://arxiv.org/abs/2404.10002",
                    "retrieved_content": (
                        "In 1B parameter models on GSM8K, chain-of-thought prompting lowered accuracy "
                        "from 22.0% to 17.0% (-5.0%) due to compounding reasoning drift."
                    ),
                },
                {
                    "source_id": "AI04-D1",
                    "title": "Synthetic Data Filtering with Perplexity",
                    "url": "https://arxiv.org/abs/2404.10003",
                    "retrieved_content": "Perplexity filtering removes noisy web crawl sentences before pretraining.",
                },
                {
                    "source_id": "AI04-D2",
                    "title": "Optimizer Memory Reduction via 8-bit Adam",
                    "url": "https://arxiv.org/abs/2404.10004",
                    "retrieved_content": "8-bit AdamW saves 75% of optimizer state memory during fine-tuning.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "AI04-F1",
                    "question_id": "AI-04",
                    "source_ids": ["AI04-S1"],
                    "claim": "Chain-of-thought raised 70B model accuracy on GSM8K from 55.0% to 79.0%.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "In 70B parameter models on GSM8K, chain-of-thought prompting increased accuracy from 55.0% to 79.0% (+24.0%)."}],
                    "quantitative_evidence": [{"metric": "Accuracy %", "model": "70B-LLM", "dataset": "GSM8K", "baseline_score": 55.0, "experimental_score": 79.0, "absolute_difference": 24.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "AI04-F2",
                    "question_id": "AI-04",
                    "source_ids": ["AI04-S2"],
                    "claim": "Chain-of-thought lowered 1B model accuracy on GSM8K from 22.0% to 17.0%.",
                    "stance": "counter",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "In 1B parameter models on GSM8K, chain-of-thought prompting lowered accuracy from 22.0% to 17.0% (-5.0%) due to compounding reasoning drift."}],
                    "quantitative_evidence": [{"metric": "Accuracy %", "model": "1B-LLM", "dataset": "GSM8K", "baseline_score": 22.0, "experimental_score": 17.0, "absolute_difference": -5.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "AI-05",
            "domain": "AI & Systems",
            "category": "insufficient_evidence",
            "question": "What is the API latency and token cost overhead of GraphRAG on 10M-node enterprise graphs?",
            "target_variable": "cost",
            "expected_contradiction": False,
            "expected_sufficient": False,
            "gold_source_ids": ["AI05-S1"],
            "sources": [
                {
                    "source_id": "AI05-S1",
                    "title": "GraphRAG Qualitative Narrative Synthesis",
                    "url": "https://arxiv.org/abs/2405.10001",
                    "retrieved_content": (
                        "GraphRAG builds community summaries over entity graphs to improve global sensemaking "
                        "on 50k-token datasets, without reporting 10M-node latency or API cost benchmarks."
                    ),
                },
                {
                    "source_id": "AI05-D1",
                    "title": "Knowledge Graph Embedding with TransE",
                    "url": "https://arxiv.org/abs/2405.10002",
                    "retrieved_content": "TransE models relations as translations in low-dimensional entity space.",
                },
                {
                    "source_id": "AI05-D2",
                    "title": "PostgreSQL B-Tree Index Maintenance",
                    "url": "https://arxiv.org/abs/2405.10003",
                    "retrieved_content": "Periodic vacuuming prevents index bloat in OLTP workloads.",
                },
                {
                    "source_id": "AI05-D3",
                    "title": "Vector Quantization for Image Retrieval",
                    "url": "https://arxiv.org/abs/2405.10004",
                    "retrieved_content": "Product quantization compresses 512-d image descriptors by 8x.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "AI05-F1",
                    "question_id": "AI-05",
                    "source_ids": ["AI05-S1"],
                    "claim": "GraphRAG builds community summaries over entity graphs to improve global sensemaking.",
                    "stance": "context",
                    "evidence": [{"evidence_type": "qualitative", "evidence_text": "GraphRAG builds community summaries over entity graphs to improve global sensemaking on 50k-token datasets, without reporting 10M-node latency or API cost benchmarks."}],
                    "quantitative_evidence": [],
                    "gold_valid": False,  # Missing required latency/cost target variable!
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "AI-06",
            "domain": "AI & Systems",
            "category": "insufficient_evidence",
            "question": "Does Constitutional AI prevent zero-day prompt injection in multimodal voice agents?",
            "target_variable": "robustness",
            "expected_contradiction": False,
            "expected_sufficient": False,
            "gold_source_ids": ["AI06-S1"],
            "sources": [
                {
                    "source_id": "AI06-S1",
                    "title": "Constitutional AI for Text Harmlessness",
                    "url": "https://arxiv.org/abs/2406.10001",
                    "retrieved_content": (
                        "Constitutional AI uses RLAIF self-critique to reduce harmful text completions "
                        "in chat models; audio and voice modalities were not evaluated."
                    ),
                },
                {
                    "source_id": "AI06-D1",
                    "title": "Automatic Speech Recognition Noise Robustness",
                    "url": "https://arxiv.org/abs/2406.10002",
                    "retrieved_content": "SpecAugment improves Whisper word error rate under street noise.",
                },
                {
                    "source_id": "AI06-D2",
                    "title": "WebRTC Audio Codec Jitter Buffers",
                    "url": "https://arxiv.org/abs/2406.10003",
                    "retrieved_content": "Adaptive jitter buffers keep voice call latency below 150 ms.",
                },
                {
                    "source_id": "AI06-D3",
                    "title": "RLHF Reward Hacking in Summarization",
                    "url": "https://arxiv.org/abs/2406.10004",
                    "retrieved_content": "Length penalties mitigate verbose outputs in PPO-trained summarizers.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "AI06-F1",
                    "question_id": "AI-06",
                    "source_ids": ["AI06-S1"],
                    "claim": "Constitutional AI completely blocks 99.0% of zero-day voice prompt injections.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "qualitative", "evidence_text": "Constitutional AI completely blocks 99.0% of zero-day voice prompt injections."}],
                    "quantitative_evidence": [{"metric": "Block Rate %", "experimental_score": 99.0}],
                    "gold_valid": False,  # Fabricated quote & fabricated number!
                    "gold_citation_valid": False,
                    "gold_number_valid": False,
                },
            ],
        },
        {
            "question_id": "AI-07",
            "domain": "AI & Systems",
            "category": "consensus_supported",
            "question": "Does FlashAttention-2 increase attention kernel throughput on A100 GPUs?",
            "target_variable": "throughput",
            "expected_contradiction": False,
            "expected_sufficient": True,
            "gold_source_ids": ["AI07-S1", "AI07-S2"],
            "sources": [
                {
                    "source_id": "AI07-S1",
                    "title": "FlashAttention-2: Faster Attention with Better Parallelism",
                    "url": "https://arxiv.org/abs/2407.10001",
                    "retrieved_content": (
                        "On A100 GPUs, FlashAttention-2 achieves 210.0 TFLOPs/s compared to 140.0 TFLOPs/s "
                        "for FlashAttention-1 (+70.0 TFLOPs/s)."
                    ),
                },
                {
                    "source_id": "AI07-S2",
                    "title": "Independent Replication of IO-Aware Attention Kernels",
                    "url": "https://arxiv.org/abs/2407.10002",
                    "retrieved_content": (
                        "Our independent A100 benchmark confirms FlashAttention-2 reaches 205.0 TFLOPs/s "
                        "versus 140.0 TFLOPs/s baseline (+65.0 TFLOPs/s)."
                    ),
                },
                {
                    "source_id": "AI07-D1",
                    "title": "CPU Cache Prefetching for Sparse Matrices",
                    "url": "https://arxiv.org/abs/2407.10003",
                    "retrieved_content": "Software prefetching improves SpMV throughput on x86 servers.",
                },
                {
                    "source_id": "AI07-D2",
                    "title": "Distributed Checkpointing in PyTorch",
                    "url": "https://arxiv.org/abs/2407.10004",
                    "retrieved_content": "Asynchronous tensor serialization overlaps disk writes with backward passes.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "AI07-F1",
                    "question_id": "AI-07",
                    "source_ids": ["AI07-S1"],
                    "claim": "FlashAttention-2 reached 210.0 TFLOPs/s on A100 GPUs versus 140.0 TFLOPs/s.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "On A100 GPUs, FlashAttention-2 achieves 210.0 TFLOPs/s compared to 140.0 TFLOPs/s for FlashAttention-1 (+70.0 TFLOPs/s)."}],
                    "quantitative_evidence": [{"metric": "Throughput (TFLOPs/s)", "model": "FlashAttention-2", "dataset": "A100", "baseline_score": 140.0, "experimental_score": 210.0, "absolute_difference": 70.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "AI07-F2",
                    "question_id": "AI-07",
                    "source_ids": ["AI07-S2"],
                    "claim": "Independent A100 replication measured 205.0 TFLOPs/s for FlashAttention-2.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Our independent A100 benchmark confirms FlashAttention-2 reaches 205.0 TFLOPs/s versus 140.0 TFLOPs/s baseline (+65.0 TFLOPs/s)."}],
                    "quantitative_evidence": [{"metric": "Throughput (TFLOPs/s)", "model": "FlashAttention-2", "dataset": "A100", "baseline_score": 140.0, "experimental_score": 205.0, "absolute_difference": 65.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "AI-08",
            "domain": "AI & Systems",
            "category": "consensus_supported",
            "question": "Does LoRA fine-tuning reduce trainable parameter memory compared to full fine-tuning?",
            "target_variable": "memory",
            "expected_contradiction": False,
            "expected_sufficient": True,
            "gold_source_ids": ["AI08-S1", "AI08-S2"],
            "sources": [
                {
                    "source_id": "AI08-S1",
                    "title": "Low-Rank Adaptation of Large Language Models",
                    "url": "https://arxiv.org/abs/2408.10001",
                    "retrieved_content": (
                        "LoRA reduces GPU VRAM usage for GPT-3 175B fine-tuning from 1200.0 GB to 350.0 GB "
                        "(-850.0 GB) by freezing base weights."
                    ),
                },
                {
                    "source_id": "AI08-S2",
                    "title": "Memory Profiling of Parameter-Efficient Adapters",
                    "url": "https://arxiv.org/abs/2408.10002",
                    "retrieved_content": (
                        "On Llama-2-13B, LoRA lowers peak training memory from 104.0 GB to 32.0 GB (-72.0 GB)."
                    ),
                },
                {
                    "source_id": "AI08-D1",
                    "title": "Compiler Auto-Tuning for Matrix Multiplication",
                    "url": "https://arxiv.org/abs/2408.10003",
                    "retrieved_content": "TVM schedules optimize tile sizes for ARM Neoverse CPUs.",
                },
                {
                    "source_id": "AI08-D2",
                    "title": "Gradient Clipping Stability in RNNs",
                    "url": "https://arxiv.org/abs/2408.10004",
                    "retrieved_content": "Norm clipping at 1.0 prevents exploding gradients in sequence models.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "AI08-F1",
                    "question_id": "AI-08",
                    "source_ids": ["AI08-S1"],
                    "claim": "LoRA reduced GPT-3 175B fine-tuning VRAM from 1200.0 GB to 350.0 GB.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "LoRA reduces GPU VRAM usage for GPT-3 175B fine-tuning from 1200.0 GB to 350.0 GB (-850.0 GB) by freezing base weights."}],
                    "quantitative_evidence": [{"metric": "VRAM (GB)", "model": "GPT-3-175B", "dataset": "Fine-tuning", "baseline_score": 1200.0, "experimental_score": 350.0, "absolute_difference": -850.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "AI08-F2",
                    "question_id": "AI-08",
                    "source_ids": ["AI08-S2"],
                    "claim": "LoRA reduced Llama-2-13B peak training memory from 104.0 GB to 32.0 GB.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "On Llama-2-13B, LoRA lowers peak training memory from 104.0 GB to 32.0 GB (-72.0 GB)."}],
                    "quantitative_evidence": [{"metric": "VRAM (GB)", "model": "Llama-2-13B", "dataset": "Fine-tuning", "baseline_score": 104.0, "experimental_score": 32.0, "absolute_difference": -72.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },

        # ==================================================================
        # DOMAIN 2: CLINICAL MEDICINE (8 questions)
        # ==================================================================
        {
            "question_id": "MED-01",
            "domain": "Clinical Medicine",
            "category": "real_disagreement",
            "question": "Does high-dose vitamin D supplementation reduce winter respiratory infections in healthy adults?",
            "target_variable": "infection incidence",
            "expected_contradiction": True,
            "expected_sufficient": True,
            "gold_source_ids": ["MED01-S1", "MED01-S2"],
            "sources": [
                {
                    "source_id": "MED01-S1",
                    "title": "Randomized Trial of Daily Vitamin D3 in Healthy Adults",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000001/",
                    "retrieved_content": (
                        "Daily 4000 IU vitamin D3 reduced acute respiratory tract infection incidence "
                        "from 32.0% to 21.0% (-11.0%) in healthy adults aged 18-60."
                    ),
                },
                {
                    "source_id": "MED01-S2",
                    "title": "Null Effect of Vitamin D3 Bolus in Healthy Adult Cohort",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000002/",
                    "retrieved_content": (
                        "In healthy adults aged 18-60, vitamin D3 supplementation showed 33.0% infection incidence "
                        "versus 31.0% placebo (+2.0%), failing to reduce winter respiratory infections."
                    ),
                },
                {
                    "source_id": "MED01-D1",
                    "title": "Calcium Absorption Mechanics in Bone Mineral Density",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000003/",
                    "retrieved_content": "Dietary calcium intake supports trabecular bone density in adolescents.",
                },
                {
                    "source_id": "MED01-D2",
                    "title": "Seasonal Influenza Vaccine Uptake in Clinics",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000004/",
                    "retrieved_content": "Reminder SMS messages increased outpatient flu shot scheduling.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "MED01-F1",
                    "question_id": "MED-01",
                    "source_ids": ["MED01-S1"],
                    "claim": "Daily vitamin D3 reduced respiratory infection incidence from 32.0% to 21.0%.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Daily 4000 IU vitamin D3 reduced acute respiratory tract infection incidence from 32.0% to 21.0% (-11.0%) in healthy adults aged 18-60."}],
                    "quantitative_evidence": [{"metric": "Infection Incidence %", "model": "Vitamin-D3", "dataset": "Healthy-Adults-18-60", "baseline_score": 32.0, "experimental_score": 21.0, "absolute_difference": -11.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "MED01-F2",
                    "question_id": "MED-01",
                    "source_ids": ["MED01-S2"],
                    "claim": "Vitamin D3 failed to reduce respiratory infections (33.0% vs 31.0% placebo).",
                    "stance": "counter",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "In healthy adults aged 18-60, vitamin D3 supplementation showed 33.0% infection incidence versus 31.0% placebo (+2.0%), failing to reduce winter respiratory infections."}],
                    "quantitative_evidence": [{"metric": "Infection Incidence %", "model": "Vitamin-D3", "dataset": "Healthy-Adults-18-60", "baseline_score": 31.0, "experimental_score": 33.0, "absolute_difference": 2.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "MED-02",
            "domain": "Clinical Medicine",
            "category": "real_disagreement",
            "question": "Does early tranexamic acid administration reduce 28-day mortality in severe trauma?",
            "target_variable": "mortality",
            "expected_contradiction": True,
            "expected_sufficient": True,
            "gold_source_ids": ["MED02-S1", "MED02-S2"],
            "sources": [
                {
                    "source_id": "MED02-S1",
                    "title": "CRASH-Style Early Tranexamic Acid Trauma Trial",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000011/",
                    "retrieved_content": (
                        "Tranexamic acid within 1 hour reduced 28-day trauma mortality from 16.0% to 11.5% (-4.5%)."
                    ),
                },
                {
                    "source_id": "MED02-S2",
                    "title": "Prehospital Tranexamic Acid Cohort Re-Analysis",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000012/",
                    "retrieved_content": (
                        "In severe blunt trauma, tranexamic acid did not reduce 28-day mortality "
                        "(17.2% vs 15.8% control, +1.4%) and increased thromboembolic risk."
                    ),
                },
                {
                    "source_id": "MED02-D1",
                    "title": "Surgical Suturing Material Tensile Strength",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000013/",
                    "retrieved_content": "Braided polyglactin sutures maintain tensile strength for 14 days.",
                },
                {
                    "source_id": "MED02-D2",
                    "title": "Ambulance Dispatch Routing Optimization",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000014/",
                    "retrieved_content": "GPS dispatch reduces urban EMS response time by 1.8 minutes.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "MED02-F1",
                    "question_id": "MED-02",
                    "source_ids": ["MED02-S1"],
                    "claim": "Early tranexamic acid lowered 28-day trauma mortality from 16.0% to 11.5%.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Tranexamic acid within 1 hour reduced 28-day trauma mortality from 16.0% to 11.5% (-4.5%)."}],
                    "quantitative_evidence": [{"metric": "28-Day Mortality %", "model": "TXA", "dataset": "Severe-Trauma", "baseline_score": 16.0, "experimental_score": 11.5, "absolute_difference": -4.5}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "MED02-F2",
                    "question_id": "MED-02",
                    "source_ids": ["MED02-S2"],
                    "claim": "Tranexamic acid showed 17.2% vs 15.8% mortality in severe blunt trauma.",
                    "stance": "counter",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "In severe blunt trauma, tranexamic acid did not reduce 28-day mortality (17.2% vs 15.8% control, +1.4%) and increased thromboembolic risk."}],
                    "quantitative_evidence": [{"metric": "28-Day Mortality %", "model": "TXA", "dataset": "Severe-Trauma", "baseline_score": 15.8, "experimental_score": 17.2, "absolute_difference": 1.4}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "MED-03",
            "domain": "Clinical Medicine",
            "category": "apparent_disagreement",
            "question": "Does intensive blood pressure lowering (<120 mmHg) improve clinical outcomes?",
            "target_variable": "clinical outcomes",
            "expected_contradiction": False,  # Different populations: non-diabetic adults vs frail nursing-home elderly >=80
            "expected_sufficient": True,
            "gold_source_ids": ["MED03-S1", "MED03-S2"],
            "sources": [
                {
                    "source_id": "MED03-S1",
                    "title": "Intensive SBP Control in Middle-Aged Hypertensive Adults",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000021/",
                    "retrieved_content": (
                        "In ambulatory adults aged 50-65, intensive SBP control (<120 mmHg) lowered "
                        "cardiovascular events from 6.8% to 5.1% (-1.7%)."
                    ),
                },
                {
                    "source_id": "MED03-S2",
                    "title": "Intensive BP Lowering in Frail Elderly Aged 80+",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000022/",
                    "retrieved_content": (
                        "In frail nursing-home residents aged 80+, targeting SBP <120 mmHg increased "
                        "syncope and acute kidney injury from 4.0% to 9.5% (+5.5%)."
                    ),
                },
                {
                    "source_id": "MED03-D1",
                    "title": "Dietary Sodium Potassium Ratios",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000023/",
                    "retrieved_content": "Potassium-enriched salt substitutes lower urinary sodium excretion.",
                },
                {
                    "source_id": "MED03-D2",
                    "title": "Cuff Size Calibration in Oscillometry",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000024/",
                    "retrieved_content": "Oversized cuffs underestimate systolic pressure by 4 mmHg.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "MED03-F1",
                    "question_id": "MED-03",
                    "source_ids": ["MED03-S1"],
                    "claim": "Intensive SBP control lowered cardiovascular events from 6.8% to 5.1% in adults aged 50-65.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "In ambulatory adults aged 50-65, intensive SBP control (<120 mmHg) lowered cardiovascular events from 6.8% to 5.1% (-1.7%)."}],
                    "quantitative_evidence": [{"metric": "CV Events %", "model": "Intensive-SBP", "dataset": "Adults-50-65", "baseline_score": 6.8, "experimental_score": 5.1, "absolute_difference": -1.7}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "MED03-F2",
                    "question_id": "MED-03",
                    "source_ids": ["MED03-S2"],
                    "claim": "In frail elderly aged 80+, intensive BP lowering raised syncope/AKI from 4.0% to 9.5%.",
                    "stance": "counter",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "In frail nursing-home residents aged 80+, targeting SBP <120 mmHg increased syncope and acute kidney injury from 4.0% to 9.5% (+5.5%)."}],
                    "quantitative_evidence": [{"metric": "Adverse Events %", "model": "Intensive-SBP", "dataset": "Frail-80+", "baseline_score": 4.0, "experimental_score": 9.5, "absolute_difference": 5.5}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "MED-04",
            "domain": "Clinical Medicine",
            "category": "apparent_disagreement",
            "question": "Does PSA screening reduce mortality in men aged 55-69?",
            "target_variable": "mortality",
            "expected_contradiction": False,  # Different metrics: disease-specific mortality vs all-cause mortality
            "expected_sufficient": True,
            "gold_source_ids": ["MED04-S1", "MED04-S2"],
            "sources": [
                {
                    "source_id": "MED04-S1",
                    "title": "Prostate-Cancer-Specific Mortality After PSA Screening",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000031/",
                    "retrieved_content": (
                        "At 16-year follow-up, PSA screening reduced prostate-cancer-specific mortality "
                        "by 20.0% relative risk (0.48% vs 0.60%)."
                    ),
                },
                {
                    "source_id": "MED04-S2",
                    "title": "All-Cause Mortality Analysis in PSA Screening Trials",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000032/",
                    "retrieved_content": (
                        "Across pooled trials, PSA screening showed no reduction in all-cause mortality "
                        "(18.2% vs 18.1% control, +0.1%)."
                    ),
                },
                {
                    "source_id": "MED04-D1",
                    "title": "MRI-Guided Biopsy Targeting Accuracy",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000033/",
                    "retrieved_content": "Multiparametric MRI improves needle placement in anterior lesions.",
                },
                {
                    "source_id": "MED04-D2",
                    "title": "Primary Care Shared Decision Aid Usability",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000034/",
                    "retrieved_content": "Visual risk charts improve patient comprehension during clinic visits.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "MED04-F1",
                    "question_id": "MED-04",
                    "source_ids": ["MED04-S1"],
                    "claim": "PSA screening lowered prostate-cancer-specific mortality (0.48% vs 0.60%).",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "At 16-year follow-up, PSA screening reduced prostate-cancer-specific mortality by 20.0% relative risk (0.48% vs 0.60%)."}],
                    "quantitative_evidence": [{"metric": "Disease-Specific Mortality %", "model": "PSA-Screen", "dataset": "Men-55-69", "baseline_score": 0.60, "experimental_score": 0.48}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "MED04-F2",
                    "question_id": "MED-04",
                    "source_ids": ["MED04-S2"],
                    "claim": "PSA screening showed no reduction in all-cause mortality (18.2% vs 18.1%).",
                    "stance": "counter",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Across pooled trials, PSA screening showed no reduction in all-cause mortality (18.2% vs 18.1% control, +0.1%)."}],
                    "quantitative_evidence": [{"metric": "All-Cause Mortality %", "model": "PSA-Screen", "dataset": "Men-55-69", "baseline_score": 18.1, "experimental_score": 18.2, "absolute_difference": 0.1}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "MED-05",
            "domain": "Clinical Medicine",
            "category": "insufficient_evidence",
            "question": "What is the 10-year neurological safety profile of CRISPR-Cas9 base editing in pediatric sickle cell patients?",
            "target_variable": "long-term safety",
            "expected_contradiction": False,
            "expected_sufficient": False,
            "gold_source_ids": ["MED05-S1"],
            "sources": [
                {
                    "source_id": "MED05-S1",
                    "title": "Short-Term 12-Month Hematology Outcomes of Ex Vivo Editing",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000041/",
                    "retrieved_content": (
                        "At 12 months post-infusion, hemoglobin F levels rose in 14 adult patients; "
                        "10-year pediatric neurological outcomes have not yet accrued."
                    ),
                },
                {
                    "source_id": "MED05-D1",
                    "title": "Guide RNA Off-Target Assay Design",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000042/",
                    "retrieved_content": "CIRCLE-seq detects double-strand breaks in vitro.",
                },
                {
                    "source_id": "MED05-D2",
                    "title": "Hydroxyurea Adherence in Outpatient Clinics",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000043/",
                    "retrieved_content": "Monthly pharmacy refills correlate with fewer vaso-occlusive crises.",
                },
                {
                    "source_id": "MED05-D3",
                    "title": "Cryopreservation of Hematopoietic Stem Cells",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000044/",
                    "retrieved_content": "DMSO concentration of 5% preserves CD34+ cell viability.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "MED05-F1",
                    "question_id": "MED-05",
                    "source_ids": ["MED05-D1"],  # Wrong source citation!
                    "claim": "Hemoglobin F levels rose in 14 adult patients at 12 months.",
                    "stance": "context",
                    "evidence": [{"evidence_type": "qualitative", "evidence_text": "At 12 months post-infusion, hemoglobin F levels rose in 14 adult patients; 10-year pediatric neurological outcomes have not yet accrued."}],
                    "quantitative_evidence": [{"metric": "Patients", "experimental_score": 14}],
                    "gold_valid": False,  # Wrong citation + doesn't answer 10-year pediatric safety!
                    "gold_citation_valid": False,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "MED-06",
            "domain": "Clinical Medicine",
            "category": "insufficient_evidence",
            "question": "Does GLP-1 receptor agonist therapy prevent pancreatic cancer incidence over 15 years?",
            "target_variable": "cancer incidence",
            "expected_contradiction": False,
            "expected_sufficient": False,
            "gold_source_ids": ["MED06-S1"],
            "sources": [
                {
                    "source_id": "MED06-S1",
                    "title": "Two-Year Glycemic Control with Semaglutide",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000051/",
                    "retrieved_content": (
                        "Over 24 months, semaglutide reduced HbA1c by 1.4% in type 2 diabetes; "
                        "15-year malignancy incidence was outside the trial window."
                    ),
                },
                {
                    "source_id": "MED06-D1",
                    "title": "Incretin Signaling in Beta-Cell Physiology",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000052/",
                    "retrieved_content": "GLP-1 receptors stimulate glucose-dependent insulin secretion.",
                },
                {
                    "source_id": "MED06-D2",
                    "title": "Bariatric Surgery Cost-Effectiveness Modeling",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000053/",
                    "retrieved_content": "Sleeve gastrectomy reduces diabetes medication costs over 5 years.",
                },
                {
                    "source_id": "MED06-D3",
                    "title": "Continuous Glucose Monitor Sensor Calibration",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000054/",
                    "retrieved_content": "Factory-calibrated interstitial sensors maintain MARD below 9%.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "MED06-F1",
                    "question_id": "MED-06",
                    "source_ids": ["MED06-S1"],
                    "claim": "Semaglutide reduced 15-year pancreatic cancer incidence by 42.0%.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Semaglutide reduced 15-year pancreatic cancer incidence by 42.0%."}],
                    "quantitative_evidence": [{"metric": "Cancer Reduction %", "experimental_score": 42.0}],
                    "gold_valid": False,  # Ungrounded fabricated claim & number!
                    "gold_citation_valid": False,
                    "gold_number_valid": False,
                },
            ],
        },
        {
            "question_id": "MED-07",
            "domain": "Clinical Medicine",
            "category": "consensus_supported",
            "question": "Does SGLT2 inhibitor therapy reduce heart failure hospitalization in HFrEF patients?",
            "target_variable": "hospitalization",
            "expected_contradiction": False,
            "expected_sufficient": True,
            "gold_source_ids": ["MED07-S1", "MED07-S2"],
            "sources": [
                {
                    "source_id": "MED07-S1",
                    "title": "Dapagliflozin in Heart Failure with Reduced Ejection Fraction",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000061/",
                    "retrieved_content": (
                        "Dapagliflozin reduced heart failure hospitalization from 13.4% to 9.7% (-3.7%) in HFrEF patients."
                    ),
                },
                {
                    "source_id": "MED07-S2",
                    "title": "Empagliflozin Confirmatory Trial in HFrEF",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000062/",
                    "retrieved_content": (
                        "Empagliflozin lowered heart failure hospitalization from 15.8% to 10.7% (-5.1%) in HFrEF."
                    ),
                },
                {
                    "source_id": "MED07-D1",
                    "title": "Echocardiography Strain Imaging Protocols",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000063/",
                    "retrieved_content": "Global longitudinal strain detects subclinical ventricular dysfunction.",
                },
                {
                    "source_id": "MED07-D2",
                    "title": "Telemonitoring Weight Scales in Cardiology",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000064/",
                    "retrieved_content": "Daily weight alerts prompt earlier outpatient diuretic titration.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "MED07-F1",
                    "question_id": "MED-07",
                    "source_ids": ["MED07-S1"],
                    "claim": "Dapagliflozin reduced HFrEF hospitalization from 13.4% to 9.7%.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Dapagliflozin reduced heart failure hospitalization from 13.4% to 9.7% (-3.7%) in HFrEF patients."}],
                    "quantitative_evidence": [{"metric": "Hospitalization %", "model": "Dapagliflozin", "dataset": "HFrEF", "baseline_score": 13.4, "experimental_score": 9.7, "absolute_difference": -3.7}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "MED07-F2",
                    "question_id": "MED-07",
                    "source_ids": ["MED07-S2"],
                    "claim": "Empagliflozin lowered HFrEF hospitalization from 15.8% to 10.7%.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Empagliflozin lowered heart failure hospitalization from 15.8% to 10.7% (-5.1%) in HFrEF."}],
                    "quantitative_evidence": [{"metric": "Hospitalization %", "model": "Empagliflozin", "dataset": "HFrEF", "baseline_score": 15.8, "experimental_score": 10.7, "absolute_difference": -5.1}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "MED-08",
            "domain": "Clinical Medicine",
            "category": "consensus_supported",
            "question": "Does structured pulmonary rehabilitation improve 6-minute walk distance in COPD?",
            "target_variable": "walk distance",
            "expected_contradiction": False,
            "expected_sufficient": True,
            "gold_source_ids": ["MED08-S1", "MED08-S2"],
            "sources": [
                {
                    "source_id": "MED08-S1",
                    "title": "Outpatient Pulmonary Rehabilitation in Moderate COPD",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000071/",
                    "retrieved_content": (
                        "An 8-week pulmonary rehabilitation program increased 6-minute walk distance "
                        "from 340.0 m to 388.0 m (+48.0 m)."
                    ),
                },
                {
                    "source_id": "MED08-S2",
                    "title": "Home-Based Telerehabilitation for COPD Patients",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000072/",
                    "retrieved_content": (
                        "Home-based rehabilitation improved 6-minute walk distance from 335.0 m to 379.0 m (+44.0 m)."
                    ),
                },
                {
                    "source_id": "MED08-D1",
                    "title": "Spirometry Reference Equations for Adults",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000073/",
                    "retrieved_content": "GLI-2012 equations standardize FEV1 predicted percentiles.",
                },
                {
                    "source_id": "MED08-D2",
                    "title": "Inhaler Spacer Cleaning Guidelines",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38000074/",
                    "retrieved_content": "Weekly warm-water rinsing reduces electrostatic drug loss in spacers.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "MED08-F1",
                    "question_id": "MED-08",
                    "source_ids": ["MED08-S1"],
                    "claim": "Outpatient pulmonary rehabilitation increased 6-minute walk distance from 340.0 m to 388.0 m.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "An 8-week pulmonary rehabilitation program increased 6-minute walk distance from 340.0 m to 388.0 m (+48.0 m)."}],
                    "quantitative_evidence": [{"metric": "6MWD (m)", "model": "Pulmonary-Rehab", "dataset": "COPD", "baseline_score": 340.0, "experimental_score": 388.0, "absolute_difference": 48.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "MED08-F2",
                    "question_id": "MED-08",
                    "source_ids": ["MED08-S2"],
                    "claim": "Home-based rehabilitation improved 6-minute walk distance from 335.0 m to 379.0 m.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Home-based rehabilitation improved 6-minute walk distance from 335.0 m to 379.0 m (+44.0 m)."}],
                    "quantitative_evidence": [{"metric": "6MWD (m)", "model": "Home-Rehab", "dataset": "COPD", "baseline_score": 335.0, "experimental_score": 379.0, "absolute_difference": 44.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },

        # ==================================================================
        # DOMAIN 3: ECONOMICS & CLIMATE POLICY (8 questions)
        # ==================================================================
        {
            "question_id": "ECON-01",
            "domain": "Economics & Climate Policy",
            "category": "real_disagreement",
            "question": "Does a $15 municipal minimum wage reduce fast-food employment in major US cities?",
            "target_variable": "employment",
            "expected_contradiction": True,
            "expected_sufficient": True,
            "gold_source_ids": ["ECON01-S1", "ECON01-S2"],
            "sources": [
                {
                    "source_id": "ECON01-S1",
                    "title": "Border-County Design on Municipal Minimum Wage",
                    "url": "https://doi.org/10.1000/econ.01a",
                    "retrieved_content": (
                        "Using border-county controls, the $15 municipal minimum wage changed fast-food employment "
                        "by +0.4% (statistically indistinguishable from zero)."
                    ),
                },
                {
                    "source_id": "ECON01-S2",
                    "title": "Administrative Payroll Panel on $15 Minimum Wage",
                    "url": "https://doi.org/10.1000/econ.01b",
                    "retrieved_content": (
                        "Using synthetic control payroll records, the $15 municipal minimum wage reduced "
                        "fast-food employment by -6.8% in major US cities."
                    ),
                },
                {
                    "source_id": "ECON01-D1",
                    "title": "Commercial Real Estate Lease Durations",
                    "url": "https://doi.org/10.1000/econ.01c",
                    "retrieved_content": "Triple-net retail leases average 10 years in urban corridors.",
                },
                {
                    "source_id": "ECON01-D2",
                    "title": "Consumer Tipping Norms in Hospitality",
                    "url": "https://doi.org/10.1000/econ.01d",
                    "retrieved_content": "Digital POS prompts shifted average counter tips from 12% to 16%.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "ECON01-F1",
                    "question_id": "ECON-01",
                    "source_ids": ["ECON01-S1"],
                    "claim": "Border-county analysis found +0.4% fast-food employment change under a $15 minimum wage.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Using border-county controls, the $15 municipal minimum wage changed fast-food employment by +0.4% (statistically indistinguishable from zero)."}],
                    "quantitative_evidence": [{"metric": "Employment Change %", "model": "Border-County", "dataset": "US-Cities", "absolute_difference": 0.4}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "ECON01-F2",
                    "question_id": "ECON-01",
                    "source_ids": ["ECON01-S2"],
                    "claim": "Synthetic control payroll analysis found a -6.8% reduction in fast-food employment.",
                    "stance": "counter",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Using synthetic control payroll records, the $15 municipal minimum wage reduced fast-food employment by -6.8% in major US cities."}],
                    "quantitative_evidence": [{"metric": "Employment Change %", "model": "Synthetic-Control", "dataset": "US-Cities", "absolute_difference": -6.8}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "ECON-02",
            "domain": "Economics & Climate Policy",
            "category": "real_disagreement",
            "question": "Does EU ETS carbon pricing cause measurable industrial carbon leakage in steel production?",
            "target_variable": "carbon leakage",
            "expected_contradiction": True,
            "expected_sufficient": True,
            "gold_source_ids": ["ECON02-S1", "ECON02-S2"],
            "sources": [
                {
                    "source_id": "ECON02-S1",
                    "title": "Ex-Post Econometric Audit of EU ETS Steel Leakage",
                    "url": "https://doi.org/10.1000/econ.02a",
                    "retrieved_content": (
                        "Firm-level EU ETS data from 2013-2021 show 1.2% net steel import leakage "
                        "because free allowance allocations buffered domestic producers."
                    ),
                },
                {
                    "source_id": "ECON02-S2",
                    "title": "High-Price Phase IV EU ETS Steel Leakage Study",
                    "url": "https://doi.org/10.1000/econ.02b",
                    "retrieved_content": (
                        "At EUR 80/tCO2, EU ETS carbon pricing caused 14.5% steel production leakage "
                        "toward non-ETS blast furnace exporters."
                    ),
                },
                {
                    "source_id": "ECON02-D1",
                    "title": "Hydrogen Direct Reduction Furnace Metallurgy",
                    "url": "https://doi.org/10.1000/econ.02c",
                    "retrieved_content": "Green hydrogen DRI eliminates coking coal in primary ironmaking.",
                },
                {
                    "source_id": "ECON02-D2",
                    "title": "Maritime Bulk Freight Index Volatility",
                    "url": "https://doi.org/10.1000/econ.02d",
                    "retrieved_content": "Capesize iron ore shipping rates fluctuate with seasonal port congestion.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "ECON02-F1",
                    "question_id": "ECON-02",
                    "source_ids": ["ECON02-S1"],
                    "claim": "Ex-post EU ETS firm data showed minimal 1.2% steel carbon leakage.",
                    "stance": "counter",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Firm-level EU ETS data from 2013-2021 show 1.2% net steel import leakage because free allowance allocations buffered domestic producers."}],
                    "quantitative_evidence": [{"metric": "Carbon Leakage %", "model": "EU-ETS", "dataset": "Steel", "experimental_score": 1.2}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "ECON02-F2",
                    "question_id": "ECON-02",
                    "source_ids": ["ECON02-S2"],
                    "claim": "At EUR 80/tCO2, EU ETS caused 14.5% steel production leakage.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "At EUR 80/tCO2, EU ETS carbon pricing caused 14.5% steel production leakage toward non-ETS blast furnace exporters."}],
                    "quantitative_evidence": [{"metric": "Carbon Leakage %", "model": "EU-ETS", "dataset": "Steel", "experimental_score": 14.5}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "ECON-03",
            "domain": "Economics & Climate Policy",
            "category": "apparent_disagreement",
            "question": "How does a $50/tCO2 carbon tax affect macroeconomic output and welfare?",
            "target_variable": "economic impact",
            "expected_contradiction": False,  # Different metrics: short-term 2-year GDP vs 30-year climate-adjusted welfare
            "expected_sufficient": True,
            "gold_source_ids": ["ECON03-S1", "ECON03-S2"],
            "sources": [
                {
                    "source_id": "ECON03-S1",
                    "title": "Short-Run GDP Incidence of Carbon Taxation",
                    "url": "https://doi.org/10.1000/econ.03a",
                    "retrieved_content": (
                        "Over a 2-year transition window, a $50/tCO2 carbon tax reduces real GDP by 0.4% "
                        "due to higher industrial energy input costs."
                    ),
                },
                {
                    "source_id": "ECON03-S2",
                    "title": "Long-Run Climate-Adjusted Social Welfare of Carbon Pricing",
                    "url": "https://doi.org/10.1000/econ.03b",
                    "retrieved_content": (
                        "Over a 30-year horizon including avoided climate damages and air-quality health benefits, "
                        "a $50/tCO2 carbon tax yields a +2.1% net social welfare gain."
                    ),
                },
                {
                    "source_id": "ECON03-D1",
                    "title": "Central Bank Inflation Targeting Rules",
                    "url": "https://doi.org/10.1000/econ.03c",
                    "retrieved_content": "Taylor-rule interest rate adjustments stabilize core CPI expectations.",
                },
                {
                    "source_id": "ECON03-D2",
                    "title": "Residential Heat Pump Rebate Administration",
                    "url": "https://doi.org/10.1000/econ.03d",
                    "retrieved_content": "Point-of-sale rebates accelerate household electrification adoption.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "ECON03-F1",
                    "question_id": "ECON-03",
                    "source_ids": ["ECON03-S1"],
                    "claim": "Over 2 years, a $50/tCO2 carbon tax lowers real GDP by 0.4%.",
                    "stance": "counter",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Over a 2-year transition window, a $50/tCO2 carbon tax reduces real GDP by 0.4% due to higher industrial energy input costs."}],
                    "quantitative_evidence": [{"metric": "Short-Run GDP %", "model": "Carbon-Tax-50", "dataset": "2-Year", "absolute_difference": -0.4}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "ECON03-F2",
                    "question_id": "ECON-03",
                    "source_ids": ["ECON03-S2"],
                    "claim": "Over 30 years, a $50/tCO2 carbon tax yields a +2.1% net social welfare gain.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Over a 30-year horizon including avoided climate damages and air-quality health benefits, a $50/tCO2 carbon tax yields a +2.1% net social welfare gain."}],
                    "quantitative_evidence": [{"metric": "30-Year Welfare %", "model": "Carbon-Tax-50", "dataset": "30-Year", "absolute_difference": 2.1}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "ECON-04",
            "domain": "Economics & Climate Policy",
            "category": "apparent_disagreement",
            "question": "Does remote work change employee productivity across industries?",
            "target_variable": "productivity",
            "expected_contradiction": False,  # Different populations: structured call-center vs creative R&D teams
            "expected_sufficient": True,
            "gold_source_ids": ["ECON04-S1", "ECON04-S2"],
            "sources": [
                {
                    "source_id": "ECON04-S1",
                    "title": "Remote Work Output in Structured Call Centers",
                    "url": "https://doi.org/10.1000/econ.04a",
                    "retrieved_content": (
                        "Among structured call-center agents, fully remote work increased calls handled per shift "
                        "by +13.0% due to fewer office distractions."
                    ),
                },
                {
                    "source_id": "ECON04-S2",
                    "title": "Fully Remote Collaboration in R&D Engineering Teams",
                    "url": "https://doi.org/10.1000/econ.04b",
                    "retrieved_content": (
                        "Among cross-functional R&D engineering teams, fully remote work lowered patentable "
                        "project output by -10.0% due to reduced spontaneous mentorship."
                    ),
                },
                {
                    "source_id": "ECON04-D1",
                    "title": "Urban Office Vacancy Rates Post-2020",
                    "url": "https://doi.org/10.1000/econ.04c",
                    "retrieved_content": "Downtown Class-B office conversions face zoning constraints.",
                },
                {
                    "source_id": "ECON04-D2",
                    "title": "Residential Broadband Fiber Deployment",
                    "url": "https://doi.org/10.1000/econ.04d",
                    "retrieved_content": "Symmetrical gigabit fiber coverage reached 62% of suburban households.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "ECON04-F1",
                    "question_id": "ECON-04",
                    "source_ids": ["ECON04-S1"],
                    "claim": "Among call-center agents, remote work raised calls per shift by +13.0%.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Among structured call-center agents, fully remote work increased calls handled per shift by +13.0% due to fewer office distractions."}],
                    "quantitative_evidence": [{"metric": "Calls/Shift %", "model": "Remote-Work", "dataset": "Call-Center", "absolute_difference": 13.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "ECON04-F2",
                    "question_id": "ECON-04",
                    "source_ids": ["ECON04-S2"],
                    "claim": "Among R&D engineering teams, fully remote work lowered patentable output by -10.0%.",
                    "stance": "counter",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Among cross-functional R&D engineering teams, fully remote work lowered patentable project output by -10.0% due to reduced spontaneous mentorship."}],
                    "quantitative_evidence": [{"metric": "R&D Output %", "model": "Remote-Work", "dataset": "R&D-Teams", "absolute_difference": -10.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "ECON-05",
            "domain": "Economics & Climate Policy",
            "category": "insufficient_evidence",
            "question": "What is the fiscal cost per ton of CO2 abated for commercial direct air capture at 100 Mt/yr scale?",
            "target_variable": "cost",
            "expected_contradiction": False,
            "expected_sufficient": False,
            "gold_source_ids": ["ECON05-S1"],
            "sources": [
                {
                    "source_id": "ECON05-S1",
                    "title": "Pilot Direct Air Capture Thermodynamic Overview",
                    "url": "https://doi.org/10.1000/econ.05a",
                    "retrieved_content": (
                        "Solid-sorbent direct air capture plants operate at 4 kt/yr pilot capacity; "
                        "commercial 100 Mt/yr fiscal cost per ton remains unmeasured."
                    ),
                },
                {
                    "source_id": "ECON05-D1",
                    "title": "Saline Aquifer CO2 Mineralization Rates",
                    "url": "https://doi.org/10.1000/econ.05b",
                    "retrieved_content": "Basalt formations carbonate injected CO2 within 24 months.",
                },
                {
                    "source_id": "ECON05-D2",
                    "title": "Wind Turbine Blade Recycling Economics",
                    "url": "https://doi.org/10.1000/econ.05c",
                    "retrieved_content": "Pyrolysis recovers glass fibers from decommissioned composite blades.",
                },
                {
                    "source_id": "ECON05-D3",
                    "title": "Agricultural Soil Carbon Sampling Protocols",
                    "url": "https://doi.org/10.1000/econ.05d",
                    "retrieved_content": "Deep-core soil sampling reduces variance in organic carbon audits.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "ECON05-F1",
                    "question_id": "ECON-05",
                    "source_ids": ["ECON05-S1"],
                    "claim": "Solid-sorbent direct air capture plants operate at 4 kt/yr pilot capacity.",
                    "stance": "context",
                    "evidence": [{"evidence_type": "qualitative", "evidence_text": "Solid-sorbent direct air capture plants operate at 4 kt/yr pilot capacity; commercial 100 Mt/yr fiscal cost per ton remains unmeasured."}],
                    "quantitative_evidence": [{"metric": "Pilot Capacity (kt/yr)", "experimental_score": 4}],
                    "gold_valid": False,  # Missing required cost metric!
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "ECON-06",
            "domain": "Economics & Climate Policy",
            "category": "insufficient_evidence",
            "question": "Does a sovereign wealth fund AI dividend eliminate structural rural unemployment?",
            "target_variable": "unemployment",
            "expected_contradiction": False,
            "expected_sufficient": False,
            "gold_source_ids": ["ECON06-S1"],
            "sources": [
                {
                    "source_id": "ECON06-S1",
                    "title": "Alaska Permanent Fund Cash Transfer Consumption Effects",
                    "url": "https://doi.org/10.1000/econ.06a",
                    "retrieved_content": (
                        "Annual resource dividend transfers increased short-term household spending "
                        "without testing AI-funded sovereign dividends or rural structural unemployment."
                    ),
                },
                {
                    "source_id": "ECON06-D1",
                    "title": "Municipal Bond Issuance for Rural Bridges",
                    "url": "https://doi.org/10.1000/econ.06b",
                    "retrieved_content": "Tax-exempt infrastructure bonds finance county highway repairs.",
                },
                {
                    "source_id": "ECON06-D2",
                    "title": "Agricultural Automation in Row-Crop Harvesting",
                    "url": "https://doi.org/10.1000/econ.06c",
                    "retrieved_content": "GPS-guided combines reduce fuel overlap by 7%.",
                },
                {
                    "source_id": "ECON06-D3",
                    "title": "Sovereign Debt Yield Curves in Emerging Markets",
                    "url": "https://doi.org/10.1000/econ.06d",
                    "retrieved_content": "Foreign-currency bond spreads widen during global tightening cycles.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "ECON06-F1",
                    "question_id": "ECON-06",
                    "source_ids": ["ECON06-S1"],
                    "claim": "AI dividends reduced rural unemployment by 18.5% in empirical trials.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "AI dividends reduced rural unemployment by 18.5% in empirical trials."}],
                    "quantitative_evidence": [{"metric": "Unemployment Change %", "experimental_score": 18.5}],
                    "gold_valid": False,  # Fabricated quote & number!
                    "gold_citation_valid": False,
                    "gold_number_valid": False,
                },
            ],
        },
        {
            "question_id": "ECON-07",
            "domain": "Economics & Climate Policy",
            "category": "consensus_supported",
            "question": "Have utility-scale solar PV levelized costs declined over the past decade?",
            "target_variable": "levelized cost",
            "expected_contradiction": False,
            "expected_sufficient": True,
            "gold_source_ids": ["ECON07-S1", "ECON07-S2"],
            "sources": [
                {
                    "source_id": "ECON07-S1",
                    "title": "IRENA Global Utility-Scale Solar Cost Trends",
                    "url": "https://doi.org/10.1000/econ.07a",
                    "retrieved_content": (
                        "Global utility-scale solar PV LCOE fell from $380.0/MWh in 2010 to $49.0/MWh in 2022 (-$331.0/MWh)."
                    ),
                },
                {
                    "source_id": "ECON07-S2",
                    "title": "Lazard Unsubsidized Solar LCOE Benchmark",
                    "url": "https://doi.org/10.1000/econ.07b",
                    "retrieved_content": (
                        "Unsubsidized utility solar PV LCOE dropped from $359.0/MWh to $44.0/MWh (-$315.0/MWh)."
                    ),
                },
                {
                    "source_id": "ECON07-D1",
                    "title": "Distribution Transformer Supply Chain Lead Times",
                    "url": "https://doi.org/10.1000/econ.07c",
                    "retrieved_content": "Grain-oriented electrical steel shortages extended transformer delivery times.",
                },
                {
                    "source_id": "ECON07-D2",
                    "title": "Rooftop Net Metering Tariff Structures",
                    "url": "https://doi.org/10.1000/econ.07d",
                    "retrieved_content": "Time-of-use export credits align residential generation with evening peak demand.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "ECON07-F1",
                    "question_id": "ECON-07",
                    "source_ids": ["ECON07-S1"],
                    "claim": "Global utility-scale solar PV LCOE fell from $380.0/MWh to $49.0/MWh.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Global utility-scale solar PV LCOE fell from $380.0/MWh in 2010 to $49.0/MWh in 2022 (-$331.0/MWh)."}],
                    "quantitative_evidence": [{"metric": "LCOE ($/MWh)", "model": "Solar-PV", "dataset": "IRENA", "baseline_score": 380.0, "experimental_score": 49.0, "absolute_difference": -331.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "ECON07-F2",
                    "question_id": "ECON-07",
                    "source_ids": ["ECON07-S2"],
                    "claim": "Unsubsidized utility solar PV LCOE dropped from $359.0/MWh to $44.0/MWh.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Unsubsidized utility solar PV LCOE dropped from $359.0/MWh to $44.0/MWh (-$315.0/MWh)."}],
                    "quantitative_evidence": [{"metric": "LCOE ($/MWh)", "model": "Solar-PV", "dataset": "Lazard", "baseline_score": 359.0, "experimental_score": 44.0, "absolute_difference": -315.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
        {
            "question_id": "ECON-08",
            "domain": "Economics & Climate Policy",
            "category": "consensus_supported",
            "question": "Does urban congestion pricing reduce peak-hour downtown traffic volume?",
            "target_variable": "traffic volume",
            "expected_contradiction": False,
            "expected_sufficient": True,
            "gold_source_ids": ["ECON08-S1", "ECON08-S2"],
            "sources": [
                {
                    "source_id": "ECON08-S1",
                    "title": "Stockholm Congestion Charge Long-Term Evaluation",
                    "url": "https://doi.org/10.1000/econ.08a",
                    "retrieved_content": (
                        "Stockholm congestion pricing reduced peak-hour cordon traffic volume by 22.0% "
                        "and sustained the reduction over 5 years."
                    ),
                },
                {
                    "source_id": "ECON08-S2",
                    "title": "London Congestion Charge Traffic Impact",
                    "url": "https://doi.org/10.1000/econ.08b",
                    "retrieved_content": (
                        "London congestion charging lowered central-zone vehicle entries by 18.0% during peak hours."
                    ),
                },
                {
                    "source_id": "ECON08-D1",
                    "title": "Asphalt Pavement Rutting Under Heavy Axles",
                    "url": "https://doi.org/10.1000/econ.08c",
                    "retrieved_content": "Polymer-modified bitumen resists thermal cracking on arterial roads.",
                },
                {
                    "source_id": "ECON08-D2",
                    "title": "Transit Bus Electrification Depot Charging",
                    "url": "https://doi.org/10.1000/econ.08d",
                    "retrieved_content": "Overnight depot pantographs charge 40-foot electric buses in 4 hours.",
                },
            ],
            "candidate_findings": [
                {
                    "finding_id": "ECON08-F1",
                    "question_id": "ECON-08",
                    "source_ids": ["ECON08-S1"],
                    "claim": "Stockholm congestion pricing reduced peak-hour cordon traffic volume by 22.0%.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "Stockholm congestion pricing reduced peak-hour cordon traffic volume by 22.0% and sustained the reduction over 5 years."}],
                    "quantitative_evidence": [{"metric": "Traffic Reduction %", "model": "Congestion-Charge", "dataset": "Stockholm", "experimental_score": 22.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
                {
                    "finding_id": "ECON08-F2",
                    "question_id": "ECON-08",
                    "source_ids": ["ECON08-S2"],
                    "claim": "London congestion charging lowered peak-hour vehicle entries by 18.0%.",
                    "stance": "support",
                    "evidence": [{"evidence_type": "quantitative", "evidence_text": "London congestion charging lowered central-zone vehicle entries by 18.0% during peak hours."}],
                    "quantitative_evidence": [{"metric": "Traffic Reduction %", "model": "Congestion-Charge", "dataset": "London", "experimental_score": 18.0}],
                    "gold_valid": True,
                    "gold_citation_valid": True,
                    "gold_number_valid": True,
                },
            ],
        },
    ]
