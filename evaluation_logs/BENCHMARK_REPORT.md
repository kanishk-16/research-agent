# ARA Held-Out Evaluation & Architecture Ablation Report

## 1. Methodology
- **Corpus**: 24 held-out questions across 3 domains (AI & Systems, Clinical Medicine, Economics & Climate Policy), with frozen source documents and hand-labeled ground-truth evidence.
- **Categories**: 6 real disagreements, 6 apparent disagreements (different populations or metrics), 6 insufficient-evidence questions, and 6 consensus-supported questions.
- **Reproducibility**: Executed completely offline (`gemini_client=None`) with deterministic sparse embeddings and frozen source texts.

## 2. Held-Out Benchmark Scores
| Metric | Score | Notes |
|---|---|---|
| Citation Precision (post-validation) | 100.00% | Raw pre-validation: 90.48% |
| Numerical Grounding Accuracy | 97.56% | Fail-closed `ClaimVerifier.verify_quantitative_numbers` |
| Contradiction Precision | 50.00% | TP=6, FP=6 |
| Contradiction Recall | 100.00% | FN=0, TN=12 |
| Contradiction F1 | 66.67% | `detect_empirical_contradictions()` |
| Insufficient-Evidence Rejection Rate | 66.67% | EVL Gate 1 + ClaimVerifier |

### Concrete Failure Examples
- **`AI-03` (AI & Systems, `apparent_disagreement`) — `contradiction_false_positive`**: Flagged stance_opposition on apparent_disagreement (detector ignores population/metric differences between studies)
- **`AI-04` (AI & Systems, `apparent_disagreement`) — `contradiction_false_positive`**: Flagged stance_opposition on apparent_disagreement (detector ignores population/metric differences between studies)
- **`AI-05` (AI & Systems, `insufficient_evidence`) — `insufficient_evidence_accepted`**: Unsupported finding survived on insufficient-evidence question
- **`AI-08` (AI & Systems, `consensus_supported`) — `valid_evidence_rejected`**: EVL Gate 1 rejected: Missing comparative reasoning/accuracy indicators for Question
- **`MED-03` (Clinical Medicine, `apparent_disagreement`) — `valid_evidence_rejected`**: EVL Gate 1 rejected: Disqualified biological/medical marker in claim
- **`MED-03` (Clinical Medicine, `apparent_disagreement`) — `contradiction_false_positive`**: Flagged stance_opposition on apparent_disagreement (detector ignores population/metric differences between studies)
- **`MED-04` (Clinical Medicine, `apparent_disagreement`) — `contradiction_false_positive`**: Flagged stance_opposition on apparent_disagreement (detector ignores population/metric differences between studies)
- **`MED-05` (Clinical Medicine, `insufficient_evidence`) — `numerical_grounding_mismatch`**: pred=False vs gold=True (Quantitative values not found in source text (unverified))

## 3. Architecture Ablations (Fixed Corpus & Model)
### A. Retrieval: BM25-Only vs. Hybrid (BM25 + Vector)
| Configuration | Precision@2 | Recall@2 | MRR |
|---|---|---|---|
| BM25-Only (`semantic_weight=0.0`) | 0.8542 | 0.9792 | 0.9583 |
| Hybrid (`semantic_weight=0.65`) | 0.8542 | 0.9792 | 0.9792 |
| **Delta (Hybrid - BM25)** | **+0.0000** | **+0.0000** | **+0.0209** |

### B. Evidence Validation: Without vs. With (5-Gate EVL + ClaimVerifier)
| Configuration | Total Claims | Unsupported Claim Rate | Valid Evidence Retention |
|---|---|---|---|
| Without Validation | 42 | 14.29% | 100.00% |
| With Validation (EVL + ClaimVerifier) | 34 | 5.88% | 88.89% |
| **Delta (With - Without)** | — | **-8.41%** | **-11.11%** |
