
  Evaluation Plan: LLM-Augmented Changepoint Detection Framework

  Overview

  This evaluation assesses three core contributions:
  1. Ensemble detection vs individual methods vs auto-selection
  2. LLM-based explanation quality across different LLMs
  3. RAG pipeline effectiveness for private data scenarios

  ---
  Part 1: Detection & Explanation Evaluation (Real-World Data)

  1.1 Dataset Collection

  Task: Find 10 real-world time series datasets with:
  - Known changepoint locations (ground truth timestamps)
  - Known reasons for each changepoint (ground truth explanations)

  Suggested domains:
  - Economic/financial data (stock crashes, policy changes, interest rate shifts)
  - COVID-related series (clear before/after March 2020)
  - Climate/environmental data with documented events
  - Political/social data with known events (elections, wars, protests)
  - Energy/commodity prices with documented supply shocks

  For each dataset, document:
  - Source URL
  - Time range and frequency (daily, monthly, yearly)
  - Number of observations (n)
  - Ground truth changepoint timestamps
  - Ground truth reasons (1-2 sentences each)
  - Data format (CSV preferred)

  1.2 Detection Methods to Run

  Run the following on each dataset:

  Individual methods (10):
  1. CUSUM
  2. PELT
  3. Binary Segmentation
  4. Bottom-Up
  5. Window-based
  6. Kernel CPD
  7. Bayesian Online CPD
  8. Prophet
  9. E-Divisive
  10. BOCPD

  Framework methods (2):
  11. Auto-selection (multi-criteria decision matrix)
  12. Ensemble (voting aggregation)

  1.3 Detection Metrics

  For each method on each dataset, compute:

  Primary metrics (using tolerance window δ):
  - Precision: TP / (TP + FP)
  - Recall: TP / (TP + FN)
  - F1 Score: 2 × (Precision × Recall) / (Precision + Recall)

  Tolerance window: Use δ = appropriate to data frequency:
  - Daily data: δ = 7 days
  - Monthly data: δ = 1 month
  - Yearly data: δ = 1 year

  A detection is a True Positive (TP) if within δ of a ground truth changepoint.

  Secondary metrics:
  - False Positive Rate: FP / total predictions
  - Mean Temporal Error: Average |predicted - actual| for matched detections
  - Median Temporal Error: More robust to outliers

  Runtime:
  - Wall-clock time per method (seconds)
  - Total framework time for ensemble

  1.4 Explanation Evaluation

  LLMs to test (3):
  1. GPT-4 (or GPT-4o)
  2. Claude-3.5-Sonnet (or Claude-3-Opus)
  3. Llama-3-70B (or Mistral-Large)

  Settings:
  - Temperature: 0.0 (deterministic, reproducible)
  - Use the framework's standard prompt template

  For each correctly detected changepoint:
  1. Generate explanation using each of the 3 LLMs
  2. Evaluate using LLM-as-judge (see below)

  Baseline comparison:
  - Also test a "naive baseline": Query the LLM with just the date, without the framework's context (no magnitude, direction, statistical summaries)
  - This shows value-add of the framework's context construction

  1.5 LLM-as-Judge Setup

  Judge model: Use a different model than those being tested (e.g., GPT-4-turbo or Claude-3-Opus)

  Judge prompt template:
  You are evaluating whether an LLM-generated explanation correctly identifies the reason for a changepoint in a time series.

  Ground Truth Reason: {ground_truth_reason}

  Generated Explanation: {generated_explanation}

  Evaluate the following:

  1. **Correctness (Binary):** Does the explanation mention the correct event/reason? 
     Answer: YES or NO

  2. **Relevance Score (1-5):**
     - 5: Perfectly identifies the correct reason with accurate details
     - 4: Identifies the correct reason with minor inaccuracies
     - 3: Partially correct or mentions related events
     - 2: Vaguely related but misses the main reason
     - 1: Completely incorrect or irrelevant

  3. **Brief justification** (1-2 sentences)

  Output format:
  Correctness: [YES/NO]
  Relevance: [1-5]
  Justification: [your justification]

  Metrics to report:
  - Reason Accuracy: % of explanations marked as correct (YES)
  - Mean Relevance Score: Average across all explanations
  - Per-LLM breakdown

  1.6 Statistical Significance Tests

  Comparisons:
  1. Ensemble vs each individual method (detection F1)
  2. Auto-selection vs each individual method (detection F1)
  3. Framework explanations vs naive baseline (reason accuracy)
  4. Pairwise LLM comparisons (reason accuracy)

  Test procedure:
  - Use paired tests across the 10 datasets
  - If data is normally distributed: paired t-test
  - If not: Wilcoxon signed-rank test
  - Apply Holm-Bonferroni correction for multiple comparisons
  - Report p-values and effect sizes

  ---
  Part 2: RAG Evaluation (Synthetic Data)

  2.1 Synthetic Setup

  Create a controlled experiment:

  1. Generate synthetic time series:
    - Length: n = 500-1000 observations
    - Plant 5 known changepoints at specific timestamps
    - Each changepoint has a known "event" that caused it
  2. Create synthetic document corpus:
    - Generate 50-100 fake documents
    - Document types: reports, emails, news articles, memos
    - Formats: .txt and .pdf
    - Each document has a date and content
    - 5 documents are "relevant" (describe the events causing changepoints)
    - 45-95 documents are "distractors" (unrelated content, various dates)
  3. Ground truth mapping:
    - For each planted changepoint, document which file(s) contain the correct explanation

  2.2 RAG Configurations to Test

  | Config        | Semantic Search | Temporal Filtering | Description                      |
  |---------------|-----------------|--------------------|----------------------------------|
  | Full (Hybrid) | ✓               | ✓                  | α = 0.7 (default)                |
  | Semantic-only | ✓               | ✗                  | α = 1.0                          |
  | Temporal-only | ✗               | ✓                  | α = 0.0                          |
  | No RAG        | ✗               | ✗                  | Baseline (LLM without retrieval) |

  2.3 RAG Metrics

  Retrieval metrics (per changepoint):
  - Precision@k: Of top-k retrieved docs, how many are relevant?
  - Recall@k: Of all relevant docs, how many are in top-k?
  - Use k = 3 and k = 5

  End-to-end metrics:
  - Reason Accuracy: Same LLM-as-judge setup as Part 1
  - Compare across RAG configurations

  2.4 What to Report

  - Table comparing retrieval accuracy across configurations
  - Table comparing explanation accuracy with/without RAG
  - Show that hybrid (semantic + temporal) outperforms either alone

  ---
  Part 3: Output Format

  3.1 Tables to Produce

  Table 1: Detection Performance (Individual vs Framework)
  | Method         | Precision | Recall | F1  | Mean Temporal Error | Runtime (s) |
  |----------------|-----------|--------|-----|---------------------|-------------|
  | CUSUM          |           |        |     |                     |             |
  | PELT           |           |        |     |                     |             |
  | ...            |           |        |     |                     |             |
  | Auto-selection |           |        |     |                     |             |
  | Ensemble       |           |        |     |                     |             |

  Table 2: Explanation Quality by LLM
  | LLM            | Reason Accuracy (%) | Mean Relevance | vs Baseline (p-value) |
  |----------------|---------------------|----------------|-----------------------|
  | GPT-4          |                     |                |                       |
  | Claude-3.5     |                     |                |                       |
  | Llama-3-70B    |                     |                |                       |
  | Naive Baseline |                     |                |                       |

  Table 3: RAG Ablation
  | Configuration  | Precision@5 | Recall@5 | Reason Accuracy (%) |
  |----------------|-------------|----------|---------------------|
  | Hybrid (α=0.7) |             |          |                     |
  | Semantic-only  |             |          |                     |
  | Temporal-only  |             |          |                     |
  | No RAG         |             |          |                     |

  Table 4: Statistical Significance Summary
  | Comparison                     | Test     | p-value | Significant? |
  |--------------------------------|----------|---------|--------------|
  | Ensemble vs Best Individual    | Wilcoxon |         |              |
  | Auto-select vs Best Individual | Wilcoxon |         |              |
  | GPT-4 vs Baseline              | Wilcoxon |         |              |
  | Hybrid RAG vs No RAG           | Wilcoxon |         |              |

  3.2 Additional Outputs

  - Qualitative examples: 2-3 examples showing (detected break → LLM explanation → ground truth) for the paper
  - Per-dataset breakdown: Full results for supplementary material
  - Cost tracking: API costs per LLM, total cost

  ---
  Execution Checklist

  - Collect 10 datasets with ground truth breaks and reasons
  - Run all 12 detection methods on all 10 datasets
  - Compute detection metrics (P/R/F1, temporal error, runtime)
  - Generate explanations for detected changepoints (3 LLMs × 10 datasets)
  - Generate baseline explanations (naive prompt, no context)
  - Run LLM-as-judge on all explanations
  - Create synthetic time series and document corpus for RAG
  - Run RAG ablation (4 configurations)
  - Evaluate RAG retrieval accuracy and explanation quality
  - Run statistical significance tests
  - Compile all tables
  - Select 2-3 qualitative examples for the paper

  ---
  Notes

  - Reproducibility: Set random seeds where applicable, document all parameters
  - Error handling: If a detection method fails on a dataset, document and exclude from that comparison
  - Edge cases: If no changepoints are detected, record as 0 precision/recall
  - LLM API: Use consistent API versions throughout evaluation

  ---