# Evaluation Plan for ACL Paper: LLM-Augmented Changepoint Detection

This document outlines a structured evaluation plan designed to meet the rigorous standards of the Association for Computational Linguistics (ACL). The evaluation focuses on two core pillars: **Statistical Detection Performance** and **Natural Language Explanation Quality**.

## Research Questions (RQs)
*   **RQ1 (Detection):** Does the ensemble method outperform individual state-of-the-art changepoint detection algorithms?
*   **RQ2 (Explanation):** Can LLMs accurately attribute detected changepoints to correct historical events?
*   **RQ3 (RAG Utility):** Does Retrieval-Augmented Generation (RAG) significantly reduce hallucinations and improve explanation specificity compared to standard LLM generation?

---

## 1. Quantitative Evaluation: Changepoint Detection (RQ1)
**Goal:** Prove the ensemble method is robust and accurate.

### Datasets
*   **Real-World (The "Diverse 10"):** S&P 500, Bitcoin, Global Temp, etc. (from `data/` folder).
*   **Benchmark:** The Turing Change Point Dataset (TCPD) - 37 datasets with expert annotations.

### Baselines
Compare the **Ensemble** against:
1.  **PELT** (Optimal offline)
2.  **Bayesian Online CPD** (BOCPD)
3.  **Prophet** (Trend-based)
4.  **CUSUM** (Mean-shift baseline)

### Metrics
*   **F1-Score (Time-Tolerant):** Standard CP metric. A detection is "True Positive" if it falls within $\pm \delta$ (e.g., 7 days) of a ground truth break.
*   **Covering Metric:** Measures overlap between ground truth and detected segments.
*   **Mean Absolute Error (MAE):** Average time distance (in days) between detected and actual break.

---

## 2. Qualitative & Quantitative Evaluation: Explanation Quality (RQ2 & RQ3)
**Goal:** Prove the "LLM-Augmented" part adds value for the NLP community.

### Experiment Setup
For each correctly detected changepoint in the "Diverse 10" dataset:
1.  Generate explanation via **Standard Mode** (GPT-4 / Claude 3.5 Sonnet).
2.  Generate explanation via **RAG Mode** (if docs available) or **Ablated LLM** (e.g., Llama 3).
3.  Compare against **Ground Truth Reason** (from `data/README.md`).

### Metrics
#### A. Automated Metrics (Reference-Based)
*   **BERTScore / SemScore:** Semantic similarity between generated explanation and ground truth reason.
*   **Factuality Score (LLM-as-a-Judge):** Use a strong LLM (e.g., GPT-4o) to grade:
    *   *Is the attributed event correct? (Binary: Yes/No)*
    *   *Is the date alignment accurate? (Scale 1-5)*

#### B. Human Evaluation (The "Gold Standard" for ACL)
*   **Setup:** Blind study with 3 annotators.
*   **Criteria:**
    1.  **Correctness:** Does the explanation identify the true cause?
    2.  **Specificity:** Is it vague ("market volatility") or specific ("Lehman Brothers collapse")?
    3.  **Hallucination:** Does it invent events?

---

## 3. Ablation Studies & Sensitivity (RQ3)
*   **LLM Comparison:** Compare GPT-4 vs. Open Source (Llama 3 / Mistral). Does model size matter for event attribution?
*   **Context Window:** Does providing more statistical context (trend, volatility before/after) improve the explanation?
*   **Ensemble Threshold:** How does varying the voting threshold ($v_{min}$) affect Precision vs. Recall?

---

## 4. Proposed Figures/Tables for Paper
1.  **Table 1:** Detection F1-scores on TCPD Benchmark (Ensemble vs. Baselines).
2.  **Table 2:** Explanation Quality Scores (Human vs. Automated) for the "Diverse 10".
3.  **Figure 1:** Case Study: S&P 500 (2020 Crash). Show the plot + Ensemble Detections + Generated Text.
4.  **Figure 2:** "Hallucination Rate" bar chart: Standard LLM vs. RAG (hypothetical, or using Wikipedia as RAG source).

## 5. Action Items
1.  [ ] **Implement Metrics**: Code `f1_score_tolerant` and `evaluate_explanation_llm_judge`.
2.  [ ] **Run Detection Benchmark**: Run ensemble on all 10 datasets + TCPD.
3.  [ ] **Generate Explanations**: Batch generate explanations for all detected breaks.
4.  [ ] **Conduct Eval**: Run the LLM-as-a-judge script.
