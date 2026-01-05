# Structural Break Analyzer

Analyze structural breaks and time series features with a clean, composable Python API. Generate beautiful reports, use interactive widgets, and optionally enrich results with LLM explanations and RAG.

<div align="center">
  <img src="./images/logo/logo_stub.svg" width="240"/>

  
  [![PyPI - Python Version](https://img.shields.io/pypi/pyversions/structural-break-analyzer.svg)](https://pypi.org/project/structural-break-analyzer/)
  [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)
</div>

## 🏃 Quickstart

```python
import pandas as pd
from structural_break_analyzer import StructuralBreakAnalyzer

df = pd.DataFrame({
    'date': pd.date_range('2020-01-01', periods=200, freq='D'),
    'value': list(range(100)) + list(range(50, 150)),
})

analyzer = StructuralBreakAnalyzer()
result = analyzer.analyze(df, method='auto', value_col='value', date_col='date')

print(result.summary())
result.plot()
```

## 📖 Features

- Multiple detection methods: Bai–Perron, PELT, Binary Segmentation, Dynamic Programming, CUSUM, and ensembles
- Time series analysis: preprocessing, feature extraction, and diagnostics
- LLM-powered explanations with optional RAG context
- Interactive Jupyter widgets for exploratory analysis
- Report generation: HTML, PDF, and Markdown
- Web UI: React frontend + Python backend

## 🔧 Installation

```bash
pip install structural-break-analyzer
```

For optional components:

```bash
# Widgets
pip install panel

# PELT via ruptures
pip install ruptures

# Prophet-based changepoints
pip install prophet
```

