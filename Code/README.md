<div align="center">
  <img src="./docs/images/logo/logo_stub.svg" width="420"/>

  
  <a href="docs/index.rst"><img alt="Docs" src="https://img.shields.io/badge/docs-latest-blue"/></a>
  <a href="https://pypi.org/project/structural-break-analyzer/"><img alt="Python Versions" src="https://img.shields.io/pypi/pyversions/structural-break-analyzer.svg"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-blue.svg"/></a>

  
  <br/>
  <a href="docs/index.rst">📘 Documentation</a> |
  <a href="docs/installation.md">🛠️ Installation</a> |
  <a href="docs/api/analyzer.rst">API</a> |
  <a href="https://github.com/yourusername/structural-break-analyzer/issues">🤔 Report Issues</a>
</div>

<div style="text-align: center;">
  <h1>Structural Break Analyzer</h1>
</div>

A comprehensive Python package for detecting and analyzing structural breaks in time series data with advanced AI-powered explanations, interactive widgets, and professional reporting capabilities.

## ✨ Features

### 🔍 **Advanced Detection Methods**
- **Bai–Perron**: Classical econometric test for multiple structural breaks
- **PELT**: Pruned Exact Linear Time algorithm via `ruptures`
- **Binary Segmentation**: Fast recursive segmentation for large datasets
- **CUSUM**: Cumulative Sum control charts for quality monitoring
- **Dynamic Programming**: Optimal break point detection
- **Ensemble Methods**: Voting-based combination of multiple detectors
- **Auto Selection**: Intelligent method selection based on data characteristics

### 🤖 **LLM-Powered Explanations**
- **Multiple Providers**: Azure OpenAI, OpenAI, Anthropic Claude, and local models
- **RAG Integration**: Context-aware explanations using document retrieval
- **Customizable Detail Levels**: Basic, medium, or detailed explanations
- **Batch Processing**: Explain multiple analyses efficiently

### 📊 **Interactive Analysis**
- **Jupyter Widgets**: Easy-to-use GUI for exploratory analysis
- **Web UI**: Full-featured React frontend with Python backend
- **Real-time Visualization**: Interactive plots and results display
- **Data Upload**: Support for CSV, Excel files with auto-detection

### 📄 **Professional Reporting**
- **Multiple Formats**: HTML, PDF, and Markdown reports
- **Beautiful Styling**: Modern, professional appearance
- **Embedded Plots**: High-quality visualizations included
- **Template System**: Customizable report templates
- **Batch Generation**: Create multiple reports simultaneously

### 🔧 **Rich Analysis Features**
- **Comprehensive Preprocessing**: Missing value handling, outlier detection, normalization
- **Time Series Analysis**: Feature extraction, stationarity tests, trend analysis
- **Statistical Validation**: Significance tests, confidence intervals
- **Metadata Generation**: Rich result objects with detailed information
- **Serialization**: Export results in JSON format

## 🏃 Quickstart

### Installation

```bash
# Basic installation
pip install -e .

# With all features (recommended)
pip install -e ".[all]"

# Specific feature sets
pip install -e ".[llm]"      # LLM integrations
pip install -e ".[widgets]"  # Jupyter widgets
pip install -e ".[web]"      # Web UI
pip install -e ".[reports]"  # Report generation
pip install -e ".[dev]"      # Development tools
```

### Basic Usage

```python
import pandas as pd
from structural_break_analyzer import StructuralBreakAnalyzer

# Load your data
df = pd.DataFrame({
    'date': pd.date_range('2020-01-01', periods=200),
    'value': your_time_series_data
})

# Detect structural breaks (auto-selects a method)
analyzer = StructuralBreakAnalyzer()
result = analyzer.analyze(df, value_col='value', date_col='date', method='auto')

# Display results
print(result.summary())
result.plot()

# Export results
result_dict = result.to_dict()
```

### Interactive Widget

```python
from structural_break_analyzer import AnalysisWidget

# Launch interactive widget
widget = AnalysisWidget()
widget.show()  # In Jupyter notebook

# Or serve as web app
widget.servable()  # Run with: panel serve script.py --show
```

### LLM-Enhanced Analysis

```python
from structural_break_analyzer import StructuralBreakAnalyzer, LLMExplainer

# Analyze with AI explanations
analyzer = StructuralBreakAnalyzer()
result = analyzer.detect(df, value_col='value', date_col='date')

# Generate explanations
explainer = LLMExplainer(
    provider='azure',  # or 'openai', 'anthropic'
    api_key='your-key',
    azure_endpoint='https://your-endpoint.openai.azure.com/',
    deployment_name='gpt-4'
)

explained_result = explainer.explain_breaks(result, detail_level='detailed')
print(explained_result.explanation)
```

### Professional Reports

```python
from structural_break_analyzer import ReportGenerator

generator = ReportGenerator()
reports = generator.generate_report(
    break_result=result,
    format=['html', 'pdf', 'markdown'],
    title="Market Analysis Report",
    filename="analysis_2024"
)

print(f"HTML: {reports['html']}")
print(f"PDF: {reports['pdf']}")
```

## 🌐 Web UI

Launch the full-featured web application:

```bash
cd web_ui
docker-compose up --build
```

Access at:
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000

Features:
- **Drag & Drop**: Easy file upload interface
- **Interactive Configuration**: Visual parameter selection
- **Real-time Analysis**: Live results and plotting
- **Report Generation**: Download professional reports
- **API Integration**: RESTful API for programmatic access

## 🎯 Use Cases

### Financial Analysis
- Stock price break detection
- Market regime changes
- Portfolio risk analysis
- Trading signal generation

### Economic Research
- Policy impact assessment
- Macroeconomic trend analysis
- Inflation change points
- GDP growth transitions

### Quality Control
- Manufacturing process monitoring
- Performance metric tracking
- System reliability analysis
- SPC control charts

### Climate Science
- Temperature trend changes
- Precipitation pattern shifts
- Environmental monitoring
- Climate regime detection

## 📚 Documentation

- Start here: `docs/index.rst` (home), `docs/homepage.md` (landing)
- Getting started: `docs/installation.md`
- API reference:
  - Analyzer: `docs/api/analyzer.rst`
  - Detection Methods: `docs/api/detection.rst`
  - Time Series: `docs/api/timeseries.rst`
  - LLM and RAG: `docs/api/llm.rst`, `docs/api/rag.rst`
  - Widgets and Reports: `docs/api/widgets.rst`, `docs/api/reports.rst`
- Examples (notebooks): `docs/examples/user_workflow.rst`, `docs/examples/univariate_timeseries_mvp.rst`

Build docs locally:

```bash
pip install -r docs/requirements_docs.txt
sphinx-build -b html docs _site
open _site/index.html  # or xdg-open on Linux
```

## 🔧 Requirements

### Core Requirements
- Python ≥ 3.8
- NumPy, pandas, SciPy, statsmodels
- matplotlib for plotting
- ruptures for PELT detection

### Optional Dependencies
- **LLM Features**: openai, anthropic, azure-openai
- **RAG System**: chromadb, sentence-transformers
- **Widgets**: panel, bokeh
- **Web UI**: fastapi, uvicorn, react (via npm)
- **Reports**: jinja2, weasyprint, reportlab

## 🧪 Development

### Setup Development Environment

```bash
git clone <repository-url>
cd structural-break-analyzer
pip install -e ".[dev]"
```

### Running Tests

```bash
# Run all tests
pytest

# Run specific test suites
pytest tests/unit/          # Unit tests
pytest tests/integration/   # Integration tests
pytest tests/e2e/          # End-to-end tests

# With coverage
pytest --cov=structural_break_analyzer --cov-report=html
```

### Code Quality

```bash
# Format code
black structural_break_analyzer/
isort structural_break_analyzer/

# Lint code
flake8 structural_break_analyzer/
mypy structural_break_analyzer/

# Security check
bandit -r structural_break_analyzer/
```

### Project Structure

```
structural_break_analyzer/
├── analyzer.py              # Main analyzer classes
├── detection/               # Detection methods
│   ├── statistical/         # Statistical methods (Bai-Perron, CUSUM)
│   ├── changepoint/         # Changepoint methods (PELT, Binary Seg)
│   └── ensemble/            # Ensemble methods
├── llm/                     # LLM integration
│   ├── providers/           # LLM providers (Azure, OpenAI, etc.)
│   └── prompts.py           # Prompt templates
├── rag/                     # RAG system
├── timeseries/              # Time series utilities
├── narrative/               # Report generation
│   ├── formatters/          # Format-specific generators
│   └── widgets/             # Interactive widgets
├── analysis_widget.py       # Main widget interface
└── report_generator.py      # Report generation interface

web_ui/
├── backend/                 # FastAPI backend
│   ├── api/                 # API endpoints
│   └── utils/               # Utilities
└── frontend/                # React frontend
    ├── src/components/      # React components
    └── public/              # Static assets

tests/
├── unit/                    # Unit tests
├── integration/             # Integration tests
└── e2e/                     # End-to-end tests

docs/
├── conf.py                  # Sphinx config (DeepTabular style)
├── index.rst                # Root ToC (includes homepage)
├── homepage.md              # Landing page
├── installation.md          # Install guide
├── api/                     # API reference pages
├── examples/                # Links to notebooks
├── requirements_docs.txt    # Doc build requirements
└── images/logo/logo_stub.svg
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

### Development Workflow

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Update documentation
6. Submit a pull request

### Reporting Issues

Please use the GitHub issue tracker to report bugs or request features. Include:
- Python version and OS
- Complete error messages
- Minimal code example to reproduce the issue

## 📊 Performance

The package is optimized for various data sizes:

- **Small datasets** (< 1,000 points): All methods work well
- **Medium datasets** (1,000 - 100,000 points): Recommended: auto, bai_perron, pelt
- **Large datasets** (> 100,000 points): Recommended: binary_segmentation, pelt

Benchmarks available in `benchmarks/` directory.

## 🔐 Security

### API Keys
- Never commit API keys to version control
- Use environment variables or secure vaults
- Rotate keys regularly

### Data Privacy
- LLM explanations send analysis results (not raw data) to external APIs
- RAG system processes documents locally by default
- Web UI supports secure credential management

## 📜 License

MIT License - see [LICENSE](LICENSE) for details.

## 📖 Citation

```bibtex
@software{structural_break_analyzer,
  title={Structural Break Analyzer: A Comprehensive Python Package for Time Series Break Detection},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/structural-break-analyzer},
  version={0.2.0}
}
```

## 🙏 Acknowledgments

- **statsmodels** and **ruptures** for core statistical methods
- **OpenAI**, **Anthropic**, and **Azure** for LLM capabilities
- **Panel** and **React** for interactive interfaces
- The Python scientific computing ecosystem

## 📈 Roadmap

### v0.3.0 (Planned)
- [ ] Additional detection methods (Markov switching models)
- [ ] Real-time streaming analysis
- [ ] Cloud deployment templates
- [ ] Enhanced visualization options

### v0.4.0 (Future)
- [ ] Multi-variate structural break detection
- [ ] Bayesian change point detection
- [ ] Time series forecasting integration
- [ ] Advanced ensemble methods

## 🏷️ Version History

- **v0.2.0**: Added LLM explanations, RAG system, widgets, web UI, professional reports
- **v0.1.0**: Initial release with basic detection methods and preprocessing

---

**Start detecting structural breaks in your time series data today!** 🎉

For questions, support, or contributions, please visit our [GitHub repository](https://github.com/yourusername/structural-break-analyzer) or check the [documentation](docs/).
