"""
Sphinx configuration for Structural Break Analyzer docs.

Style and structure aligned with OpenTabular/DeepTabular.
"""

import os
import sys
from datetime import datetime


# -- Paths -------------------------------------------------------------------

# Make project importable for autodoc
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PKG_ROOT = os.path.join(ROOT, "structural_break_analyzer")
# Add project root and docs dir so local extensions (mdinclude.py) can be imported
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))


# -- Project information ------------------------------------------------------

project = "structural-break-analyzer"
author = "Structural Break Analyzer Authors"
copyright = f"{datetime.now().year}, {author}"

# Read version from package without importing heavy deps
version = "0.0.0"
release = version
version_path = os.path.join(PKG_ROOT, "__init__.py")
try:
    with open(version_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("__version__"):
                version = line.split("=")[-1].strip().strip('"').strip("'")
                release = version
                break
except Exception:
    pass


# -- General configuration ----------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.duration",
    "sphinx.ext.doctest",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.coverage",
    "sphinx.ext.mathjax",
    "sphinx.ext.ifconfig",
    "sphinx_copybutton",
    "sphinx_togglebutton",
    "nbsphinx",
    "nbsphinx_link",
    "numpydoc",
    "IPython.sphinxext.ipython_console_highlighting",
    "IPython.sphinxext.ipython_directive",
    "myst_parser",
    "mdinclude",  # local extension, defined in docs/mdinclude.py
    "sphinx_rtd_theme",
    "sphinx_autodoc_typehints",
]

autodoc_mock_imports = [
    # Optional/heavy deps that may not be present during doc build
    "panel",
    "ruPutures",  # common misspelling safeguard (will be ignored)
    "ruptures",
    "prophet",
    "jinja2",
]

templates_path = ["_templates"]

# Support both .rst and .md
source_suffix = [".rst", ".md"]
master_doc = "index"
language = "en"

exclude_patterns = ["_build", "_templates"]

default_role = "literal"
add_function_parentheses = True
add_module_names = True
show_authors = False
pygments_style = "sphinx"


# -- Options for HTML output --------------------------------------------------

html_theme = "sphinx_book_theme"
html_theme_options = {
    "globaltoc_collapse": False,
}

html_logo = "images/logo/logo_stub.svg"
html_title = f"{project} {version}"
html_last_updated_fmt = "%Y-%m-%d"


# -- Autodoc and autosummary --------------------------------------------------

autodoc_default_options = {
    "members": True,
    "inherited-members": True,
    "show-inheritance": True,
    "undoc-members": True,
}

autosummary_generate = True

# Do not execute notebooks during doc build
nbsphinx_execute = "never"

# -- Numpydoc -----------------------------------------------------------------

numpydoc_show_class_members = False


# -- Intersphinx --------------------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}
