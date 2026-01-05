import os
from pathlib import Path

import pandas as pd

from structural_break_analyzer.rag.document_parser import DocumentParser


def test_parse_text_file(tmp_path):
    p = tmp_path / "note_2020-03-15.txt"
    p.write_text("Hello world\nThis is a test.")

    result = DocumentParser.parse_file(str(p))

    assert "content" in result and "metadata" in result
    assert result["metadata"]["title"] == p.stem
    assert result["metadata"]["type"] == "text"
    # date extracted from filename
    assert result["metadata"]["date"] is not None


def test_parse_markdown_file(tmp_path):
    p = tmp_path / "report_2021-01-02.md"
    p.write_text("# My Report\nContent here.")

    result = DocumentParser.parse_file(str(p))
    assert result["metadata"]["type"] == "markdown"
    assert result["metadata"]["title"] == "My Report"
    assert result["metadata"]["date"] is not None


def test_parse_csv_file(tmp_path):
    p = tmp_path / "events_2021-05-10.csv"
    df = pd.DataFrame({"date": ["2021-05-01", "2021-05-09"], "val": [1, 2]})
    df.to_csv(p, index=False)

    result = DocumentParser.parse_file(str(p))
    assert result["metadata"]["type"] == "csv"
    assert result["metadata"]["shape"] == (2, 2)
    assert "First few rows" in result["content"]


def test_parse_pdf_without_dependency(tmp_path):
    # This test asserts graceful messaging when PyPDF2 is not installed
    p = tmp_path / "paper_2020-01-01.pdf"
    p.write_bytes(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")

    result = DocumentParser.parse_file(str(p))
    # Either parsed or an informative message if PyPDF2 is missing
    assert result["metadata"]["type"] == "pdf"
    if "error" in result["metadata"]:
        # Accept any informative error message (dependency missing or parse failure)
        assert any(
            fragment in result["content"]
            for fragment in ("PyPDF2", "Error parsing PDF")
        )
