"""
Unit tests for the OutputWriter component.

Tests cover:
- CSV output format and encoding
- JSON output format and encoding
- Directory creation
- Overwrite warning
"""

import json
from pathlib import Path

import pytest

from src.config_loader import PipelineConfig
from src.output_writer import ContractRecord, OutputWriter


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_records() -> list[ContractRecord]:
    return [
        ContractRecord(
            contract_id="contract_1",
            summary="This is a summary of the first contract.",
            termination_clause="Either party may terminate on 30 days notice.",
            confidentiality_clause="Both parties shall maintain confidentiality.",
            liability_clause="Liability shall not exceed $1,000,000.",
        ),
        ContractRecord(
            contract_id="contract_2",
            summary="Second contract summary here.",
            termination_clause="",
            confidentiality_clause="NDA applies for 3 years.",
            liability_clause="",
        ),
    ]


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


class TestCSVOutput:
    def test_csv_file_created(self, tmp_path: Path):
        config = PipelineConfig(output_dir=str(tmp_path), output_format="csv")
        writer = OutputWriter(config)
        records = _make_records()

        path = writer.write(records)

        assert path.exists()
        assert path.suffix == ".csv"
        assert path.name == "results.csv"

    def test_csv_content(self, tmp_path: Path):
        config = PipelineConfig(output_dir=str(tmp_path), output_format="csv")
        writer = OutputWriter(config)
        records = _make_records()

        path = writer.write(records)

        content = path.read_text(encoding="utf-8")
        lines = content.strip().split("\n")

        # Header + 2 data rows
        assert len(lines) == 3
        assert "contract_id" in lines[0]
        assert "summary" in lines[0]
        assert "termination_clause" in lines[0]
        assert "contract_1" in lines[1]
        assert "contract_2" in lines[2]

    def test_empty_records_csv(self, tmp_path: Path):
        config = PipelineConfig(output_dir=str(tmp_path), output_format="csv")
        writer = OutputWriter(config)

        path = writer.write([])
        assert path.exists()
        # Should have at least the header row (or be a valid empty CSV)


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


class TestJSONOutput:
    def test_json_file_created(self, tmp_path: Path):
        config = PipelineConfig(output_dir=str(tmp_path), output_format="json")
        writer = OutputWriter(config)

        path = writer.write(_make_records())

        assert path.exists()
        assert path.suffix == ".json"

    def test_json_content(self, tmp_path: Path):
        config = PipelineConfig(output_dir=str(tmp_path), output_format="json")
        writer = OutputWriter(config)

        path = writer.write(_make_records())

        data = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(data, list)
        assert len(data) == 2
        assert data[0]["contract_id"] == "contract_1"
        assert data[1]["contract_id"] == "contract_2"

    def test_json_has_all_fields(self, tmp_path: Path):
        config = PipelineConfig(output_dir=str(tmp_path), output_format="json")
        writer = OutputWriter(config)

        path = writer.write(_make_records())

        data = json.loads(path.read_text(encoding="utf-8"))
        expected_keys = {
            "contract_id",
            "summary",
            "termination_clause",
            "confidentiality_clause",
            "liability_clause",
        }
        for record in data:
            assert set(record.keys()) == expected_keys

    def test_empty_records_json(self, tmp_path: Path):
        config = PipelineConfig(output_dir=str(tmp_path), output_format="json")
        writer = OutputWriter(config)

        path = writer.write([])
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data == []


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_creates_output_directory(self, tmp_path: Path):
        new_dir = tmp_path / "nested" / "output"
        config = PipelineConfig(output_dir=str(new_dir), output_format="csv")
        writer = OutputWriter(config)

        path = writer.write(_make_records())
        assert new_dir.exists()
        assert path.exists()

    def test_invalid_format_raises(self, tmp_path: Path):
        config = PipelineConfig(output_dir=str(tmp_path), output_format="csv")
        # Manually override to test validation
        config = config.model_copy(update={"output_format": "xml"})  # type: ignore
        writer = OutputWriter(config)

        with pytest.raises(ValueError, match="Unsupported"):
            writer.write(_make_records())
