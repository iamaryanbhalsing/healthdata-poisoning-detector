import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from core.config import settings
from core.ingestion import DatasetIngestor
from core.errors import IngestError


def test_tc08_empty_csv(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("")
    ing = DatasetIngestor()
    with pytest.raises(IngestError):
        ing.load(str(p), filename="empty.csv")


def test_tc08_no_header_or_bad_content(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text(",,,," )
    ing = DatasetIngestor()
    # pandas may parse this oddly; our code should reject empty/no-data cases
    with pytest.raises(Exception):
        df = ing.load(str(p), filename="bad.csv")
        # if it somehow loads, it should be unusable
        assert df.empty


def test_upload_size_limit(monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 1)
    payload = b"a,b\n" + b"x,y\n" * 300_000  # > 1 MB
    with pytest.raises(IngestError, match="too large"):
        DatasetIngestor().load(payload, filename="big.csv")
