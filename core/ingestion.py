"""CSV ingestion, schema mapping, and normalization."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.config import settings
from core.errors import IngestError, SchemaError
from core.schema import CANONICAL_COLUMNS, NUMERIC_COLUMNS, TIMESTAMP_COLUMNS, SchemaMap


@dataclass
class IngestReport:
    rows: int = 0
    columns: int = 0
    missing_required: list[str] = field(default_factory=list)
    parse_warnings: list[str] = field(default_factory=list)
    coerced_counts: dict[str, int] = field(default_factory=dict)


class DatasetIngestor:
    @staticmethod
    def _source_size_bytes(source: Any) -> int | None:
        """Best-effort size check for paths, bytes, and file-like uploads."""
        size = getattr(source, "size", None)
        if isinstance(size, (int, float)):
            return int(size)
        if isinstance(source, bytes):
            return len(source)
        if isinstance(source, str):
            try:
                return Path(source).stat().st_size
            except OSError:
                return None
        if hasattr(source, "seek") and hasattr(source, "tell"):
            try:
                pos = source.tell()
                source.seek(0, io.SEEK_END)
                end = source.tell()
                source.seek(pos)
                return int(end)
            except (OSError, ValueError):
                return None
        return None

    @staticmethod
    def _validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Apply the same sanity checks to loaded CSVs and in-memory DataFrames."""
        if df.empty:
            raise IngestError("The file has no data rows. Add at least one record and upload again.")
        # Drop completely empty columns created by trailing commas
        df = df.dropna(axis=1, how="all")
        if df.columns.empty:
            raise IngestError("No columns were found. Add a header row with column names and upload again.")
        if df.columns.duplicated().any():
            dupes = df.columns[df.columns.duplicated()].tolist()
            raise IngestError(f"Duplicate column names found: {dupes}. Rename them and upload again.")
        return df

    def load(self, source: Any, filename: str = "upload.csv") -> pd.DataFrame:
        """Load a CSV from a path, bytes, file-like object, or an in-memory DataFrame."""
        if isinstance(source, pd.DataFrame):
            return self._validate_dataframe(source.copy())
        name = filename.lower()
        if not name.endswith(".csv"):
            raise IngestError("Only CSV files are supported in this prototype. Please upload a .csv file.")
        size_bytes = self._source_size_bytes(source)
        max_bytes = settings.max_upload_mb * 1024 * 1024
        if size_bytes is not None and size_bytes > max_bytes:
            raise IngestError(
                f"File is too large ({size_bytes / (1024 * 1024):.1f} MB). "
                f"The prototype accepts CSV files up to {settings.max_upload_mb} MB."
            )
        try:
            if isinstance(source, (str, bytes)):
                if isinstance(source, str):
                    df = pd.read_csv(source)
                else:
                    df = pd.read_csv(io.BytesIO(source))
            else:
                # file-like (Streamlit UploadedFile)
                pos = source.tell() if hasattr(source, "tell") else None
                if hasattr(source, "seek"):
                    source.seek(0)
                df = pd.read_csv(source)
                if hasattr(source, "seek") and pos is not None:
                    source.seek(pos)
        except pd.errors.EmptyDataError as exc:
            raise IngestError("The file is empty. Add a header row and at least one data row, then upload again.") from exc
        except pd.errors.ParserError as exc:
            raise IngestError(f"Could not parse the CSV file: {exc}") from exc
        except UnicodeDecodeError as exc:
            raise IngestError("Could not read the file encoding. Save the CSV as UTF-8 and try again.") from exc
        except Exception as exc:
            raise IngestError(f"Could not read the file: {exc}") from exc

        return self._validate_dataframe(df)

    def apply_schema_map(self, df: pd.DataFrame, schema_map: SchemaMap) -> tuple[pd.DataFrame, IngestReport]:
        missing = schema_map.missing_required()
        if missing:
            raise SchemaError(f"Required mapping missing for: {', '.join(missing)}. Map these columns before scanning.")

        rename = schema_map.to_rename_dict()
        # only rename columns that exist
        missing_sources = [src for src in rename if src not in df.columns]
        if missing_sources:
            raise SchemaError(f"Mapped source columns not found in file: {missing_sources}")

        out = df.rename(columns=rename).copy()
        # Keep only canonical columns plus any extras we ignore
        for col in CANONICAL_COLUMNS:
            if col not in out.columns:
                out[col] = np.nan
        out = out[CANONICAL_COLUMNS].copy()

        report = IngestReport(rows=len(out), columns=len(df.columns), missing_required=missing)
        return out, report

    def normalize(self, df: pd.DataFrame, schema_map: SchemaMap) -> tuple[pd.DataFrame, IngestReport]:
        out = df.copy()
        report = IngestReport(rows=len(out), columns=len(out.columns))

        # record_id
        if out["record_id"].isna().all() or (out["record_id"].astype(str).str.strip() == "").all():
            out["record_id"] = [f"rec_{i+1:06d}" for i in range(len(out))]
        else:
            out["record_id"] = out["record_id"].astype(str).str.strip()
            # fill missing ids
            missing = out["record_id"].isna() | (out["record_id"] == "") | (out["record_id"] == "nan")
            out.loc[missing, "record_id"] = [f"rec_{i+1:06d}" for i in out.index[missing]]

        # patient_id
        out["patient_id"] = out["patient_id"].astype(str).str.strip()
        out.loc[out["patient_id"].isin(["", "nan", "None"]), "patient_id"] = np.nan

        # numeric coercion
        for col in NUMERIC_COLUMNS:
            raw = out[col]
            coerced = pd.to_numeric(raw, errors="coerce")
            bad = raw.notna() & coerced.isna() & (raw.astype(str).str.strip() != "")
            n_bad = int(bad.sum())
            if n_bad:
                report.coerced_counts[col] = n_bad
                report.parse_warnings.append(f"{col}: {n_bad} value(s) could not be parsed as numbers.")
            out[col] = coerced

        # temperature unit conversion
        if schema_map.temp_unit.upper() == "F":
            mask = out["temp_c"].notna()
            out.loc[mask, "temp_c"] = (out.loc[mask, "temp_c"] - 32.0) * (5.0 / 9.0)
            report.parse_warnings.append("temp_c: converted from Fahrenheit to Celsius.")

        # timestamps
        for col in TIMESTAMP_COLUMNS:
            raw = out[col]
            parsed = pd.to_datetime(raw, errors="coerce", dayfirst=schema_map.timestamp_dayfirst, utc=False)
            bad = raw.notna() & parsed.isna() & (raw.astype(str).str.strip() != "")
            n_bad = int(bad.sum())
            if n_bad:
                report.coerced_counts[col] = n_bad
                report.parse_warnings.append(f"{col}: {n_bad} timestamp(s) could not be parsed.")
            out[col] = parsed

        # strip categoricals
        for col in ["sex", "diagnosis_code", "site_id"]:
            out[col] = out[col].where(out[col].notna(), np.nan)
            out[col] = out[col].astype(object)
            mask = out[col].notna()
            out.loc[mask, col] = out.loc[mask, col].astype(str).str.strip()

        # dedupe record_id collisions by making unique
        if out["record_id"].duplicated().any():
            counts: dict[str, int] = {}
            new_ids = []
            for rid in out["record_id"].astype(str):
                c = counts.get(rid, 0)
                counts[rid] = c + 1
                new_ids.append(rid if c == 0 else f"{rid}__{c}")
            out["record_id"] = new_ids
            report.parse_warnings.append("Duplicate record_id values were made unique.")

        return out, report

    def ingest(self, source: Any, schema_map: SchemaMap, filename: str = "upload.csv") -> tuple[pd.DataFrame, IngestReport]:
        # The UI keeps uploaded/demo data in session state as a DataFrame, so accept it directly.
        df = self._validate_dataframe(source.copy()) if isinstance(source, pd.DataFrame) else self.load(source, filename=filename)
        mapped, _ = self.apply_schema_map(df, schema_map)
        normalized, report = self.normalize(mapped, schema_map)
        report.rows = len(normalized)
        return normalized, report
