"""Source-specific schemas. Cohorts and endpoints are never silently pooled."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import openpyxl
import pandas as pd


def registry(root: Path) -> dict:
    return json.loads((root / "configs/datasets.json").read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(root: Path, name: str) -> Path:
    source = registry(root)[name]
    path = root / "data/raw" / source["filename"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if digest(path) != source["sha256"]:
            raise ValueError(f"Checksum changed for {name}; review upstream version before updating manifest")
        return path
    temporary = path.with_suffix(".download")
    try:
        request = urllib.request.Request(source["download"], headers={"User-Agent": "salivary-stress-signature/0.1"})
        with urllib.request.urlopen(request, timeout=60) as response:
            temporary.write_bytes(response.read())
        if digest(temporary) != source["sha256"]:
            raise ValueError(f"Unexpected bytes for {name}; no unverified data accepted")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def read_table(path: Path, sheet: str, identifier: str) -> pd.DataFrame:
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = book[sheet]
        # MAST's saved dimension says A1 although actual data extend beyond it.
        ws.reset_dimensions()
        iterator = iter(ws.values)
        header = next(iterator)
        columns = [(i, str(v)) for i, v in enumerate(header) if v is not None]
        id_index = next(i for i, v in columns if v == identifier)
        records = [
            {col: row[i] if i < len(row) else None for i, col in columns}
            for row in iterator
            if len(row) > id_index and row[id_index] is not None
        ]
    finally:
        book.close()
    frame = pd.DataFrame(records)
    if frame[identifier].duplicated().any():
        raise ValueError(f"Duplicate participant identifiers in {path.name}")
    return frame


def numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def log_positive(values: pd.Series) -> pd.Series:
    values = numeric(values)
    return np.log(values.where(values > 0))


def sex_code(values: pd.Series) -> pd.Series:
    return values.astype(str).str.lower().str.strip().map({"female": 1.0, "male": 0.0})


def clock_hours(value) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (dt.time, dt.datetime)):
        return value.hour + value.minute / 60 + value.second / 3600
    try:
        parts = str(value).split(":")
        return float(parts[0]) + float(parts[1]) / 60
    except (ValueError, IndexError):
        return np.nan


def condition_code(values: pd.Series) -> pd.Series:
    labels = values.astype(str).str.strip().str.lower().map({"stress": 1, "control": 0})
    if labels.isna().any():
        raise ValueError("Unknown condition label; inspect source coding")
    return labels.astype(int)


def tsst_table(path: Path) -> pd.DataFrame:
    raw = read_table(path, "Mastersheet", "VPN")
    base = pd.DataFrame({
        "subject": "tsst:" + raw.VPN.astype(str), "target": condition_code(raw.Condition),
        "age": numeric(raw.Age), "female": sex_code(raw.Sex),
        "wake_hours": raw.Wakeup_Time.map(clock_hours),
    })
    records = []
    # Sv8/Sv9 are measurement 6/7, not eight/nine elapsed time units.
    for visit, slot in enumerate([1, 2, 3, 4, 5, 8, 9], start=1):
        frame = base.copy()
        frame["visit"] = visit
        frame["source_slot"] = slot
        frame["phase"] = ["baseline_1", "baseline_2", "task", "early_1", "early_2", "late_1", "late_2"][visit - 1]
        for marker, original in [("cortisol", "Cort"), ("saa", "Amylase")]:
            frame[marker] = numeric(raw[f"Sv{slot}_{original}"])
            frame[f"log_{marker}"] = log_positive(frame[marker])
            # Second pre-task baseline, verified in the original hormone script.
            frame[f"delta_{marker}"] = frame[f"log_{marker}"] - log_positive(raw[f"Sv2_{original}"])
        records.append(frame)
    return pd.concat(records, ignore_index=True)


def academic_table(path: Path) -> pd.DataFrame:
    raw = read_table(path, "Dataset", "Sample")
    out = pd.DataFrame({
        "subject": "academic4:" + raw.Sample.astype(str),
        "target": numeric(raw["Stress percentage"]), "female": sex_code(raw.Sex),
    })
    for marker, column in {
        "cortisol": "Cortisol (ng/mL)", "il1b": "IL-1 Beta (pg/mL)",
        "crp": "PCR (ng/mL)", "iga": "IgA (ng/mL)",
    }.items():
        out[marker] = numeric(raw[column])
        out[f"log_{marker}"] = log_positive(out[marker])
    if out.target.isna().any() or not out.target.between(0, 100).all():
        raise ValueError("Invalid SISCO target")
    return out


def mast_table(path: Path) -> pd.DataFrame:
    raw = read_table(path, "Sheet 1", "SubID")
    base = pd.DataFrame({
        "subject": "mast:" + raw.SubID.astype(str), "target": condition_code(raw.Group),
        "age": numeric(raw.Age), "female": sex_code(raw.Gender), "bmi": numeric(raw.BMI),
    })
    frames = []
    for visit in range(1, 6):
        frame = base.copy()
        frame["visit"] = visit
        frame["cortisol"] = numeric(raw[f"Cortisol_{visit:02}"])
        frame["log_cortisol"] = log_positive(frame.cortisol)
        frame["delta_cortisol"] = frame.log_cortisol - log_positive(raw.Cortisol_02)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


LOADERS = {"tsst": tsst_table, "academic4": academic_table, "mast": mast_table}


def prepare(root: Path) -> dict:
    destination = root / "data/processed"
    destination.mkdir(parents=True, exist_ok=True)
    audit = {}
    for name, source in registry(root).items():
        path = root / "data/raw" / source["filename"]
        if not path.exists():
            raise FileNotFoundError(f"{path}: run saliva fetch first")
        if digest(path) != source["sha256"]:
            raise ValueError(f"Source integrity failure: {name}")
        data = LOADERS[name](path)
        subjects = data.subject.nunique()
        if subjects != source["expected_subjects"]:
            raise ValueError(f"Unexpected subject count: {name}: {subjects}")
        data.to_csv(destination / f"{name}.csv", index=False)
        audit[name] = {
            "subjects": subjects, "observations": len(data), "sha256": source["sha256"],
            "missing": {c: int(v) for c, v in data.isna().sum().items()},
            "target_by_subject": data.drop_duplicates("subject").target.value_counts().to_dict() if name != "academic4" else None,
        }
    audit["notes"] = [
        "MAST current recoded snapshot has 240 stress / 131 control; paper reports 241 / 130. Resolve with source authors before confirmatory work.",
        "TSST visit order is verified from its codebook; elapsed minutes are not inferred from column names.",
        "Nonpositive biomarker values become missing for log analysis; no fabricated detection-limit values.",
    ]
    (destination / "audit.json").write_text(json.dumps(audit, indent=2))
    return audit
