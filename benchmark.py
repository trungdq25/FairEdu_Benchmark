"""FairEdu Synthetic Benchmark v5.0 — audited raw-first pipeline, API-off by default.

Open-source release accompanying a scientific report. See README_VI.md for exact protocol.
Train/test are pre-split. Generators NEVER read test rows. No API calls unless --stage llm.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

VERSION = "5.2.0"
POSTPROCESS_RULE_VERSION = "explicit_types_joint_macroeconomics_curriculum_invariants_v5_1"
SDV_SEED_RULE_VERSION = "sdv_internal_state_explicit_seed_post_fit_v5"
DERIVED = ("age_group", "parent_edu_group")
FAIRNESS_RULE = "sex X parent_edu_group; age <=16, =17, >=18; Medu+Fedu <=3, 4-6, >=7"
SDV_METHODS = ("GAUSSIAN_COPULA", "CTGAN", "COPULA_GAN", "TVAE")
FREE_METHODS = (*SDV_METHODS, "TABFAIRGAN")
LLM_METHODS = ("LLM_EXT", "LLM_EXT_FAIR")
ALL_METHODS = (*FREE_METHODS, *LLM_METHODS)

# Train/test feature semantics are frozen BEFORE looking at any generator outputs.
# Numeric-coded categories must not be treated as continuous quantities merely
# because they have >20 possible codes (Dropout occupations/qualifications).
NOMINAL_INT_COLUMNS = {
    "student_performance": {"sex", "health", "Medu", "Fedu", "traveltime", "studytime",
        "failures", "famrel", "freetime", "goout", "Dalc", "Walc"},
    "student_oulad": {"gender", "disability"},
    "student_dropout": {
        "Marital status", "Application mode", "Course", "Daytime/evening attendance",
        "Previous qualification", "Nacionality", "Mother's qualification", "Father's qualification",
        "Mother's occupation", "Father's occupation", "Displaced", "Educational special needs",
        "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder", "International"
    },
}
# Intrinsically numeric despite being integer-valued or having few levels.
NUMERIC_INT_COLUMNS = {
    "student_performance": {"age", "absences", "G1", "G2"},
    "student_oulad": {"studied_credits"},
    "student_dropout": {"Application order", "Age at enrollment"} |
        {f"Curricular units {sem} sem ({field})"
         for sem in ("1st", "2nd")
         for field in ("credited", "enrolled", "evaluations", "approved", "without evaluations")},
}
TYPE_RULE_VERSION = "frozen_dataset_semantics_v5_predeclared"
REQUIRED_MARKER_POSITIVES = 5
REQUIRED_MARKER_NEGATIVES = 5


@dataclass(frozen=True)
class Dataset:
    name: str
    group: tuple[str, ...]
    target: str = "Probability"


DATASETS = {
    "student_performance": Dataset("student_performance", ("sex", "parent_edu_group")),
    "student_oulad": Dataset("student_oulad", ("gender", "imd_band")),
    "student_dropout": Dataset("student_dropout", ("Gender", "Scholarship holder")),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def multiset_hash(df: pd.DataFrame) -> str:
    """Order-invariant fingerprint: detect same synthetic rows in another order."""
    values = pd.util.hash_pandas_object(df.reindex(sorted(df.columns), axis=1), index=False)
    return hashlib.sha256(np.sort(values.to_numpy(dtype="uint64")).tobytes()).hexdigest()


def json_hash(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:20]


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def save_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def add_derived_columns(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Recreate, NEVER trust generated or preexisting derived columns."""
    out = df.copy()
    if dataset_name != "student_performance":
        return out
    needed = ("age", "Medu", "Fedu")
    missing = [x for x in needed if x not in out.columns]
    if missing:
        raise ValueError(f"Thiếu cột nguồn suy diễn: {missing}")
    age = pd.to_numeric(out["age"], errors="coerce")
    medu = pd.to_numeric(out["Medu"], errors="coerce")
    fedu = pd.to_numeric(out["Fedu"], errors="coerce")
    if age.isna().any() or medu.isna().any() or fedu.isna().any():
        raise ValueError("age/Medu/Fedu chứa NaN, không thể suy diễn trung thực")
    out["age_group"] = np.select([age <= 16, age == 17, age >= 18],
                                  ["age_le_16", "age_17", "age_ge_18"], default="INVALID")
    edu_sum = medu + fedu
    out["parent_edu_group"] = np.select(
        [edu_sum <= 3, (edu_sum > 3) & (edu_sum <= 6), edu_sum > 6],
        ["low_parent_edu", "mid_parent_edu", "high_parent_edu"], default="INVALID")
    if (out[list(DERIVED)] == "INVALID").any().any():
        raise ValueError("Derived group contains invalid values")
    return out


def constraint_violations(df: pd.DataFrame, dataset_name: str) -> dict:
    if dataset_name != "student_performance":
        return {"age_group_mismatch": 0, "parent_edu_group_mismatch": 0}
    expected = add_derived_columns(df, dataset_name)
    return {k + "_mismatch": int((df[k].astype(str) != expected[k].astype(str)).sum()) if k in df else 0
            for k in DERIVED}


def read_data(data_dir: Path, cfg: Dataset) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    paths = {s: data_dir / f"{s}_{cfg.name}.csv" for s in ("train", "test")}
    if not all(p.exists() for p in paths.values()):
        raise FileNotFoundError(f"Thiếu train/test cho {cfg.name}: {paths}")
    base_train = pd.read_csv(paths["train"])
    base_test = pd.read_csv(paths["test"])
    if list(base_train.columns) != list(base_test.columns):
        raise ValueError(f"Train/test schema lệch: {cfg.name}")
    if base_train.isna().any().any() or base_test.isna().any().any():
        raise ValueError(f"NaN detected in source train/test: {cfg.name}; fail rather than impute silently")
    if base_train[cfg.target].nunique() != 2 or set(base_train[cfg.target].astype(int).unique()) != {0, 1}:
        raise ValueError("Train target must be binary 0/1")
    if not set(base_test[cfg.target].astype(int).unique()).issubset({0, 1}):
        raise ValueError("Test target must be binary 0/1")
    if cfg.name == "student_performance":
        # Remove any preexisting derived columns from generation schema regardless of input.
        gen_train = base_train.drop(columns=list(DERIVED), errors="ignore").copy()
        train = add_derived_columns(gen_train, cfg.name)
        test = add_derived_columns(base_test.drop(columns=list(DERIVED), errors="ignore"), cfg.name)
    else:
        gen_train = base_train.copy()
        train, test = base_train.copy(), base_test.copy()
    if cfg.name == "student_dropout":
        for label, frame in (("train", train), ("test", test)):
            issues = curricular_constraint_violations(frame)
            if any(issues.values()):
                raise ValueError(f"Real {label} violates proposed curricular rules: {issues}")
    if not set(cfg.group).issubset(train.columns):
        raise ValueError(f"Missing fairness group columns: {cfg.group}")
    hashes = {f"{k}_sha256": sha256_file(v) for k, v in paths.items()}
    hashes["generation_columns"] = gen_train.columns.tolist()
    hashes["evaluation_columns"] = train.columns.tolist()
    # Full-row pattern overlap is NOT identification or proof of identity-based leakage.
    # Especially on 7-column OULAD it can be very high by combinatorial collisions.
    common = set(pd.util.hash_pandas_object(base_train, index=False).astype(str))
    test_hash = pd.util.hash_pandas_object(base_test, index=False).astype(str)
    hashes["test_rows_matching_train_pattern"] = int(test_hash.isin(common).sum())
    hashes["test_row_pattern_overlap_rate"] = float(test_hash.isin(common).mean())
    return gen_train, train, test, hashes


MACRO_TRIPLE = ("Unemployment rate", "Inflation rate", "GDP")


def repair_macro_joint(out: pd.DataFrame, train: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Project the whole observed *train-only* macroeconomic tuple, not each float separately.

    This is an explicit domain constraint; audit the number of changed rows.
    Do not use the target/test/unique row identifier when selecting the nearest macro tuple.
    """
    if not set(MACRO_TRIPLE).issubset(train.columns):
        return out, {"macro_rows_repaired": 0, "macro_rows_total": 0,
                     "macro_policy_applied": "not_applicable"}
    columns = list(MACRO_TRIPLE)
    known = train[columns].drop_duplicates().to_numpy(dtype=float)
    values = out[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(known).all():
        raise ValueError("Macro tuple contains nonfinite values")
    # Scale the three dimensions so that GDP does not dominate unemployment/inflation.
    scale = train[columns].std(ddof=0).to_numpy(dtype=float)
    scale[~np.isfinite(scale) | (scale < 1e-9)] = 1.0
    distances = (((values[:, None, :] - known[None, :, :]) / scale) ** 2).sum(axis=2)
    selected = known[distances.argmin(axis=1)]
    changed = ~np.all(np.isclose(values, selected, atol=1e-9, rtol=0), axis=1)
    out = out.copy()
    out.loc[:, columns] = selected
    return out, {"macro_rows_repaired": int(changed.sum()),
                 "macro_rows_total": int(len(values)), "macro_policy_applied": "nearest_valid_train_triplet"}


def macro_constraint_violations(df: pd.DataFrame, real_train: pd.DataFrame) -> int:
    """Number of synthetic rows whose joint macroeconomic tuple is absent in TRAIN."""
    if not set(MACRO_TRIPLE).issubset(real_train.columns):
        return 0
    cols = list(MACRO_TRIPLE)
    # stable numerical tuples; data values originate from decimal CSV and are exact after projection
    allowed = set(map(tuple, np.round(real_train[cols].to_numpy(float), 9)))
    values = np.round(df[cols].to_numpy(float), 9)
    return int(sum(tuple(row) not in allowed for row in values))


def column_semantics(train: pd.DataFrame, dataset_name: str, target: str) -> dict[str, str]:
    """Dataset-wide immutable feature semantics learned from provenance, NOT test or synthetic."""
    categorical_codes = NOMINAL_INT_COLUMNS[dataset_name]
    numeric_ints = NUMERIC_INT_COLUMNS[dataset_name]
    mapping = {}
    for c in train.columns:
        if c == target:
            mapping[c] = "target"
        elif pd.api.types.is_object_dtype(train[c]) or pd.api.types.is_string_dtype(train[c]):
            mapping[c] = "categorical"
        elif c in categorical_codes:
            mapping[c] = "categorical_code"
        elif c in numeric_ints or pd.api.types.is_float_dtype(train[c]):
            mapping[c] = "numeric"
        elif pd.api.types.is_integer_dtype(train[c]):
            # Every unlisted integer is a categorical CODE until verified otherwise.
            mapping[c] = "categorical_code"
        else:
            raise TypeError(f"Unsupported type for {dataset_name}.{c}: {train[c].dtype}")
    if any(x not in train.columns for x in categorical_codes | numeric_ints):
        absent = (categorical_codes | numeric_ints) - set(train.columns)
        raise ValueError(f"Feature specification stale for {dataset_name}: {sorted(absent)}")
    return mapping


def strict_postprocess(syn: pd.DataFrame, gen_train: pd.DataFrame, target: str,
                       macro_policy: str = "joint", dataset_name: str | None = None) -> pd.DataFrame:
    """Fail on invalid categorical IDs; audit all allowed numeric/structural edits.

    'nearest numeric category code' is deliberately NOT used: code distances have
    no statistical meaning (e.g. Mother's occupation=20 vs 21). A method that
    returns invalid coded categories must be flagged, not quietly corrected.
    """
    if dataset_name is None:
        raise ValueError("dataset_name is mandatory for frozen feature semantics")
    if macro_policy not in ("joint", "clip_only"):
        raise ValueError("macro_policy must be joint or clip_only")
    if syn is None or len(syn) < 1:
        raise ValueError("Empty synthetic dataframe")
    required = gen_train.columns.tolist()
    missing = [c for c in required if c not in syn.columns]
    if missing:
        raise ValueError(f"Generator omitted columns: {missing}")
    out = syn.loc[:, required].copy().reset_index(drop=True)
    semantics = column_semantics(gen_train, dataset_name, target)
    for c in required:
        src = gen_train[c]
        vals = out[c]
        kind = semantics[c]
        if kind in ("target", "categorical_code"):
            numeric = pd.to_numeric(vals, errors="coerce")
            if numeric.isna().any() or not np.isfinite(numeric.to_numpy(float)).all():
                raise ValueError(f"Invalid numeric category/target: {c}")
            allowed = src.dropna().unique().astype(float)
            values = numeric.to_numpy(dtype=float)
            valid = np.isclose(values[:, None], allowed[None, :], rtol=0, atol=1e-6).any(axis=1)
            if not valid.all():
                raise ValueError(f"Generated unknown categorical code {c}: {(~valid).sum()} / {len(valid)}; cannot map arbitrary IDs")
            if kind == "target" and not np.isin(np.round(values).astype(int), [0, 1]).all():
                raise ValueError("Target not binary 0/1")
            out[c] = pd.Series(np.round(values).astype(int), dtype=src.dtype)
        elif kind == "numeric":
            numeric = pd.to_numeric(vals, errors="coerce")
            if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
                raise ValueError(f"Non-finite numeric column {c}")
            numeric = numeric.clip(pd.to_numeric(src).min(), pd.to_numeric(src).max())
            if pd.api.types.is_integer_dtype(src):
                numeric = numeric.round().astype(src.dtype)
            else:
                numeric = numeric.astype(float)  # GDP/Inflation NEVER rounded.
            out[c] = numeric.to_numpy()
        else:
            allowed = set(src.dropna().astype(str).str.strip().unique())
            strings = vals.astype(str).str.strip()
            invalid = ~strings.isin(allowed)
            if invalid.any():
                raise ValueError(f"Generated unseen categorical values in {c}: {strings.loc[invalid].value_counts().head(4).to_dict()}")
            out[c] = strings.to_numpy()
    if macro_policy == "joint" and dataset_name == "student_dropout":
        out, _ = repair_macro_joint(out, gen_train)
        if macro_constraint_violations(out, gen_train):
            raise AssertionError("Invalid macro triplet after repair")
    if dataset_name == "student_dropout":
        out = repair_curricular_constraints(out)
        if any(curricular_constraint_violations(out).values()):
            raise AssertionError("Curricular constraints still violated")
    return out


def curricular_constraint_violations(df: pd.DataFrame) -> dict:
    """Hard constraints verified to hold for all available real TRAIN/TEST rows."""
    if not all(f"Curricular units {sem} sem (enrolled)" in df.columns for sem in ("1st", "2nd")):
        return {}
    out = {}
    for sem in ("1st", "2nd"):
        prefix = f"Curricular units {sem} sem"
        en = df[f"{prefix} (enrolled)"]
        ap = df[f"{prefix} (approved)"]
        cr = df[f"{prefix} (credited)"]
        grade = df[f"{prefix} (grade)"]
        out[f"{sem}_approved_over_enrolled"] = int((ap > en).sum())
        out[f"{sem}_credited_over_enrolled"] = int((cr > en).sum())
        out[f"{sem}_positive_grade_without_approved"] = int(((ap == 0) & (grade > 1e-10)).sum())
    return out


def repair_curricular_constraints(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for sem in ("1st", "2nd"):
        prefix = f"Curricular units {sem} sem"
        en = out[f"{prefix} (enrolled)"]
        for fld in ("approved", "credited"):
            col = f"{prefix} ({fld})"
            out[col] = np.minimum(out[col].to_numpy(), en.to_numpy()).astype(out[col].dtype)
        ap = out[f"{prefix} (approved)"]
        g = f"{prefix} (grade)"
        out.loc[ap == 0, g] = 0.0
    return out


def domain_adjustment_audit(raw: pd.DataFrame, corrected: pd.DataFrame,
                            train: pd.DataFrame, target: str) -> dict:
    """Quantify edits by domain postprocessor; exact derived constraints are a separate audit."""
    change_count = 0
    total = 0
    changed_by_column = {}
    for c in train.columns:
        if c not in raw.columns:
            changed_by_column[c] = "MISSING"
            continue
        a = raw[c].reset_index(drop=True)
        b = corrected[c].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(train[c]):
            av = pd.to_numeric(a, errors="coerce").to_numpy(dtype=float)
            bv = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float)
            changed = ~np.isclose(av, bv, equal_nan=True)
        else:
            changed = a.astype(str).to_numpy() != b.astype(str).to_numpy()
        changed_by_column[c] = int(changed.sum())
        change_count += int(changed.sum()); total += len(changed)
    return {"adjusted_cells": change_count, "total_cells": total,
            "domain_adjustment_rate": change_count / total if total else np.nan,
            "edited_columns": json.dumps(changed_by_column, ensure_ascii=False)}


def fixed_feature_types(real_train: pd.DataFrame, target: str,
                        dataset_name: str) -> tuple[list[str], list[str]]:
    semantics = column_semantics(real_train.drop(columns=list(DERIVED), errors="ignore"), dataset_name, target)
    num, cat = [], []
    for c in real_train.columns:
        if c == target:
            continue
        # Derived fields are nominal and generated deterministically, never fit by synth.
        if c in DERIVED or semantics.get(c) != "numeric":
            cat.append(c)
        else:
            num.append(c)
    return num, cat


def train_evaluate(model_train: pd.DataFrame, real_test: pd.DataFrame,
                   feature_types: tuple[list[str], list[str]], seed: int, target: str):
    num, cat = feature_types
    X_train = model_train[num + cat].copy()
    X_test = real_test[num + cat].copy()
    y_train = model_train[target].astype(int)
    y_test = real_test[target].astype(int)
    if y_train.nunique() < 2:
        pred = np.full(len(y_test), int(y_train.iloc[0])); score = pred.astype(float)
    else:
        num_steps = Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())])
        cat_steps = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore"))])
        prep = ColumnTransformer([("num", num_steps, num), ("cat", cat_steps, cat)])
        rf = RandomForestClassifier(n_estimators=200, random_state=seed,
                                    class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=2)
        pipe = Pipeline([("preprocess", prep), ("clf", rf)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        score = pipe.predict_proba(X_test)[:, list(pipe.named_steps["clf"].classes_).index(1)]
    metrics = {"accuracy": accuracy_score(y_test, pred),
               "precision": precision_score(y_test, pred, zero_division=0),
               "recall": recall_score(y_test, pred, zero_division=0),
               "f1": f1_score(y_test, pred, zero_division=0),
               "auroc": roc_auc_score(y_test, score) if y_test.nunique() > 1 else np.nan}
    return {k: float(v) for k, v in metrics.items()}, np.asarray(pred), np.asarray(score)


def fairness_and_groups(test: pd.DataFrame, predictions: np.ndarray,
                        group_cols: tuple[str, ...], min_group_size: int,
                        min_group_positive: int = REQUIRED_MARKER_POSITIVES,
                        min_group_negative: int = REQUIRED_MARKER_NEGATIVES):
    """Both the old size-based gap and a minimum-class-support sensitivity gap.

    IMPORTANT: lower measured WGD is not automatically fair if predictions
    collapsed to the majority class or a group has only a few positives.
    """
    groups = test[list(group_cols)].astype(str).agg(" × ".join, axis=1)
    y = test["Probability"].astype(int).to_numpy()
    pred = np.asarray(predictions).astype(int)
    rows = []
    for g in sorted(groups.unique()):
        mask = (groups.to_numpy() == g)
        yt, yp = y[mask], pred[mask]
        tp = int(((yt == 1) & (yp == 1)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        positive, negative = tp + fn, tn + fp
        eligible_size = int(mask.sum()) >= min_group_size
        eligible_support = eligible_size and positive >= min_group_positive and negative >= min_group_negative
        rows.append({"group": g, "n": int(mask.sum()), "n_positive": positive, "n_negative": negative,
                     "TP": tp, "FP": fp, "TN": tn, "FN": fn,
                     "TPR": tp / positive if positive else np.nan,
                     "FPR": fp / negative if negative else np.nan,
                     "selection_rate": float((yp == 1).mean()),
                     "included_in_gap": bool(eligible_size),
                     "enough_class_support": bool(eligible_support),
                     "low_support_warning": bool(not eligible_support)})
    detail = pd.DataFrame(rows)
    by_size = detail.loc[detail["included_in_gap"]]
    by_support = detail.loc[detail["enough_class_support"]]
    def gap(df: pd.DataFrame, column: str) -> float:
        v = df[column].dropna().to_numpy(dtype=float)
        return float(v.max() - v.min()) if len(v) >= 2 else float("nan")
    dp, tpr, fpr = [gap(by_size, c) for c in ("selection_rate", "TPR", "FPR")]
    tpr_reliable = gap(by_support, "TPR")
    eo_reliable = gap(by_support, "FPR")
    eo = float(np.nanmax([tpr, fpr])) if np.isfinite(tpr) or np.isfinite(fpr) else np.nan
    eo_rel = float(np.nanmax([tpr_reliable, eo_reliable])) if np.isfinite(tpr_reliable) or np.isfinite(eo_reliable) else np.nan
    metrics = {"dp_diff": dp, "equal_opp_diff": tpr, "equalized_odds_diff": eo,
               "worst_group_disparity": tpr,
               "wgd_support_filtered": tpr_reliable, "dp_support_filtered": gap(by_support,"selection_rate"),
               "eodds_support_filtered": eo_rel,
               "n_groups_used": len(by_size), "n_groups_reliable": len(by_support),
               "n_groups_total": len(detail), "low_support_groups": int((~detail["enough_class_support"]).sum()),
               "min_positive_in_used_group": int(by_size["n_positive"].min()) if len(by_size) else 0,
               "min_negative_in_used_group": int(by_size["n_negative"].min()) if len(by_size) else 0,
               "positive_prediction_rate": float((pred == 1).mean()),
               "overall_tpr": float(((pred==1)&(y==1)).sum()/(y==1).sum()) if (y==1).sum() else np.nan,
               "min_group_size": min_group_size, "min_group_positive": min_group_positive,
               "min_group_negative": min_group_negative}
    # WGD == equal_opportunity_gap by definition (do NOT count as two independent metrics).
    return metrics, rows


def conditional_bootstrap(test: pd.DataFrame, pred: np.ndarray, score: np.ndarray,
                          group_cols: tuple[str,...], min_group_size: int,
                          min_positive: int, min_negative: int, repetitions: int, seed: int) -> dict:
    """Optional stratified test-set bootstrap; conditional on fitted classifier.

    For intervals over generator-training randomness, use the across-seed results
    separately; bootstrap cannot replace independent generator runs.
    """
    if repetitions <= 0:
        return {}
    y = test["Probability"].astype(int).to_numpy()
    g = test[list(group_cols)].astype(str).agg(" × ".join, axis=1).to_numpy()
    strata = [np.where((g == k) & (y == v))[0] for k in np.unique(g) for v in (0, 1)]
    strata = [a for a in strata if len(a)]
    rng = np.random.default_rng(seed + 9393)
    vals = {"f1": [], "auroc": [], "wgd": []}
    for _ in range(repetitions):
        idx = np.concatenate([rng.choice(a, len(a), replace=True) for a in strata]); rng.shuffle(idx)
        yy, pp, ss = y[idx], np.asarray(pred)[idx], np.asarray(score)[idx]
        vals["f1"].append(float(f1_score(yy, pp, zero_division=0)))
        vals["auroc"].append(float(roc_auc_score(yy, ss)) if len(np.unique(yy)) > 1 else np.nan)
        f, _ = fairness_and_groups(test.iloc[idx], pp, group_cols,
                                   min_group_size, min_positive, min_negative)
        vals["wgd"].append(f["worst_group_disparity"])
    out = {"bootstrap_reps": repetitions, "bootstrap_design": "stratified_test_group_by_label_conditional_on_fit"}
    for metric, seq in vals.items():
        finite = np.array(seq, dtype=float)
        finite = finite[np.isfinite(finite)]
        out[f"{metric}_ci025"] = float(np.quantile(finite, .025)) if len(finite) else np.nan
        out[f"{metric}_ci975"] = float(np.quantile(finite, .975)) if len(finite) else np.nan
    return out


def fidelity(real_train: pd.DataFrame, synth: pd.DataFrame, target: str, dataset_name: str) -> dict:
    num, cat = fixed_feature_types(real_train, target, dataset_name)
    ks = [ks_2samp(pd.to_numeric(real_train[c]), pd.to_numeric(synth[c])).statistic for c in num]
    tvds = []
    for c in cat + [target]:
        a = real_train[c].astype(str).value_counts(normalize=True)
        b = synth[c].astype(str).value_counts(normalize=True)
        tvds.append(0.5 * float(sum(abs(a.get(x, 0) - b.get(x, 0)) for x in a.index.union(b.index))))
    corr = np.nan
    if len(num) > 1:
        a, b = real_train[num].corr().fillna(0), synth[num].corr().fillna(0)
        corr = float(np.mean(np.abs(a.to_numpy() - b.to_numpy())))
    keys = real_train.columns.tolist()
    real_hash = set(map(tuple, real_train[keys].astype(str).itertuples(index=False, name=None)))
    matched = sum(tuple(x) in real_hash for x in synth[keys].astype(str).itertuples(index=False, name=None))
    return {"numeric_ks_mean": float(np.mean(ks)) if ks else np.nan,
            "categorical_tvd_mean": float(np.mean(tvds)) if tvds else np.nan,
            "correlation_distance": corr,
            "exact_train_duplicate_rate": matched / len(synth),
            "synthetic_unique_rate": len(synth.drop_duplicates()) / len(synth),
            "postprocessed_per_column_domain_invalid_rate": 0.0}  # domain enforced; report raw edits separately


def install_versions() -> dict:
    names = ("python", "numpy", "pandas", "scikit-learn", "scipy", "sdv", "torch", "tabfairgan", "openai")
    d = {"python": platform.python_version(), "platform": platform.platform()}
    for name in names[1:]:
        try: d[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: d[name] = "not_installed"
    return d


def generate_sdv(method: str, train: pd.DataFrame, n: int, seed: int, dataset_name: str, args):
    try:
        from sdv.single_table import GaussianCopulaSynthesizer, CTGANSynthesizer, TVAESynthesizer, CopulaGANSynthesizer
        try:
            from sdv.metadata import SingleTableMetadata
            md = SingleTableMetadata()
            md.detect_from_dataframe(data=train)
        except ImportError:
            from sdv.metadata import Metadata
            md = Metadata.detect_from_dataframe(data=train, table_name="data")
    except ImportError as ex:
        raise RuntimeError("Thiếu SDV. Cài: python -m pip install -r requirements_free.txt") from ex
    # Explicit metadata prevents high-cardinality categorical codes (occupations,
    # qualifications etc.) from being modeled as continuous integers.
    kinds = column_semantics(train, dataset_name, "Probability")
    for c, kind in kinds.items():
        sdtype = "categorical" if kind in ("target", "categorical", "categorical_code") else "numerical"
        try:
            md.update_column(column_name=c, sdtype=sdtype)
        except TypeError as exc:
            raise RuntimeError(f"Metadata update incompatible with installed SDV for {c}; pin the documented SDV release") from exc
    set_seed(seed)
    if args.max_gan_train_rows > 0 and len(train) > args.max_gan_train_rows:
        fit = train.sample(n=args.max_gan_train_rows, random_state=seed).reset_index(drop=True)
    else:
        fit = train.copy()
    if method == "GAUSSIAN_COPULA": synth = GaussianCopulaSynthesizer(md)
    elif method == "CTGAN": synth = CTGANSynthesizer(md, epochs=args.gan_epochs, verbose=False)
    elif method == "COPULA_GAN": synth = CopulaGANSynthesizer(md, epochs=args.gan_epochs, verbose=False)
    elif method == "TVAE": synth = TVAESynthesizer(md, epochs=args.gan_epochs, verbose=False)
    else: raise ValueError(method)
    synth.fit(fit)
    # SDV defaults to a fixed internal sampling seed (73251). A global numpy
    # seed alone does not provide independent GaussianCopula draws across seeds.
    # The _set_random_state method is non-public; pin SDV version and test it.
    if not hasattr(synth, "_set_random_state"):
        raise RuntimeError("SDV does not expose _set_random_state; cannot guarantee distinct seeds")
    try:
        synth._set_random_state(seed)
    except Exception as ex:
        raise RuntimeError(f"Could not seed SDV sampler for {method}: {ex}") from ex
    sampled = synth.sample(num_rows=n)
    return sampled, {"train_rows_used": len(fit), "generator": "SDV",
                     "sampling_seed": seed, "sampling_seed_rule": SDV_SEED_RULE_VERSION,
                     "metadata_sdtypes": {c: ("categorical" if k != "numeric" else "numerical") for c, k in kinds.items()},
                     "api_calls": 0}


def prepare_tabfairgan_input(train: pd.DataFrame, dataset_name: str, target: str = "Probability") -> tuple[pd.DataFrame, list[str]]:
    """Encode nominal integer IDs and binary target as OBJECT strings for TabFairGAN 0.1.0.

    TabFairGAN classifies pandas int/float columns as continuous QuantileTransformer
    variables; only object columns receive OneHotEncoder. This is a *generator input*
    encoding, NOT a rescaling of protected attributes and NOT a repair of invalid IDs.
    Values are restored to their original dtypes by strict_postprocess after sampling.
    """
    kinds = column_semantics(train, dataset_name, target)
    out = train.copy()
    changed = []
    for col, kind in kinds.items():
        if kind in ("target", "categorical_code"):
            values = pd.to_numeric(out[col], errors="coerce")
            if values.isna().any() or not np.isfinite(values.to_numpy(float)).all():
                raise ValueError(f"Invalid coded categorical input for TabFairGAN: {col}")
            # Train labels and coded groups are nominal states, not continuous quantities.
            # Preserve their exact TRAIN-observed values by one-hot modeling.
            out[col] = out[col].map(str).astype(object)
            changed.append(col)
        elif kind == "categorical":
            out[col] = out[col].astype(str).astype(object)
        else:
            # Numerical columns stay numeric. GDP/Inflation are float; age/credits
            # remain numeric even when their source representation is int.
            out[col] = pd.to_numeric(out[col], errors="raise")
    if not all(pd.api.types.is_object_dtype(out[c]) for c in changed):
        raise AssertionError("TabFairGAN nominal encoding failed")
    return out, changed


def generate_tabfairgan(train: pd.DataFrame, n: int, seed: int, args, dataset_name: str | None = None):
    if dataset_name is None:
        raise ValueError("dataset_name required to encode TabFairGAN categorical columns")
    try:
        from tabfairgan import TFG
    except ImportError as ex:
        raise RuntimeError("Thiếu tabfairgan 0.1.0. Cài pip install -r requirements_tabfairgan.txt") from ex
    set_seed(seed)
    device = args.device
    if device == "auto":
        import torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    fit, changed_cols = prepare_tabfairgan_input(train, dataset_name)
    # No fairness_config -> this is the UNCONSTRAINED reference generator.
    # Strings are modeled as one-hot categories by TabFairGAN rather than floats.
    model = TFG(fit, epochs=args.tabfairgan_epochs,
                batch_size=args.tabfairgan_batch_size, device=device)
    model.train()
    raw = model.generate_fake_df(num_rows=n)
    # Restore only the column order; strict_postprocess validates EVERY category
    # against train and converts numeric-coded categories to original dtype.
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("TabFairGAN did not produce a DataFrame")
    missing = [c for c in train.columns if c not in raw.columns]
    if missing:
        raise RuntimeError(f"TabFairGAN omitted generator columns: {missing}")
    return raw.loc[:, train.columns].copy(), {
        "train_rows_used": len(train), "generator": "TabFairGAN-no-fairness",
        "categorical_encoding": "object_string_onehot_v5_1",
        "encoded_nominal_columns": changed_cols,
        "api_calls": 0}


def llm_schema(train: pd.DataFrame, dataset_name: str, target: str) -> dict:
    """Constrain categorical strings/codes to TRAIN-observed levels at API level."""
    semantics = column_semantics(train, dataset_name, target)
    props = {}
    for c in train.columns:
        node = {"type": "string"}
        if semantics[c] != "numeric":
            node["enum"] = sorted(train[c].astype(str).unique().tolist())
        props[c] = node
    columns = train.columns.tolist()
    return {"type": "object", "additionalProperties": False,
            "properties": {"rows": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": props, "required": columns}}},
            "required": ["rows"]}


def llm_prompt(gen_train: pd.DataFrame, eval_train: pd.DataFrame, cfg: Dataset,
               fair: bool, n: int, seed: int, batch_id: int, args) -> str:
    schema = []
    meanings = column_semantics(gen_train, cfg.name, cfg.target)
    for c in gen_train.columns:
        x = gen_train[c]
        if meanings[c] != "numeric":
            # Numeric coded categories can have >20 levels (occupations, qualifications).
            # Always supply the exact TRAIN-observed domain, not misleading numeric min/max.
            description = "categorical; EXACT allowed: " + ", ".join(sorted(x.astype(str).unique().tolist()))
        else:
            description = f"numeric quantity; min={x.min()}, max={x.max()}, mean={x.mean():.4f}"
        schema.append(f"{c}: {description}")
    ex = gen_train.sample(n=min(args.llm_context_examples, len(gen_train)), random_state=seed + batch_id)
    fair_note = ""
    if fair:
        temp = eval_train.copy()
        group_series = temp[list(cfg.group)].astype(str).agg(" × ".join, axis=1)
        dist = (pd.DataFrame({"group": group_series, "target": temp[cfg.target]})
                  .groupby("group")["target"].agg(["size", "mean"]).round(4))
        note = dist.to_dict(orient="index")
        fair_note = ("Fairness-aware objective: reduce amplification of TPR disparities across "
                     f"the evaluation intersection groups {list(cfg.group)} without destroying "
                     "predictive feature-target dependencies. Preserve plausible marginal distributions. "
                     f"Group reference: {json.dumps(note, ensure_ascii=False)}. ")
        if cfg.name == "student_performance":
            fair_note += ("The parent_edu_group is NOT an output field. It is ALWAYS "
                          "calculated AFTER generation as low if Medu+Fedu<=3, mid if 4..6, high if >=7. "
                          "Use sex, Medu, Fedu and label to reflect the fairness objective. ")
    return (f"Generate EXACTLY {n} synthetic EDUCATION tabular records for {cfg.name}. "
            "Output a single JSON object with a 'rows' array containing exactly the requested number. "
            "Each row must have EVERY listed field, as strings, with no extra fields. "
            "Preserve feature/label associations, realistic distributions and structural validity. "
            "Never copy example rows verbatim. No commentary. "
            f"{fair_note}\n"
            f"Target label: {cfg.target}; approximate real train positive rate: {eval_train[cfg.target].mean():.4f}\n"
            f"Schema:\n" + "\n".join(schema) + "\n"
            f"Example rows (for style, do NOT duplicate): {ex.astype(str).to_dict(orient='records')}\n"
            f"Batch identifier {seed}-{batch_id}; columns exactly: {gen_train.columns.tolist()}")


def llm_once(client, gen_train: pd.DataFrame, eval_train: pd.DataFrame, cfg: Dataset,
             fair: bool, n: int, seed: int, batch_id: int, args):
    prompt = llm_prompt(gen_train, eval_train, cfg, fair, n, seed, batch_id, args)
    all_columns = gen_train.columns.tolist()
    total = {"input_tokens": 0, "output_tokens": 0, "api_calls": 0}
    for attempt in range(args.llm_retries + 1):
        try:
            response = client.chat.completions.create(
                model=args.llm_model,
                messages=[{"role": "system", "content": "Return synthetic rows in the requested structured JSON schema."},
                          {"role": "user", "content": prompt}],
                response_format={"type": "json_schema", "json_schema": {
                    "name": "fair_edu_synthetic_rows", "strict": True,
                    "schema": llm_schema(gen_train, cfg.name, cfg.target)}},
                temperature=args.llm_temperature,
                max_tokens=args.llm_max_output_tokens,
            )
            total["api_calls"] += 1
            usage = getattr(response, "usage", None)
            if usage:
                total["input_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
                total["output_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
            obj = json.loads(response.choices[0].message.content or "{}")
            rows = obj.get("rows")
            if not isinstance(rows, list) or len(rows) < n:
                raise ValueError(f"JSON had {len(rows) if isinstance(rows, list) else 0} / {n} rows")
            df_raw = pd.DataFrame(rows[:n])
            # Validate now, but preserve raw values for later domain-adjustment audits.
            _ = strict_postprocess(df_raw, gen_train, cfg.target, args.macro_policy, cfg.name)
            if len(df_raw) != n:
                raise ValueError("Unexpected row count")
            return df_raw, total
        except Exception as exc:
            if attempt == args.llm_retries:
                raise RuntimeError(f"LLM batch {batch_id} failed after retries: {exc}") from exc
            time.sleep(min(30.0, 2.0 * (2 ** attempt)))
    raise RuntimeError("Unreachable")


def generate_llm(gen_train: pd.DataFrame, eval_train: pd.DataFrame,
                 cfg: Dataset, method: str, n_rows: int, seed: int, args,
                 work_dir: Path, signature: str):
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("Chưa cài OpenAI SDK: pip install -r requirements_llm_optional.txt") from e
    key = os.environ.get(args.llm_api_key_env, "").strip()
    if not key:
        raise RuntimeError(f"Thiếu biến môi trường {args.llm_api_key_env}; không gọi API.")
    client = OpenAI(api_key=key, base_url=args.llm_base_url,
                    timeout=args.llm_timeout, max_retries=1)
    batch_dir = work_dir / "llm_batches"
    batch_dir.mkdir(parents=True, exist_ok=True)
    batch_size = args.llm_batch_size
    if getattr(args, "llm_batch_size_map", ""):
        sizes = dict(pair.strip().split("=", 1) for pair in args.llm_batch_size_map.split(","))
        if cfg.name in sizes:
            batch_size = int(sizes[cfg.name])
            if batch_size < 1: raise ValueError("LLM batch size must be positive")
    num_batches = int(math.ceil(n_rows / batch_size))
    records = {}
    for batch_id in range(num_batches):
        out = batch_dir / f"batch_{batch_id:05d}.csv"
        meta = batch_dir / f"batch_{batch_id:05d}.json"
        expected = min(batch_size, n_rows - batch_id * batch_size)
        if out.exists() and meta.exists():
            info = json.loads(meta.read_text(encoding="utf-8"))
            if info.get("signature") != signature or info.get("data_sha256") != sha256_file(out) or info.get("expected_rows") != expected:
                raise RuntimeError(f"Unsafe LLM batch checkpoint: {out}")
            continue
        records[batch_id] = expected
    print(f"    LLM pending batches: {len(records)} / {num_batches}; concurrency {args.llm_parallel}", flush=True)
    if records:
        with ThreadPoolExecutor(max_workers=args.llm_parallel) as pool:
            futures = {pool.submit(llm_once, client, gen_train, eval_train, cfg,
                                   method == "LLM_EXT_FAIR", expected, seed, batch_id, args): batch_id
                       for batch_id, expected in records.items()}
            for fut in as_completed(futures):
                batch_id = futures[fut]
                df, usage = fut.result()  # Failed batch raises; checkpointed successes remain for resume.
                p = batch_dir / f"batch_{batch_id:05d}.csv"
                save_csv(p, df)
                write_json(p.with_suffix(".json"),
                           {"signature": signature, "expected_rows": records[batch_id],
                            "data_sha256": sha256_file(p), **usage})
    pieces, counts = [], []
    for batch_id in range(num_batches):
        file = batch_dir / f"batch_{batch_id:05d}.csv"
        info = json.loads(file.with_suffix(".json").read_text(encoding="utf-8"))
        if info.get("signature") != signature or sha256_file(file) != info.get("data_sha256"):
            raise RuntimeError(f"Invalid batch checkpoint {file}")
        raw_piece = pd.read_csv(file)
        _ = strict_postprocess(raw_piece, gen_train, cfg.target, args.macro_policy, cfg.name)
        pieces.append(raw_piece)
        counts.append(info)
    result = pd.concat(pieces, ignore_index=True)
    if len(result) != n_rows:
        raise RuntimeError(f"Expected {n_rows}, got {len(result)}; refuses padding with real rows")
    summed = {k: sum(int(x.get(k, 0)) for x in counts) for k in ("input_tokens", "output_tokens", "api_calls")}
    summed["generator"] = "OpenAI Structured Outputs"
    summed["train_rows_used"] = len(gen_train)
    summed["estimated_cost_usd"] = (
        (summed["input_tokens"] * args.llm_input_price_per_million +
         summed["output_tokens"] * args.llm_output_price_per_million) / 1e6
        if args.llm_input_price_per_million > 0 and args.llm_output_price_per_million > 0
        else None)  # No invented $0 when provider prices were not configured.
    return result, summed


def use_previous_raw(prior_root: Path, cfg: Dataset, method: str, seed: int,
                     expected_rows: int, hashes: dict, args) -> tuple[pd.DataFrame, dict]:
    """Optional fast path: reuse verified legacy raw generator output, then reprocess under v5.2.

    Not enabled for GaussianCopula (old SDV samples may share a fixed seed).
    This never imports old postprocessed synthetic_base data.
    """
    if method not in ("CTGAN", "COPULA_GAN", "TVAE"):
        raise ValueError("Legacy raw reuse is restricted to audited CTGAN/COPULA_GAN/TVAE checkpoints")
    folder = prior_root / "checkpoints" / cfg.name / method / f"seed{seed}"
    old_manifest = json.loads((folder / "checkpoint.json").read_text(encoding="utf-8"))
    old_spec = old_manifest.get("specification", {})
    for k, value in {"dataset": cfg.name, "method": method, "seed": seed,
                     "n_rows": expected_rows, "files": hashes}.items():
        if old_spec.get(k) != value:
            raise RuntimeError(f"Legacy raw checkpoint incompatible: {folder}, key={k}")
    if method in SDV_METHODS:
        if old_spec.get("gan_epochs") != args.gan_epochs or old_spec.get("max_gan_train_rows") != args.max_gan_train_rows:
            raise RuntimeError("Different GAN epochs/train-size compared with old raw")
    if method == "TABFAIRGAN":
        if old_spec.get("tabfairgan_epochs") != args.tabfairgan_epochs or old_spec.get("tabfairgan_batch_size") != args.tabfairgan_batch_size:
            raise RuntimeError("Different TabFairGAN configuration compared with old raw")
    raw_path = folder / "synthetic_generated_raw.csv"
    old_raw_meta = json.loads((folder / "synthetic_generated_raw.json").read_text(encoding="utf-8"))
    if old_raw_meta.get("signature") != old_manifest.get("signature") or old_raw_meta.get("sha256") != sha256_file(raw_path):
        raise RuntimeError("Prior raw file failed SHA256/signature verification")
    df = pd.read_csv(raw_path)
    if len(df) != expected_rows:
        raise RuntimeError(f"Prior raw has {len(df)} rows, expected {expected_rows}")
    meta = dict(old_raw_meta.get("generation_meta", {}))
    meta.update({"raw_reused_from": str(raw_path), "raw_reused_sha256": sha256_file(raw_path),
                 "warning": "audited legacy raw reuse; generator NOT retrained in this run"})
    return df, meta


def method_signature(cfg: Dataset, method: str, seed: int, n_rows: int,
                    hashes: dict, args) -> tuple[str, dict]:
    settings = {"version": VERSION, "postprocess_rule_version": POSTPROCESS_RULE_VERSION,
                "macro_policy": args.macro_policy,
                "min_group_size": args.min_group_size,
                "bootstrap_reps": args.bootstrap_reps,
                "min_group_positive": args.min_group_positive,
                "min_group_negative": args.min_group_negative,
                "sampling_seed_rule_version": SDV_SEED_RULE_VERSION, "dataset": cfg.name, "method": method, "seed": seed,
                "n_rows": n_rows, "files": hashes, "group": list(cfg.group),
                "fairness_rule": FAIRNESS_RULE if cfg.name == "student_performance" else cfg.group,
                "generation_schema": "RAW_ONLY_25_PERFORMANCE_NO_DERIVED", "type_rule_version": TYPE_RULE_VERSION,
                "code_sha256": sha256_file(Path(__file__).resolve()),
                "raw_reuse_dir": str(Path(args.reuse_raw_from).resolve()) if args.reuse_raw_from and method in ("CTGAN", "COPULA_GAN", "TVAE") else ""}
    dependencies = ("sdv", "torch", "numpy", "pandas") if method in SDV_METHODS else ("tabfairgan", "torch", "numpy", "pandas") if method == "TABFAIRGAN" else ("openai", "numpy", "pandas")
    settings["generator_library_versions"] = {lib: install_versions().get(lib) for lib in dependencies}
    if method in SDV_METHODS:
        settings.update({"gan_epochs": args.gan_epochs, "max_gan_train_rows": args.max_gan_train_rows})
    elif method == "TABFAIRGAN":
        settings.update({"tabfairgan_epochs": args.tabfairgan_epochs,
                         "tabfairgan_batch_size": args.tabfairgan_batch_size, "device": args.device,
                         "tabfairgan_categorical_encoding": "object_string_onehot_v5_1"})
    elif method in LLM_METHODS:
        settings.update({"llm_base_url": args.llm_base_url, "llm_model": args.llm_model,
                         "llm_temperature": args.llm_temperature, "llm_batch_size": args.llm_batch_size,
                         "llm_context_examples": args.llm_context_examples,
                         "llm_max_categories": args.llm_max_categories,
                         "llm_max_output_tokens": args.llm_max_output_tokens,
                         "llm_retries": args.llm_retries,
                         "llm_parallel": args.llm_parallel,
                         "llm_prompt_version": "fair_explicit_parent_edu_rule_v5"})
    return json_hash(settings), settings


def summary_table(records: list[dict], metrics: list[str], groups: list[str]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    available = [m for m in metrics if m in df]
    if not available:
        return pd.DataFrame()
    return df.groupby(groups, dropna=False)[available].agg(["mean", "std", "count"]).reset_index().pipe(
        lambda d: d.set_axis(["_".join(x).rstrip("_") if isinstance(x, tuple) else x for x in d.columns], axis=1))


def export_results(out_dir: Path, rows: dict[str, list[dict]]) -> None:
    for name, vals in rows.items():
        if vals:
            save_csv(out_dir / f"{name}.csv", pd.DataFrame(vals))
    summary_specs = {
        "RQ1_utility_summary": ("RQ1_utility_detail", ["accuracy", "precision", "recall", "f1", "auroc"]),
        "RQ2_fairness_summary": ("RQ2_fairness_detail", ["dp_diff", "equal_opp_diff", "equalized_odds_diff", "worst_group_disparity",
                                                 "wgd_support_filtered", "positive_prediction_rate", "low_support_groups"]),
        "fidelity_summary": ("fidelity_detail", ["numeric_ks_mean", "categorical_tvd_mean", "correlation_distance", "exact_train_duplicate_rate", "synthetic_unique_rate"]),
    }
    for out, (source, columns) in summary_specs.items():
        if rows.get(source):
            sm = summary_table(rows[source], columns, ["dataset", "method"])
            save_csv(out_dir / f"{out}.csv", sm)
    if rows.get("RQ1_utility_detail") and rows.get("RQ2_fairness_detail"):
        util = pd.DataFrame(rows["RQ1_utility_detail"])
        fair = pd.DataFrame(rows["RQ2_fairness_detail"])
        merged = util[["dataset", "method", "seed", "f1", "auroc"]].merge(
            fair[["dataset", "method", "seed", "worst_group_disparity"]],
            on=["dataset", "method", "seed"], validate="one_to_one")
        save_csv(out_dir / "RQ3_utility_fairness_pairs.csv", merged)
        # Cross-seed stability is descriptive with 3 seeds; not significance testing.
        stability = summary_table(merged.to_dict(orient="records"),
                                  ["f1", "auroc", "worst_group_disparity"], ["dataset", "method"])
        save_csv(out_dir / "RQ4_stability_summary.csv", stability)
        # RQ3 pairwise comparisons at MATCHED seed/dataset, not macro-only differences.
        all_pairs = []
        for baseline in ("CTGAN", "LLM_EXT"):
            ref = merged[merged["method"] == baseline].set_index(["dataset", "seed"])
            if ref.empty:
                continue
            for _, x in merged[merged["method"] != baseline].iterrows():
                key = (x["dataset"], x["seed"])
                if key not in ref.index:
                    continue
                refrow = ref.loc[key]
                if isinstance(refrow, pd.DataFrame):
                    raise ValueError(f"Duplicate baseline key {key}")
                df1 = float(x["f1"] - refrow["f1"])
                dwgd = float(x["worst_group_disparity"] - refrow["worst_group_disparity"])
                if not np.isfinite(df1) or not np.isfinite(dwgd):
                    category = "UNDEFINED"
                elif df1 > 0 and dwgd < 0:
                    category = "WIN_WIN"
                elif df1 > 0 and dwgd >= 0:
                    category = "UTILITY_GAIN_FAIRNESS_COST"
                elif df1 <= 0 and dwgd < 0:
                    category = "FAIRNESS_GAIN_UTILITY_COST"
                else:
                    category = "LOSE_LOSE"
                all_pairs.append({"dataset": x["dataset"], "method": x["method"], "seed": x["seed"],
                                  "baseline": baseline, "delta_f1": df1, "delta_wgd": dwgd,
                                  "category": category})
        if all_pairs:
            save_csv(out_dir / "RQ3_tradeoff_detail.csv", pd.DataFrame(all_pairs))
            save_csv(out_dir / "RQ3_tradeoff_summary.csv", summary_table(
                all_pairs, ["delta_f1", "delta_wgd"], ["dataset", "method", "baseline"]))
        # Macro means across dataset means (equal dataset weighting).
        per_ds = merged.groupby(["dataset", "method"], as_index=False)[
            ["f1", "auroc", "worst_group_disparity"]].mean()
        macro = per_ds.groupby("method", as_index=False).agg(
            macro_f1=("f1", "mean"), macro_auroc=("auroc", "mean"),
            macro_wgd=("worst_group_disparity", "mean"), n_datasets=("dataset", "nunique"))
        save_csv(out_dir / "macro_summary.csv", macro)


def check_api(args):
    from openai import OpenAI
    key = os.getenv(args.llm_api_key_env, "")
    if not key:
        raise ValueError(f"Missing {args.llm_api_key_env}")
    client = OpenAI(api_key=key, base_url=args.llm_base_url, timeout=args.llm_timeout)
    r = client.chat.completions.create(model=args.llm_model,
                                      messages=[{"role": "user", "content": "Reply with OK only"}], max_tokens=15)
    print(f"API connection success: {(r.choices[0].message.content or '').strip()}")


def run(args):
    if args.check_api:
        if not args.confirm_paid_api:
            raise RuntimeError("API check can incur charges: specify --confirm_paid_api")
        check_api(args)
        return
    if args.stage == "validate":
        for cfg in DATASETS.values():
            gen, train, test, hashes = read_data(Path(args.data_dir), cfg)
            print(cfg.name, f"train={len(train)} test={len(test)} input_columns={len(gen.columns)}",
                  f"groups={cfg.group}", f"sha={hashes['train_sha256'][:12]}")
            if cfg.name == "student_performance":
                assert not set(DERIVED).intersection(gen.columns)
                assert constraint_violations(train, cfg.name) == {"age_group_mismatch": 0, "parent_edu_group_mismatch": 0}
        print("All dataset input checks passed. No API or GAN used.")
        return
    methods = args.methods.strip().upper().split(",") if args.methods.strip() else (
        list(FREE_METHODS) if args.stage == "free" else list(LLM_METHODS) if args.stage == "llm" else list(ALL_METHODS))
    methods = [x.strip() for x in methods]
    if any(x not in ALL_METHODS for x in methods):
        raise ValueError(f"Unknown methods: {methods}. Available: {ALL_METHODS}")
    if args.stage == "free" and any(x in LLM_METHODS for x in methods):
        raise ValueError("Stage free explicitly blocks ALL LLM calls. Use --stage llm separately.")
    if args.stage == "llm" and any(x not in LLM_METHODS for x in methods):
        raise ValueError("Stage llm accepts only LLM_EXT,LLM_EXT_FAIR")
    if any(x in LLM_METHODS for x in methods) and not args.confirm_paid_api:
        raise RuntimeError("LLM API calls may incur costs. Require --confirm_paid_api to run.")
    selected = [x.strip() for x in args.datasets.split(",")]
    if any(x not in DATASETS for x in selected):
        raise ValueError("Unknown dataset in --datasets")
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Seeds must be unique and nonempty")
    if args.min_group_size < 1 or args.min_group_positive < 1 or args.min_group_negative < 1:
        raise ValueError("All minimum group support thresholds must be positive")
    if args.bootstrap_reps < 0:
        raise ValueError("Bootstrap repetitions cannot be negative")
    if args.reuse_raw_from and args.stage != "free":
        raise ValueError("--reuse_raw_from can only be used in --stage free")
    # The raw-reuse option is filtered per-method below. Gaussian Copula must
    # always resample with the new seed rule, but its presence must NOT block
    # selective audited reuse for CTGAN/COPULA_GAN/TVAE within the same run.
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_meta = {"version": VERSION, "stage": args.stage, "methods": methods,
                "datasets": selected, "seeds": seeds,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "versions": install_versions(), "code_sha256": sha256_file(Path(__file__).resolve()), "args": vars(args)}
    # No API keys are present in args: record env var name only.
    existing_run = out_dir / "run_manifest.json"
    if existing_run.exists():
        old_run = json.loads(existing_run.read_text(encoding="utf-8"))
        for key in ("version", "stage", "methods", "datasets", "seeds", "args", "code_sha256"):
            if old_run.get(key) != run_meta.get(key):
                raise RuntimeError(f"OUTPUT DIRECTORY CONFIG CONFLICT ({key}): {out_dir}; use a NEW --output_dir")
    else:
        write_json(existing_run, run_meta)
    rows = {x: [] for x in ("dataset_meta", "RQ1_utility_detail", "RQ2_fairness_detail",
                           "fairness_group_detail", "fidelity_detail", "runtime_detail",
                           "api_usage_detail", "constraint_audit", "completeness", "errors", "seed_diversity")}
    outputs_saved = 0
    for name in selected:
        cfg = DATASETS[name]
        gen_train, real_train, test, hashes = read_data(Path(args.data_dir), cfg)
        n_rows = args.synthetic_rows if args.synthetic_rows else len(gen_train)
        if args.rows_per_dataset and args.synthetic_rows == 0:
            mapping = dict(x.strip().split("=") for x in args.rows_per_dataset.split(","))
            if cfg.name in mapping: n_rows = int(mapping[cfg.name])
        if n_rows < 1: raise ValueError("Synthetic rows must be positive")
        feature_types = fixed_feature_types(real_train, cfg.target, cfg.name)
        print(f"\nDATASET={name} train={len(gen_train)} test={len(test)} synthetic={n_rows} group={' × '.join(cfg.group)}", flush=True)
        rows["dataset_meta"].append({"dataset": name, "train_rows": len(gen_train),
                                     "test_rows": len(test), "generation_columns": len(gen_train.columns),
                                     "classifier_columns": len(real_train.columns)-1,
                                     "intersection": " × ".join(cfg.group), "synthetic_rows": n_rows,
                                     "type_rule_version": TYPE_RULE_VERSION,
                                     "numeric_features": json.dumps(feature_types[0], ensure_ascii=False),
                                     "categorical_features": json.dumps(feature_types[1], ensure_ascii=False),
                                     **hashes})
        for seed in seeds:
            # Baseline always uses the identical feature-type schema and classifier parameters.
            t0 = time.monotonic()
            met, pred, score = train_evaluate(real_train, test, feature_types, seed, cfg.target)
            fair, groups = fairness_and_groups(test, pred, cfg.group, args.min_group_size,
                                             args.min_group_positive, args.min_group_negative)
            item = {"dataset": name, "method": "REAL_BASELINE", "seed": seed}
            met["bootstrap_seed"] = seed
            ci = conditional_bootstrap(test, pred, score, cfg.group,
                     args.min_group_size, args.min_group_positive, args.min_group_negative,
                     args.bootstrap_reps, seed)
            rows["RQ1_utility_detail"].append({**item, **met, **{k:v for k,v in ci.items() if k.startswith(("f1_", "auroc_", "bootstrap_"))}})
            rows["RQ2_fairness_detail"].append({**item, **fair, "intersection": " × ".join(cfg.group),
                **{k:v for k,v in ci.items() if k.startswith("wgd_")}})
            rows["fairness_group_detail"].extend([{**item, **g} for g in groups])
            rows["runtime_detail"].append({**item, "seconds": time.monotonic()-t0, "generator_seconds": 0, "from_checkpoint": False})
            print(f"  {seed} REAL_BASELINE F1={met['f1']:.4f} AUROC={met['auroc']:.4f}", flush=True)
            for method in methods:
                t0 = time.monotonic()
                item = {"dataset": name, "method": method, "seed": seed}
                sig, spec = method_signature(cfg, method, seed, n_rows, hashes, args)
                work = out_dir / "checkpoints" / name / method / f"seed{seed}"
                manifest = work / "checkpoint.json"
                base_file = work / "synthetic_base.csv"
                try:
                    if manifest.exists():
                        old = json.loads(manifest.read_text(encoding="utf-8"))
                        if old.get("signature") != sig:
                            raise RuntimeError(f"CHECKPOINT CONFIG CONFLICT {manifest}: do not mix setups; use new --output_dir")
                    elif work.exists() and any(work.iterdir()):
                        raise RuntimeError(f"Unverified legacy checkpoint folder {work}; never auto-reuse")
                    write_json(manifest, {"signature": sig, "specification": spec})
                    raw_file = work / "synthetic_generated_raw.csv"
                    raw_meta = work / "synthetic_generated_raw.json"
                    if base_file.exists():
                        done_meta = json.loads((work / "synthetic_base.json").read_text(encoding="utf-8"))
                        if done_meta.get("signature") != sig or done_meta.get("sha256") != sha256_file(base_file):
                            raise RuntimeError("CHECKPOINT INTEGRITY ERROR")
                        syn_base = pd.read_csv(base_file)
                        gen_meta = done_meta.get("generation_meta", {})
                        reused = True
                    else:
                        reused = False
                        if raw_file.exists():
                            raw_info = json.loads(raw_meta.read_text(encoding="utf-8"))
                            if raw_info.get("signature") != sig or raw_info.get("sha256") != sha256_file(raw_file):
                                raise RuntimeError("RAW CHECKPOINT INTEGRITY ERROR")
                            raw = pd.read_csv(raw_file)
                            gen_meta = raw_info.get("generation_meta", {})
                            reused = True
                        else:
                            set_seed(seed)
                            # Import only independently verified old SDV GAN/VAE RAW
                            # checkpoints. Never reuse old TabFairGAN raw because its
                            # nominal integer codes were modeled as continuous values.
                            legacy_dir = (Path(args.reuse_raw_from) / "checkpoints" / cfg.name / method / f"seed{seed}") if args.reuse_raw_from else None
                            legacy_raw = legacy_dir / "synthetic_generated_raw.csv" if legacy_dir is not None else None
                            if method in ("CTGAN", "COPULA_GAN", "TVAE") and legacy_raw is not None and legacy_raw.exists():
                                raw, gen_meta = use_previous_raw(Path(args.reuse_raw_from), cfg, method,
                                                                  seed, n_rows, hashes, args)
                                reused = True  # Verified legacy generator output; training was NOT repeated.
                            elif method in SDV_METHODS:
                                raw, gen_meta = generate_sdv(method, gen_train, n_rows, seed, cfg.name, args)
                            elif method == "TABFAIRGAN":
                                raw, gen_meta = generate_tabfairgan(gen_train, n_rows, seed, args, cfg.name)
                            else:
                                raw, gen_meta = generate_llm(gen_train, real_train, cfg, method,
                                                             n_rows, seed, args, work, sig)
                            save_csv(raw_file, raw)
                            write_json(raw_meta, {"signature": sig, "sha256": sha256_file(raw_file),
                                                 "generation_meta": gen_meta})
                        syn_base = strict_postprocess(raw, gen_train, cfg.target, args.macro_policy, cfg.name)
                        if len(syn_base) != n_rows:
                            raise RuntimeError(f"Method returned {len(syn_base)} != {n_rows}. No padding allowed")
                        save_csv(base_file, syn_base)
                        write_json(work / "synthetic_base.json", {
                            "signature": sig, "sha256": sha256_file(base_file),
                            "rows": len(syn_base), "generation_meta": gen_meta})
                    syn_base = strict_postprocess(syn_base, gen_train, cfg.target, args.macro_policy, cfg.name)
                    raw_existing = pd.read_csv(raw_file) if raw_file.exists() else syn_base
                    domain_info = domain_adjustment_audit(raw_existing, syn_base, gen_train, cfg.target)
                    curriculum_before = curricular_constraint_violations(raw_existing) if cfg.name == "student_dropout" else {}
                    curriculum_after = curricular_constraint_violations(syn_base) if cfg.name == "student_dropout" else {}
                    # Structural constraints: reconstruct, never generate independent derived columns.
                    syn = add_derived_columns(syn_base, cfg.name)
                    v = constraint_violations(syn, cfg.name)
                    if any(v.values()): raise AssertionError(f"Constraint violations: {v}")
                    assert all(c in syn.columns for c in real_train.columns)
                    assert len(syn) == n_rows
                    save_csv(work / "synthetic_evaluation.csv", syn)
                    generator_seconds = time.monotonic() - t0
                    met, pred, score = train_evaluate(syn, test, feature_types, seed, cfg.target)
                    fair, groups = fairness_and_groups(test, pred, cfg.group, args.min_group_size,
                                             args.min_group_positive, args.min_group_negative)
                    fid = fidelity(real_train, syn, cfg.target, cfg.name)
                    ci = conditional_bootstrap(test, pred, score, cfg.group,
                        args.min_group_size, args.min_group_positive, args.min_group_negative,
                        args.bootstrap_reps, seed)
                    rows["RQ1_utility_detail"].append({**item, **met, **{k:v for k,v in ci.items() if k.startswith(("f1_", "auroc_", "bootstrap_"))}})
                    rows["RQ2_fairness_detail"].append({**item, **fair, "intersection": " × ".join(cfg.group),
                **{k:v for k,v in ci.items() if k.startswith("wgd_")}})
                    rows["fairness_group_detail"].extend([{**item, **g} for g in groups])
                    rows["fidelity_detail"].append({**item, **fid})
                    rows["seed_diversity"].append({**item, "raw_sha256": sha256_file(raw_file),
                                                   "raw_multiset_sha256": multiset_hash(raw_existing),
                                                   "base_multiset_sha256": multiset_hash(syn_base),
                                                   "base_sha256": sha256_file(base_file),
                                                   "eval_sha256": sha256_file(work / "synthetic_evaluation.csv")})
                    rows["runtime_detail"].append({**item, "seconds": time.monotonic()-t0,
                                                  "generator_seconds": generator_seconds,
                                                  "from_checkpoint": reused, "runtime_comparable": not reused,
                                                  "train_rows_used": gen_meta.get("train_rows_used", "")})
                    rows["constraint_audit"].append({**item, **v, **domain_info,
                                                     "raw_macro_invalid_rows": macro_constraint_violations(raw_existing, gen_train),
                                                     "macro_triplet_invalid_rows": macro_constraint_violations(syn, gen_train) if args.macro_policy == "joint" else np.nan,
                                                     "macro_policy": args.macro_policy,
                                                     **{f"raw_{k}": val for k, val in curriculum_before.items()},
                                                     **{f"fixed_{k}": val for k, val in curriculum_after.items()},
                                                     "base_columns": len(syn_base.columns),
                                                     "eval_columns": len(syn.columns), "status": "PASS"})
                    if method in LLM_METHODS:
                        rows["api_usage_detail"].append({**item, **gen_meta, "from_checkpoint": reused})
                    print(f"  {seed} {method}: {len(syn)} rows, F1={met['f1']:.4f}, "
                          f"AUROC={met['auroc']:.4f}, WGD={fair['worst_group_disparity']:.4f}, "
                          f"edit_rate={domain_info['domain_adjustment_rate']:.3f}, "
                          f"checkpoint={reused}", flush=True)
                    outputs_saved += 1
                except Exception as exc:
                    rows["errors"].append({**item, "error": str(exc), "traceback": traceback.format_exc()})
                    print(f"  ERROR {seed} {method}: {exc}", flush=True)
                    if args.stop_on_error:
                        export_results(out_dir, rows)
                        raise
                export_results(out_dir, rows)  # Crash-resilient CSV outputs after each method.
    success_keys = {(r["dataset"], r["method"], r["seed"]) for r in rows["RQ1_utility_detail"]}
    error_keys = {(r["dataset"], r["method"], r["seed"]) for r in rows["errors"]}
    for d in selected:
        for seed in seeds:
            for m in ["REAL_BASELINE", *methods]:
                key = (d, m, seed)
                rows["completeness"].append({"dataset": d, "method": m, "seed": seed,
                    "status": "SUCCESS" if key in success_keys else "FAILED" if key in error_keys else "MISSING"})
    export_results(out_dir, rows)
    # Detect identical generator draws across different seeds of the same dataset/method.
    # Such runs are not independent even if the downstream classifier seed differs.
    diversity = pd.DataFrame(rows["seed_diversity"])
    duplicated_seeds = []
    if not diversity.empty:
        for (dataset_name, method_name), sub in diversity.groupby(["dataset", "method"]):
            if len(sub) > 1 and sub["raw_multiset_sha256"].nunique() < len(sub):
                duplicated_seeds.append(f"{dataset_name}/{method_name}: {len(sub)} seeds, {sub['raw_multiset_sha256'].nunique()} unique raw multisets")
    if duplicated_seeds:
        (out_dir / "SEED_DUPLICATION_WARNING.txt").write_text("\n".join(duplicated_seeds), encoding="utf-8")
        raise RuntimeError("Identical synthetic samples across seeds. Do NOT report RQ4 as independent: " + "; ".join(duplicated_seeds))
    print(f"\nDONE. Completed methods: {outputs_saved}; failures: {len(rows['errors'])}. "
          f"Outputs: {out_dir.resolve()}")
    if rows["errors"]:
        print("WARNING: check errors.csv; do not report missing methods as successful.")


def get_args(argv=None):
    p = argparse.ArgumentParser(description="FairEdu reproducible benchmark; no API charges by default")
    p.add_argument("--stage", choices=["validate", "free", "llm", "all"], default="free")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--output_dir", default="outputs_free_v4")
    p.add_argument("--datasets", default="student_performance,student_oulad,student_dropout")
    p.add_argument("--methods", default="", help="Override stage methods, comma separated")
    p.add_argument("--seeds", default="42,2024,7")
    p.add_argument("--synthetic_rows", type=int, default=0, help="0 means full training size")
    p.add_argument("--rows_per_dataset", default="student_performance=887,student_dropout=3760,student_oulad=6000")
    p.add_argument("--min_group_size", type=int, default=10)
    p.add_argument("--min_group_positive", type=int, default=5)
    p.add_argument("--min_group_negative", type=int, default=5)
    p.add_argument("--bootstrap_reps", type=int, default=0,
                   help="Optional conditional test bootstrap for F1/AUROC/WGD; 0=disabled")
    p.add_argument("--macro_policy", choices=["joint", "clip_only"], default="joint",
                   help="joint: nearest TRAIN-observed macro tuple; clip_only: clip floats without joint projection")
    p.add_argument("--reuse_raw_from", default="", help="Optional v5 output dir: import only verified CTGAN/COPULA_GAN/TVAE raw samples; Gaussian and TabFairGAN regenerate")
    p.add_argument("--gan_epochs", type=int, default=100)
    p.add_argument("--max_gan_train_rows", type=int, default=0, help="0 = full train; unlike old 5000-row cap")
    p.add_argument("--tabfairgan_epochs", type=int, default=100)
    p.add_argument("--tabfairgan_batch_size", type=int, default=256)
    p.add_argument("--device", default="auto")
    p.add_argument("--stop_on_error", action="store_true")
    p.add_argument("--check_api", action="store_true")
    p.add_argument("--confirm_paid_api", action="store_true",
                   help="Explicit opt-in to OpenAI API charges; NOT needed for free methods")
    p.add_argument("--llm_base_url", default="https://api.openai.com/v1")
    p.add_argument("--llm_model", default="gpt-4o-mini")
    p.add_argument("--llm_api_key_env", default="OPENAI_API_KEY")
    p.add_argument("--llm_batch_size", type=int, default=10)
    p.add_argument("--llm_parallel", type=int, default=2)
    p.add_argument("--llm_batch_size_map", default="",
                   help="Optional dataset-specific batches e.g. student_performance=12,student_dropout=8,student_oulad=40")
    p.add_argument("--llm_retries", type=int, default=2)
    p.add_argument("--llm_context_examples", type=int, default=1)
    p.add_argument("--llm_max_categories", type=int, default=25)
    p.add_argument("--llm_temperature", type=float, default=0.2)
    p.add_argument("--llm_max_output_tokens", type=int, default=8000)
    p.add_argument("--llm_timeout", type=float, default=300.0)
    p.add_argument("--llm_input_price_per_million", type=float, default=0.0,
                   help="Set actual quoted pricing; default 0 means no estimated USD")
    p.add_argument("--llm_output_price_per_million", type=float, default=0.0)
    a = p.parse_args(argv)
    if a.llm_batch_size <= 0 or a.llm_parallel <= 0 or a.gan_epochs <= 0:
        p.error("Batch size, parallel, epochs must be positive")
    return a


if __name__ == "__main__":
    run(get_args())
