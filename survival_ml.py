"""
survival_ml.py
--------------
Clinical Survival Prediction (BraTS 2020 ~236 patients with survival labels)
using tumor volumetric/morphological features + patient Age + Extent of Resection.

Tasks (evaluated with strict 5-fold Cross-Validation, zero leakage):
  1. 3-Class Survival Risk Classification (BraTS standard):
       - Short (< 300 days), Mid (300-450 days), Long (> 450 days)
  2. Continuous Survival Days Regression:
       - MAE (days), RMSE (days), Spearman rho, Pearson r

Note: Uses standard csv + numpy + scikit-learn + scipy (no pandas) for Windows compatibility.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import csv
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config


def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper() in ("NA", "NAN", "NONE", "NULL"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _survival_class(days: float) -> int:
    """BraTS standard 3-class survival binning: 0=Short (<300d), 1=Mid (300-450d), 2=Long (>450d)."""
    if days < 300.0:
        return 0
    if days <= 450.0:
        return 1
    return 2


CLASS_NAMES = ["Short (<300d)", "Mid (300-450d)", "Long (>450d)"]


def _find_survival_csv() -> Optional[Path]:
    out_dir = Path(getattr(config, "OUT_DIR", "outputs"))
    candidates = [out_dir / "survival_info.csv"]
    for attr in ("TRAIN_DIR", "DATA_DIR", "RAW_DIR", "BRATS_DIR"):
        d = getattr(config, attr, None)
        if d:
            candidates.append(Path(d) / "survival_info.csv")
    candidates.append(Path("archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/survival_info.csv"))
    for c in candidates:
        if c.exists():
            return c
    return None


def load_survival_dataset() -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    """
    Merge outputs/features.csv with survival_info.csv (from config.TRAIN_DIR).
    Returns: X, y_days, y_class, feature_names, case_ids
    """
    out_dir = Path(getattr(config, "OUT_DIR", "outputs"))
    feat_path = out_dir / "features.csv"
    if not feat_path.exists():
        raise FileNotFoundError(f"features.csv not found at {feat_path}. Run features.py first.")

    feat_rows: Dict[str, Dict[str, str]] = {}
    with open(feat_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("features.csv is empty.")
        id_col = next((c for c in reader.fieldnames if c.lower() in ("id", "case_id", "patient_id", "brats20id")), None)
        if not id_col:
            raise ValueError(f"No ID column found in features.csv: {reader.fieldnames}")
        for r in reader:
            feat_rows[str(r[id_col]).strip()] = r

    surv_rows: Dict[str, Dict[str, str]] = {}
    surv_csv = _find_survival_csv()
    if surv_csv is not None:
        print(f"Using survival labels from: {surv_csv}")
        with open(surv_csv, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                sid_col = next((c for c in reader.fieldnames if "id" in c.lower()), reader.fieldnames[0])
                for r in reader:
                    surv_rows[str(r[sid_col]).strip()] = r

    exclude_cols = {"id", "case_id", "patient_id", "brats20id", "grade", "survival_days", "survival", "alive", "labels"}
    sample_row = next(iter(feat_rows.values()))
    numeric_cols: List[str] = []
    for col in sample_row.keys():
        if col.lower() in exclude_cols:
            continue
        vals = [_to_float(r.get(col)) for r in list(feat_rows.values())[:20]]
        if sum(v is not None for v in vals) >= 10:
            numeric_cols.append(col)

    has_age_in_feat = any(c.lower() == "age" for c in numeric_cols)
    feature_names = list(numeric_cols)
    if not has_age_in_feat:
        feature_names.append("Age")
    feature_names.extend(["resection_GTR", "resection_STR"])

    X_list: List[List[float]] = []
    y_days_list: List[float] = []
    y_cls_list: List[int] = []
    case_ids: List[str] = []

    for cid, f_row in feat_rows.items():
        s_row = surv_rows.get(cid, {})

        raw_surv = (
            f_row.get("survival_days")
            or f_row.get("Survival_days")
            or s_row.get("Survival_days")
            or s_row.get("survival_days")
        )
        days = _to_float(raw_surv)
        if days is None or days <= 0:
            continue

        feats: List[float] = []
        for col in numeric_cols:
            v = _to_float(f_row.get(col))
            feats.append(v if v is not None else np.nan)

        if not has_age_in_feat:
            age_v = _to_float(s_row.get("Age") or s_row.get("age") or f_row.get("Age") or f_row.get("age"))
            feats.append(age_v if age_v is not None else np.nan)

        resect = str(
            s_row.get("Extent_of_Resection")
            or f_row.get("Extent_of_Resection")
            or f_row.get("resection")
            or ""
        ).strip().upper()
        feats.append(1.0 if resect == "GTR" else 0.0)
        feats.append(1.0 if resect == "STR" else 0.0)

        X_list.append(feats)
        y_days_list.append(days)
        y_cls_list.append(_survival_class(days))
        case_ids.append(cid)

    if len(X_list) < 20:
        raise RuntimeError(
            f"Only {len(X_list)} valid survival cases found. "
            "Ensure survival_info.csv is accessible in config.TRAIN_DIR or outputs/."
        )

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(y_days_list, dtype=np.float32),
        np.asarray(y_cls_list, dtype=np.int64),
        feature_names,
        case_ids,
    )


def _plot_survival_summary(
    y_days: np.ndarray,
    pred_days: np.ndarray,
    y_cls: np.ndarray,
    pred_cls: np.ndarray,
    feature_names: List[str],
    importances: np.ndarray,
    save_path: Path,
) -> None:
    """Save a 2-panel dark-theme figure: Top Feature Importances + Confusion Matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), facecolor="#0B1120")

    ax0 = axes[0]
    ax0.set_facecolor("#111827")
    top_k = min(10, len(feature_names))
    order = np.argsort(importances)[-top_k:]
    ax0.barh(
        [feature_names[i] for i in order],
        importances[order],
        color="#00F0FF",
        edgecolor="#030712",
    )
    ax0.set_title("Top Survival Predictors (Random Forest)", color="#E2E8F0", fontsize=11, pad=10)
    ax0.set_xlabel("Importance", color="#CBD5E1")
    ax0.tick_params(colors="#94A3B8")
    ax0.grid(axis="x", alpha=0.18, color="#475569")
    for s in ax0.spines.values():
        s.set_color("#334155")

    ax1 = axes[1]
    ax1.set_facecolor("#111827")
    cm = confusion_matrix(y_cls, pred_cls, labels=[0, 1, 2])
    ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks([0, 1, 2])
    ax1.set_yticks([0, 1, 2])
    ax1.set_xticklabels(["Short", "Mid", "Long"], color="#E2E8F0")
    ax1.set_yticklabels(["Short", "Mid", "Long"], color="#E2E8F0")
    ax1.set_xlabel("Predicted Risk Group", color="#CBD5E1")
    ax1.set_ylabel("True Risk Group", color="#CBD5E1")
    acc = accuracy_score(y_cls, pred_cls)
    ax1.set_title(f"5-Fold CV Risk Confusion Matrix (Acc={acc:.3f})", color="#E2E8F0", fontsize=11, pad=10)

    for i in range(3):
        for j in range(3):
            ax1.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="#FFFFFF" if cm[i, j] > cm.max() * 0.5 else "#E2E8F0", fontweight="bold")

    fig.suptitle("BraTS 2020 Clinical Survival ML Analysis", color="#38BDF8", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_survival_ml(n_splits: int = 5, seed: int = 42) -> Dict[str, Any]:
    """Train & cross-validate survival classifiers and regressors."""
    out_root = Path(getattr(config, "OUT_DIR", "outputs")) / "survival"
    out_root.mkdir(parents=True, exist_ok=True)

    X, y_days, y_cls, feature_names, case_ids = load_survival_dataset()
    print(f"Loaded {len(case_ids)} patients with survival labels & {len(feature_names)} features.")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    classifiers = {
        "RandomForest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=300, max_depth=6, random_state=seed)),
        ]),
        "GradientBoosting": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=seed)),
        ]),
        "LogisticRegression": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]),
    }

    cls_results: Dict[str, Any] = {}
    best_cls_name = ""
    best_cls_acc = -1.0
    best_cls_preds = np.zeros_like(y_cls)

    for name, pipe in classifiers.items():
        preds = cross_val_predict(pipe, X, y_cls, cv=skf)
        acc = float(accuracy_score(y_cls, preds))
        f1 = float(f1_score(y_cls, preds, average="macro"))
        cls_results[name] = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4)}
        if acc > best_cls_acc:
            best_cls_acc = acc
            best_cls_name = name
            best_cls_preds = preds

    regressors = {
        "RandomForest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("reg", RandomForestRegressor(n_estimators=300, max_depth=6, random_state=seed)),
        ]),
        "GradientBoosting": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("reg", GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=seed)),
        ]),
        "Ridge": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=10.0)),
        ]),
    }

    reg_results: Dict[str, Any] = {}
    best_reg_name = ""
    best_reg_mae = float("inf")
    best_reg_preds = np.zeros_like(y_days)

    for name, pipe in regressors.items():
        preds = cross_val_predict(pipe, X, y_days, cv=kf)
        mae = float(mean_absolute_error(y_days, preds))
        rmse = float(root_mean_squared_error(y_days, preds))
        sr, _ = spearmanr(y_days, preds)
        pr, _ = pearsonr(y_days, preds)
        reg_results[name] = {
            "mae_days": round(mae, 2),
            "rmse_days": round(rmse, 2),
            "spearman_r": round(float(sr), 4),
            "pearson_r": round(float(pr), 4),
        }
        if mae < best_reg_mae:
            best_reg_mae = mae
            best_reg_name = name
            best_reg_preds = preds

    best_cls_pipe = classifiers[best_cls_name].fit(X, y_cls)
    best_reg_pipe = regressors[best_reg_name].fit(X, y_days)
    rf_for_imp = classifiers["RandomForest"].fit(X, y_cls)
    importances = rf_for_imp.named_steps["clf"].feature_importances_

    pred_csv = out_root / "survival_predictions.csv"
    with open(pred_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "true_days", "pred_days_cv", "true_class", "pred_class_cv"])
        for cid, td, pd_v, tc, pc in zip(case_ids, y_days, best_reg_preds, y_cls, best_cls_preds):
            writer.writerow([cid, round(float(td), 1), round(float(pd_v), 1), CLASS_NAMES[tc], CLASS_NAMES[pc]])

    bundle_path = out_root / "survival_model.pkl"
    with open(bundle_path, "wb") as f:
        pickle.dump({
            "classifier": best_cls_pipe,
            "regressor": best_reg_pipe,
            "feature_names": feature_names,
            "class_names": CLASS_NAMES,
        }, f)

    plot_path = out_root / "survival_analysis.png"
    _plot_survival_summary(y_days, best_reg_preds, y_cls, best_cls_preds, feature_names, importances, plot_path)

    summary = {
        "n_patients": len(case_ids),
        "n_features": len(feature_names),
        "cv_folds": n_splits,
        "classification": cls_results,
        "best_classifier": best_cls_name,
        "regression": reg_results,
        "best_regressor": best_reg_name,
        "top_features": [
            {"feature": feature_names[i], "importance": round(float(importances[i]), 4)}
            for i in np.argsort(importances)[::-1][:10]
        ],
    }
    summary_path = out_root / "survival_results.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Survival ML Summary ===")
    print(f"Patients : {len(case_ids)} | Features: {len(feature_names)} | {n_splits}-Fold CV")
    print(f"Best Classifier ({best_cls_name}): Acc={cls_results[best_cls_name]['accuracy']} | F1={cls_results[best_cls_name]['macro_f1']}")
    print(f"Best Regressor  ({best_reg_name}): MAE={reg_results[best_reg_name]['mae_days']}d | Spearman={reg_results[best_reg_name]['spearman_r']}")
    print(f"Saved Results : {summary_path}")
    print(f"Saved Plot    : {plot_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train & evaluate BraTS survival ML models.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_survival_ml(n_splits=args.folds, seed=args.seed)