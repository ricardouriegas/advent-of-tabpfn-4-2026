"""Adaptive High-Stakes ED Triage Router (Day 3 App).

Routes routine, high-confidence patients through fast TabPFN-4 (Thinking OFF),
and escalates high-acuity, borderline, or red-flag patients to TabPFN-4 Thinking ON.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

from src.data import get_or_create_splits, stratified_subsample
from src.metrics import ESI_LABELS, compute_triage_metrics

load_dotenv(ROOT_DIR / ".env")
import tabpfn_client
from tabpfn_client import TabPFNClassifier

TRAIN_N = 2000
MARGIN_THRESHOLD = 0.22
CRITICAL_PROB_THRESHOLD = 0.20


def check_red_flags(patient: dict[str, Any]) -> list[str]:
    """Return clinical red-flag vital sign triggers."""
    flags = []
    if float(patient.get("shock_index") or 0) >= 1.0:
        flags.append(f"Shock Index >= 1.0 ({float(patient['shock_index']):.2f})")
    if float(patient.get("spo2") or 100) < 92.0:
        flags.append(f"Hypoxia SpO2 < 92% ({float(patient['spo2']):.1f}%)")
    if float(patient.get("gcs_total") or 15) < 13.0:
        flags.append(f"Altered GCS < 13 ({int(patient['gcs_total'])})")
    if float(patient.get("news2_score") or 0) >= 7.0:
        flags.append(f"High NEWS2 >= 7 ({int(patient['news2_score'])})")
    return flags


def evaluate_escalation(
    pred: int,
    proba: np.ndarray,
    patient: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Decide whether to escalate a patient from Thinking OFF to Thinking ON."""
    reasons: list[str] = []
    sorted_p = np.sort(proba)[::-1]
    margin = float(sorted_p[0] - sorted_p[1])
    p_crit = float(proba[0] + proba[1])

    if pred in (1, 2):
        reasons.append(f"High-acuity Stage 1 prediction (ESI-{pred})")
    if margin < MARGIN_THRESHOLD:
        reasons.append(f"Borderline confidence (top-2 margin {margin:.2f} < {MARGIN_THRESHOLD})")
    if p_crit >= CRITICAL_PROB_THRESHOLD and pred >= 3:
        reasons.append(f"Elevated critical risk P(ESI 1-2) = {p_crit:.2%}")
    reasons.extend(check_red_flags(patient))
    return (len(reasons) > 0), reasons


class TriageRouterState:
    """Thread-safe holder for cached Standard & Thinking TabPFN-4 models."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status = "initializing"
        self.error: str | None = None
        self.std_clf: TabPFNClassifier | None = None
        self.thk_clf: TabPFNClassifier | None = None
        self.std_fit_s = 0.0
        self.thk_fit_s = 0.0
        self.feature_cols: list[str] = []
        self.template_row: dict[str, Any] = {}
        self.X_test: pd.DataFrame | None = None
        self.y_test: pd.Series | None = None

    def initialize(self) -> None:
        try:
            token = os.getenv("TABPFN_TOKEN")
            if not token:
                raise RuntimeError("TABPFN_TOKEN missing in .env")
            tabpfn_client.set_access_token(token)

            X_pool, y_pool, _, _, X_test, y_test = get_or_create_splits(
                dataset_dir=ROOT_DIR / "dataset" / "triagegeist",
                work_dir=ROOT_DIR / "work" / "day-3",
            )
            X_tr, y_tr = stratified_subsample(X_pool, y_pool, n_samples=TRAIN_N, random_state=42)
            self.feature_cols = list(X_tr.columns)
            self.X_test = X_test
            self.y_test = y_test

            # Build neutral template row for single-patient partial payloads
            tmpl: dict[str, Any] = {}
            for col in self.feature_cols:
                if pd.api.types.is_numeric_dtype(X_tr[col]):
                    tmpl[col] = float(X_tr[col].median())
                else:
                    tmpl[col] = str(X_tr[col].mode().iloc[0])
            self.template_row = tmpl

            t0 = time.perf_counter()
            std = TabPFNClassifier(
                thinking_mode=False, fit_mode="fit_with_cache", random_state=42
            )
            std.fit(X_tr, y_tr)
            self.std_fit_s = time.perf_counter() - t0
            self.std_clf = std

            t1 = time.perf_counter()
            thk = TabPFNClassifier(
                thinking_mode=True,
                thinking_effort="medium",
                thinking_metric="quadratic_kappa",
                fit_mode="fit_with_cache",
                random_state=42,
            )
            thk.fit(X_tr, y_tr)
            self.thk_fit_s = time.perf_counter() - t1
            self.thk_clf = thk
            self.status = "ready"
            print(
                f"[TriageRouter] Ready! Standard fit={self.std_fit_s:.1f}s, "
                f"Thinking fit={self.thk_fit_s:.1f}s"
            )
        except Exception as exc:
            self.status = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            print(f"[TriageRouter] Init failed: {self.error}")

    def build_df(self, payload: dict[str, Any]) -> pd.DataFrame:
        row = dict(self.template_row)
        for k, v in payload.items():
            if k in row and v is not None and v != "":
                row[k] = v
        # Recompute derived clinical ratios if vitals were edited
        sbp = float(row.get("systolic_bp") or 120.0)
        dbp = float(row.get("diastolic_bp") or 80.0)
        hr = float(row.get("heart_rate") or 80.0)
        if sbp > 0:
            row["shock_index"] = round(hr / sbp, 3)
            row["mean_arterial_pressure"] = round((sbp + 2.0 * dbp) / 3.0, 1)
            row["pulse_pressure"] = round(sbp - dbp, 1)
        return pd.DataFrame([row])[self.feature_cols]

    def route_single(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.status != "ready" or self.std_clf is None or self.thk_clf is None:
            raise RuntimeError(f"Router not ready (status={self.status}, error={self.error})")

        df = self.build_df(payload)
        patient_dict = df.iloc[0].to_dict()

        t0 = time.perf_counter()
        p1 = self.std_clf.predict_proba(df)[0]
        s1_ms = (time.perf_counter() - t0) * 1000.0
        pred1 = int(self.std_clf.classes_[int(np.argmax(p1))])

        escalate, reasons = evaluate_escalation(pred1, p1, patient_dict)

        p2 = None
        pred2 = None
        s2_ms = 0.0
        if escalate:
            t1 = time.perf_counter()
            p2 = self.thk_clf.predict_proba(df)[0]
            s2_ms = (time.perf_counter() - t1) * 1000.0
            pred2 = int(self.thk_clf.classes_[int(np.argmax(p2))])

        return {
            "escalated": escalate,
            "reasons": reasons,
            "final_esi": pred2 if escalate and pred2 is not None else pred1,
            "stage1": {
                "esi": pred1,
                "probs": {str(c): round(float(pr), 4) for c, pr in zip(ESI_LABELS, p1)},
                "latency_ms": round(s1_ms, 1),
            },
            "stage2": (
                {
                    "esi": pred2,
                    "probs": {str(c): round(float(pr), 4) for c, pr in zip(ESI_LABELS, p2)},
                    "latency_ms": round(s2_ms, 1),
                }
                if escalate and p2 is not None
                else None
            ),
            "computed_vitals": {
                "shock_index": patient_dict.get("shock_index"),
                "mean_arterial_pressure": patient_dict.get("mean_arterial_pressure"),
                "pulse_pressure": patient_dict.get("pulse_pressure"),
            },
        }

    def simulate_batch(self, n_patients: int = 25, seed: int = 7) -> dict[str, Any]:
        if self.status != "ready" or self.std_clf is None or self.thk_clf is None:
            raise RuntimeError(f"Router not ready (status={self.status})")
        assert self.X_test is not None and self.y_test is not None

        n = max(5, min(60, int(n_patients)))
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.X_test), size=n, replace=False)
        Xb = self.X_test.iloc[idx].reset_index(drop=True)
        yb = self.y_test.iloc[idx].to_numpy(dtype=int)

        t0 = time.perf_counter()
        proba1 = self.std_clf.predict_proba(Xb)
        stage1_s = time.perf_counter() - t0
        pred1 = self.std_clf.classes_[np.argmax(proba1, axis=1)].astype(int)

        esc_indices = []
        esc_reasons = []
        for i in range(n):
            esc, reasons = evaluate_escalation(int(pred1[i]), proba1[i], Xb.iloc[i].to_dict())
            if esc:
                esc_indices.append(i)
                esc_reasons.append(reasons)

        pred_adaptive = pred1.copy()
        proba_adaptive = proba1.copy()
        stage2_s = 0.0
        if esc_indices:
            t1 = time.perf_counter()
            proba2 = self.thk_clf.predict_proba(Xb.iloc[esc_indices])
            stage2_s = time.perf_counter() - t1
            pred2 = self.thk_clf.classes_[np.argmax(proba2, axis=1)].astype(int)
            for j, orig_i in enumerate(esc_indices):
                pred_adaptive[orig_i] = pred2[j]
                proba_adaptive[orig_i] = proba2[j]

        m_std = compute_triage_metrics(yb, pred1, proba1, 0.0, stage1_s)
        m_adp = compute_triage_metrics(yb, pred_adaptive, proba_adaptive, 0.0, stage1_s + stage2_s)

        esc_set = set(esc_indices)
        reason_map = dict(zip(esc_indices, esc_reasons))
        rows = []
        for i in range(n):
            rows.append({
                "idx": i + 1,
                "chief_complaint": str(Xb.iloc[i]["chief_complaint_raw"])[:60],
                "news2": int(Xb.iloc[i]["news2_score"]),
                "shock_index": round(float(Xb.iloc[i]["shock_index"] or 0), 2),
                "true_esi": int(yb[i]),
                "stage1_esi": int(pred1[i]),
                "final_esi": int(pred_adaptive[i]),
                "escalated": i in esc_set,
                "reasons": reason_map.get(i, []),
            })

        return {
            "n_patients": n,
            "n_escalated": len(esc_indices),
            "escalation_rate": round(len(esc_indices) / n, 3),
            "stage1_time_s": round(stage1_s, 2),
            "stage2_time_s": round(stage2_s, 2),
            "total_time_s": round(stage1_s + stage2_s, 2),
            "stage1_metrics": {"qwk": round(m_std["qwk"], 4), "under_triage": round(m_std["critical_under_triage"], 4)},
            "adaptive_metrics": {"qwk": round(m_adp["qwk"], 4), "under_triage": round(m_adp["critical_under_triage"], 4)},
            "patients": rows,
        }


STATE = TriageRouterState()

PRESETS = [
    {
        "id": "critical_shock",
        "name": "Critical: Septic / Hemorrhagic Shock",
        "description": "High shock index, hypoxia, elevated NEWS2",
        "data": {
            "age": 68, "sex": "M", "arrival_mode": "ambulance",
            "mental_status_triage": "confused", "chief_complaint_system": "cardiovascular",
            "chief_complaint_raw": "severe hypotension, syncope and shortness of breath",
            "systolic_bp": 78, "diastolic_bp": 48, "heart_rate": 124,
            "respiratory_rate": 28, "temperature_c": 39.1, "spo2": 89,
            "gcs_total": 12, "pain_score": 8, "news2_score": 12,
        },
    },
    {
        "id": "borderline_chest",
        "name": "Borderline: Atypical Chest Pain",
        "description": "Stable vitals but concerning complaint; tests uncertainty gate",
        "data": {
            "age": 54, "sex": "F", "arrival_mode": "walk-in",
            "mental_status_triage": "alert", "chief_complaint_system": "cardiovascular",
            "chief_complaint_raw": "intermittent chest tightness radiating to left shoulder",
            "systolic_bp": 126, "diastolic_bp": 78, "heart_rate": 92,
            "respiratory_rate": 19, "temperature_c": 37.0, "spo2": 96,
            "gcs_total": 15, "pain_score": 6, "news2_score": 2,
        },
    },
    {
        "id": "routine_ankle",
        "name": "Routine: Mild Ankle Sprain",
        "description": "Low-acuity musculoskeletal visit; served fast with Thinking OFF",
        "data": {
            "age": 26, "sex": "M", "arrival_mode": "walk-in",
            "mental_status_triage": "alert", "chief_complaint_system": "musculoskeletal",
            "chief_complaint_raw": "twisted right ankle playing soccer, mild swelling",
            "systolic_bp": 122, "diastolic_bp": 76, "heart_rate": 74,
            "respiratory_rate": 16, "temperature_c": 36.7, "spo2": 99,
            "gcs_total": 15, "pain_score": 3, "news2_score": 0,
        },
    },
]


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/" or self.path == "/index.html":
            html = (APP_DIR / "static" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/api/status":
            self._send_json(200, {
                "status": STATE.status,
                "error": STATE.error,
                "train_n": TRAIN_N,
                "std_fit_s": round(STATE.std_fit_s, 2),
                "thk_fit_s": round(STATE.thk_fit_s, 2),
                "thresholds": {
                    "margin": MARGIN_THRESHOLD,
                    "critical_prob": CRITICAL_PROB_THRESHOLD,
                },
            })
        elif self.path == "/api/presets":
            self._send_json(200, PRESETS)
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        try:
            if self.path == "/api/triage":
                self._send_json(200, STATE.route_single(body))
            elif self.path == "/api/simulate_batch":
                n = int(body.get("n_patients", 25))
                seed = int(body.get("seed", 7))
                self._send_json(200, STATE.simulate_batch(n_patients=n, seed=seed))
            else:
                self._send_json(404, {"error": "Not found"})
        except Exception as exc:
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    port = int(os.environ.get("PORT", "8765"))
    t = threading.Thread(target=STATE.initialize, daemon=True)
    t.start()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[TriageRouter] Serving at http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
