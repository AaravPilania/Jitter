import { useMemo } from "react";

type AblationRow = {
  model: string;
  selected?: boolean;
  frac_80?: number[];
  rand_frac_80?: number;
  reruns_ratio_80?: number[];
  ap?: number[];
  pooled_pr_auc?: number[];
  pooled_roc_auc?: number[];
  pr_curve?: { recall: number[]; precision: number[]; ap: number; prevalence: number };
};

const LABELS: Record<string, string> = {
  random: "Random",
  heuristic: "Smell heuristic",
  hybrid_v1: "Previous hybrid",
  text: "TF-IDF + LR",
  code_ngrams: "Code char-ngrams",
  code_svd: "Code SVD embedding",
  lgbm_tuned: "LightGBM tuned",
  lgbm_rich: "LightGBM rich",
  xgb_tuned: "XGBoost tuned (v1)",
  xgb_rich: "XGBoost rich",
  code_emb_lr: "Code embeddings + LR",
  codebert_lr: "CodeBERT + LR",
  fusion: "Fusion blend",
  stack_calibrated: "Calibrated stack",
};

export function AblationBars({ rows }: { rows: AblationRow[] }) {
  const max = 1;
  return (
    <div className="bars">
      {rows.map((r) => {
        const v = r.reruns_ratio_80?.[0];
        const label = LABELS[r.model] || r.model;
        return (
          <div className="bar-row" key={r.model}>
            <div style={{ display: "flex", justifyContent: "space-between", gap: 12 }}>
              <span className="label">
                {label}
                {r.selected ? " · selected" : ""}
              </span>
              <span className="mono">
                {v != null ? `${v.toFixed(3)}×` : "—"}
                {r.frac_80 ? ` · ${(r.frac_80[0] * 100).toFixed(1)}% suite` : ""}
              </span>
            </div>
            <div className="bar-track">
              <div
                className={`bar-fill ${r.model === "random" ? "muted" : r.selected ? "" : "ok"}`}
                style={{ width: `${Math.min(100, ((v ?? 0) / max) * 100)}%` }}
              />
            </div>
          </div>
        );
      })}
      <p className="mono" style={{ color: "var(--bone-dim)", fontSize: 12, lineHeight: 1.55 }}>
        Bars show total-reruns ratio vs random to find 80% of known flaky tests (lower is better).
        Source: <code>data/results/ranker_eval.json</code>.
      </p>
    </div>
  );
}

export function PRCurve({ curve, title }: { curve?: AblationRow["pr_curve"]; title: string }) {
  const points = useMemo(() => {
    if (!curve?.recall?.length) return "";
    const w = 320;
    const h = 200;
    const pad = 28;
    const coords = curve.recall.map((r, i) => {
      const x = pad + r * (w - 2 * pad);
      const y = h - pad - (curve.precision[i] ?? 0) * (h - 2 * pad);
      return `${x},${y}`;
    });
    return coords.join(" ");
  }, [curve]);

  if (!curve?.recall?.length) {
    return <p className="mono" style={{ color: "var(--bone-dim)" }}>No PR curve in exported metrics.</p>;
  }

  const prevY = 200 - 28 - curve.prevalence * (200 - 56);

  return (
    <div className="method-card">
      <div className="label">{title}</div>
      <h3 className="display" style={{ fontSize: 28, margin: "10px 0" }}>
        AP {curve.ap.toFixed(3)}
      </h3>
      <svg viewBox="0 0 320 200" width="100%" height="200" role="img" aria-label="Precision-recall curve">
        <line x1="28" y1="172" x2="292" y2="172" stroke="rgba(236,231,218,0.2)" />
        <line x1="28" y1="28" x2="28" y2="172" stroke="rgba(236,231,218,0.2)" />
        <line x1="28" y1={prevY} x2="292" y2={prevY} stroke="rgba(140,136,126,0.6)" strokeDasharray="4 4" />
        <polyline fill="none" stroke="#ff5a1f" strokeWidth="2" points={points} />
      </svg>
      <p className="mono" style={{ color: "var(--bone-dim)", fontSize: 11 }}>
        Dashed line = prevalence ({(curve.prevalence * 100).toFixed(2)}%). OOF scores from grouped CV.
      </p>
    </div>
  );
}
