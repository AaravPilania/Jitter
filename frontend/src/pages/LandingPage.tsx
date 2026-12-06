import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { FlipMatrix } from "../components/FlipMatrix";
import { AblationBars, PRCurve } from "../components/ModelCharts";
import {
  IndexData,
  RankerCV,
  RankerEval,
  ScanReport,
  fmt,
  loadRanker,
  loadRankerEval,
  loadScan,
  shortSha,
} from "../lib/data";

const METHOD = [
  { n: "01", title: "Rank", body: "Score every test with rich-feature XGBoost (static + source + relative ranks). Highest risk goes first." },
  { n: "02", title: "Shuffle", body: "Rerun the suite in reverse and random orders. Order-dependent victims flip." },
  { n: "03", title: "Replay", body: "Replay every failing order. If it fails again, the dependence is confirmed." },
  { n: "04", title: "Stress", body: "Rerun the top-ranked tests under CPU load. Timing and concurrency show up." },
  { n: "05", title: "Isolate", body: "Run suspects alone, and once twice in-session, to separate NIO from OD." },
  { n: "06", title: "Classify", body: "Map the evidence to a cause: order, NIO, timing, network, randomness." },
];

export function LandingPage({ index }: { index: IndexData | null }) {
  const [hero, setHero] = useState<ScanReport | null>(null);
  const [ranker, setRanker] = useState<RankerCV | null>(null);
  const [evalData, setEvalData] = useState<RankerEval | null>(null);

  const featured = useMemo(
    () => index?.projects.find((p) => p.mode === "active" && (p.confirmed_flaky || 0) > 0)?.name,
    [index],
  );

  useEffect(() => {
    loadRanker().then(setRanker);
    loadRankerEval().then(setEvalData);
  }, []);

  useEffect(() => {
    if (!featured) return;
    loadScan(featured).then(setHero);
  }, [featured]);

  if (!index) {
    return <div className="shell missing mono">Loading committed scan reports…</div>;
  }

  const selectedKey = evalData?.selected || ranker?.selected || "hybrid";
  const selected = ranker?.models?.[selectedKey]?.all || ranker?.models?.hybrid?.all || ranker?.models?.fusion?.all;
  const random = ranker?.models?.random?.all;
  const heur = ranker?.models?.heuristic?.all;
  const prev = ranker?.models?.hybrid_v1?.all || ranker?.models?.hybrid?.all;
  const runLabels = hero?.runs?.map((r) => r.label) || [];
  const ablation = evalData?.ablation || [];
  const selectedCurve = ablation.find((a) => a.model === selectedKey)?.pr_curve
    || ablation.find((a) => a.selected)?.pr_curve;

  return (
    <main>
      <section className="shell hero">
        <div className="hero-copy">
          <div className="label">§00 · hybrid flaky-test detector</div>
          <h1 className="display">
            Confirm the <em>flip</em>.
          </h1>
          <p className="hero-lede">
            Jitter ranks a suite by flakiness risk, then actually reruns it out of order under stress.
            Tests that flip are confirmed — not guessed.
          </p>
          <div className="hero-cta">
            <Link className="btn" to={featured ? `/scan/${featured}` : "/"} data-cursor="OPEN">
              Open real scan
            </Link>
            <a className="btn btn-ghost" href="#results" data-cursor="JUMP">Field results</a>
          </div>
          <div className="hero-stats">
            <div>
              <div className="label">projects scanned</div>
              <strong className="mono">{fmt(index.totals.active)}</strong>
            </div>
            <div>
              <div className="label">flaky confirmed</div>
              <strong className="mono">{fmt(index.totals.confirmed_flaky)}</strong>
            </div>
            <div>
              <div className="label">test executions</div>
              <strong className="mono">{fmt(index.totals.test_executions)}</strong>
            </div>
          </div>
        </div>
        <div>
          {hero ? (
            <FlipMatrix
              tests={hero.flaky_tests}
              runLabels={runLabels}
              title={`${featured} @ ${shortSha(hero.repo.sha)}`}
              maxRows={14}
            />
          ) : (
            <div className="matrix mono" style={{ color: "var(--bone-dim)" }}>
              Waiting for an active scan report…
            </div>
          )}
        </div>
      </section>

      <section className="shell section" id="method">
        <div className="section-head">
          <div>
            <div className="label">§01</div>
            <h2 className="display">How a scan actually works</h2>
          </div>
          <p>
            Active detection is ground truth. The ML model only decides which tests to stress first —
            every confirmed flaky test below came from a real flip.
          </p>
        </div>
        <div className="method-track">
          {METHOD.map((m) => (
            <article className="method-card" key={m.n}>
              <div>
                <div className="label">{m.n}</div>
                <h3 className="display">{m.title}</h3>
                <p>{m.body}</p>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="shell section" id="ranking">
        <div className="section-head">
          <div>
            <div className="label">§02</div>
            <h2 className="display">Ranking, measured honestly</h2>
          </div>
          <p>
            Project-level grouped CV on IDoFT. Headline metric: fraction of the suite you must
            rerun to find 80% of that project&apos;s known flaky tests, versus a random order.
          </p>
        </div>
        {selected ? (
          <>
            <div className="rank-grid">
              <div className="bars">
                {[
                  { name: "Random order", value: random?.frac_80?.[0], cls: "muted" },
                  { name: "Smell heuristic", value: heur?.frac_80?.[0], cls: "ok" },
                  { name: "Previous hybrid", value: prev?.frac_80?.[0], cls: "ok" },
                  { name: `Selected (${selectedKey})`, value: selected?.frac_80?.[0], cls: "" },
                ].map((row) => (
                  <div className="bar-row" key={row.name}>
                    <div style={{ display: "flex", justifyContent: "space-between" }}>
                      <span className="label">{row.name}</span>
                      <span className="mono">{row.value != null ? `${(row.value * 100).toFixed(1)}% suite @80%` : "—"}</span>
                    </div>
                    <div className="bar-track">
                      <div
                        className={`bar-fill ${row.cls}`}
                        style={{ width: `${Math.min(100, (row.value || 0) * 100)}%`, transform: "scaleX(1)" }}
                      />
                    </div>
                  </div>
                ))}
                <p className="mono" style={{ color: "var(--bone-dim)", fontSize: 12, lineHeight: 1.55 }}>
                  Selected reruns vs random @80%:{" "}
                  {selected.reruns_ratio_80
                    ? `${selected.reruns_ratio_80[0].toFixed(3)}× [${selected.reruns_ratio_80[1].toFixed(3)}, ${selected.reruns_ratio_80[2].toFixed(3)}]`
                    : "—"}
                  . {selected.n_projects} projects · <code>data/results/ranker_cv.json</code>
                </p>
              </div>
              <div className="method-card">
                <div className="label">selected model</div>
                <h3 className="display" style={{ fontSize: 42 }}>{selectedKey}</h3>
                <p>
                  Project-grouped CV. Ablation includes tuned LightGBM/XGBoost, code char-ngrams,
                  optional frozen embeddings, and the previous hybrid. The shipped artifact is whichever
                  wins on frac@80% — if a fancier arm loses, we say so and keep the best.
                </p>
              </div>
            </div>
            {ablation.length > 0 && (
              <div className="rank-grid" style={{ marginTop: 36 }}>
                <AblationBars rows={ablation} />
                <PRCurve curve={selectedCurve} title={`PR curve · ${selectedKey}`} />
              </div>
            )}
          </>
        ) : (
          <p className="mono" style={{ color: "var(--bone-dim)" }}>Ranking metrics not exported yet.</p>
        )}
      </section>

      <section className="shell section" id="results">
        <div className="section-head">
          <div>
            <div className="label">§03</div>
            <h2 className="display">Field results</h2>
          </div>
          <p>
            Every row is a real <code>jitter scan</code> of an IDoFT project at the labelled commit.
            Open any active scan to see the flip matrix and evidence.
          </p>
        </div>
        <table className="field-table">
          <thead>
            <tr>
              <th>project</th>
              <th>mode</th>
              <th>confirmed</th>
              <th>known</th>
              <th>overlap</th>
              <th>new</th>
              <th>wall</th>
            </tr>
          </thead>
          <tbody>
            {index.projects.map((p) => (
              <tr key={p.name}>
                <td>
                  <Link to={`/scan/${p.name}`} data-cursor="OPEN" className="mono">
                    {p.name}
                  </Link>
                  <div className="label" style={{ marginTop: 4 }}>{p.language} · {p.build}</div>
                </td>
                <td>
                  <span className={`badge ${p.mode === "active" ? "active" : "static"}`}>
                    {p.mode}
                  </span>
                </td>
                <td className="mono">{fmt(p.confirmed_flaky)}</td>
                <td className="mono">{fmt(p.known_flaky)}</td>
                <td className="mono">{fmt(p.confirmed_and_known)}</td>
                <td className="mono">{fmt(p.confirmed_not_in_idoft)}</td>
                <td className="mono">{p.scan_seconds != null ? `${p.scan_seconds}s` : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="shell section" id="limits">
        <div className="section-head">
          <div>
            <div className="label">§04</div>
            <h2 className="display">What this is not</h2>
          </div>
        </div>
        <div className="limits">
          <article className="limit-card">
            <div className="label">prediction</div>
            <h3 className="display">Not a crystal ball</h3>
            <p>
              Cross-project static prediction alone is weak (grouped PR-AUC ≈ 0.02). Jitter leads with
              active confirmation and uses ML only to prioritise reruns.
            </p>
          </article>
          <article className="limit-card">
            <div className="label">coverage</div>
            <h3 className="display">Not every flake</h3>
            <p>
              Rare flakes need more seeds. Network stress needs <code>tc netem</code>. Gradle method
              ordering is still surefire/JUnit5-limited.
            </p>
          </article>
          <article className="limit-card">
            <div className="label">labels</div>
            <h3 className="display">Positive-unlabelled</h3>
            <p>
              IDoFT lists known flaky tests; tests absent from IDoFT are “not known flaky”, not proven
              stable. Match rates are reported in EXPERIMENTS.md.
            </p>
          </article>
        </div>
      </section>

      <footer className="shell footer">
        <div className="cli">
          <code>jitter scan https://github.com/org/repo --rev &lt;sha&gt; --known idoft</code>
          <button
            className="label"
            data-cursor="COPY"
            onClick={() => navigator.clipboard.writeText("jitter scan https://github.com/org/repo --rev <sha> --known idoft")}
          >
            copy
          </button>
        </div>
        <p className="mono" style={{ color: "var(--bone-dim)", fontSize: 12, lineHeight: 1.6 }}>
          Reproduce: <code>python scripts/download_datasets.py</code> →
          <code> python scripts/build_idoft_dataset.py</code> →
          <code> python scripts/train_ranker.py</code> →
          <code> python scripts/run_idoft_e2e.py</code> →
          <code> python scripts/export_frontend_data.py</code>.
          Every number on this page comes from those scripts.
        </p>
      </footer>
    </main>
  );
}
