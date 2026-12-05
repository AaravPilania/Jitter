import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { FlipMatrix } from "../components/FlipMatrix";
import {
  FlakyTest,
  IndexData,
  ScanReport,
  fmt,
  loadScan,
  shortSha,
  shortTest,
} from "../shared/data";

export function DashboardPage({ index }: { index: IndexData | null }) {
  const { name = "" } = useParams();
  const [report, setReport] = useState<ScanReport | null>(null);
  const [selected, setSelected] = useState<FlakyTest | null>(null);
  const [err, setErr] = useState(false);

  useEffect(() => {
    setSelected(null);
    setErr(false);
    loadScan(name).then((r) => {
      if (!r) setErr(true);
      setReport(r);
      if (r?.flaky_tests?.[0]) setSelected(r.flaky_tests[0]);
    });
  }, [name]);

  const runLabels = useMemo(() => report?.runs?.map((r) => r.label) || [], [report]);
  const causes: Array<[string, number]> = Object.entries(report?.cause_counts || {})
    .map(([k, v]) => [k, Number(v)] as [string, number])
    .sort((a, b) => b[1] - a[1]);
  const known = report?.prioritisation?.known_flaky;
  const summary = index?.projects.find((p) => p.name === name);

  return (
    <div className="dash">
      <aside className="dash-rail">
        <div className="label" style={{ marginBottom: 16 }}>scans</div>
        {(index?.projects || []).map((p) => (
          <Link key={p.name} to={`/scan/${p.name}`} className={p.name === name ? "is-active" : ""} data-cursor="OPEN">
            {p.name}
            <div className="label" style={{ marginTop: 4 }}>
              {p.mode} · {fmt(p.confirmed_flaky)} flaky
            </div>
          </Link>
        ))}
      </aside>
      <main className="dash-main">
        {err && <div className="dash-banner">No report at /data/{name}.json — export frontend data first.</div>}
        {!report && !err && <div className="mono" style={{ color: "var(--bone-dim)" }}>Loading…</div>}
        {report && (
          <>
            {report.mode === "static-only" && (
              <div className="dash-banner">
                STATIC-ONLY — no tests were executed. {report.static_only_reason}
              </div>
            )}
            <div className="label">dashboard · {report.repo.language} · {report.repo.build}</div>
            <h1 className="display" style={{ fontSize: "clamp(42px, 7vw, 84px)", marginTop: 10 }}>
              {name}
            </h1>
            <p className="mono" style={{ color: "var(--bone-dim)", marginTop: 10, fontSize: 13 }}>
              {report.repo.url} @ {shortSha(report.repo.sha)} · model: {report.model}
            </p>
            <div className="dash-meta">
              <div>
                <div className="label">confirmed</div>
                <strong>{fmt(report.flaky_tests.length)}</strong>
              </div>
              <div>
                <div className="label">known (IDoFT)</div>
                <strong>{fmt(report.known_flaky?.n)}</strong>
              </div>
              <div>
                <div className="label">executions</div>
                <strong>{fmt(report.test_executions_total)}</strong>
              </div>
              <div>
                <div className="label">wall</div>
                <strong>{report.runtime_seconds != null ? `${report.runtime_seconds}s` : "—"}</strong>
              </div>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1.4fr 0.8fr", gap: 24 }}>
              <FlipMatrix
                tests={report.flaky_tests}
                runLabels={runLabels}
                title="confirmed flips"
                onSelect={setSelected}
                selectedId={selected?.test_id}
                maxRows={24}
              />
              <div>
                <div className="label" style={{ marginBottom: 14 }}>causes</div>
                <div className="bars">
                  {causes.map(([cause, n]) => (
                    <div className="bar-row" key={cause}>
                      <div style={{ display: "flex", justifyContent: "space-between" }}>
                        <span className="label">{cause}</span>
                        <span className="mono">{n}</span>
                      </div>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{
                            width: `${(n / Math.max(1, report.flaky_tests.length)) * 100}%`,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                  {causes.length === 0 && (
                    <p className="mono" style={{ color: "var(--bone-dim)" }}>No causes — nothing flipped.</p>
                  )}
                </div>
                {known && (
                  <div className="detail" style={{ marginTop: 22 }}>
                    <div className="label">prioritisation vs random</div>
                    <h3 className="display" style={{ fontSize: 28 }}>known flaky</h3>
                    <pre>{JSON.stringify(known, null, 2)}</pre>
                    {summary?.prioritisation?.confirmed_flaky && (
                      <>
                        <div className="label" style={{ marginTop: 16 }}>confirmed flaky</div>
                        <pre>{JSON.stringify(summary.prioritisation.confirmed_flaky, null, 2)}</pre>
                      </>
                    )}
                  </div>
                )}
              </div>
            </div>

            {selected && (
              <div className="detail">
                <div className="label">{selected.kind} · rank {selected.rank}</div>
                <h3 className="display">{shortTest(selected.test_id)}</h3>
                <p className="mono" style={{ fontSize: 12, color: "var(--bone-dim)", marginBottom: 12 }}>
                  {selected.test_id}
                  {selected.known_flaky ? ` · IDoFT: ${selected.known_flaky}` : " · not in IDoFT"}
                </p>
                <pre>
                  {[...(selected.evidence || [])].join("\n")}
                  {"\n\n"}outcomes: {JSON.stringify(selected.outcomes, null, 2)}
                  {"\n"}static: {(selected.static_signals || []).join(", ") || "—"}
                </pre>
              </div>
            )}

            <div className="section" style={{ borderTop: "1px solid var(--rule)", marginTop: 36, paddingTop: 36 }}>
              <div className="label" style={{ marginBottom: 14 }}>risk ranking (static, top 80)</div>
              <table className="field-table">
                <thead>
                  <tr>
                    <th>rank</th>
                    <th>risk</th>
                    <th>known</th>
                    <th>signals</th>
                    <th>test</th>
                  </tr>
                </thead>
                <tbody>
                  {(report.ranking || []).map((r) => (
                    <tr key={r.test_id}>
                      <td className="mono">{r.rank}</td>
                      <td className="mono">{r.risk.toFixed(3)}</td>
                      <td className="mono">{r.known_flaky ? String(r.known_flaky) : ""}</td>
                      <td className="mono">{(r.static_signals || []).join(", ")}</td>
                      <td className="mono">{r.test_id}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </main>
    </div>
  );
}
