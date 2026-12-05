import { useMemo, useState } from "react";
import { FlakyTest, shortTest } from "../shared/data";

type Props = {
  tests: FlakyTest[];
  runLabels: string[];
  title?: string;
  onSelect?: (t: FlakyTest) => void;
  selectedId?: string;
  maxRows?: number;
};

export function FlipMatrix({ tests, runLabels, title, onSelect, selectedId, maxRows = 18 }: Props) {
  const [hover, setHover] = useState<string | null>(null);
  const rows = useMemo(() => tests.slice(0, maxRows), [tests, maxRows]);
  const cols = Math.max(runLabels.length, 1);

  return (
    <div className="matrix">
      <div className="matrix-head">
        <div>
          <div className="label">{title || "flip matrix"}</div>
          <div className="mono" style={{ marginTop: 6, fontSize: 12, color: "var(--bone-dim)" }}>
            {rows.length} flaky × {cols} runs · signal = fail
          </div>
        </div>
        <div className="label">{hover || selectedId || "hover a row"}</div>
      </div>
      <table className="matrix-table">
        <thead>
          <tr>
            <th className="matrix-label">test</th>
            {runLabels.map((l) => (
              <th key={l} title={l}>{l.replace(/targeted\+?/i, "t").slice(0, 10)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((t) => {
            const map = new Map<number, string>();
            for (const [idx, out] of t.timeline || []) map.set(idx, out);
            return (
              <tr
                key={t.test_id}
                data-cursor="OPEN"
                onMouseEnter={() => setHover(shortTest(t.test_id))}
                onMouseLeave={() => setHover(null)}
                onClick={() => onSelect?.(t)}
                style={{ cursor: "none", opacity: selectedId && selectedId !== t.test_id ? 0.45 : 1 }}
              >
                <td className="matrix-label" title={t.test_id}>
                  <span style={{ color: t.cause === "order-dependent" ? "var(--signal)" : "inherit" }}>
                    {shortTest(t.test_id)}
                  </span>
                </td>
                {runLabels.map((_, i) => {
                  const out = map.get(i);
                  const cls = out === "f" ? "fail" : out === "p" ? "pass" : out ? "skip" : "";
                  return (
                    <td key={`${t.test_id}-${i}`}>
                      <span className={`cell ${cls}`} title={`${runLabels[i]}: ${out || "—"}`} />
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
      {tests.length === 0 && (
        <p className="mono" style={{ color: "var(--bone-dim)", marginTop: 12 }}>
          No confirmed flaky tests in this report.
        </p>
      )}
    </div>
  );
}
