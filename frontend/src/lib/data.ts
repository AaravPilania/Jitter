export type ProjectSummary = {
  name: string;
  url?: string;
  sha?: string;
  build?: string;
  language?: string;
  mode?: string;
  static_only_reason?: string;
  n_tests_static?: number;
  n_tests_executed?: number;
  test_executions?: number;
  suite_runs?: number;
  known_flaky?: number;
  confirmed_flaky?: number;
  confirmed_and_known?: number;
  confirmed_not_in_idoft?: number;
  cause_counts?: Record<string, number>;
  prioritisation?: any;
  scan_seconds?: number;
  model?: string;
  toolchain?: string;
};

export type IndexData = {
  generated_from: string;
  projects: ProjectSummary[];
  totals: {
    projects: number;
    active: number;
    confirmed_flaky: number;
    known_flaky: number;
    test_executions: number;
  };
};

export type FlakyTest = {
  test_id: string;
  rank?: number;
  risk?: number;
  cause?: string;
  kind?: string;
  evidence?: string[];
  static_signals?: string[];
  outcomes?: Record<string, { passed: number; failed: number }>;
  known_flaky?: string | boolean | null;
  found_by?: string;
  timeline?: Array<[number, string]>;
};

export type ScanReport = {
  jitter_version: string;
  generated_at: string;
  repo: { url?: string; sha?: string; build?: string; language?: string };
  model?: string;
  n_tests_static: number;
  mode: string;
  static_only_reason?: string;
  known_flaky?: { source?: string; n?: number };
  n_tests_executed?: number;
  suite_seconds_original_order?: number;
  test_executions_total?: number;
  flaky_tests: FlakyTest[];
  consistently_failing?: string[];
  cause_counts?: Record<string, number>;
  runs: Array<{
    label: string;
    order: string;
    stress: string;
    seed?: number | string | null;
    wall_seconds?: number;
    n_executions?: number;
    n_failed?: number;
  }>;
  ranking?: Array<{
    test_id: string;
    file?: string;
    rank: number;
    risk: number;
    static_signals?: string[];
    known_flaky?: string | boolean | null;
  }>;
  prioritisation?: any;
  runtime_seconds?: number;
  stress_skipped?: string[];
};

export type RankerCV = {
  generated_at?: string;
  dataset?: any;
  models?: Record<string, any>;
  selected?: string;
};

async function getJson<T>(path: string): Promise<T | null> {
  try {
    const res = await fetch(path);
    if (!res.ok) return null;
    return (await res.json()) as T;
  } catch {
    return null;
  }
}

export type RankerEval = {
  generated_at?: string;
  selected?: string;
  compute_seconds?: number;
  ablation?: Array<{
    model: string;
    selected?: boolean;
    frac_80?: number[];
    rand_frac_80?: number;
    reruns_ratio_80?: number[];
    ap?: number[];
    pooled_pr_auc?: number[];
    pooled_roc_auc?: number[];
    pr_curve?: { recall: number[]; precision: number[]; ap: number; prevalence: number };
  }>;
  category_classifier?: Record<string, unknown>;
  baseline_comparison?: Record<string, unknown>;
};

export const loadIndex = () => getJson<IndexData>("/data/index.json");
export const loadScan = (name: string) => getJson<ScanReport>(`/data/${name}.json`);
export const loadRanker = () => getJson<RankerCV>("/data/ranker_cv.json");
export const loadRankerEval = () => getJson<RankerEval>("/data/ranker_eval.json");

export function fmt(n: number | undefined | null, digits = 0) {
  if (n == null || Number.isNaN(n)) return "—";
  return n.toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });
}

export function shortSha(sha?: string) {
  return sha ? sha.slice(0, 12) : "—";
}

export function shortTest(id: string) {
  const parts = id.split(/::|\./);
  return parts[parts.length - 1] || id;
}
