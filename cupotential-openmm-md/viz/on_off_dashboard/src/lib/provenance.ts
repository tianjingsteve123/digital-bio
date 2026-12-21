/**
 * Where what is on screen comes from, in the order a reader asks: which data, measured when, built
 * when. Computed from the data object for the footer of the shell and for the line a full-screen
 * scene of the story carries in its place.
 *
 * A data set can be a mix of runs (demo1 and demo2 from one night, demo3 from another, measured
 * with another version of the shared code). The footer therefore prints the SPAN of the recorded
 * runs, not the date of one of them, and `mixedCode` names the shared files whose fingerprints
 * differ between the runs.
 */
import { legsOf } from "./derive";
import type { Dashboard, Environment } from "./types";
import { bi } from "./words";
import type { Bi, Lang } from "./words";

/**
 * The licence note of the footer. The boundary is the licence's own: "to third parties without
 * NVIDIA's prior written permission". It binds whoever runs the software, a partner from their
 * own side as well, so it is never worded as a line drawn around NVIDIA. The footer is one line that is cut
 * at its end in a narrow window: the rule stands first, what it covers and where it is written
 * last, and the sentence is short enough to stand whole beside the provenance at 1440 px (the
 * English one therefore does not repeat the name of the software, which the top bar carries).
 */
export const LICENCE_NOTE: Bi = bi(
  "未经 NVIDIA 事先书面许可，不得向第三方分发或披露 cuPotential 的性能、基准、精度或功能数据（许可证第 2.12 条）。",
  "No distribution or disclosure to third parties without NVIDIA's prior written permission: performance, benchmark, accuracy or functionality data (licence 2.12).",
);

export interface RecordedRun {
  /** "demo1", "demo2", "demo3 · complex" */
  name: string;
  env: Environment | undefined;
}

/** The runs the data set holds, each with the environment block it recorded. */
export function recordedRuns(data: Dashboard): RecordedRun[] {
  const legs = legsOf(data);
  return [
    ...(data.md_validation ? [{ name: "demo1", env: data.md_validation.environment }] : []),
    ...(data.md ? [{ name: "demo2", env: data.md.environment }] : []),
    ...legs.map((leg) => ({ name: legs.length > 1 ? `demo3 · ${leg.id}` : "demo3", env: leg.fep.environment })),
  ];
}

const minute = (date: string) => date.replace("T", " ").slice(0, 16);

/** The earliest and the latest start of the recorded runs ("2026-01-02 03:04"), or null when no run records a date. */
export function measuredSpan(data: Dashboard): { from: string; to: string } | null {
  const dates = recordedRuns(data)
    .map((run) => run.env?.date)
    .filter((date): date is string => typeof date === "string" && date.length >= 16)
    .map(minute)
    .sort();
  const fallback = typeof data.environment?.date === "string" ? minute(data.environment.date) : null;
  if (!dates.length) return fallback ? { from: fallback, to: fallback } : null;
  return { from: dates[0], to: dates[dates.length - 1] };
}

/** "2026-01-02 03:04" or "2026-01-02 03:04 to 05:06" (the day is not repeated when both ends share it). */
export function spanWords(span: { from: string; to: string }, lang: Lang): string {
  if (span.from === span.to) return span.from;
  const to = span.to.slice(0, 10) === span.from.slice(0, 10) ? span.to.slice(11) : span.to;
  return lang === "zh" ? `${span.from} 至 ${to}` : `${span.from} to ${to}`;
}

/** Files of the measuring code that more than one run fingerprints, and that differ between runs: {file: {fingerprint: [runs]}}. */
export function mixedCode(data: Dashboard): Record<string, Record<string, string[]>> {
  const seen: Record<string, Record<string, string[]>> = {};
  for (const run of recordedRuns(data)) {
    for (const [file, hash] of Object.entries(run.env?.code ?? {})) {
      ((seen[file] ??= {})[String(hash)] ??= []).push(run.name);
    }
  }
  return Object.fromEntries(Object.entries(seen).filter(([, hashes]) => Object.keys(hashes).length > 1));
}

/** The provenance line: the kind of data and where it came from, when it was measured, when the page was built. */
export function provenanceWords(data: Dashboard, lang: Lang, simulated: boolean): string {
  const zh = lang === "zh";
  const span = measuredSpan(data);
  const parts = [
    data.source === "measured" ? (simulated ? (zh ? "数据：模拟运行" : "data: simulated run") : zh ? `数据：实测${data.results_dir ? `（${data.results_dir}/）` : ""}` : `data: measured${data.results_dir ? ` (${data.results_dir}/)` : ""}`) : zh ? "数据：合成样例（src/data/sample.json）" : "data: synthetic sample (src/data/sample.json)",
    // the recorded dates are the starts of the runs: a span is worded as one, so that it is not read as "the measurement ended then"
    data.source === "measured" && span ? (span.from === span.to ? (zh ? `运行开始于 ${span.from}` : `run started ${span.from}`) : zh ? `各次运行开始于 ${spanWords(span, lang)}` : `runs started ${spanWords(span, lang)}`) : null,
    // the sample carries a fixed stamp so that it is reproducible: not a build time, so not shown as one
    data.source === "measured" && data.generated ? (zh ? `页面由 build.sh 构建于 ${minute(data.generated)}` : `page built by build.sh ${minute(data.generated)}`) : null,
  ];
  return parts.filter(Boolean).join(" · ");
}
