/**
 * Files the page hands out from its own data, with no server: a Blob (or a data URL) behind a
 * temporary link with the download attribute. Works from file://.
 */
import { isNum } from "@/lib/format";
import type { ArmKey, FepBlock, MdValidationBlock } from "@/lib/types";

import { ARM_KEYS, ARM_NAME, legArms } from "./model";
import type { EdgeItem, LegItem, SystemItem, TrajectoryItem } from "./model";

function click(href: string, name: string): void {
  const link = document.createElement("a");
  link.href = href;
  link.download = name;
  link.rel = "noopener";
  link.style.display = "none";
  document.body.appendChild(link);
  link.click();
  link.remove();
}

export function downloadText(name: string, text: string, mime = "text/plain"): void {
  const url = URL.createObjectURL(new Blob([text], { type: `${mime};charset=utf-8` }));
  click(url, name);
  // the browser reads the blob when the click is handled; a minute is far more than it needs
  window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

export function downloadDataUrl(name: string, dataUrl: string): void {
  click(dataUrl, name);
}

function cell(value: unknown): string {
  if (value === null || value === undefined) return "";
  const text = typeof value === "number" ? String(value) : String(value);
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

export function toCsv(header: string[], rows: unknown[][]): string {
  return `${[header, ...rows].map((row) => row.map(cell).join(",")).join("\n")}\n`;
}

/**
 * One row per timed block of each arm: the numbers behind the rates of a benchmark system. Every
 * row carries the data-quality marks of its run, because a file that leaves the page is the one
 * place where the numbers travel without the page around them: the flags of the row's arm, the
 * flags of the run as a whole, the notes of the run and the verdict, as codes of the result file
 * joined with ";". They are the page's own marks (item.marks, item.quality), so the file says
 * what the card says: a clock mismatch is a note, also for an older file that lists it as a flag.
 */
export function systemCsv(item: SystemItem): string {
  const rows: unknown[][] = [];
  const codes = (kind: "flag" | "note", scope: string) =>
    item.marks
      .filter((mark) => mark.kind === kind && mark.scope === scope)
      .map((mark) => mark.code)
      .join(";");
  const [runFlags, runNotes] = [codes("flag", ""), codes("note", "")];
  const clean = item.quality === "clean" ? true : item.quality === "flagged" ? false : "";
  for (const key of ARM_KEYS) {
    const arm = item.run?.[key];
    const repeats = arm?.repeats ?? [];
    const marks = [codes("flag", ARM_NAME[key].label), runFlags, runNotes, clean];
    if (repeats.length) {
      repeats.forEach((repeat, r) => (repeat.blocks_ns_per_day ?? []).forEach((value, b) => rows.push([item.id, item.ensemble, key, r + 1, repeat.order_position, b + 1, value, repeat.block_steps, repeat.disturbed, repeat.host?.cpu_canary_ratio, ...marks])));
    } else (arm?.blocks_ns_per_day ?? []).forEach((value, b) => rows.push([item.id, item.ensemble, key, "", "", b + 1, value, "", "", "", ...marks]));
  }
  return toCsv(["system", "ensemble", "arm", "repeat", "order_position", "block", "ns_per_day", "block_steps", "disturbed", "cpu_canary_ratio", "arm_flags", "run_flags", "run_notes", "run_clean"], rows);
}

/** The time series of both arms of demo1, one row per report interval. */
export function trajectoryCsv(demo1: MdValidationBlock): string {
  const columns = ["temperature_k", "density_g_ml", "potential_kj_mol", "volume_nm3"] as const;
  const rows: unknown[][] = [];
  for (const key of ARM_KEYS) {
    const series = demo1.series?.[key];
    (series?.time_ps ?? []).forEach((time, i) => rows.push([key, time, ...columns.map((column) => series?.[column]?.[i])]));
  }
  return toCsv(["arm", "time_ps", ...columns], rows);
}

/** A lambda as the schedule means it: 0.30000000000000004 is written 0.3 (six decimals at most, no trailing zeros). */
function lambdaText(value: unknown): unknown {
  return typeof value === "number" && Number.isFinite(value) ? Number(value.toFixed(6)) : value;
}

/** One row per lambda window and arm of a leg: the free-energy profile, the overlap to the next window and the timings. */
export function legCsv(fep: FepBlock, legId: string): string {
  const arms = legArms(fep);
  const rows: unknown[][] = [];
  for (const key of ARM_KEYS as ArmKey[]) {
    const engine = arms[key];
    if (!engine) continue;
    const n = Math.max(engine.windows?.length ?? 0, engine.free_energy_profile?.length ?? 0);
    for (let i = 0; i < n; i++) {
      const window = engine.windows?.[i];
      const point = engine.free_energy_profile?.[i];
      rows.push([legId, key, i, lambdaText(window?.lambda ?? point?.lambda ?? fep.lambdas?.[i]), point?.dg_kcal_mol, point?.ddg_kcal_mol, engine.neighbour_overlap?.[i], window?.ns_per_day_p50 ?? window?.ns_per_day, window?.dynamics_s, window?.energy_s, window?.setup_s, window?.n_samples, window?.disturbed, window?.finite]);
    }
  }
  return toCsv(["leg", "arm", "window", "lambda", "dg_kcal_mol", "ddg_kcal_mol", "overlap_to_next_window", "ns_per_day", "dynamics_s", "energy_s", "setup_s", "n_samples", "disturbed", "finite"], rows);
}

/** JSON of a value with the bulky per-sample traces left out (they stay in the result files). */
export function compactJson(value: unknown): string {
  return JSON.stringify(
    value,
    (key, inner) => {
      if (key === "trace" || key === "svg" || key === "pdb" || key === "xyz") return undefined;
      if (typeof inner === "number" && !isNum(inner)) return null;
      return inner;
    },
    2,
  );
}

export function systemJson(item: SystemItem): string {
  return compactJson({ system: item.system });
}

export function trajectoryJson(item: TrajectoryItem): string {
  return compactJson({ demo1: item.demo1 });
}

export function edgeJson(edge: EdgeItem, leg: LegItem): string {
  return compactJson({ binding: edge.binding, leg: leg.id, [`fep_${leg.id}`]: leg.fep });
}
