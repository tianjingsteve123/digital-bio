/**
 * What the top bar says about the data as a whole: what kind it is (a synthetic sample, a
 * simulated run) and how many runs of the MD benchmark carry a data-quality flag. The notices
 * under the bar are computed in src/lib/quality.ts (pageNotices), for every mode alike.
 */
import { isSimulated } from "@/lib/derive";
import type { Dashboard } from "@/lib/types";

import { buildProject } from "./model";

/** "sample": synthetic numbers; "simulated": stock OpenMM behind the plugin's names; null: a real measurement. */
export function dataKind(data: Dashboard): "sample" | "simulated" | null {
  if (data.source !== "measured") return "sample";
  return isSimulated(data) ? "simulated" : null;
}

/**
 * The count behind the chip in the top bar: runs of the MD benchmark that carry a data-quality
 * flag, out of all that have a run. Counted by the page's one rule (runFlagItems of
 * src/lib/derive.ts, through the project's items), not read from demo2's summary: the summary of
 * a file written by an older demo2 counts a run that carries nothing but the clock note
 * (clock_mismatch) as flagged, and the chip must agree with the rows.
 */
export function flagSummary(data: Dashboard): { flagged: number; runs: number; clean: number; flags: number } | null {
  const project = buildProject(data);
  const systems = [...project.proteins, ...project.references].filter((s) => s.run);
  if (!systems.length) return null;
  const flagged = systems.filter((s) => s.quality === "flagged");
  return { flagged: flagged.length, runs: systems.length, clean: systems.filter((s) => s.quality === "clean").length, flags: flagged.reduce((sum, s) => sum + s.marks.filter((m) => m.kind === "flag").length, 0) };
}
