/**
 * Constants and small selectors over the data object. Nothing here estimates anything: the
 * selectors pick, sort and take minima / maxima of numbers that the demos measured, and they
 * read both the current result format (data contract v2) and the older one (v1).
 */
import { fixed, isNum, signed } from "./format";
import type { Arm, ArmKey, Dashboard, Ensemble, FepBlock, MdBlock, MdSystem, MdValidationBlock, Num, Run } from "./types";
import { bi } from "./words";
import type { Bi, Lang } from "./words";

/** Series colours, as CSS variables so that both themes resolve them. */
export const COLOR = {
  off: "var(--off)",
  on: "var(--on)",
  offSoft: "var(--off-soft)",
  onSoft: "var(--on-soft)",
  ink: "var(--ink)",
  muted: "var(--ink-3)",
} as const;

export const ARMS: { key: ArmKey; label: string; long: string; longZh: string; name: string; nameZh: string; color: string; soft: string }[] = [
  { key: "off", label: "OFF", long: "OFF, stock OpenMM", longZh: "OFF，原版 OpenMM", name: "stock OpenMM", nameZh: "原版 OpenMM", color: COLOR.off, soft: COLOR.offSoft },
  { key: "on", label: "ON", long: "ON, cuPotential", longZh: "ON，cuPotential", name: "cuPotential", nameZh: "cuPotential", color: COLOR.on, soft: COLOR.onSoft },
];

export const ENSEMBLES: Ensemble[] = ["nvt", "npt"];

/**
 * Published context, from NVIDIA's chart for cuPotential (tag v0.3.5): NPT, mixed precision,
 * systems of 24k to 409k atoms on seven other GPUs; the largest speedup on each GPU lies between
 * 2.64x and 3.99x. The RTX 5000 Ada of this project is not among them: context, not a target.
 */
export const PUBLISHED = { low: 2.64, high: 3.99, atomsLow: 24_000, atomsHigh: 409_000 } as const;

/**
 * Limits demo3_fep_on_off.py applies in its Hamiltonian check: relative energy difference,
 * relative force RMSE over all atoms, relative force difference on the alchemical atoms.
 * The pass / fail flag itself always comes from the data (within_limits).
 */
export const HAMILTONIAN_LIMITS: Record<"pme" | "prolate", [number, number, number]> = {
  pme: [1e-5, 2e-4, 2e-4],
  prolate: [1e-4, 1e-3, 2e-3],
};

/**
 * Thresholds of the measuring code as data contract v2 states them. A result file that records
 * its own (settings.flag_thresholds, settings.quiet_check, environment.quiet_check) overrides
 * them: see threshold().
 */
export const CONTRACT = {
  quietUtilizationPct: 15,
  repeatsDisagreePct: 10,
  noisySpreadPct: 10,
  cpuContentionRatio: 1.3,
  clockMismatch: 0.05,
  throttledFraction: 0.1,
  pooledBlocksForPercentiles: 40,
} as const;

/**
 * The names of the two end states from an edge's description, or null: "benzene -> toluene
 * (solvent leg)" and "ejm_31 -> ejm_42 bound to TYK2 (complex leg)" give the two ligand names.
 */
export function endStates(edge: string | undefined | null): [string, string] | null {
  const match = edge?.match(/^\s*(.+?)\s*(?:->|→|\s+to\s+)\s*(.+?)\s*(?:\s(?:bound to|in|on|with)\s.*|[(,].*)?$/);
  return match ? [match[1], match[2]] : null;
}

/** An edge's description as it is printed: the ASCII arrow of the result file becomes a real one. */
export function edgeText(edge: string | undefined | null): string | null {
  return typeof edge === "string" && edge.trim() ? edge.replace(/\s*->\s*/g, " → ") : null;
}

export interface Leg {
  /** "complex" | "solvent" | the name the file gives | "single" for the one-leg file of an older demo3 */
  id: string;
  /** "Complex leg", "Solvent leg": how the leg is named on the page */
  label: string;
  /** what the leg is, in a few words */
  what: string;
  /** the two above in both languages */
  labelBi: Bi;
  whatBi: Bi;
  fep: FepBlock;
}

const LEG_WORDS: Record<string, [string, string]> = {
  complex: ["Complex leg", "the ligand bound to the protein"],
  solvent: ["Solvent leg", "the ligand alone in water"],
};
const LEG_WORDS_ZH: Record<string, [string, string]> = {
  complex: ["复合物支", "配体结合在蛋白口袋里"],
  solvent: ["溶剂支", "配体单独在水里"],
};

function legOf(id: string, fep: FepBlock, fallback: string): Leg {
  const [label, what] = [LEG_WORDS[id]?.[0] ?? fallback, LEG_WORDS[id]?.[1] ?? "one leg of the edge"];
  return { id, label, what, labelBi: bi(LEG_WORDS_ZH[id]?.[0] ?? (id === "single" ? "FEP 这一支" : `${id} 支`), label), whatBi: bi(LEG_WORDS_ZH[id]?.[1] ?? "这条边的一支", what), fep };
}

/**
 * The FEP legs of the data set, complex first. A current demo3 writes one result file per leg
 * (fep_legs); an older one wrote a single file (fep), which is one leg here.
 */
export function legsOf(data: Dashboard): Leg[] {
  const legs: Leg[] = [];
  const named = data.fep_legs ?? {};
  const order = [...["complex", "solvent"].filter((id) => named[id]), ...Object.keys(named).filter((id) => id !== "complex" && id !== "solvent" && named[id])];
  for (const id of order) {
    const fep = named[id];
    if (fep) legs.push(legOf(id, fep, `${id.charAt(0).toUpperCase()}${id.slice(1)} leg`));
  }
  if (!legs.length && data.fep) legs.push(legOf(typeof data.fep.leg === "string" && data.fep.leg ? data.fep.leg : "single", data.fep, "The FEP leg"));
  return legs;
}

/** The leg with this id, or the first one. */
export function pickLeg(legs: Leg[], id: string | null | undefined): Leg | null {
  return legs.find((leg) => leg.id === id) ?? legs[0] ?? null;
}

/** True for the group name of the benchmark proteins ("JACS / FEP+ benchmark set"). */
function isBenchmarkGroup(group: string | undefined): boolean {
  return typeof group === "string" && /jacs|fep\+|benchmark set/i.test(group);
}

export interface SystemGroup {
  /** "benchmark": the proteins of the JACS / FEP+ set; "reference": everything else; "all": a file that records no groups */
  id: "benchmark" | "reference" | "all";
  /** the group's name as the result file gives it, or null */
  name: string | null;
  title: Bi;
  systems: MdSystem[];
}

/**
 * The systems of demo2 in the groups the result file gives them (contract v3), the benchmark
 * proteins first, each group by atom count. A file without groups gives one group of all systems.
 */
export function groupedSystems(md: MdBlock | null | undefined): SystemGroup[] {
  const systems = sortedSystems(md);
  if (!systems.some((s) => typeof s.group === "string" && s.group)) return systems.length ? [{ id: "all", name: null, title: bi("全部体系", "All systems"), systems }] : [];
  const bench = systems.filter((s) => isBenchmarkGroup(s.group));
  const rest = systems.filter((s) => !isBenchmarkGroup(s.group));
  const groups: SystemGroup[] = [];
  if (bench.length) groups.push({ id: "benchmark", name: bench[0].group ?? null, title: bi(`JACS / FEP+ 基准集的 ${bench.length} 个蛋白`, `${bench[0].group ?? "Benchmark set"}: ${bench.length} proteins`), systems: bench });
  if (rest.length) groups.push({ id: "reference", name: rest[0].group ?? null, title: bi(`参考体系（${rest.length} 个）`, `Reference systems (${rest.length})`), systems: rest });
  return groups;
}

/** Which group a system belongs to: "benchmark", "reference", or "all" in a file without groups. */
export function groupIdOf(md: MdBlock | null | undefined, system: MdSystem): SystemGroup["id"] {
  return groupedSystems(md).find((group) => group.systems.includes(system))?.id ?? "all";
}

/** The name of a system in the result file: the key of structures.targets, of selections and of downloads. */
export function systemId(system: MdSystem): string {
  return system.name ?? system.spec ?? "unnamed system";
}

/** The reference systems by the kind their id starts with: how the page names them in both languages. */
const REFERENCE_TITLES: [RegExp, Bi][] = [
  [/^benzene/i, bi("水中的苯", "Benzene in water")],
  [/^dhfr/i, bi("DHFR", "DHFR")],
  [/^water/i, bi("水盒子", "Water box")],
];

/**
 * How a system is named on the page, in every mode: a benchmark protein by the name its description
 * opens with ("MCL1", "Thrombin", "p38": gene and protein names, not the lower-case ids of the
 * result file), a reference system of a known kind in words, anything else by its id.
 */
export function systemTitle(system: MdSystem): Bi {
  const id = systemId(system);
  const known = REFERENCE_TITLES.find(([pattern]) => pattern.test(id));
  if (known) return known[1];
  const head = system.description?.split(/\s*[(,]/)[0]?.trim();
  // only a description that opens with the id itself, in its proper case, names the system ("MCL1 (JACS ...")
  if (head && head.length <= 16 && head.toLowerCase().replace(/[^a-z0-9]/g, "") === id.toLowerCase().replace(/[^a-z0-9]/g, "")) return bi(head, head);
  return isBenchmarkGroup(system.group) ? bi(id.toUpperCase(), id.toUpperCase()) : bi(id, id);
}

/** Display name of a system in one language (English unless told otherwise). */
export function systemName(system: MdSystem, lang: Lang = "en"): string {
  const title = systemTitle(system);
  return lang === "zh" ? title.zh : title.en;
}

/** The systems of demo2, smallest first; systems without an atom count go last. */
export function sortedSystems(md: MdBlock | null | undefined): MdSystem[] {
  return [...(md?.systems ?? [])].sort((a, b) => (a.n_atoms ?? Infinity) - (b.n_atoms ?? Infinity));
}

/** True when both arms of a run carry a throughput. */
export function hasBothArms(run: Run | undefined): run is Run & { off: Arm; on: Arm } {
  return isNum(run?.off?.ns_per_day) && isNum(run?.on?.ns_per_day);
}

/** Smallest and largest of the finite values, or null. */
export function minMax(values: (number | null | undefined)[]): [number, number] | null {
  const finite = values.filter(isNum);
  return finite.length ? [Math.min(...finite), Math.max(...finite)] : null;
}

/**
 * A number the measuring code recorded somewhere in a settings-like object under one of several
 * possible names (the contract fixes the meaning of the thresholds, not their key), searched one
 * level deep as well; `fallback` (the contract's value) when the file does not record it.
 */
export function threshold(source: Record<string, unknown> | null | undefined, names: string[], fallback: number): { value: number; recorded: boolean } {
  const pools: Record<string, unknown>[] = [];
  if (source) {
    pools.push(source);
    for (const value of Object.values(source)) if (value && typeof value === "object" && !Array.isArray(value)) pools.push(value as Record<string, unknown>);
  }
  for (const name of names) {
    for (const pool of pools) {
      const value = pool[name];
      if (isNum(value)) return { value, recorded: true };
    }
  }
  return { value: fallback, recorded: false };
}

// ---- one arm, read from either format ----------------------------------------------------------

/** Lower and upper bound of an arm's throughput and what they are, from a v2 or a v1 file. */
export function armBounds(arm: Arm | undefined): { low: number | null; high: number | null; kind: string | null } {
  if (isNum(arm?.ns_per_day_low) || isNum(arm?.ns_per_day_high)) {
    return { low: isNum(arm?.ns_per_day_low) ? arm.ns_per_day_low : null, high: isNum(arm?.ns_per_day_high) ? arm.ns_per_day_high : null, kind: arm?.bounds_kind ?? null };
  }
  if (isNum(arm?.ns_per_day_p05) || isNum(arm?.ns_per_day_p95)) {
    return { low: isNum(arm?.ns_per_day_p05) ? arm.ns_per_day_p05 : null, high: isNum(arm?.ns_per_day_p95) ? arm.ns_per_day_p95 : null, kind: "p05-p95" };
  }
  return { low: null, high: null, kind: null };
}

/** What a pair of bounds is, in words: "slowest to fastest timed block" for min-max, "p05 to p95" for percentiles. */
export function boundsWords(kind: string | null | undefined, short = false): string {
  if (kind === "min-max") return short ? "min to max" : "slowest to fastest timed block";
  if (kind === "p05-p95") return short ? "p05 to p95" : "p05 to p95 of the timed blocks";
  return kind ? kind : short ? "low to high" : "low to high bound";
}

/** The bounds kinds that occur among the arms of a file, most frequent first (usually exactly one). */
export function boundsKinds(md: MdBlock | null | undefined): string[] {
  const count = new Map<string, number>();
  for (const system of md?.systems ?? []) {
    for (const ensemble of ENSEMBLES) {
      for (const key of ["off", "on"] as const) {
        const kind = armBounds(system.runs?.[ensemble]?.[key]).kind;
        if (kind) count.set(kind, (count.get(kind) ?? 0) + 1);
      }
    }
  }
  return [...count.entries()].sort((a, b) => b[1] - a[1]).map(([kind]) => kind);
}

/** Seconds to build an arm's Context (v2: context_seconds; v1: setup_seconds). */
export function contextSeconds(arm: Arm | undefined): Num {
  return arm?.context_seconds ?? arm?.setup_seconds ?? arm?.notes?.context_seconds ?? arm?.notes?.setup_seconds;
}

/** ns/day per watt of GPU board power (v2: median over the repeats; v1: pooled median over one repeat's power). */
export function perWatt(arm: Arm | undefined): Num {
  return arm?.ns_per_day_per_gpu_board_watt ?? arm?.ns_per_day_per_watt;
}

/** Steps per timed block of an arm: one value per repeat in a v2 file, one for the arm in a v1 file. */
export function blockSteps(arm: Arm | undefined): number[] {
  const perRepeat = (arm?.repeats ?? []).map((r) => r.block_steps).filter(isNum);
  return perRepeat.length ? perRepeat : isNum(arm?.block_steps) ? [arm.block_steps] : [];
}

/** Number of pooled timed blocks of an arm. */
export function blockCount(arm: Arm | undefined): number | null {
  return isNum(arm?.n_blocks) ? arm.n_blocks : Array.isArray(arm?.blocks_ns_per_day) ? arm.blocks_ns_per_day.length : null;
}

// ---- what the GPU ran at, per arm ---------------------------------------------------------------

function medianOf(values: Num[]): number | null {
  const finite = values.filter(isNum).sort((a, b) => a - b);
  if (!finite.length) return null;
  const mid = finite.length >> 1;
  return finite.length % 2 ? finite[mid] : (finite[mid - 1] + finite[mid]) / 2;
}

/**
 * The GPU under load for one arm, as the page prints it everywhere: the median over the repeats of
 * each repeat's median (what demo2's clock_ratio_on_over_off is the quotient of), and only for a
 * file without per-repeat medians the summary of its typical repeat. One function, so that the
 * same quantity never has two values on one page.
 */
export function armGpu(arm: Arm | undefined): { clockMhz: number | null; powerW: number | null; temperatureC: number | null; utilizationPct: number | null; perRepeat: boolean } {
  const repeats = arm?.repeats ?? [];
  const over = (pick: (gpu: NonNullable<Arm["gpu"]>) => Num) => medianOf(repeats.map((repeat) => (repeat.gpu ? pick(repeat.gpu) : null)));
  const first = (...values: Num[]): number | null => values.find(isNum) ?? null;
  return {
    clockMhz: first(arm?.clock_mhz_p50_median, over((gpu) => gpu.clock_mhz_p50), arm?.gpu?.clock_mhz_p50),
    powerW: first(arm?.power_w_p50_median, over((gpu) => gpu.power_w_p50), arm?.gpu?.power_w_p50),
    temperatureC: first(arm?.temperature_c_p50_median, over((gpu) => gpu.temperature_c_p50), arm?.gpu?.temperature_c_p50),
    utilizationPct: first(over((gpu) => gpu.utilization_pct_p50), arm?.gpu?.utilization_pct_p50),
    perRepeat: isNum(arm?.clock_mhz_p50_median) || repeats.some((repeat) => isNum(repeat.gpu?.clock_mhz_p50)),
  };
}

/** The share by which the GPU board power of one arm has to lie below that of the other before the page says so. */
export const POWER_GAP = 0.05;

/**
 * Which arm of a run draws more than POWER_GAP less GPU board power than the other: "off" or "on",
 * "same" when neither does (the two are within POWER_GAP of each other), null when the powers are
 * not recorded. The test is the same in both directions; `share` is what the lower arm is short of
 * the higher one, as a fraction of the higher one.
 */
export function lowerPowerArm(run: Run | undefined): { arm: "off" | "on" | "same"; share: number } | null {
  const [off, on] = [armGpu(run?.off).powerW, armGpu(run?.on).powerW];
  if (!isNum(off) || !isNum(on) || Math.max(off, on) <= 0) return null;
  const share = 1 - Math.min(off, on) / Math.max(off, on);
  return { arm: share > POWER_GAP ? (off < on ? "off" : "on") : "same", share };
}

// ---- data-quality flags and notes of one MD run -------------------------------------------------

/** "12.3 %" spread of the repeat medians of an arm around their median, or null. */
function repeatSpreadPct(arm: Arm | undefined): number | null {
  const recorded = (arm as { repeats_disagreement_pct?: Num } | undefined)?.repeats_disagreement_pct;
  if (isNum(recorded)) return recorded;
  const per = (arm?.ns_per_day_per_repeat ?? []).filter(isNum).sort((a, b) => a - b);
  if (per.length < 2) return null;
  const mid = per.length % 2 ? per[per.length >> 1] : (per[per.length / 2 - 1] + per[per.length / 2]) / 2;
  return mid > 0 ? (100 * (per[per.length - 1] - per[0])) / mid : null;
}

/** The two arms' GPU core clocks under load, in words: what "clock_mismatch" records. */
function clockWords(run: Run | undefined): Bi {
  const ratio = run?.clock_ratio_on_over_off;
  const [off, on] = [armGpu(run?.off).clockMhz, armGpu(run?.on).clockMhz];
  const mhz = isNum(off) && isNum(on) ? [`（OFF ${fixed(off, 0)} MHz，ON ${fixed(on, 0)} MHz）`, ` (OFF ${fixed(off, 0)} MHz, ON ${fixed(on, 0)} MHz)`] : ["", ""];
  return bi(`两条路径的 GPU 核心频率不同${isNum(ratio) ? `：ON ÷ OFF = ${fixed(ratio, 3)}` : ""}${mhz[0]}`, `GPU core clocks differ between the arms${isNum(ratio) ? `: ON ÷ OFF = ${fixed(ratio, 3)}` : ""}${mhz[1]}`);
}

/** One flag code of demo2 (contract B) in words, both languages; an unknown code is shown as it is. */
function flagWords(code: string, arm: Arm | undefined, run: Run | undefined): Bi {
  switch (code) {
    case "disturbed": {
      const [n, of] = [arm?.disturbed_repeats, arm?.n_repeats];
      return isNum(n) && n > 0
        ? bi(`${isNum(of) ? of : "若干"} 次重复里有 ${n} 次 GPU 被别的任务占用`, `GPU shared with another job in ${n} of ${isNum(of) ? of : "its"} repeats`)
        : bi("某次重复时 GPU 被别的任务占用", "GPU shared with another job during a repeat");
    }
    case "quiet_check_unavailable":
      return bi("GPU 空闲检查没能运行，不能排除外来负载", "the quiet-GPU check could not run, so a foreign load is not ruled out");
    case "unstable":
      return bi("不稳定（某次重复的最后两个计时块不一致）", "not stable (the last two timed blocks of a repeat disagree)");
    case "repeats_disagree": {
      const spread = repeatSpreadPct(arm);
      return bi(`各次重复不一致${isNum(spread) ? `：各次中位数的跨度是它们中位数的 ${fixed(spread, 1)} %` : ""}`, `repeats disagree${isNum(spread) ? `: their medians span ${fixed(spread, 1)} % of the median of the repeat medians` : ""}`);
    }
    case "noisy": {
      const worst = minMax((arm?.repeats ?? []).map((r) => r.spread_pct))?.[1];
      return bi(`噪声大${isNum(worst) ? `：某次重复的计时块相差 ${fixed(worst, 1)} %` : ""}`, `noisy${isNum(worst) ? `: the timed blocks of one repeat spread by ${fixed(worst, 1)} %` : ": the timed blocks of a repeat spread widely"}`);
    }
    case "cpu_contention": {
      const worst = minMax((arm?.repeats ?? []).map((r) => r.host?.cpu_canary_ratio))?.[1];
      return bi(`某次重复之前 CPU 被占用${isNum(worst) ? `（金丝雀循环是最快一次的 ${fixed(worst, 2)}×）` : ""}`, `CPU contention before a repeat${isNum(worst) ? ` (canary ${fixed(worst, 2)}× the fastest)` : ""}`);
    }
    case "non_finite":
      return bi("势能不是有限值", "potential energy not finite");
    case "clock_mismatch":
      return clockWords(run);
    case "missing_arm":
      return bi("缺一条路径", "an arm is missing");
    default:
      return bi(code.replace(/_/g, " "), code.replace(/_/g, " "));
  }
}

/** A flag code as a short word for a chip or a count: "unstable" -> "not stable" / "不稳定". */
export function flagShort(code: string): Bi {
  const words: Record<string, Bi> = {
    disturbed: bi("GPU 被占用", "GPU shared"),
    quiet_check_unavailable: bi("无空闲检查", "no quiet check"),
    unstable: bi("不稳定", "not stable"),
    repeats_disagree: bi("重复不一致", "repeats disagree"),
    noisy: bi("噪声大", "noisy"),
    cpu_contention: bi("CPU 被占用", "CPU contention"),
    non_finite: bi("非有限值", "not finite"),
    clock_mismatch: bi("频率不同", "clocks differ"),
    missing_arm: bi("缺一条路径", "arm missing"),
    short_of_repeats: bi("重复次数不足", "short of repeats"),
    unexplained: bi("未说明原因", "no reason recorded"),
  };
  return words[code] ?? bi(code.replace(/_/g, " "), code.replace(/_/g, " "));
}

/** Codes of conditions a run records beside its numbers that are not a blemish of the measurement: shown as notes, never counted as flags. */
export const NOTE_CODES = new Set(["clock_mismatch"]);

export interface RunFlag {
  /** the arm the flag belongs to, or "run" for a flag of the run as a whole */
  arm: "off" | "on" | "run";
  code: string;
  text: Bi;
  /** the number is not a measurement at all (not finite, an arm missing) */
  critical: boolean;
}

/**
 * Data-quality flags of one measured run (one system under one ensemble). Empty for a clean
 * run. Nothing here is a judgement of this page:
 *   - a v2 file carries the flags itself (run.flags per arm and for the run, run.clean);
 *   - for a v1 file the conditions demo2 recorded then are read instead: stable == false,
 *     finite == false, disturbed_repeats > 0;
 *   - in both, an arm with fewer repeats than the run was asked for (an interrupted run).
 * Throttling is not among them: a throttle flag says under which limit the GPU was running, not
 * that a measurement went wrong (demo2_md_on_off.py, "GPU clocks and throttle flags" in its
 * module header), so it is shown with the clocks in the GPU section.
 */
export function runFlagItems(run: Run | undefined, plannedRepeats?: number | null): RunFlag[] {
  const flags: RunFlag[] = [];
  if (!run) return flags;
  // decided once, for every mode: a code of NOTE_CODES is a note even where an older file lists it among the flags
  let noted = Array.isArray(run.notes) && run.notes.length > 0;
  const arms = [
    ["off", run.off],
    ["on", run.on],
  ] as const;
  const push = (arm: RunFlag["arm"], code: string, text: Bi) => {
    if (NOTE_CODES.has(code)) noted = true;
    else flags.push({ arm, code, text, critical: code === "non_finite" || code === "missing_arm" });
  };
  const recorded = run.flags && typeof run.flags === "object";
  if (recorded) {
    for (const [key, arm] of arms) for (const code of run.flags?.[key] ?? []) push(key, String(code), flagWords(String(code), arm, run));
    for (const code of run.flags?.run ?? []) push("run", String(code), flagWords(String(code), undefined, run));
    // flag codes this page was not told about, under any other key of the flags object
    for (const [key, codes] of Object.entries(run.flags ?? {})) {
      if (key === "off" || key === "on" || key === "run" || !Array.isArray(codes)) continue;
      for (const code of codes) push("run", String(code), flagWords(String(code), undefined, run));
    }
  } else {
    for (const [key, arm] of arms) {
      if (!arm) continue;
      if (arm.finite === false) push(key, "non_finite", flagWords("non_finite", arm, run));
      if (arm.stable === false) push(key, "unstable", flagWords("unstable", arm, run));
      if (isNum(arm.disturbed_repeats) && arm.disturbed_repeats > 0) push(key, "disturbed", flagWords("disturbed", arm, run));
    }
  }
  for (const [key, arm] of arms) {
    if (arm && isNum(arm.n_repeats) && isNum(plannedRepeats) && arm.n_repeats < plannedRepeats) push(key, "short_of_repeats", bi(`只完成了 ${plannedRepeats} 次重复里的 ${arm.n_repeats} 次`, `${arm.n_repeats} of ${plannedRepeats} repeats`));
  }
  // "not clean" without a flag: unexplained, unless the file's only reason was a condition this page shows as a note
  if (run.clean === false && flags.length === 0 && !noted) push("run", "unexplained", bi("demo2 标记为不干净（clean = false），但没有记录原因", "flagged by demo2 (clean = false) without a recorded reason"));
  return flags;
}

/** A flag as it is printed: "OFF: not stable (...)". */
export function flagText(flag: RunFlag, lang: Lang): string {
  const text = lang === "zh" ? flag.text.zh : flag.text.en;
  return flag.arm === "run" ? text : `${flag.arm.toUpperCase()}${lang === "zh" ? "：" : ": "}${text}`;
}

/** The flags of a run as sentences (English unless a language is given): what tooltips, tables and accessible names print. */
export function runFlags(run: Run | undefined, plannedRepeats?: number | null, lang: Lang = "en"): string[] {
  return runFlagItems(run, plannedRepeats).map((flag) => flagText(flag, lang));
}

export interface RunNote {
  code: string;
  text: Bi;
}

/**
 * Notes of a run (run.notes): conditions demo2 records beside the numbers of a run that are not a
 * blemish of the measurement. They are shown as notes wherever the run's numbers are, never as flags.
 */
export function runNotes(run: Run | undefined): RunNote[] {
  if (!run) return [];
  const recorded = Array.isArray(run.notes) ? run.notes.map(String) : [];
  // an older file lists a note code among its flags: it is a note here all the same
  const amongFlags = Object.values(run.flags ?? {})
    .flatMap((codes) => (Array.isArray(codes) ? codes.map(String) : []))
    .filter((code) => NOTE_CODES.has(code));
  const codes = Array.from(new Set([...recorded, ...amongFlags]));
  return codes.map((code) => {
    if (code === "clock_mismatch") return { code, text: clockNote(run) };
    return { code, text: bi(code.replace(/_/g, " "), code.replace(/_/g, " ")) };
  });
}

/**
 * The clock note of a run, computed: the ratio of the two clocks, the board power of both arms in
 * the timed section, and what the two numbers say together. It names no cause. With both powers
 * on record the relation is two-sided (lowerPowerArm): when one arm draws more than POWER_GAP less
 * board power than the other, the note names that arm, whichever it is, with the share; only when
 * the two are within POWER_GAP of each other does it say "the same", and then, when the clocks
 * differ, whether the ON arm's clock is the lower or the higher one.
 */
export function clockNote(run: Run | undefined): Bi {
  const ratio = run?.clock_ratio_on_over_off;
  const [off, on] = [armGpu(run?.off), armGpu(run?.on)];
  const clocks = isNum(off.clockMhz) && isNum(on.clockMhz) ? [`（OFF ${fixed(off.clockMhz, 0)} MHz，ON ${fixed(on.clockMhz, 0)} MHz）`, ` (OFF ${fixed(off.clockMhz, 0)} MHz, ON ${fixed(on.clockMhz, 0)} MHz)`] : ["", ""];
  const head = isNum(ratio) ? [`GPU 核心频率 ON ÷ OFF = ${fixed(ratio, 2)}${clocks[0]}`, `GPU core clock, ON ÷ OFF = ${fixed(ratio, 2)}${clocks[1]}`] : ["两条路径的 GPU 核心频率不同", "the GPU core clocks of the two arms differ"];
  let power = ["", ""];
  if (isNum(off.powerW) && isNum(on.powerW)) {
    const lower = lowerPowerArm(run);
    const gap = fixed(POWER_GAP * 100, 0);
    const share = fixed((lower?.share ?? 0) * 100, 0);
    const relation =
      lower?.arm === "off"
        ? [`OFF 的整板功率比 ON 低 ${share} %`, `the OFF arm draws ${share} % less board power than the ON arm`]
        : lower?.arm === "on"
          ? [`ON 的整板功率比 OFF 低 ${share} %`, `the ON arm draws ${share} % less board power than the OFF arm`]
          : isNum(ratio) && Math.abs(ratio - 1) > 1e-9
            ? [`两条路径的整板功率相同（相差不到 ${gap} %），在这个功率下 ON 的频率更${ratio < 1 ? "低" : "高"}`, `both arms draw the same board power (within ${gap} %), and at that power the ON arm runs at the ${ratio < 1 ? "lower" : "higher"} clock`]
            : [`两条路径的整板功率相同（相差不到 ${gap} %）`, `both arms draw the same board power (within ${gap} %)`];
    power = [`；计时段内整板功率 OFF ${fixed(off.powerW, 1)} W、ON ${fixed(on.powerW, 1)} W：${relation[0]}`, `; board power in the timed section OFF ${fixed(off.powerW, 1)} W, ON ${fixed(on.powerW, 1)} W: ${relation[1]}`];
  }
  return bi(`${head[0]}${power[0]}。demo2 把它记为备注，不是数据质量标记`, `${head[1]}${power[1]}. demo2 records this as a note, not as a data-quality flag`);
}

export interface SpeedupPoint {
  /** the display name (English): what a row, a lane or a table line is labelled with */
  system: string;
  /** the same in both languages, for sentences and labels that follow the page's language */
  name: Bi;
  /** the name in the result file */
  id: string;
  atoms: number | null;
  /** "benchmark" (the JACS / FEP+ proteins), "reference", or "all" in a file without groups */
  group: SystemGroup["id"];
  ensemble: Ensemble;
  speedup: number;
  /** the envelope: opposite bounds of the two arms */
  low: number | null;
  high: number | null;
  /** what the bounds of the arms are ("min-max", "p05-p95"), when both arms agree on it */
  kind: string | null;
  /** smallest and largest speedup of the single repeats (v2), or null */
  perRepeat: [number, number] | null;
  off: number;
  on: number;
  /** data-quality flags of the run this speedup comes from, in English (runFlags); empty when clean */
  flags: string[];
  /** the same flags with their arm, code and both languages */
  flagItems: RunFlag[];
  /** notes of the run: conditions the run records beside its numbers, not blemishes */
  notes: RunNote[];
}

/** Every measured speedup: one entry per system and ensemble that has both arms. */
export function speedupPoints(md: MdBlock | null | undefined): SpeedupPoint[] {
  const points: SpeedupPoint[] = [];
  const planned = isNum(md?.settings?.repeats) ? md.settings.repeats : null;
  for (const system of sortedSystems(md)) {
    for (const ensemble of ENSEMBLES) {
      const run = system.runs?.[ensemble];
      if (!hasBothArms(run) || !isNum(run.speedup)) continue;
      const kinds = [armBounds(run.off).kind, armBounds(run.on).kind];
      const perRepeat = isNum(run.speedup_per_repeat_min) && isNum(run.speedup_per_repeat_max) ? ([run.speedup_per_repeat_min, run.speedup_per_repeat_max] as [number, number]) : minMax(run.speedup_per_repeat ?? []);
      const flagItems = runFlagItems(run, planned);
      points.push({
        system: systemName(system),
        name: systemTitle(system),
        id: systemId(system),
        atoms: isNum(system.n_atoms) ? system.n_atoms : null,
        group: groupIdOf(md, system),
        ensemble,
        speedup: run.speedup,
        low: isNum(run.speedup_low) ? run.speedup_low : null,
        high: isNum(run.speedup_high) ? run.speedup_high : null,
        kind: kinds[0] === kinds[1] ? kinds[0] : null,
        perRepeat,
        off: run.off.ns_per_day as number,
        on: run.on.ns_per_day as number,
        flags: flagItems.map((flag) => flagText(flag, "en")),
        flagItems,
        notes: runNotes(run),
      });
    }
  }
  return points;
}

/** Ensembles that at least one system was measured in, in the fixed NVT, NPT order. */
export function measuredEnsembles(md: MdBlock | null | undefined): Ensemble[] {
  return ENSEMBLES.filter((e) => (md?.systems ?? []).some((s) => s.runs?.[e]));
}

/** True when any block of the data set came from the simulator (--simulate) instead of the real plugin. */
export function isSimulated(data: Dashboard): boolean {
  return Boolean(data.simulated || data.environment?.simulated || data.md?.environment?.simulated || legsOf(data).some((leg) => leg.fep.environment?.simulated) || data.md_validation?.environment?.simulated);
}

// ---- which format a block is in -----------------------------------------------------------------

/** 2 when demo2's file follows data contract v2, 1 for the older format, null without a file. */
export function mdFormat(md: MdBlock | null | undefined): 1 | 2 | null {
  if (!md) return null;
  if (md.summary || "quiet_wait_budget_exhausted" in md) return 2;
  const runs = (md.systems ?? []).flatMap((s) => ENSEMBLES.map((e) => s.runs?.[e])).filter((run): run is Run => run !== undefined);
  return runs.some((run) => "clean" in run || "flags" in run || run.off?.bounds_kind !== undefined || run.on?.bounds_kind !== undefined) ? 2 : 1;
}

/** As mdFormat, for demo1's file. */
export function demo1Format(demo1: MdValidationBlock | null | undefined): 1 | 2 | null {
  if (!demo1) return null;
  const results = Object.values(demo1.results ?? {});
  return demo1.comparison || results.some((r) => r && ("ns_per_day_p50" in r || "interval_ms_per_step" in r)) ? 2 : 1;
}

// ---- demo1: the set point of the thermostat -----------------------------------------------------

export interface SetPoint {
  kelvin: number;
  /** true when the collector took the value from demo2's settings: demo1's own file records none */
  borrowed: boolean;
  /** where the value comes from, as a clause for a sentence */
  source: Bi;
  /** second-half mean temperature minus the set point, per arm that has a mean, K */
  offsets: { arm: ArmKey; kelvin: number }[];
  /** the label of the reference line in a temperature chart: "set point 300.0 K" */
  label: Bi;
  /** the set point, its source and how far each arm's mean is from it, in one statement; no cause is named */
  text: Bi;
  /** what the page does not do with that offset: it compares the arms with each other */
  notExamined: Bi;
  /** both statements, one after the other */
  full: Bi;
}

/**
 * The set point of the thermostat of demo1's two arms, or null when no set point can be had: the
 * page then compares ON with OFF only and lists the absolute temperature among what was not
 * checked. A demo1 file records no temperature; the collector supplies demo2's when both files
 * fingerprint the same cupo_common.py (settings.temperature_k_source says so), and the sentence
 * names that source wherever the number is used.
 */
export function setPointOf(demo1: MdValidationBlock | null | undefined): SetPoint | null {
  const kelvin = demo1?.settings?.temperature_k;
  if (!isNum(kelvin)) return null;
  const borrowed = typeof demo1?.settings?.temperature_k_source === "string" && demo1.settings.temperature_k_source.length > 0;
  const source = borrowed ? bi("取自 demo2 的记录；demo1 用的是同一个 cupo_common.py", "as demo2 records it; demo1 ran from the same cupo_common.py") : bi("demo1 自己的记录", "as demo1 records it");
  const offsets = (["off", "on"] as const).flatMap((arm) => {
    const mean = demo1?.results?.[arm]?.temperature_k?.mean;
    return isNum(mean) ? [{ arm, kelvin: mean - kelvin }] : [];
  });
  const each = (lang: Lang) => offsets.map((entry) => `${entry.arm.toUpperCase()} ${signed(entry.kelvin, 2)} K`).join(lang === "zh" ? "、" : " and ");
  const text = offsets.length
    ? bi(`恒温器的设定值是 ${fixed(kelvin, 2)} K（${source.zh}）；后半段的平均温度相对它是 ${each("zh")}。`, `The thermostat's set point is ${fixed(kelvin, 2)} K (${source.en}); against it the second-half means read ${each("en")}.`)
    : bi(`恒温器的设定值是 ${fixed(kelvin, 2)} K（${source.zh}）。`, `The thermostat's set point is ${fixed(kelvin, 2)} K (${source.en}).`);
  const notExamined = bi("本页比较的是 ON 与 OFF；平均温度相对设定值的偏差不在考察之内。", "This page compares ON with OFF; the offset of the means from the set point is not examined.");
  // in a label the set point is printed as it was set: 300 K, 298.15 K
  const compact = String(Number(kelvin.toFixed(2)));
  return { kelvin, borrowed, source, offsets, label: bi(`设定值 ${compact} K`, `set point ${compact} K`), text, notExamined, full: bi(`${text.zh}${notExamined.zh}`, `${text.en} ${notExamined.en}`) };
}

/** As mdFormat, for demo3's file. */
export function fepFormat(fep: FepBlock | null | undefined): 1 | 2 | null {
  if (!fep) return null;
  if ("production_ps_actual" in fep || "ligand" in fep || "contexts" in fep || "leg" in fep) return 2;
  const comparison = fep.comparison;
  if (comparison && ("break_even_reason" in comparison || "n_windows_used" in comparison)) return 2;
  const windows = [...Object.values(fep.engines ?? {}), ...Object.values(fep.engines_partial ?? {})].flatMap((engine) => engine?.windows ?? []);
  return windows.some((w) => "context_s" in w || "first_use_s" in w) ? 2 : 1;
}

/** The blocks of the data set that are in the older format, by the name of the demo that wrote them. */
export function olderBlocks(data: Dashboard): string[] {
  return [
    demo1Format(data.md_validation) === 1 ? "demo1" : null,
    mdFormat(data.md) === 1 ? "demo2" : null,
    legsOf(data).some((leg) => fepFormat(leg.fep) === 1) ? "demo3" : null,
  ].filter((name): name is string => name !== null);
}
