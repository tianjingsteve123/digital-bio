/**
 * Time to solution of one leg of the FEP calculation.
 *
 * demo3 times, per window and arm, the parts of the set-up (building the Context, the first use,
 * to which the plugin defers its device set-up
 * (upstream/plugins/openmm/tests/test_compact_policy.py: "Device setup (and backend selection)
 * is deferred to first use"), moving a shared Context to the window, the warm-up, an untimed
 * thermal warm-up, one untimed energy sweep), the dynamics between samples and the re-evaluation
 * of every sample at all lambda states.
 * From them it derives a linear model of the wall time an arm needs for the n windows it compares,
 *
 *     wall time  =  one-off x k  +  n x (overhead + sampling seconds per ps x window length),
 *
 * with k = 1 when one Context serves every window of the arm ("shared") and k = n when every
 * window builds its own ("per-window"), and the window length at which the two arms' model times
 * are equal: the break-even. The model is a linear extrapolation from the one window length that
 * was run, not a measurement at other lengths.
 *
 * This module reads those numbers from whichever form the result file has:
 *   - contract v3: comparison.time_to_solution gives the model's parameters, the measured wall
 *     time of both arms and the break-even for both ways of using Contexts;
 *   - contract v2 and older: one Context per window; the comparison gives the median set-up per
 *     window, the sampling cost per ps and one break-even;
 *   - no comparison at all (a run interrupted while sampling): demo3's formulas are applied to the
 *     windows that are there, and `source` says so.
 * Like demo3 it uses only the windows that are clean and finite in both arms (the comparison
 * names the ones it left out). It never fills in a number the result file does not determine.
 *
 * Two different things are kept apart everywhere: the MEASURED wall time of the windows used
 * (`totals`, a sum) and the MODEL's line. Wherever the page prints a ratio beside two wall times
 * it is the quotient of exactly those two numbers.
 */
import { isNum } from "./format";
import { fepArms } from "./quality";
import { median } from "./scale";
import type { FepBlock, FepComparison, FepEngine, FepWindow, Num, TimeToSolution } from "./types";
import type { Lang } from "./words";

export type ContextMode = "shared" | "per-window";

/**
 * The parts of a window's set-up in the order they happen, with the words they are shown with.
 * `once` marks what belongs to a Context (paid once when it is shared); the rest is paid by every
 * window in both ways of using Contexts.
 */
export const SETUP_PARTS = [
  { key: "context_s", label: "Context", long: "building the Context", once: true },
  { key: "first_use_s", label: "first use", long: "first use: one step and one energy read, to which the plugin defers its device set-up", once: true },
  { key: "state_switch_s", label: "state switch", long: "moving the Context to the window's state", once: false },
  { key: "warmup_s", label: "warm-up", long: "warm-up steps", once: false },
  { key: "thermal_warmup_s", label: "thermal warm-up", long: "the benchmark's untimed thermal warm-up of dynamics, the same in both arms", once: false },
  { key: "first_sweep_s", label: "first sweep", long: "one untimed energy sweep", once: true },
] as const;

export type SetupKey = (typeof SETUP_PARTS)[number]["key"];

export interface SetupPart {
  key: SetupKey | "setup_s" | "one_off_s" | "overhead_s";
  label: string;
  long: string;
  seconds: number;
}

export interface WindowTime {
  index: number;
  lambda: Num;
  setup: number;
  dynamics: number;
  energy: number;
  /** why the window is not part of the model (disturbed, not finite, left out by demo3), or null */
  excluded: string | null;
}

/** Wall seconds of one arm over the windows used, as the run was made: a sum, not a model. */
export interface ArmTotals {
  oneOff: number;
  overhead: number;
  dynamics: number;
  energy: number;
  all: number;
  /**
   * Part of `overhead`: the benchmark's own untimed thermal warm-up, which both arms run so that
   * the timed loop starts on a loaded GPU. A production run does not pay it. null when the file
   * does not record it.
   */
  thermal: number | null;
}

export interface ArmTime {
  /** windows this arm has timings for, and how many of them the model uses */
  windows: number;
  used: number;
  /** set-up one window pays itself: the comparison's value (a median), or the median of the used windows */
  setup: number;
  /** that set-up split into the parts the windows record; one part "set-up" when the file does not split it */
  parts: SetupPart[];
  /** mean seconds per used window */
  dynamics: number;
  energy: number;
  /** wall seconds of sampling (dynamics + energy re-evaluation) per ps of production */
  rate: number;
  each: WindowTime[];
  /** the model: seconds one Context costs before its first timed sample */
  oneOff: number;
  oneOffParts: SetupPart[];
  /** the model: seconds every window pays whichever way Contexts are used */
  overhead: number;
  overheadParts: SetupPart[];
  /**
   * What the windows used paid on top of the one-off cost, part by part, as SUMS over those windows
   * (not medians of one window): the rows of a table whose other rows are totals. With one shared
   * Context the untimed sweep of every window belongs here; with one Context per window the parts
   * that belong to a Context do not.
   */
  overheadSums: SetupPart[];
  totals: ArmTotals;
}

/** Parts scaled so that they add up to `total`: the split a table prints under a sum row, in the measured proportions. */
export function partsOf(parts: SetupPart[], total: number): SetupPart[] {
  const sum = parts.reduce((all, part) => all + part.seconds, 0);
  return sum > 0 && Number.isFinite(total) ? parts.map((part) => ({ ...part, seconds: (part.seconds / sum) * total })) : parts;
}

export interface TimeModel {
  /** the window length that was run, ps (production_ps_actual when the file has it) */
  productionPs: number;
  /** the window pairs the model and the measured totals cover */
  n: number;
  /** how the run used Contexts, and the ways the file lets the model be evaluated */
  mode: ContextMode;
  modes: ContextMode[];
  off: ArmTime;
  on: ArmTime;
  /** window length at which the two arms' model times are equal, per way of using Contexts; null when the lines do not cross there */
  breakEven: Partial<Record<ContextMode, number | null>>;
  /** "crossover" | "on_always_ahead" | "on_never_ahead" | another word of the file | null */
  reasons: Partial<Record<ContextMode, string | null>>;
  /** the two above for the way the run was made */
  breakEvenPs: number | null;
  reason: string | null;
  /** v2: the per-window break-even read as total sampling when one Context serves every window */
  oneContextTotalPs: number | null;
  /** the conditions the set-up was measured under */
  conditions: { cudaCacheDisabled: boolean | null; contextsPerArm: number | null };
  /** windows left out of the timing comparison, with the reason */
  excluded: { index: number; lambda: Num; reason: string }[];
  /** window pairs the model uses although a window of them is disturbed or not finite (an older file, or nothing clean) */
  tainted: number;
  /** "comparison": the numbers demo3 wrote; "windows": demo3's formulas applied here to the windows in the file; "legs": several legs summed on this page (combineModels) */
  source: "comparison" | "windows" | "legs";
  /** how many legs the model covers: 1, or more for a model of the whole edge */
  legs: number;
  /** a model of the whole edge: the models of its legs, which legSeconds and legFixed add up (`n` is then the windows of all legs) */
  parts?: TimeModel[];
  /** where the measured totals come from: time_to_solution.measured of the file, or the sums of the windows used */
  totalsFrom: "time_to_solution" | "windows";
  /** what the file says its measured wall time includes and leaves out, verbatim */
  includes: string | null;
  excludes: string | null;
}

const timed = (w: FepWindow | undefined): w is FepWindow => isNum(w?.setup_s) && isNum(w?.dynamics_s) && isNum(w?.energy_s);

/** Why demo3's rule leaves a window out of the comparison, or null. */
function blemish(w: FepWindow | undefined): string | null {
  return w?.disturbed === true ? "disturbed" : w?.finite === false ? "not finite" : null;
}

/** "shared" / "per-window" from the words a file uses for it, or null. */
export function contextMode(value: unknown): ContextMode | null {
  if (typeof value !== "string") return null;
  if (/shared/i.test(value)) return "shared";
  return /per.?window/i.test(value) ? "per-window" : null;
}

/**
 * The breakdown of the set-up per window that the comparison block records for one arm. The
 * contract fixes what it holds (medians of context, first use and warm-up), not the key it sits
 * under, so every object-valued key of the comparison whose name mentions the set-up or a
 * breakdown is tried, either per arm (..._off / ..._on) or with the arms inside.
 */
function recordedParts(comparison: FepComparison | undefined, arm: "off" | "on"): Partial<Record<SetupKey, number>> | null {
  if (!comparison) return null;
  for (const [name, value] of Object.entries(comparison)) {
    if (!value || typeof value !== "object" || Array.isArray(value) || !/setup|breakdown/i.test(name) || name === "setup_conditions") continue;
    const record = value as Record<string, unknown>;
    const own = name.endsWith(`_${arm}`) || name.startsWith(`${arm}_`) ? record : record[arm];
    if (!own || typeof own !== "object") continue;
    const found: Partial<Record<SetupKey, number>> = {};
    for (const part of SETUP_PARTS) {
      const seconds = (own as Record<string, unknown>)[part.key] ?? (own as Record<string, unknown>)[part.key.replace(/_s$/, "")] ?? (own as Record<string, unknown>)[part.key.replace(/_s$/, "_seconds")];
      if (isNum(seconds)) found[part.key] = seconds;
    }
    if (Object.keys(found).length) return found;
  }
  return null;
}

type ArmBase = Omit<ArmTime, "oneOff" | "oneOffParts" | "overhead" | "overheadParts" | "overheadSums" | "totals"> & { sums: { setup: number; dynamics: number; energy: number; thermal: number | null; perPart: Partial<Record<SetupKey, number>> } };

function armBase(engine: FepEngine | undefined, key: "off" | "on", use: (index: number) => string | null, productionPs: number, comparison: FepComparison | undefined): ArmBase | null {
  const all = engine?.windows ?? [];
  const each: WindowTime[] = all
    .map((w, index) => ({ w, index }))
    .filter(({ w }) => timed(w))
    .map(({ w, index }) => ({ index, lambda: w.lambda, setup: w.setup_s as number, dynamics: w.dynamics_s as number, energy: w.energy_s as number, excluded: use(index) }));
  const used = each.filter((w) => w.excluded === null);
  if (!used.length) return null;
  const n = used.length;
  const sum = (pick: (w: WindowTime) => number) => used.reduce((total, w) => total + pick(w), 0);
  const fromFile = comparison?.[`setup_s_per_window_${key}`];
  const setup = isNum(fromFile) ? fromFile : (median(used.map((w) => w.setup)) as number);
  const rateFromFile = comparison?.time_to_solution?.[`sampling_s_per_ps_${key}`] ?? comparison?.[`sampling_s_per_ps_${key}`];
  // the parts: the comparison's medians, else the medians of the used windows, else the set-up as one part
  const recorded = recordedParts(comparison, key);
  const parts: SetupPart[] = [];
  for (const part of SETUP_PARTS) {
    const seconds = recorded?.[part.key] ?? median(used.map((w) => all[w.index]?.[part.key]));
    if (isNum(seconds)) parts.push({ key: part.key, label: part.label, long: part.long, seconds });
  }
  if (!parts.length) parts.push({ key: "setup_s", label: "set-up", long: "set-up, from the start of building the arm to the first timed sample (this file does not split it)", seconds: setup });
  // the same parts as sums over the windows used: what a table of totals lists
  const perPart: Partial<Record<SetupKey, number>> = {};
  for (const part of SETUP_PARTS) {
    const values = used.map((w) => all[w.index]?.[part.key]).filter(isNum);
    if (values.length) perPart[part.key] = values.reduce((total, value) => total + value, 0);
  }
  return {
    windows: each.length,
    used: n,
    setup,
    parts,
    dynamics: sum((w) => w.dynamics) / n,
    energy: sum((w) => w.energy) / n,
    rate: isNum(rateFromFile) ? rateFromFile : sum((w) => w.dynamics + w.energy) / (n * productionPs),
    each,
    sums: { setup: sum((w) => w.setup), dynamics: sum((w) => w.dynamics), energy: sum((w) => w.energy), thermal: isNum(perPart.thermal_warmup_s) ? perPart.thermal_warmup_s : null, perPart },
  };
}

const isOnce = (key: string) => SETUP_PARTS.some((part) => part.key === key && part.once);

/** The leg-level numbers of one arm: the model's two constants with their parts, and the measured totals. */
function armLeg(base: ArmBase, engine: FepEngine | undefined, key: "off" | "on", tts: TimeToSolution | null, mode: ContextMode): ArmTime {
  const { sums, ...arm } = base;
  const once = arm.parts.filter((part) => isOnce(part.key));
  const each = arm.parts.filter((part) => !isOnce(part.key) && part.key !== "setup_s");
  const add = (parts: SetupPart[]) => parts.reduce((total, part) => total + part.seconds, 0);
  // what one Context cost before its first timed sample, in its parts: time_to_solution.one_off_parts_<arm>, else the arm's one_off_s
  const fileParts = tts?.[`one_off_parts_${key}`];
  const recorded = (fileParts && typeof fileParts === "object" ? fileParts : engine?.one_off_s) as Record<string, unknown> | null | undefined;
  const recordedParts: SetupPart[] = [];
  for (const part of SETUP_PARTS) {
    const seconds = part.once ? recorded?.[part.key] : null;
    if (isNum(seconds)) recordedParts.push({ key: part.key, label: part.label, long: part.long, seconds });
  }
  const recordedTotal = isNum(recorded?.total_s) ? recorded.total_s : recordedParts.length ? add(recordedParts) : null;

  let oneOff: number;
  let overhead: number;
  const fromFile = [tts?.[`one_off_s_${key}`], tts?.[`per_window_overhead_s_${key}`]];
  if (isNum(fromFile[0]) && isNum(fromFile[1])) {
    [oneOff, overhead] = [fromFile[0], fromFile[1]];
  } else if (mode === "shared" && recordedTotal !== null) {
    // one Context for the arm: what it cost once is on record; every window pays its own set-up on top
    [oneOff, overhead] = [recordedTotal, arm.setup];
  } else if (once.length && add(arm.parts) > 0) {
    // one Context per window: the set-up of a window is split in the proportion of its recorded parts
    oneOff = (arm.setup * add(once)) / add(arm.parts);
    overhead = arm.setup - oneOff;
  } else {
    [oneOff, overhead] = [arm.setup, 0];
  }
  const oneOffParts: SetupPart[] = recordedParts.length && add(recordedParts) > 0 ? recordedParts : once.length && add(once) > 0 ? once : [{ key: "one_off_s", label: "one-off", long: "what a Context costs before its first timed sample (this file does not split it)", seconds: oneOff }];
  const overheadParts: SetupPart[] = each.length && add(each) > 0 ? each : [{ key: "overhead_s", label: "per-window overhead", long: "what every window pays before its first timed sample", seconds: overhead }];

  // measured, as run: the file's own total when it gives one, else the sums of the windows used
  const measured = tts?.measured?.[`${key}_s`];
  const sampled = sums.dynamics + sums.energy;
  const ran = mode === "shared" ? (recordedTotal ?? oneOff) : arm.setup > 0 ? (sums.setup * oneOff) / arm.setup : 0;
  const all = isNum(measured) ? measured : sums.setup + sampled + (mode === "shared" ? (recordedTotal ?? 0) : 0);
  const once_ = Math.max(0, Math.min(ran, all - sampled));
  // the sums of the per-window parts: with a shared Context everything a window records is paid on top of the one-off cost
  const overheadSums: SetupPart[] = [];
  for (const part of SETUP_PARTS) {
    const seconds = sums.perPart[part.key];
    if (!isNum(seconds) || (part.once && (mode !== "shared" || seconds <= 0))) continue;
    overheadSums.push({ key: part.key, label: part.label, long: part.long, seconds });
  }
  // the thermal warm-up of the leg: the arm's own record when all its windows are used, else the sum over the windows used
  const recordedThermal = engine?.wall_thermal_warmup_s;
  const thermal = isNum(recordedThermal) && arm.used === arm.windows ? recordedThermal : sums.thermal;
  return {
    ...arm,
    oneOff,
    oneOffParts,
    overhead,
    overheadParts,
    overheadSums: overheadSums.length ? overheadSums : overheadParts.map((part) => ({ ...part, seconds: part.seconds * arm.used })),
    totals: { oneOff: once_, overhead: Math.max(0, all - sampled - once_), dynamics: sums.dynamics, energy: sums.energy, all, thermal: isNum(thermal) ? Math.min(thermal, Math.max(0, all - sampled - once_)) : null },
  };
}

/** Where the two arms' model lines cross in one way of using Contexts, and what kind of answer that is. */
function crossing(off: ArmTime, on: ArmTime, n: number, mode: ContextMode): { ps: number | null; reason: string | null } {
  const fixed = (arm: ArmTime) => arm.oneOff * (mode === "shared" ? 1 : n) + n * arm.overhead;
  const [aOff, aOn] = [fixed(off), fixed(on)];
  // demo3's rule: a crossing counts only when ON pays more to start and less per ps
  if (off.rate > on.rate && aOn > aOff) return { ps: (aOn - aOff) / (n * (off.rate - on.rate)), reason: "crossover" };
  if (on.rate <= off.rate) return { ps: null, reason: "on_always_ahead" };
  return { ps: null, reason: aOn >= aOff ? "on_never_ahead" : null };
}

/** The time model of one leg of a demo3 result, or null when it holds no set-up times for both arms. */
export function timeModel(fep: FepBlock | null | undefined): TimeModel | null {
  const productionPs = isNum(fep?.production_ps_actual) ? fep.production_ps_actual : fep?.production_ps;
  if (!fep || !isNum(productionPs) || productionPs <= 0) return null;
  const arms = fepArms(fep);
  const cmp = fep.comparison;
  const tts = cmp?.time_to_solution && typeof cmp.time_to_solution === "object" ? cmp.time_to_solution : null;
  const [wOff, wOn] = [arms.off?.windows ?? [], arms.on?.windows ?? []];
  /*
   * Which windows count. demo3 (contract v2 on) builds its comparison only from the windows that
   * are clean and finite in both arms, paired by index, and lists the ones it left out; that list
   * is followed. An older comparison block was built from every window, so every window is used
   * with it (the page flags the disturbed ones). Without a comparison block (a run interrupted
   * while sampling) the v2 rule is applied here, unless it would leave nothing.
   */
  const pairs = Array.from({ length: Math.max(wOff.length, wOn.length) }, (_, index) => index).filter((index) => timed(wOff[index]) && timed(wOn[index]));
  const own = (index: number): string | null => {
    const found = (
      [
        ["off", blemish(wOff[index])],
        ["on", blemish(wOn[index])],
      ] as const
    ).filter(([, why]) => why);
    return found.length ? found.map(([arm, why]) => `${arm}: ${why}`).join("; ") : null;
  };
  const listed = Array.isArray(cmp?.windows_excluded) || isNum(cmp?.n_windows_used) ? new Map((cmp?.windows_excluded ?? []).filter((e) => isNum(e.index)).map((e) => [e.index as number, e.reason ?? "left out by demo3"])) : null;
  const olderComparison = !listed && cmp !== undefined && cmp !== null && ("break_even_ps_per_window" in cmp || "setup_s_per_window_off" in cmp);
  const anyClean = pairs.some((index) => own(index) === null);
  const reasonFor = (index: number): string | null => {
    // a window that only one arm has finished cannot be paired
    if (!pairs.includes(index)) return "not finished in both arms";
    if (listed) return listed.get(index) ?? null;
    if (olderComparison || !anyClean) return null;
    return own(index);
  };
  const baseOff = armBase(arms.off, "off", reasonFor, productionPs, cmp);
  const baseOn = armBase(arms.on, "on", reasonFor, productionPs, cmp);
  if (!baseOff || !baseOn) return null;

  const contextsPerArm = isNum(cmp?.setup_conditions?.contexts_per_arm) ? cmp.setup_conditions.contexts_per_arm : null;
  const mode: ContextMode = contextMode(fep.contexts) ?? contextMode(tts?.contexts) ?? (contextsPerArm === 1 && Math.max(wOff.length, wOn.length) > 1 ? "shared" : "per-window");
  const n = isNum(tts?.n_windows) && tts.n_windows > 0 ? tts.n_windows : baseOff.used;
  const off = armLeg(baseOff, arms.off, "off", tts, mode);
  const on = armLeg(baseOn, arms.on, "on", tts, mode);

  // the break-even: per way of using Contexts where the file gives both, the per-window reading under the older key
  const fileBoth = tts?.break_even_ps_per_window && typeof tts.break_even_ps_per_window === "object" ? tts.break_even_ps_per_window : null;
  const fileReasons = tts?.break_even_reason && typeof tts.break_even_reason === "object" ? tts.break_even_reason : null;
  const older = cmp !== undefined && cmp !== null && "break_even_ps_per_window" in cmp && (cmp.break_even_ps_per_window === null || isNum(cmp.break_even_ps_per_window));
  const modes: ContextMode[] = tts && isNum(tts.one_off_s_on) ? ["shared", "per-window"] : [mode];
  const breakEven: TimeModel["breakEven"] = {};
  const reasons: TimeModel["reasons"] = {};
  let fromFile = false;
  for (const each of modes) {
    const derived = crossing(off, on, n, each);
    const name = each === "shared" ? "shared" : "per_window";
    if (fileBoth && name in fileBoth) {
      fromFile = true;
      breakEven[each] = isNum(fileBoth[name]) ? fileBoth[name] : null;
      reasons[each] = typeof fileReasons?.[name] === "string" ? fileReasons[name] : derived.reason;
    } else if (older && each === "per-window") {
      fromFile = true;
      breakEven[each] = isNum(cmp.break_even_ps_per_window) ? cmp.break_even_ps_per_window : null;
      reasons[each] = typeof cmp.break_even_reason === "string" ? cmp.break_even_reason : derived.reason;
    } else {
      breakEven[each] = derived.ps;
      reasons[each] = derived.reason;
    }
  }
  const excluded = Array.from(new Set([...off.each, ...on.each].filter((w) => w.excluded !== null).map((w) => w.index)))
    .sort((a, b) => a - b)
    .map((index) => ({ index, lambda: wOff[index]?.lambda ?? wOn[index]?.lambda, reason: reasonFor(index) as string }));
  return {
    productionPs,
    n,
    mode,
    modes,
    off,
    on,
    breakEven,
    reasons,
    breakEvenPs: breakEven[mode] ?? null,
    reason: reasons[mode] ?? null,
    oneContextTotalPs: isNum(cmp?.break_even_ps_total_one_context) ? cmp.break_even_ps_total_one_context : null,
    conditions: {
      cudaCacheDisabled: typeof cmp?.setup_conditions?.cuda_cache_disabled === "boolean" ? cmp.setup_conditions.cuda_cache_disabled : typeof fep.environment?.cuda_cache_disabled === "boolean" ? fep.environment.cuda_cache_disabled : null,
      contextsPerArm,
    },
    excluded,
    tainted: pairs.filter((index) => reasonFor(index) === null && own(index) !== null).length,
    source: fromFile ? "comparison" : "windows",
    legs: 1,
    totalsFrom: isNum(tts?.measured?.off_s) && isNum(tts?.measured?.on_s) ? "time_to_solution" : "windows",
    includes: typeof tts?.includes === "string" ? tts.includes : null,
    excludes: typeof tts?.excludes === "string" ? tts.excludes : typeof cmp?.excludes === "string" ? cmp.excludes : null,
  };
}

/** The model: wall seconds one arm needs for the n windows at `ps` picoseconds each, in one way of using Contexts. */
export function legSeconds(model: TimeModel, key: "off" | "on", ps: number, mode: ContextMode = model.mode): number {
  if (model.parts) return model.parts.reduce((sum, part) => sum + legSeconds(part, key, ps, mode), 0);
  const arm = model[key];
  return arm.oneOff * (mode === "shared" ? 1 : model.n) + model.n * (arm.overhead + arm.rate * ps);
}

/** The model: what an arm pays before any sampling, for the n windows: one-off cost and per-window overhead. */
export function legFixed(model: TimeModel, key: "off" | "on", mode: ContextMode = model.mode): { oneOff: number; overhead: number } {
  if (model.parts) {
    const each = model.parts.map((part) => legFixed(part, key, mode));
    return { oneOff: each.reduce((sum, part) => sum + part.oneOff, 0), overhead: each.reduce((sum, part) => sum + part.overhead, 0) };
  }
  const arm = model[key];
  return { oneOff: arm.oneOff * (mode === "shared" ? 1 : model.n), overhead: model.n * arm.overhead };
}

/** Measured: OFF / ON of the wall time of the windows used, as the run was made. The quotient of the two totals the page prints. */
export function measuredRatio(model: TimeModel): number {
  return model.off.totals.all / model.on.totals.all;
}

/** True when `ps` is the window length that was run and `mode` the way it was run: the one place where a measurement exists. */
export function isMeasuredPoint(model: TimeModel, ps: number, mode: ContextMode = model.mode): boolean {
  return mode === model.mode && Math.abs(ps - model.productionPs) <= model.productionPs * 1e-3;
}

/** How Contexts are used, in words: "one Context per arm, moved from window to window". */
export function contextWords(model: TimeModel, mode: ContextMode = model.mode, lang: Lang = "en"): string {
  if (lang === "zh") return mode === "shared" ? "每条路径一个 Context，逐个窗口复用" : `每个窗口新建一个 Context（每条路径 ${model.n} 个）`;
  return mode === "shared" ? "one Context per arm, moved from window to window" : `one fresh Context per window (${model.n} per arm)`;
}

/** What the break-even of a model says, in one clause that reads after "the lines". */
export function breakEvenWords(model: TimeModel, length: (ps: number) => string, mode: ContextMode = model.mode, lang: "zh" | "en" = "en"): string {
  const [ps, reason] = [model.breakEven[mode] ?? null, model.reasons[mode] ?? null];
  if (lang === "zh") {
    // the same four cases, as the end of "外推的两条线…"
    if (ps !== null && ps > 0) return `在每窗口约 ${length(ps)} 处相交：从那里起，外推给出 ON 的墙钟时间更短`;
    if (reason === "on_always_ahead") return "不相交：ON 每皮秒用的时间不比 OFF 多，任何窗口长度下都领先";
    if (reason === "on_never_ahead") return "不相交：这次运行里 ON 每皮秒的采样不比 OFF 快，多长的窗口也补不回它先付出的时间";
    return `在正的窗口长度上不相交${reason ? `（${reason.replace(/_/g, " ")}）` : ""}`;
  }
  if (ps !== null && ps > 0) return `cross at about ${length(ps)} per window: from there on the projection gives ON the shorter wall time`;
  if (reason === "on_always_ahead") return "do not cross: ON needs no more time per ps and is ahead at every window length";
  if (reason === "on_never_ahead") return "do not cross: ON does not sample faster per ps than OFF in this run, so no window length makes up for what it pays first";
  return `do not cross at a positive window length${reason ? ` (${reason.replace(/_/g, " ")})` : ""}`;
}

// ---- the edge: every leg together ---------------------------------------------------------------

/** The model: wall seconds one arm needs for the windows of ALL legs at `ps` picoseconds per window. A sum of the legs' lines, so a line itself. */
export function edgeSeconds(models: TimeModel[], key: "off" | "on", ps: number, mode: ContextMode): number {
  return models.reduce((sum, model) => sum + legSeconds(model, key, ps, mode), 0);
}

/** Measured: the wall seconds of an arm over all legs, as the run was made (the sum of the legs' measured totals). */
export function edgeMeasured(models: TimeModel[], key: "off" | "on"): number {
  return models.reduce((sum, model) => sum + model[key].totals.all, 0);
}

/**
 * Where the two arms' edge lines cross, in one way of using Contexts: computed here from the legs'
 * models (the result files give a break-even per leg, not for the edge). null when ON does not
 * both pay more to start and sample faster.
 */
export function edgeBreakEven(models: TimeModel[], mode: ContextMode): number | null {
  if (!models.length) return null;
  const fixed = (key: "off" | "on") => edgeSeconds(models, key, 0, mode);
  const slope = (key: "off" | "on") => models.reduce((sum, model) => sum + model.n * model[key].rate, 0);
  const [aOff, aOn, bOff, bOn] = [fixed("off"), fixed("on"), slope("off"), slope("on")];
  return bOff > bOn && aOn > aOff ? (aOn - aOff) / (bOff - bOn) : null;
}

/** The window length all legs were run at, when they agree on it (to one part in a thousand), else null. */
export function commonLength(models: TimeModel[]): number | null {
  if (!models.length) return null;
  const first = models[0].productionPs;
  return models.every((model) => Math.abs(model.productionPs - first) <= first * 1e-3) ? first : null;
}

/** The ways of using Contexts every leg's model can be evaluated in. */
export function commonModes(models: TimeModel[]): ContextMode[] {
  return (["shared", "per-window"] as const).filter((mode) => models.length > 0 && models.every((model) => model.modes.includes(mode)));
}

/**
 * The legs of an edge as ONE model, so that the explorer can draw the edge like a leg. The sum of
 * the legs' lines is again a line; legSeconds and legFixed add the legs up through `parts`, so the
 * legs may use different numbers of windows (a window left out of one leg). `n` is the number of
 * windows of all legs, and the rate and overhead per window are their window-weighted means. null
 * when the legs were not run at one window length or not in one way of using Contexts: there is
 * then no single run to mark as measured. The break-even of the combined model is computed here
 * from the legs' models (the result files give one per leg), so `source` is "legs".
 */
export function combineModels(models: TimeModel[]): TimeModel | null {
  if (models.length < 2) return models[0] ?? null;
  const [first] = models;
  const length = commonLength(models);
  if (length === null || !models.every((model) => model.mode === first.mode)) return null;
  const sum = (pick: (model: TimeModel) => number) => models.reduce((total, model) => total + pick(model), 0);
  const windows = sum((model) => model.n);
  // `perWindow`: the parts are what ONE window pays, so a leg contributes them once per window it uses
  const parts = (key: "off" | "on", which: "oneOffParts" | "overheadParts" | "overheadSums" | "parts", perWindow = false): SetupPart[] => {
    const keys = Array.from(new Set(models.flatMap((model) => model[key][which].map((part) => part.key))));
    return keys.map((partKey) => {
      const found = models.flatMap((model) => {
        const part = model[key][which].find((each) => each.key === partKey);
        return part ? [{ ...part, seconds: part.seconds * (perWindow ? model.n : 1) }] : [];
      });
      return { ...found[0], seconds: found.reduce((total, part) => total + part.seconds, 0) };
    });
  };
  const thermalOf = (key: "off" | "on"): number | null => (models.every((model) => isNum(model[key].totals.thermal)) ? sum((model) => model[key].totals.thermal as number) : null);
  const arm = (key: "off" | "on"): ArmTime => ({
    windows: sum((model) => model[key].windows),
    used: sum((model) => model[key].used),
    setup: sum((model) => model[key].setup),
    parts: parts(key, "parts"),
    dynamics: sum((model) => model.n * model[key].dynamics) / windows,
    energy: sum((model) => model.n * model[key].energy) / windows,
    rate: sum((model) => model.n * model[key].rate) / windows,
    each: [],
    oneOff: sum((model) => model[key].oneOff),
    oneOffParts: parts(key, "oneOffParts"),
    overhead: sum((model) => model.n * model[key].overhead) / windows,
    // for the edge these are totals over the windows of all legs (a leg's parts times its windows), never medians added up
    overheadParts: parts(key, "overheadParts", true),
    overheadSums: parts(key, "overheadSums"),
    totals: {
      oneOff: sum((model) => model[key].totals.oneOff),
      overhead: sum((model) => model[key].totals.overhead),
      dynamics: sum((model) => model[key].totals.dynamics),
      energy: sum((model) => model[key].totals.energy),
      all: sum((model) => model[key].totals.all),
      thermal: thermalOf(key),
    },
  });
  const modes = commonModes(models);
  const breakEven: TimeModel["breakEven"] = {};
  const reasons: TimeModel["reasons"] = {};
  for (const mode of modes) {
    breakEven[mode] = edgeBreakEven(models, mode);
    reasons[mode] = breakEven[mode] !== null ? "crossover" : null;
  }
  return {
    productionPs: length,
    n: windows,
    mode: first.mode,
    modes,
    off: arm("off"),
    on: arm("on"),
    breakEven,
    reasons,
    breakEvenPs: breakEven[first.mode] ?? null,
    reason: reasons[first.mode] ?? null,
    oneContextTotalPs: null,
    conditions: first.conditions,
    excluded: [],
    tainted: sum((model) => model.tainted),
    source: "legs",
    legs: models.length,
    parts: models,
    totalsFrom: models.every((model) => model.totalsFrom === "time_to_solution") ? "time_to_solution" : "windows",
    includes: first.includes,
    excludes: first.excludes,
  };
}
