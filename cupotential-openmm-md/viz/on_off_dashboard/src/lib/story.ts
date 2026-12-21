/**
 * The models behind the animated pieces of the story, as plain functions of the data object: they
 * turn measured rates into what an animation shows at a given moment (the race of demo1's two
 * trajectories, the lanes of demo2). The ONE sentence each scene states lives in verdict.ts.
 */
import { ARMS, minMax, speedupPoints } from "./derive";
import type { SpeedupPoint } from "./derive";
import { fixed, isNum } from "./format";
import type { ArmKey, Ensemble, MdBlock, MdValidationBlock } from "./types";
import type { Lang } from "./words";

// ---- the race (demo1) ---------------------------------------------------------------------------

/** Seconds of viewing, at speed 1, in which the faster arm of the race finishes its trajectory. */
export const RACE_SECONDS = 12;
/** The most seconds of viewing, at speed 1, between the first finish and the last: the rest is fast-forwarded. */
export const RACE_TAIL_SECONDS = 8;
/** Seconds of viewing in which the same-physics scene draws the slower arm's whole trace. */
export const PHYSICS_SECONDS = 8;

export interface RaceArm {
  key: ArmKey;
  label: string;
  /** the measured rate the arm moves at */
  nsPerDay: number;
  /** which number that is: the median over the report intervals (v2), or the whole run including its reporting (older file) */
  source: "p50" | "whole run";
  low: number | null;
  high: number | null;
  psPerSecond: number;
  /** GPU seconds this arm needs for the whole trajectory at that rate */
  seconds: number;
  /** true: another job shared the GPU around the run; null: the check could not tell */
  disturbed: boolean | null | undefined;
}

export interface RaceModel {
  lengthPs: number;
  system: string;
  atoms: number | null;
  arms: RaceArm[];
  /** the arm that finishes first and the one that finishes last (the same arm when only one ran) */
  first: RaceArm;
  last: RaceArm;
  /** GPU seconds that pass per second of viewing at speed 1, until the first arm has finished: below 1 the playback is slow motion */
  lapse: number;
  /** the same from the first finish on: larger than `lapse` when the rest of the race is fast-forwarded */
  tailLapse: number;
  /** viewing seconds at speed 1 at which the first arm finishes */
  firstAt: number;
  /** viewing seconds at speed 1 until the last arm has finished */
  duration: number;
  /** demo1's own note on its speed ratio ("one run per arm; demo2 is the benchmark") */
  note: string | undefined;
}

/**
 * The race of the two demo1 trajectories, or null when no arm has a rate and a length.
 * "race": one factor for both arms, chosen so that the faster arm finishes in RACE_SECONDS; what
 * is left of the slower arm's run after that is fast-forwarded, again by one factor for both, so
 * that it takes at most RACE_TAIL_SECONDS. "physics": one factor throughout, chosen so that the
 * slower arm's trace is complete after PHYSICS_SECONDS.
 */
export function raceModel(demo1: MdValidationBlock | null | undefined, kind: "race" | "physics" = "race"): RaceModel | null {
  if (!demo1) return null;
  const series = demo1.series ?? {};
  const lastSample = minMax([...(series.off?.time_ps ?? []).slice(-1), ...(series.on?.time_ps ?? []).slice(-1)])?.[1];
  const steps = minMax(Object.values(demo1.results ?? {}).map((r) => r?.steps))?.[1];
  const lengthPs = isNum(demo1.settings?.ps) ? demo1.settings.ps : isNum(steps) && isNum(demo1.settings?.timestep_fs) ? (steps * demo1.settings.timestep_fs) / 1000 : lastSample;
  if (!isNum(lengthPs) || lengthPs <= 0) return null;
  const arms: RaceArm[] = [];
  for (const arm of ARMS) {
    const result = demo1.results?.[arm.key];
    const rate = isNum(result?.ns_per_day_p50) ? result.ns_per_day_p50 : result?.ns_per_day_including_reporting;
    if (!result || !isNum(rate) || rate <= 0) continue;
    const psPerSecond = (rate * 1000) / 86400;
    arms.push({
      key: arm.key,
      label: arm.label,
      nsPerDay: rate,
      source: isNum(result.ns_per_day_p50) ? "p50" : "whole run",
      low: isNum(result.ns_per_day_p05) ? result.ns_per_day_p05 : null,
      high: isNum(result.ns_per_day_p95) ? result.ns_per_day_p95 : null,
      psPerSecond,
      seconds: lengthPs / psPerSecond,
      disturbed: result.disturbed,
    });
  }
  if (!arms.length) return null;
  const first = arms.reduce((a, b) => (b.seconds < a.seconds ? b : a));
  const last = arms.reduce((a, b) => (b.seconds > a.seconds ? b : a));
  const base = { lengthPs, system: demo1.system ?? "the demo1 system", atoms: isNum(demo1.n_atoms) ? demo1.n_atoms : null, arms, first, last, note: demo1.comparison?.speed_ratio_note };
  if (kind === "physics") {
    const lapse = last.seconds / PHYSICS_SECONDS;
    return { ...base, lapse, tailLapse: lapse, firstAt: first.seconds / lapse, duration: PHYSICS_SECONDS };
  }
  const lapse = first.seconds / RACE_SECONDS;
  const rest = last.seconds - first.seconds;
  const tailLapse = rest / lapse > RACE_TAIL_SECONDS ? rest / RACE_TAIL_SECONDS : lapse;
  return { ...base, lapse, tailLapse, firstAt: RACE_SECONDS, duration: RACE_SECONDS + rest / tailLapse };
}

/** GPU seconds that have passed at viewing position `t` (seconds at speed 1). */
export function gpuSeconds(race: RaceModel, t: number): number {
  return t <= race.firstAt ? race.lapse * t : race.first.seconds + race.tailLapse * (t - race.firstAt);
}

/** Simulated picoseconds of an arm after `gpu` seconds of GPU time: its rate, capped at the trajectory length. */
export function simulatedPs(race: RaceModel, arm: RaceArm, gpu: number): number {
  // the finish is asked of the clock, not of the product, which can come back a rounding error short (see workbench/race.ts)
  if (gpu >= arm.seconds - 1e-9) return race.lengthPs;
  return Math.min(race.lengthPs, arm.psPerSecond * gpu);
}

/** "slow motion: N× slower than real time" / "time lapse: N× real time": a playback factor in words. */
export function lapseWords(lapse: number, lang: Lang = "en"): string {
  // within five percent of the GPU's own clock the playback is, for a viewer, real time
  if (Math.abs(lapse - 1) < 0.05) return lang === "zh" ? "实时播放" : "real time";
  if (lapse >= 1) return lang === "zh" ? `快放：实际时间的 ${fixed(lapse, lapse >= 10 ? 0 : 1)}×` : `time lapse: ${fixed(lapse, lapse >= 10 ? 0 : 1)}× real time`;
  return lang === "zh" ? `慢放：比实际时间慢 ${fixed(1 / lapse, 1 / lapse >= 10 ? 0 : 1)}×` : `slow motion: ${fixed(1 / lapse, 1 / lapse >= 10 ? 0 : 1)}× slower than real time`;
}

/** The playback factor at viewing position `t` and playback speed `speed`, with what it applies to. */
export function lapseLabel(race: RaceModel, t: number, speed: number, lang: Lang = "en"): { factor: string; note: string } {
  const tail = t > race.firstAt + 1e-9 && race.tailLapse !== race.lapse;
  const more = fixed(race.tailLapse / race.lapse, 1);
  return {
    factor: lapseWords((tail ? race.tailLapse : race.lapse) * speed, lang),
    note: tail
      ? lang === "zh"
        ? `快进到 ${race.last.label} 跑完：是之前倍率的 ${more}×，两条路径仍用同一个倍率`
        : `fast-forward to ${race.last.label}'s finish: ${more}× the factor before, again one factor for both arms`
      : lang === "zh"
        ? "两条路径用同一个倍率"
        : "one factor for both arms",
  };
}

// ---- the lanes (demo2) --------------------------------------------------------------------------

/** GPU time every runner of the lanes gets: one hour. */
export const LANE_GPU_HOURS = 1;
/** Seconds of viewing, at speed 1, that this hour takes. */
export const LANE_SECONDS = 10;

export interface Lane extends SpeedupPoint {
  /** nanoseconds each arm simulates in LANE_GPU_HOURS at its measured rate */
  nsOff: number;
  nsOn: number;
}

/** One lane per system that has both arms under `ensemble`, smallest system first. */
export function lanesOf(md: MdBlock | null | undefined, ensemble: Ensemble): Lane[] {
  return speedupPoints(md)
    .filter((p) => p.ensemble === ensemble)
    .map((p) => ({ ...p, nsOff: (p.off * LANE_GPU_HOURS) / 24, nsOn: (p.on * LANE_GPU_HOURS) / 24 }));
}
