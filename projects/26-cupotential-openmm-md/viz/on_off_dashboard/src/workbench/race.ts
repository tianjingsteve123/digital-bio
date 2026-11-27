/**
 * The race of demo1's two trajectories as a function of viewing time (the logic of the earlier
 * page's lib/story.ts, with the words in both languages).
 *
 * One GPU wall clock runs for both arms; each arm's simulation clock advances at its own measured
 * rate. One playback factor, the same for both arms, is chosen so that the faster arm finishes in
 * RACE_SECONDS of viewing; what is left of the slower arm's run is then fast-forwarded (again one
 * factor for both, named on screen) so that it takes at most RACE_TAIL_SECONDS more.
 */
import type { Bi } from "@/i18n";
import { duration, fixed, isNum, simLength, times } from "@/lib/format";
import type { ArmKey, MdValidationBlock } from "@/lib/types";

import { ARM_KEYS, ARM_NAME, bi } from "./model";

export const RACE_SECONDS = 12;
export const RACE_TAIL_SECONDS = 8;

export interface RaceArm {
  key: ArmKey;
  label: string;
  nsPerDay: number;
  /** which number the rate is: the median over the report intervals, or the whole run with its reporting (an older file) */
  source: "p50" | "whole run";
  low: number | null;
  high: number | null;
  psPerSecond: number;
  /** GPU seconds this arm needs for the whole trajectory at that rate */
  seconds: number;
  disturbed: boolean | null | undefined;
}

export interface RaceModel {
  lengthPs: number;
  arms: RaceArm[];
  first: RaceArm;
  last: RaceArm;
  /** GPU seconds per second of viewing at speed 1 until the first finish; below 1 the playback is slow motion */
  lapse: number;
  /** the same from the first finish on */
  tailLapse: number;
  /** viewing seconds at which the first arm finishes, and at which the last one has */
  firstAt: number;
  duration: number;
}

export function raceModel(demo1: MdValidationBlock | null | undefined): RaceModel | null {
  if (!demo1) return null;
  const series = demo1.series ?? {};
  const lastSamples = [series.off?.time_ps?.at(-1), series.on?.time_ps?.at(-1)].filter(isNum);
  const steps = Object.values(demo1.results ?? {})
    .map((r) => r?.steps)
    .filter(isNum);
  const lengthPs = isNum(demo1.settings?.ps) ? demo1.settings.ps : steps.length && isNum(demo1.settings?.timestep_fs) ? (Math.max(...steps) * demo1.settings.timestep_fs) / 1000 : lastSamples.length ? Math.max(...lastSamples) : null;
  if (!isNum(lengthPs) || lengthPs <= 0) return null;
  const arms: RaceArm[] = [];
  for (const key of ARM_KEYS) {
    const result = demo1.results?.[key];
    const rate = isNum(result?.ns_per_day_p50) ? result.ns_per_day_p50 : result?.ns_per_day_including_reporting;
    if (!result || !isNum(rate) || rate <= 0) continue;
    const psPerSecond = (rate * 1000) / 86400;
    arms.push({
      key,
      label: ARM_NAME[key].label,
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
  const lapse = first.seconds / RACE_SECONDS;
  const rest = last.seconds - first.seconds;
  const tailLapse = rest / lapse > RACE_TAIL_SECONDS ? rest / RACE_TAIL_SECONDS : lapse;
  return { lengthPs, arms, first, last, lapse, tailLapse, firstAt: RACE_SECONDS, duration: RACE_SECONDS + (rest > 0 ? rest / tailLapse : 0) };
}

/** GPU seconds that have passed at viewing position `t` (seconds at speed 1). */
export function gpuSeconds(race: RaceModel, t: number): number {
  return t <= race.firstAt ? race.lapse * t : race.first.seconds + race.tailLapse * (t - race.firstAt);
}

/**
 * Simulated picoseconds of an arm after `gpu` seconds of GPU time: its rate, capped at the trajectory length.
 * An arm has finished once the GPU clock has reached its time. That is asked of the clock, with the
 * tolerance the phase of the race uses, and not of the product: `arm.seconds` is lengthPs ÷ psPerSecond,
 * and psPerSecond × seconds can come back one rounding error short of lengthPs, so that the slower arm
 * would stand at 99.99… % at the end of the race and never be marked as finished.
 */
export function simulatedPs(race: RaceModel, arm: RaceArm, gpu: number): number {
  if (gpu >= arm.seconds - 1e-9) return race.lengthPs;
  return Math.min(race.lengthPs, arm.psPerSecond * gpu);
}

/** A playback factor in words: real time, a time lapse or slow motion. */
export function lapseWords(lapse: number): Bi {
  if (Math.abs(lapse - 1) < 0.05) return bi("实时播放", "real time");
  if (lapse > 1) return bi(`快放 ${fixed(lapse, lapse >= 10 ? 0 : 1)}×`, `time lapse ${fixed(lapse, lapse >= 10 ? 0 : 1)}×`);
  return bi(`慢放 ${fixed(1 / lapse, 1 / lapse >= 10 ? 0 : 1)}×`, `slow motion ${fixed(1 / lapse, 1 / lapse >= 10 ? 0 : 1)}×`);
}

/** The factor at viewing position `t` and playback speed `speed`, and what it applies to. */
export function lapseLabel(race: RaceModel, t: number, speed: number): { factor: Bi; note: Bi } {
  const tail = t > race.firstAt + 1e-9 && race.tailLapse !== race.lapse;
  return {
    factor: lapseWords((tail ? race.tailLapse : race.lapse) * speed),
    note: tail
      ? bi(`快进到 ${race.last.label} 完成：两条路径仍用同一个倍率`, `fast-forward to ${race.last.label}'s finish: still one factor for both arms`)
      : bi("两条路径用同一个倍率", "one factor for both arms"),
  };
}

/** What the race shows: computed from the two measured rates, said in the past tense once it has happened. */
export function raceSentence(race: RaceModel, phase: 0 | 1 | 2): Bi {
  const { first, last } = race;
  const length = simLength(race.lengthPs);
  if (first === last) {
    return bi(
      `只有 ${first.label} 这条路径有结果：按实测的 ${fixed(first.nsPerDay, 0)} ns/day，${length} 需要 ${duration(first.seconds)} 的 GPU 时间。`,
      `Only the ${first.label} arm has a result: at its measured ${fixed(first.nsPerDay, 0)} ns/day, ${length} take ${duration(first.seconds)} of GPU time.`,
    );
  }
  const ratio = first.nsPerDay / last.nsPerDay;
  if (phase === 0) {
    return bi(
      `两条路径从同一个平衡态出发，各自按实测速率前进：${first.label} ${fixed(first.nsPerDay, 0)} ns/day，${last.label} ${fixed(last.nsPerDay, 0)} ns/day。`,
      `Both arms start from the same equilibrated state and advance at their measured rates: ${first.label} ${fixed(first.nsPerDay, 0)} ns/day, ${last.label} ${fixed(last.nsPerDay, 0)} ns/day.`,
    );
  }
  if (phase === 1) {
    const behind = simLength(simulatedPs(race, last, first.seconds));
    return bi(
      `按中位速率，${first.label} 在 ${duration(first.seconds)} 的 GPU 时间后跑完 ${length}；此时 ${last.label} 在 ${behind}。`,
      `At its median rate ${first.label} finishes ${length} after ${duration(first.seconds)} of GPU time; ${last.label} is at ${behind} then.`,
    );
  }
  // the durations are the length of the trajectory over each arm's median rate, not measured wall times: worded as such
  return bi(
    `${length}：按各自的中位速率，${first.label} 需要 ${duration(first.seconds)} 的 GPU 时间，${last.label} 需要 ${duration(last.seconds)}，速率是 ${times(ratio)}（每条路径只跑一次；基准测试看 demo2）。`,
    `${length}: at its median rate ${first.label} needs ${duration(first.seconds)} of GPU time, ${last.label} needs ${duration(last.seconds)}: ${times(ratio)} the rate (one run per arm; demo2 is the benchmark).`,
  );
}
