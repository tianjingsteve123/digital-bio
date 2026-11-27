/**
 * Caveats that more than one mode states, computed once from the data object: what the numbers do
 * not show, with the numbers that say why. Nothing here names a cause the result files do not
 * record.
 */
import { ENSEMBLES, POWER_GAP, armGpu, hasBothArms, lowerPowerArm, minMax, sortedSystems, systemTitle } from "./derive";
import { fixed } from "./format";
import type { Dashboard, Environment } from "./types";
import { bi, listed } from "./words";
import type { Bi } from "./words";

export interface Caveat {
  id: string;
  head: Bi;
  text: Bi;
  /** strings of the result file the text quotes word for word (the name of the CPU, the kernel string) */
  quotes?: string[];
}

const span = (range: [number, number] | null, digits = 0): string | null => (range ? (fixed(range[0], digits) === fixed(range[1], digits) ? fixed(range[0], digits) : `${fixed(range[0], digits)}–${fixed(range[1], digits)}`) : null);

/** The environment block the MD benchmark was measured under, else the page's. */
function mdEnvironment(data: Dashboard): Environment | null | undefined {
  return data.md?.environment ?? data.environment ?? data.md_validation?.environment;
}

/**
 * The GPU utilisation and the board power of both arms in the timed section, in the numbers of the
 * result files, with the host the runs were made on. It describes what is recorded and states no
 * cause. Computed from the utilisation and the board power of both arms of every run; the power
 * relation is two-sided (lowerPowerArm in ./derive): the runs in which either arm draws more than
 * POWER_GAP less than the other are counted and named per arm. When there is no such run, "the
 * same" (within POWER_GAP) is said as soon as at least one run records the board power of both
 * arms, and the sentence is worded "in every run": a run that records no board power is not set
 * apart from it. When no run records the power of both arms, nothing is said about power. Null
 * when the file records no utilisation.
 */
export function offArmCaveat(data: Dashboard): Caveat | null {
  const runs = sortedSystems(data.md).flatMap((system) => ENSEMBLES.flatMap((ensemble) => (hasBothArms(system.runs?.[ensemble]) ? [{ system, run: system.runs?.[ensemble] }] : [])));
  const gpus = runs.map(({ system, run }) => ({ system, run, off: armGpu(run?.off), on: armGpu(run?.on) }));
  const [off, on] = [minMax(gpus.map((entry) => entry.off.utilizationPct)), minMax(gpus.map((entry) => entry.on.utilizationPct))];
  if (!off || !on) return null;
  const env = mdEnvironment(data);
  const gap = fixed(POWER_GAP * 100, 0);
  // the same clause for either arm: the runs in which `low` draws more than POWER_GAP less board power than the other arm
  const side = (low: "off" | "on", lang: "zh" | "en"): string | null => {
    const high = low === "off" ? "on" : "off";
    const runsOf = gpus.filter((entry) => lowerPowerArm(entry.run)?.arm === low);
    if (!runsOf.length) return null;
    const names = listed(Array.from(new Set(runsOf.map((entry) => (lang === "zh" ? systemTitle(entry.system).zh : systemTitle(entry.system).en)))), lang);
    const [lowW, highW] = [span(minMax(runsOf.map((entry) => entry[low].powerW)), 0), span(minMax(runsOf.map((entry) => entry[high].powerW)), 0)];
    return lang === "zh"
      ? `在 ${gpus.length} 次测量里的 ${runsOf.length} 次（${names}），${low.toUpperCase()} 的整板功率比 ${high.toUpperCase()} 低 ${gap} % 以上（${lowW} W 对 ${highW} W）`
      : `in ${runsOf.length} of ${gpus.length} runs (${names}) ${low.toUpperCase()} draws more than ${gap} % less board power than ${high.toUpperCase()} (${lowW} W against ${highW} W)`;
  };
  const power = (lang: "zh" | "en") => {
    const sides = [side("off", lang), side("on", lang)].filter((text): text is string => text !== null);
    if (sides.length) return sides.map((text) => `${lang === "zh" ? "；" : "; "}${text}`).join("");
    // no run has a lower arm: silent unless at least one run records the power of both arms; the
    // sentence below then says "in every run" and does not set apart runs without a recorded power
    if (!gpus.some((entry) => lowerPowerArm(entry.run))) return "";
    return lang === "zh" ? `；每一次测量里两条路径的整板功率都相同（相差不到 ${gap} %）` : `; in every run the two arms draw the same board power (within ${gap} %)`;
  };
  const host = (lang: "zh" | "en") => {
    const parts = lang === "zh" ? [env?.cpu, env?.wsl === true ? "WSL2 的调度器" : null, "结果文件没有记录是否绑定 CPU 核"] : [env?.cpu, env?.wsl === true ? "the scheduler of WSL2" : null, "no core pinning is recorded in the result files"];
    return parts.filter(Boolean).join(lang === "zh" ? "，" : ", ");
  };
  return {
    id: "off-arm",
    quotes: env?.cpu ? [env.cpu] : undefined,
    head: bi("两条路径的 GPU 利用率和整板功率", "GPU utilisation and board power of the two arms"),
    text: bi(
      `计时段内的 GPU 利用率：OFF ${span(off)} %，ON ${span(on)} %${power("zh")}。这些数取自结果文件里计时段内的采样，本页不解释它们的原因。这些运行所在的主机见结果文件的记录（${host("zh")}）：换一台主机的情况没有测过。`,
      `GPU utilisation in the timed section: OFF ${span(off)} %, ON ${span(on)} %${power("en")}. These are the samples the result files record for the timed section; the page states no cause for them. The runs were made on the host the result files record (${host("en")}): another host was not measured.`,
    ),
  };
}

/**
 * What the clocks and the board power of the two arms were, over every run: the caveat states the
 * ranges and whether the clocks were locked (or that the result files do not record it), and
 * names no cause.
 */
export function clockCaveat(data: Dashboard): Caveat {
  const env = mdEnvironment(data);
  const runs = sortedSystems(data.md).flatMap((system) => ENSEMBLES.map((ensemble) => system.runs?.[ensemble]).filter(hasBothArms));
  const ratios = minMax(runs.map((run) => run.clock_ratio_on_over_off));
  const [off, on] = [minMax(runs.map((run) => armGpu(run.off).powerW)), minMax(runs.map((run) => armGpu(run.on).powerW))];
  const locked = env?.gpu_clocks_locked;
  const ratio = (lang: "zh" | "en") => (ratios ? (lang === "zh" ? `核心频率 ON ÷ OFF 在 ${span(ratios, 2)} 之间` : `the core clock of ON was ${span(ratios, 2)} times that of OFF`) : lang === "zh" ? "结果文件没有记录两条路径的频率之比" : "the result files record no clock ratio of the two arms");
  const power = (lang: "zh" | "en") => (off && on ? (lang === "zh" ? `，计时段内整板功率 OFF ${span(off, 0)} W、ON ${span(on, 0)} W` : `, at a board power of ${span(off, 0)} W (OFF) and ${span(on, 0)} W (ON) in the timed section`) : "");
  return {
    id: "clocks",
    head: bi("锁定的 GPU 频率", "Locked GPU clocks"),
    text: bi(
      `${locked === true ? "频率已锁定" : locked === false ? "频率没有锁定" : "结果文件没有记录频率是否锁定"}：${ratio("zh")}${power("zh")}。换一台机器，或者换一种频率设置，这个比值和加速比都可能不同。`,
      `${locked === true ? "The clocks were locked" : locked === false ? "The clocks were not locked" : "The result files do not record whether the clocks were locked"}: ${ratio("en")}${power("en")}. On another machine, or with the clocks set otherwise, that ratio and the speedups can differ.`,
    ),
  };
}

/** Whether the runs were made under WSL, in the words of the environment block: nothing is assumed where it does not say. */
export function hostCaveat(env: Environment | null | undefined): Caveat {
  const os = env?.os ? `（${env.os}）` : "";
  const osEn = env?.os ? ` (${env.os})` : "";
  return {
    id: "linux",
    quotes: env?.os ? [env.os] : undefined,
    head: bi("原生 Linux", "Native Linux"),
    text:
      env?.wsl === true
        ? bi(`在 WSL2 里测的${os}，不是原生 Linux。`, `Measured under WSL2${osEn}, not on native Linux.`)
        : env?.wsl === false
          ? bi(`这次运行不在 WSL 里${os}。`, `This run was not made under WSL${osEn}.`)
          : bi(`结果文件没有记录这是不是 WSL${os}。`, `The result files do not record whether this was WSL${osEn}.`),
  };
}

/** The maturity of the plugin, with the version the result files record. */
export function softwareCaveat(env: Environment | null | undefined): Caveat {
  const version = env?.plugin;
  return {
    id: "software",
    head: bi("正式版软件", "Released software"),
    text: bi(
      `cuPotential 是早期试用版软件${version ? `（这里是 ${version}）` : "（结果文件没有记录版本）"}：行为和性能都可能变化。`,
      `cuPotential is early-access software (${version ? `${version} here` : "the result files record no version"}): behaviour and performance can change.`,
    ),
  };
}
