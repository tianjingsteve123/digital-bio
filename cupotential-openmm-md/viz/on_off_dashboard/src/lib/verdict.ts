/**
 * The verdicts of the report and the sentences of the story: each is ONE statement computed from
 * the data object, in both languages, from the same numbers. A sentence never names a cause; it
 * states what was measured, names what is flagged, and calls an extrapolation an extrapolation.
 * `flagged` is true whenever a number in it carries a data-quality flag or comes from a run that
 * did not finish: it is then shown behind the flag sign and cannot be read out as clean.
 *
 * Nothing about demo3 is written by hand anywhere: the page is rebuilt when the final demo3 run
 * arrives, and every word about the free energy (how many windows, how long, how far from the
 * experiment) is read from the files.
 */
import { ENSEMBLES, PUBLISHED, armBounds, hasBothArms, legsOf, minMax, runFlagItems, sortedSystems, speedupPoints } from "./derive";
import type { Leg, SpeedupPoint } from "./derive";
import { commonLength, edgeBreakEven, edgeMeasured, timeModel } from "./fepTime";
import type { TimeModel } from "./fepTime";
import { duration, fixed, int, isNum, sci, signed, simLength, times } from "./format";
import { demo1Flags, fepUnfinished, mdBlockFlags, pageFlags } from "./quality";
import type { Flag } from "./quality";
import { raceModel } from "./story";
import type { StructureSeries } from "./structure";
import { correlation, tailMean } from "./structure";
import type { BindingBlock, Dashboard, Ensemble, MdBlock, MdValidationBlock, Num } from "./types";
import { bi, biMap, listed, rangeText } from "./words";
import type { Bi, Lang } from "./words";

export interface Finding {
  /** one sentence per language; after a semicolon it names what is flagged, in words */
  text: Bi;
  /** true when the sentence rests on a flagged number or on a run that did not finish */
  flagged: boolean;
  /** strings of the result file that the sentence quotes word for word (a description, a reason): shown as quotations, in the language the file wrote them in */
  quotes?: string[];
}

const plain = (zh: string, en: string, flagged = false): Finding => ({ text: bi(zh, en), flagged });
/** A finding whose sentence quotes strings of the result file. */
const quoting = (quotes: string[], zh: string, en: string, flagged = false): Finding => ({ text: bi(zh, en), flagged, ...(quotes.length ? { quotes } : {}) });

/** "ON 1.23× slower", "ON 4.56× faster", or the words for a tie: an OFF ÷ ON ratio of two wall times in words. */
export function ratioWords(ratio: number, lang: Lang = "en"): string {
  if (!Number.isFinite(ratio)) return "n/a";
  if (Math.abs(ratio - 1) < 0.005) return lang === "zh" ? "两条路径用时相同" : "both arms take the same wall time";
  if (lang === "zh") return ratio > 1 ? `ON 快 ${times(ratio)}` : `ON 慢 ${times(1 / ratio)}`;
  return ratio > 1 ? `ON ${times(ratio)} faster` : `ON ${times(1 / ratio)} slower`;
}

// ---- MD throughput ------------------------------------------------------------------------------

export interface SpeedVerdict {
  ensemble: Ensemble;
  /** true when the headline is about the benchmark proteins (the file gives groups); false: about every system */
  benchmark: boolean;
  /** the runs the headline is about, smallest system first, and the others (reference systems) */
  points: SpeedupPoint[];
  others: SpeedupPoint[];
  clean: SpeedupPoint[];
  flagged: SpeedupPoint[];
  /** the headline range: the clean runs when there is one, else every run (then `hollow`) */
  lead: [number, number] | null;
  cleanRange: [number, number] | null;
  flaggedRange: [number, number] | null;
  allRange: [number, number] | null;
  atoms: [number, number] | null;
  /** how many flags of the headline runs sit on each arm */
  flagsByArm: { off: number; on: number; run: number };
  /** conditions under which no number of the block is a measurement (sample, simulated, unfinished, quick) */
  blockers: Flag[];
  /** the headline is not a clean result: drawn hollow behind the flag sign */
  hollow: boolean;
  finding: Finding;
}

/** The speedup of MD under one ensemble: the range over the clean runs of the benchmark proteins, the flagged ones named. */
export function speedVerdict(data: Dashboard, ensemble: Ensemble): SpeedVerdict {
  const { md } = data;
  const own = speedupPoints(md).filter((p) => p.ensemble === ensemble);
  const benchmark = own.some((p) => p.group === "benchmark");
  const points = benchmark ? own.filter((p) => p.group === "benchmark") : own;
  const others = benchmark ? own.filter((p) => p.group !== "benchmark") : [];
  const clean = points.filter((p) => p.flagItems.length === 0);
  const flagged = points.filter((p) => p.flagItems.length > 0);
  const [cleanRange, flaggedRange, allRange] = [minMax(clean.map((p) => p.speedup)), minMax(flagged.map((p) => p.speedup)), minMax(points.map((p) => p.speedup))];
  const blockers = [...pageFlags(data), ...mdBlockFlags(md).filter((f) => f.severity === "crit")];
  const flagsByArm = { off: 0, on: 0, run: 0 };
  for (const p of points) for (const flag of p.flagItems) flagsByArm[flag.arm] += 1;
  const atoms = minMax(points.map((p) => p.atoms));
  const base = { ensemble, benchmark, points, others, clean, flagged, lead: cleanRange ?? allRange, cleanRange, flaggedRange, allRange, atoms, flagsByArm, blockers, hollow: blockers.length > 0 || clean.length === 0 };
  if (!points.length) {
    return { ...base, finding: plain(`这个数据集里没有 ${ensemble.toUpperCase()} 下的 MD 测量。`, `No MD measurement under ${ensemble.toUpperCase()} in this data set.`, blockers.length > 0) };
  }
  const one = points.length === 1;
  const what = (lang: Lang) => {
    const size = atoms ? (atoms[0] === atoms[1] ? (lang === "zh" ? `（${int(atoms[0])} 原子）` : ` (${int(atoms[0])} atoms)`) : lang === "zh" ? `（${int(atoms[0])} 到 ${int(atoms[1])} 原子）` : ` (${int(atoms[0])} to ${int(atoms[1])} atoms)`) : "";
    if (lang === "zh") return benchmark ? `在 JACS / FEP+ 基准集的 ${points.length} 个蛋白上${size}` : `在 ${points.length} 个体系上${size}`;
    return benchmark ? `On the ${one ? "one protein" : `${points.length} proteins`} of the JACS / FEP+ benchmark set${size}` : `Across ${points.length} ${one ? "system" : "systems"}${size}`;
  };
  const named = (list: SpeedupPoint[], lang: Lang) => list.map((p) => `${lang === "zh" ? p.name.zh : p.name.en} ${times(p.speedup)}`);
  const names = (list: SpeedupPoint[], lang: Lang) => list.map((p) => (lang === "zh" ? p.name.zh : p.name.en));
  const total = flagsByArm.off + flagsByArm.on + flagsByArm.run;
  // the three counts add up to the total: a flag of the run as a whole is named, not dropped
  const byArm = (lang: Lang) =>
    total
      ? lang === "zh"
        ? `这${total === 1 ? "" : ` ${total} `}条标记里 OFF 一侧 ${flagsByArm.off} 条、ON 一侧 ${flagsByArm.on} 条${flagsByArm.run ? `、整次测量 ${flagsByArm.run} 条` : ""}`
        : `of their ${total} ${total === 1 ? "flag" : "flags"} ${flagsByArm.off} ${flagsByArm.off === 1 ? "sits" : "sit"} on the OFF arm${flagsByArm.run ? `, ${flagsByArm.on} on the ON arm and ${flagsByArm.run} on the run as a whole` : ` and ${flagsByArm.on} on the ON arm`}`
      : "";
  const stopped = (lang: Lang) => (md?.incomplete ? (lang === "zh" ? "；测量没有跑完" : "; the run did not finish") : md?.settings?.quick === true ? (lang === "zh" ? "；--quick 运行，不是测量" : "; a --quick run, not a measurement") : "");
  const e = ensemble.toUpperCase();
  const text = biMap((lang) => {
    const zh = lang === "zh";
    if (clean.length && !flagged.length) {
      return zh
        ? `${what(lang)}（${e}），打开 cuPotential 后的速度是原版 OpenMM 的 ${rangeText(cleanRange)} 倍；${points.length} 次测量都没有数据质量标记${stopped(lang)}。`
        : `${what(lang)}, ${e}, cuPotential ON runs ${rangeText(cleanRange)}× as fast as stock OpenMM; ${one ? "the run carries no" : `none of the ${points.length} runs carries a`} data-quality flag${stopped(lang)}.`;
    }
    if (clean.length) {
      return zh
        ? `${what(lang)}（${e}），在没有数据质量标记的 ${clean.length} 次测量里（${listed(names(clean, lang), lang)}），打开 cuPotential 后的速度是原版 OpenMM 的 ${rangeText(cleanRange)} 倍；带标记的 ${flagged.length} 次${flagged.length === 1 ? "是" : "在"} ${rangeText(flaggedRange)} 倍${flagged.length === 1 ? "" : "之间"}（${named(flagged, lang).join("、")}），${byArm(lang)}${stopped(lang)}。`
        : `${what(lang)}, ${e}, cuPotential ON runs ${rangeText(cleanRange)}× as fast as stock OpenMM in the ${clean.length} ${clean.length === 1 ? "run that carries" : "runs that carry"} no data-quality flag (${listed(names(clean, lang), lang)}); the ${flagged.length === 1 ? "one flagged run is at" : `${flagged.length} flagged runs span`} ${rangeText(flaggedRange)}× (${named(flagged, lang).join(", ")}), and ${byArm(lang)}${stopped(lang)}.`;
    }
    return zh
      ? `${what(lang)}（${e}），打开 cuPotential 后的速度是原版 OpenMM 的 ${rangeText(allRange)} 倍，但${one ? "这次测量" : ` ${points.length} 次测量全部`}带有数据质量标记，所以这不是一个干净的结果；${byArm(lang)}${stopped(lang)}。`
      : `${what(lang)}, ${e}, cuPotential ON runs ${rangeText(allRange)}× as fast as stock OpenMM, but ${one ? "the one run carries" : `all ${points.length} runs carry`} a data-quality flag, so this is not a clean result; ${byArm(lang)}${stopped(lang)}.`;
  });
  return { ...base, finding: { text, flagged: flagged.length > 0 || blockers.length > 0 } };
}

/** The speedup of the benchmark set beside NVIDIA's published range: the sentence of the story's third scene. */
export function setFinding(data: Dashboard, ensemble: Ensemble): Finding {
  const verdict = speedVerdict(data, ensemble);
  if (!verdict.points.length) return verdict.finding;
  const [small, large] = [verdict.points[0], verdict.points[verdict.points.length - 1]];
  const ends = (lang: Lang) =>
    verdict.points.length > 1 && isNum(small.atoms) && isNum(large.atoms)
      ? lang === "zh"
        ? `：${small.name.zh}（${int(small.atoms)} 原子）${times(small.speedup)}，${large.name.zh}（${int(large.atoms)} 原子）${times(large.speedup)}`
        : `: ${times(small.speedup)} on ${small.name.en} (${int(small.atoms)} atoms), ${times(large.speedup)} on ${large.name.en} (${int(large.atoms)} atoms)`
      : "";
  const range = verdict.allRange;
  const text = biMap((lang) => {
    const flagged = verdict.flagged.length
      ? lang === "zh"
        ? `；${verdict.points.length} 次里有 ${verdict.flagged.length} 次带数据质量标记${verdict.cleanRange ? `，干净的在 ${rangeText(verdict.cleanRange)}×` : ""}`
        : `; ${verdict.points.length === 1 ? "the one run carries" : `${verdict.flagged.length} of the ${verdict.points.length} runs ${verdict.flagged.length === 1 ? "carries" : "carry"}`} a data-quality flag${verdict.cleanRange ? `, the clean ${verdict.clean.length === 1 ? "one is at" : "ones span"} ${rangeText(verdict.cleanRange)}×` : ""}`
      : "";
    return lang === "zh"
      ? `${verdict.benchmark ? `JACS / FEP+ 基准集的 ${verdict.points.length} 个蛋白` : `${verdict.points.length} 个体系`}（${ensemble.toUpperCase()}）：ON 是 OFF 的 ${rangeText(range)} 倍${ends(lang)}${flagged}。NVIDIA 在七款 GPU 上公布的范围是 ${times(PUBLISHED.low)} 到 ${times(PUBLISHED.high)}，仅作背景，不是这块 GPU 的目标值。`
      : `${verdict.benchmark ? (verdict.points.length === 1 ? "The one protein of the JACS / FEP+ set that was measured" : `The ${verdict.points.length} proteins of the JACS / FEP+ set`) : `${verdict.points.length} ${verdict.points.length === 1 ? "system" : "systems"}`}, ${ensemble.toUpperCase()}: ON runs ${rangeText(range)}× as fast as OFF${ends(lang)}${flagged}. NVIDIA's published range on seven GPUs is ${times(PUBLISHED.low)} to ${times(PUBLISHED.high)}: context, not a target for this GPU.`;
  });
  return { text, flagged: verdict.finding.flagged };
}

// ---- same physics (demo1) -----------------------------------------------------------------------

export interface PhysicsVerdict {
  dT: number | null;
  sigmaT: number | null;
  dRho: number | null;
  sigmaRho: number | null;
  /** mean C-alpha RMSD over the second half of the stored frames, angstrom */
  rmsdOff: number | null;
  rmsdOn: number | null;
  /** Pearson correlation of the two RMSF profiles */
  rmsfR: number | null;
  finding: Finding;
}

/** The two free trajectories: temperature and density in units of the combined block standard error, and the structural checks. */
export function physicsVerdict(demo1: MdValidationBlock | null | undefined, structure: StructureSeries | null): PhysicsVerdict {
  const [off, on] = [demo1?.results?.off, demo1?.results?.on];
  const cmp = demo1?.comparison;
  const delta = (a: Num, b: Num) => (isNum(a) && isNum(b) ? a - b : null);
  const dT = isNum(cmp?.temperature_diff_k) ? cmp.temperature_diff_k : delta(on?.temperature_k?.mean, off?.temperature_k?.mean);
  const dRho = isNum(cmp?.density_diff_g_ml) ? cmp.density_diff_g_ml : delta(on?.density_g_ml?.mean, off?.density_g_ml?.mean);
  const sigmaT = isNum(cmp?.temperature_diff_sigma) ? Math.abs(cmp.temperature_diff_sigma) : null;
  const sigmaRho = isNum(cmp?.density_diff_sigma) ? Math.abs(cmp.density_diff_sigma) : null;
  const [rmsdOff, rmsdOn] = [tailMean(structure?.arms.off?.rmsd), tailMean(structure?.arms.on?.rmsd)];
  const rmsfR = correlation(structure?.arms.off?.rmsf, structure?.arms.on?.rmsf);
  const base = { dT, sigmaT, dRho, sigmaRho, rmsdOff, rmsdOn, rmsfR };
  if (!demo1 || !off || !on) {
    return { ...base, finding: plain("比较两条自由轨迹需要 demo1 两条路径的结果，这个数据集里没有。", "The comparison of the two free trajectories needs a demo1 result with both arms, which this data set does not have.") };
  }
  const flagged = demo1Flags(demo1).some((flag) => flag.severity === "crit");
  const length = isNum(demo1.settings?.ps) ? simLength(demo1.settings.ps) : null;
  const numbers = (lang: Lang) => `ΔT = ${isNum(dT) ? `${signed(dT, 2)} K` : "n/a"}${lang === "zh" ? "，" : ", "}Δρ = ${isNum(dRho) ? `${signed(dRho, 4)} g/mL` : "n/a"}`;
  const structural = (lang: Lang) => {
    if (!isNum(rmsdOff) || !isNum(rmsdOn)) return "";
    const r = isNum(rmsfR) ? (lang === "zh" ? `，两条路径逐残基 RMSF 的相关系数 r = ${fixed(rmsfR, 2)}` : `, and the per-residue RMSF profiles of the two arms correlate with r = ${fixed(rmsfR, 2)}`) : "";
    return lang === "zh" ? `；Cα RMSD 后半段平均 OFF ${fixed(rmsdOff, 2)} Å、ON ${fixed(rmsdOn, 2)} Å${r}` : `; the Cα RMSD averages ${fixed(rmsdOff, 2)} Å (OFF) and ${fixed(rmsdOn, 2)} Å (ON) over the second half${r}`;
  };
  const text = biMap((lang) => {
    if (isNum(sigmaT) && isNum(sigmaRho)) {
      return lang === "zh"
        ? `两条${length ? ` ${length} ` : ""}自由轨迹后半段的平均温度相差 ${fixed(sigmaT, 1)} 个、平均密度相差 ${fixed(sigmaRho, 1)} 个合并标准误（${numbers(lang)}，ON 减 OFF）${structural(lang)}。`
        : `Over the second half of the two${length ? ` ${length}` : ""} free trajectories the mean temperature differs by ${fixed(sigmaT, 1)} and the mean density by ${fixed(sigmaRho, 1)} combined standard errors (${numbers(lang)}, ON minus OFF)${structural(lang)}.`;
    }
    return lang === "zh"
      ? `两条自由轨迹相差 ${numbers(lang)}（ON 减 OFF，后半段）；这个旧文件没有块平均标准误，无法给出差值相当于几个标准误${structural(lang)}。`
      : `The two free trajectories differ by ${numbers(lang)} (ON minus OFF, second half); this older file has no block standard errors to set the differences against${structural(lang)}.`;
  });
  return { ...base, finding: { text, flagged } };
}

/** The race of demo1's two trajectories at their measured rates: the sentence of the story's first scene. */
export function raceFinding(demo1: MdValidationBlock | null | undefined): Finding {
  const race = raceModel(demo1);
  if (!race) return plain("这个数据集里没有 demo1 的结果，所以没有可以赛跑的轨迹。", "There is no demo1 result in this data set, so there is no trajectory to race.");
  const marked = race.arms.filter((a) => a.disturbed === true || a.disturbed === null);
  const flags = (lang: Lang) =>
    marked.length
      ? (lang === "zh" ? "；" : "; ") +
        listed(
          marked.map((a) => (lang === "zh" ? `${a.label} 这次运行${a.disturbed === null ? "没有 GPU 空闲检查" : "时 GPU 被别的任务占用"}` : `the ${a.label} run ${a.disturbed === null ? "has no quiet-GPU check" : "shared the GPU with another job"}`)),
          lang,
        )
      : "";
  const what = (lang: Lang) => (lang === "zh" ? `${isNum(race.atoms) ? `${int(race.atoms)} 原子的 ` : ""}${simLength(race.lengthPs)} 轨迹` : `the ${simLength(race.lengthPs)} trajectory${isNum(race.atoms) ? ` of ${int(race.atoms)} atoms` : ""}`);
  if (race.first === race.last) {
    return {
      text: biMap((lang) =>
        lang === "zh"
          ? `只有 ${race.first.label} 一条路径有结果：按实测的 ${fixed(race.first.nsPerDay, 0)} ns/day，跑完 ${what(lang)} 需要 ${duration(race.first.seconds)} 的 GPU 时间${flags(lang)}。`
          : `Only the ${race.first.label} arm ran: at its measured ${fixed(race.first.nsPerDay, 0)} ns/day it needs ${duration(race.first.seconds)} of GPU time for ${what(lang)}${flags(lang)}.`,
      ),
      flagged: marked.length > 0,
    };
  }
  const ratio = race.first.nsPerDay / race.last.nsPerDay;
  return {
    text: biMap((lang) =>
      lang === "zh"
        ? `按实测速度，${race.first.label} 用 ${duration(race.first.seconds)} 的 GPU 时间跑完 ${what(lang)}，${race.last.label} 用 ${duration(race.last.seconds)}：速度是 ${times(ratio)}，每条路径只跑了一次${flags(lang)}。`
        : `At the measured rates ${race.first.label} needs ${duration(race.first.seconds)} of GPU time for ${what(lang)} and ${race.last.label} needs ${duration(race.last.seconds)}: ${times(ratio)} the rate, from one run per arm${flags(lang)}.`,
    ),
    flagged: marked.length > 0,
  };
}

// ---- accuracy -----------------------------------------------------------------------------------

export interface AccuracyVerdict {
  /** largest relative force RMSE over the systems that have a reference */
  off: number | null;
  prolate: number | null;
  pme: number | null;
  /** largest ON against OFF differences at identical coordinates (Prolate splitting) */
  force: number | null;
  energy: number | null;
  systems: number;
  withReference: number;
  finding: Finding;
}

/** Agreement at identical coordinates and accuracy against the converged reference. */
export function accuracyVerdict(md: MdBlock | null | undefined): AccuracyVerdict {
  const systems = sortedSystems(md).filter((s) => s.accuracy);
  const worst = (pick: (s: (typeof systems)[number]) => Num) => minMax(systems.map(pick))?.[1] ?? null;
  const withReference = systems.filter((s) => s.accuracy?.reference);
  const [off, prolate, pme] = [worst((s) => s.accuracy?.reference?.off_rel_force_rmse), worst((s) => s.accuracy?.reference?.on_prolate_rel_force_rmse), worst((s) => s.accuracy?.reference?.on_pme_rel_force_rmse)];
  const [force, energy] = [worst((s) => s.accuracy?.prolate?.rel_force_rmse), worst((s) => s.accuracy?.prolate?.rel_energy_diff)];
  const base = { off, prolate, pme, force, energy, systems: systems.length, withReference: withReference.length };
  if (!systems.length) return { ...base, finding: plain("这个数据集里没有单点比较。", "There is no single-point comparison in this data set.") };
  if (withReference.length) {
    // the reference is described in the words of the result file (a quotation); without them, in the page's own
    const recorded = withReference[0].accuracy?.reference?.description ?? null;
    const description = recorded ?? "stock PME at a tight tolerance in double precision";
    const ratio = isNum(off) && isNum(prolate) && off > 0 ? prolate / off : null;
    return {
      ...base,
      finding: quoting(
        recorded ? [recorded] : [],
        `对同一个收敛参考（${recorded ?? "严格容差、双精度的原版 PME"}），力的相对误差：OFF ${sci(off, 2)}，ON（默认的 Prolate 分解）${sci(prolate, 2)}${ratio !== null ? `，是 OFF 的 ${fixed(ratio, 2)} 倍` : ""}，ON（PME 分解）${sci(pme, 2)}；${withReference.length === 1 ? "只有一个体系有参考" : `每个数各取 ${withReference.length} 个体系里的最大值`}。`,
        `Against one converged reference (${description}) the relative force error is ${sci(off, 2)} for OFF, ${sci(prolate, 2)} for ON with its default Prolate splitting${ratio !== null ? `, ${fixed(ratio, 2)} times OFF's,` : ""} and ${sci(pme, 2)} for ON with PME splitting: ${withReference.length === 1 ? "the values of the one system that has a reference" : `each the largest value over ${withReference.length} systems`}.`,
      ),
    };
  }
  return {
    ...base,
    finding: plain(
      `在相同坐标上，ON 的力与 OFF 相差 ${sci(force)}（相对 RMSE，默认的 Prolate 分解），PME 分解下相差 ${sci(worst((s) => s.accuracy?.pme?.rel_force_rmse))}（${systems.length === 1 ? "只有一个体系" : `各取 ${systems.length} 个体系里的最大值`}）；这个文件没有收敛参考，无法分别给出两条路径各自的误差。`,
      `At identical coordinates the forces of ON differ from those of OFF by ${sci(force)} (relative RMSE, default Prolate splitting) and by ${sci(worst((s) => s.accuracy?.pme?.rel_force_rmse))} with PME splitting (${systems.length === 1 ? "one system" : `each the largest value over ${systems.length} systems`}); this file has no converged reference to set each arm against.`,
    ),
  };
}

// ---- the FEP edge -------------------------------------------------------------------------------

/** "ejm_31 → ejm_42 on TYK2" from the binding summary, or the edge text of a leg. */
export function edgeName(binding: BindingBlock | null | undefined, legs: Leg[], lang: Lang = "en"): string {
  const [a, b] = [binding?.edge?.ligand_a?.name, binding?.edge?.ligand_b?.name];
  if (a && b) return `${a} → ${b}${binding?.edge?.target ? (lang === "zh" ? `（${binding.edge.target}）` : ` on ${binding.edge.target}`) : ""}`;
  const edge = legs[0]?.fep.edge;
  return typeof edge === "string" && edge.trim() ? edge.replace(/\s*->\s*/g, " → ").replace(/\s*\((complex|solvent) leg\)\s*$/, "") : lang === "zh" ? "这条炼金变换边" : "the alchemical edge";
}

/** "N windows of L ps per leg": what was sampled, from the legs themselves. */
export function samplingWords(legs: Leg[], lang: Lang): string {
  const described = legs.map((leg) => ({ n: leg.fep.n_windows, ps: leg.fep.production_ps_actual ?? leg.fep.production_ps }));
  if (!described.length) return lang === "zh" ? "没有采样" : "nothing sampled";
  const same = described.every((d) => d.n === described[0].n && d.ps === described[0].ps);
  const one = (d: (typeof described)[number]) => (lang === "zh" ? `${int(d.n)} 个窗口 × ${simLength(d.ps)}` : `${int(d.n)} windows of ${simLength(d.ps)}`);
  if (same) return legs.length > 1 ? (lang === "zh" ? `每一支 ${one(described[0])}` : `${one(described[0])} per leg`) : one(described[0]);
  return described.map((d, i) => `${lang === "zh" ? legs[i].labelBi.zh : legs[i].label.toLowerCase()}: ${one(d)}`).join(lang === "zh" ? "，" : ", ");
}

/**
 * What a relative binding free energy from this run is and is not: ONE edge with short windows, a
 * comparison of two engines and a plausibility check against experiment, not a converged
 * prediction. The length and the number of windows are read from the legs.
 */
export function edgeCaveat(legs: Leg[]): Bi {
  return biMap((lang) =>
    lang === "zh"
      ? `只有一条边，${samplingWords(legs, lang)}：这是两个引擎之间的比较，以及对实验值的合理性检查，不是收敛的预测。`
      : `One edge, ${samplingWords(legs, lang)}: a comparison of two engines and a plausibility check against experiment, not a converged prediction.`,
  );
}

/**
 * What a comparison "within 2 sigma" could have seen: the size of sigma in the unit of the number,
 * and twice that as the smallest difference the run would have flagged. Printed wherever a sigma
 * count is, so that "the engines agree" is never read without the resolution of the test.
 */
export function resolutionWords(sigma: Num, unit: string, digits = 2): Bi | null {
  if (!isNum(sigma) || !(sigma > 0)) return null;
  return bi(`σ = ${fixed(sigma, digits)} ${unit}；小于约 ${fixed(2 * sigma, digits)} ${unit} 的差别这次运行分辨不出来`, `σ = ${fixed(sigma, digits)} ${unit}; this run could not have seen a difference smaller than about ${fixed(2 * sigma, digits)} ${unit}`);
}

export interface BindingVerdict {
  /** ddG of binding per arm (complex leg minus solvent leg), kcal/mol */
  off: { value: number; sigma: number | null } | null;
  on: { value: number; sigma: number | null } | null;
  experiment: number | null;
  /** ON minus OFF, kcal/mol, and the same in combined standard errors */
  difference: number | null;
  differenceSigma: number | null;
  /** the combined standard error itself, kcal/mol: the size of one sigma of the line above */
  combinedSigma: number | null;
  /** within two combined standard errors; null when it cannot be said */
  agree: boolean | null;
  finding: Finding;
}

/** The relative binding free energy of the edge with both engines, beside the experiment. */
/** One engine's prediction against experiment: the distance, and that distance in the engine's own standard errors. */
export interface ExperimentGap {
  arm: "OFF" | "ON";
  /** predicted minus experimental ddG of binding, kcal/mol */
  gap: number;
  /** |gap| over the engine's own statistical error (experiment taken as exact); null without an error */
  sigmas: number | null;
}

/**
 * How far each engine's ddG of binding lies from experiment, and what that distance means next to
 * its own statistical error: beyond two standard errors the sampling error does not explain it
 * (short windows, one edge, the force field: this page cannot tell which), within two it does.
 * Stated wherever the ddG is shown against experiment, so that the distance between the two is
 * never left for the reader to subtract. It is a statement about this run, not a verdict on the
 * method.
 */
export function experimentGaps(binding: BindingBlock | null | undefined): { gaps: ExperimentGap[]; far: boolean | null; text: Bi } | null {
  const experiment = binding?.experiment?.ddg_bind_kcal_mol;
  if (!isNum(experiment)) return null;
  const gaps = (["off", "on"] as const).flatMap((key): ExperimentGap[] => {
    const engine = binding?.engines?.[key];
    if (!isNum(engine?.ddg_bind_kcal_mol)) return [];
    const gap = engine.ddg_bind_kcal_mol - experiment;
    return [{ arm: key === "off" ? "OFF" : "ON", gap, sigmas: isNum(engine.ddg_bind_sigma) && engine.ddg_bind_sigma > 0 ? Math.abs(gap) / engine.ddg_bind_sigma : null }];
  });
  if (!gaps.length) return null;
  const known = gaps.filter((entry) => entry.sigmas !== null);
  const far = known.length ? known.some((entry) => (entry.sigmas as number) > 2) : null;
  const many = gaps.length > 1;
  const text = biMap((lang) => {
    const zh = lang === "zh";
    const distances = gaps.map((entry) => `${entry.arm} ${signed(entry.gap, 2)}`).join(zh ? "、" : " and ");
    const inSigma = known.length === gaps.length ? gaps.map((entry) => fixed(entry.sigmas, 1)).join(zh ? "、" : " and ") : null;
    if (zh) return `${distances} kcal/mol${inSigma ? `（${many ? "分别是各自" : "是自身"}标准误的 ${inSigma} 倍）${far ? "，超出了统计误差能解释的范围" : "，在两倍标准误之内"}` : ""}`;
    return `${distances} kcal/mol${inSigma ? ` (${inSigma} of ${many ? "their" : "its"} own standard errors), ${far ? "further than the statistical error explains" : "within twice the statistical error"}` : ""}`;
  });
  return { gaps, far, text };
}

export function bindingVerdict(data: Dashboard): BindingVerdict {
  const binding = data.fep_binding;
  const legs = legsOf(data);
  const arm = (key: "off" | "on") => {
    const e = binding?.engines?.[key];
    return isNum(e?.ddg_bind_kcal_mol) ? { value: e.ddg_bind_kcal_mol, sigma: isNum(e.ddg_bind_sigma) ? e.ddg_bind_sigma : null } : null;
  };
  const [off, on] = [arm("off"), arm("on")];
  const experiment = isNum(binding?.experiment?.ddg_bind_kcal_mol) ? binding.experiment.ddg_bind_kcal_mol : null;
  const difference = isNum(binding?.comparison?.on_minus_off_kcal_mol) ? binding.comparison.on_minus_off_kcal_mol : off && on ? on.value - off.value : null;
  const combined = off && on && isNum(off.sigma) && isNum(on.sigma) ? Math.hypot(off.sigma, on.sigma) : null;
  const differenceSigma = isNum(binding?.comparison?.on_minus_off_sigma) ? Math.abs(binding.comparison.on_minus_off_sigma) : difference !== null && combined ? Math.abs(difference) / combined : null;
  const combinedSigma = isNum(binding?.comparison?.on_minus_off_combined_sigma_kcal_mol) ? binding.comparison.on_minus_off_combined_sigma_kcal_mol : combined;
  const base = { off, on, experiment, difference, differenceSigma, combinedSigma, agree: differenceSigma === null ? null : differenceSigma <= 2 };
  const unfinished = legs.filter((leg) => fepUnfinished(leg.fep));
  if (!off && !on) {
    if (!legs.length) return { ...base, finding: plain("这个数据集里没有 demo3 的结果，所以没有自由能计算。", "There is no demo3 result in this data set, so there is no free-energy calculation to show.") };
    const missing = (["complex", "solvent"] as const).filter((id) => !legs.some((leg) => leg.id === id));
    return {
      ...base,
      finding: {
        text: biMap((lang) =>
          lang === "zh"
            ? `${edgeName(binding, legs, lang)}：还给不出相对结合自由能${missing.length ? `（缺 ${missing.map((id) => (id === "complex" ? "复合物支" : "溶剂支")).join("、")}）` : unfinished.length ? `（${unfinished.map((leg) => leg.labelBi.zh).join("、")}没有跑完）` : "（没有结合自由能汇总文件）"}；下面是已有各支的结果。`
            : `${edgeName(binding, legs, lang)}: no relative binding free energy yet${missing.length ? ` (the ${missing.join(" and ")} leg is missing)` : unfinished.length ? ` (${unfinished.map((leg) => leg.label.toLowerCase()).join(" and ")} did not finish)` : " (there is no binding summary file)"}; the legs that exist are shown on their own.`,
        ),
        flagged: true,
      },
    };
  }
  const pm = (v: { value: number; sigma: number | null }) => `${signed(v.value, 2)} ± ${fixed(v.sigma, 2)}`;
  const text = biMap((lang) => {
    const zh = lang === "zh";
    const arms = off && on ? (zh ? `OFF ${pm(off)}、ON ${pm(on)} kcal/mol` : `${pm(off)} kcal/mol with OFF and ${pm(on)} with ON`) : zh ? `${off ? "OFF" : "ON"} ${pm((off ?? on)!)} kcal/mol（另一条路径没有结果）` : `${pm((off ?? on)!)} kcal/mol with ${off ? "OFF" : "ON"} (the other arm has no result)`;
    const resolution = resolutionWords(combinedSigma, "kcal/mol");
    const apart = differenceSigma !== null ? (zh ? `，两者相差 ${fixed(differenceSigma, 1)} 个合并标准误${resolution ? `（${resolution.zh}）` : ""}` : `, ${fixed(differenceSigma, 1)} combined standard errors apart${resolution ? ` (${resolution.en})` : ""}`) : "";
    const gap = experimentGaps(binding);
    const exp = experiment !== null ? (zh ? `；实验值 ${signed(experiment, 2)}${gap ? `，预测值与它相差 ${gap.text.zh}` : ""}` : `; experiment ${signed(experiment, 2)}${gap ? `, from which the predictions differ by ${gap.text.en}` : ""}`) : "";
    return zh ? `${edgeName(binding, legs, lang)}：相对结合自由能 ΔΔG = ${arms}${apart}${exp}。${edgeCaveat(legs).zh}` : `${edgeName(binding, legs, lang)}: ΔΔG of binding = ${arms}${apart}${exp}. ${edgeCaveat(legs).en}`;
  });
  return { ...base, finding: { text, flagged: unfinished.length > 0 || !off || !on } };
}

export interface TimeVerdict {
  /** the legs that have a time model, with it */
  legs: { leg: Leg; model: TimeModel }[];
  /** measured wall seconds of the edge (all legs with a model), as run */
  off: number | null;
  on: number | null;
  /** OFF ÷ ON of the two */
  ratio: number | null;
  /** the window length all legs were run at, when they agree */
  lengthPs: number | null;
  /** break-even of the edge in the way it was run: computed from the legs' models, a linear extrapolation */
  breakEvenPs: number | null;
  /** what of `off` and `on` is the benchmark's own thermal warm-up, and the wall times without it; null when a leg does not record it */
  thermal: ThermalShare | null;
  finding: Finding;
}

/** The benchmark's untimed thermal warm-up inside a pair of wall times: a production run does not pay it. */
export interface ThermalShare {
  off: number;
  on: number;
  /** the two wall times without it, and their quotient OFF ÷ ON */
  withoutOff: number;
  withoutOn: number;
  ratio: number | null;
  /** "of which ... is the benchmark's thermal warm-up ...; without it OFF a, ON b, OFF ÷ ON c" */
  text: Bi;
}

/** The thermal warm-up inside the wall times of some legs (their sum), with the clause that says so; null when it is not recorded for every leg. */
export function thermalShare(models: TimeModel[]): ThermalShare | null {
  if (!models.length || !models.every((model) => isNum(model.off.totals.thermal) && isNum(model.on.totals.thermal))) return null;
  const sum = (pick: (model: TimeModel) => number) => models.reduce((total, model) => total + pick(model), 0);
  const [off, on] = [sum((model) => model.off.totals.thermal as number), sum((model) => model.on.totals.thermal as number)];
  if (!(off > 0) && !(on > 0)) return null;
  const [withoutOff, withoutOn] = [sum((model) => model.off.totals.all) - off, sum((model) => model.on.totals.all) - on];
  const ratio = withoutOn > 0 ? withoutOff / withoutOn : null;
  return {
    off,
    on,
    withoutOff,
    withoutOn,
    ratio,
    text: bi(
      `其中 ${duration(off)}（OFF）和 ${duration(on)}（ON）是基准测试自带的热预热，实际生产运行不付这笔时间；去掉它，OFF ${duration(withoutOff)}、ON ${duration(withoutOn)}${ratio !== null ? `，OFF ÷ ON = ${times(ratio)}` : ""}`,
      `of which ${duration(off)} (OFF) and ${duration(on)} (ON) is the benchmark's thermal warm-up, which a production run does not pay; without it OFF ${duration(withoutOff)}, ON ${duration(withoutOn)}${ratio !== null ? `, OFF ÷ ON = ${times(ratio)}` : ""}`,
    ),
  };
}

/** Time to solution of the edge: what both arms waited for as the run was made, and where the linear model breaks even. */
export function timeVerdict(data: Dashboard): TimeVerdict {
  const all = legsOf(data);
  const legs = all.map((leg) => ({ leg, model: timeModel(leg.fep) })).filter((entry): entry is { leg: Leg; model: TimeModel } => entry.model !== null);
  const models = legs.map((entry) => entry.model);
  if (!models.length) {
    return {
      legs,
      off: null,
      on: null,
      ratio: null,
      lengthPs: null,
      breakEvenPs: null,
      thermal: null,
      finding: plain("求解时间需要两条路径各自的启动开销和采样时间，这个数据集里没有。", "The time to solution needs the set-up and the sampling time of both arms, which this data set does not have.", all.some((leg) => fepUnfinished(leg.fep))),
    };
  }
  const [off, on] = [edgeMeasured(models, "off"), edgeMeasured(models, "on")];
  const ratio = on > 0 ? off / on : null;
  const mode = models[0].mode;
  const sameMode = models.every((model) => model.mode === mode);
  const breakEvenPs = sameMode ? edgeBreakEven(models, mode) : null;
  const lengthPs = commonLength(models);
  const tainted = models.reduce((sum, model) => sum + model.tainted, 0);
  const excluded = models.reduce((sum, model) => sum + model.excluded.length, 0);
  const unfinished = legs.filter((entry) => fepUnfinished(entry.leg.fep));
  const thermal = thermalShare(models);
  const text = biMap((lang) => {
    const zh = lang === "zh";
    const what = models.length > 1 ? (zh ? `两支加起来（${samplingWords(legs.map((e) => e.leg), lang)}，${sameMode ? (mode === "shared" ? "每条路径每支一个 Context" : "每个窗口一个 Context") : "各支用法不同"}）` : `Both legs as they were run (${samplingWords(legs.map((e) => e.leg), lang)}, ${sameMode ? (mode === "shared" ? "one Context per arm and leg" : "one Context per window") : "Contexts used differently per leg"})`) : zh ? `${legs[0].leg.labelBi.zh}（${samplingWords([legs[0].leg], lang)}）` : `The ${legs[0].leg.label.toLowerCase()} as it was run (${samplingWords([legs[0].leg], lang)})`;
    const padding = thermal ? (zh ? `，${thermal.text.zh}` : `, ${thermal.text.en}`) : "";
    const measured = zh
      ? `按基准测试的方式计，OFF 用了 ${duration(off)}，ON 用了 ${duration(on)}${ratio !== null ? `（${ratioWords(ratio, lang)}）` : ""}${padding}`
      : `took ${duration(off)} with OFF and ${duration(on)} with ON as benchmarked${ratio !== null ? ` (${ratioWords(ratio, lang)})` : ""}${padding}`;
    const perPs = legs.map((e) => `${times(e.model.off.rate / e.model.on.rate)}${models.length > 1 ? (zh ? `（${e.leg.labelBi.zh}）` : ` (${e.leg.id})`) : ""}`);
    // the one-off cost of a Context for both arms, side by side: the sentence says which is which and leaves the comparison to the numbers
    const once = legs.map((e) => `${duration(e.model.off.oneOff)} / ${duration(e.model.on.oneOff)}${models.length > 1 ? (zh ? `（${e.leg.labelBi.zh}）` : ` (${e.leg.id})`) : ""}`);
    const pays = zh ? `ON 每皮秒采样的速度是 OFF 的 ${listed(perPs, lang)}；Context 的一次性开销，OFF / ON：${listed(once, lang)}` : `ON samples ${listed(perPs, lang)} as fast per ps as OFF; one-off cost of a Context, OFF / ON: ${listed(once, lang)}`;
    const crossing =
      breakEvenPs !== null && breakEvenPs > 0
        ? zh
          ? `按线性外推，每个窗口 ${simLength(breakEvenPs)} 时两者持平`
          : `the linear extrapolation breaks even at ${simLength(breakEvenPs)} per window`
        : zh
          ? "按线性外推，两条线在正的窗口长度上不相交"
          : "the two extrapolated lines do not cross at a positive window length";
    const flags = [
      unfinished.length ? (zh ? "demo3 没有跑完，只用到已完成的窗口" : "demo3 did not finish, so this rests on the windows finished so far") : null,
      excluded ? (zh ? `有 ${excluded} 对窗口因为不干净被剔除` : `${excluded} window ${excluded === 1 ? "pair was" : "pairs were"} left out as not clean`) : null,
      tainted ? (zh ? `用到的窗口里有 ${tainted} 对采样时 GPU 被占用` : `${tainted} of the window pairs used shared the GPU with another job`) : null,
    ].filter((flag): flag is string => flag !== null);
    const tail = flags.length ? (zh ? `；${flags.join("；")}` : `; ${flags.join("; ")}`) : "";
    return zh ? `${what}：${measured}。${pays}；${crossing}${tail}。` : `${what} ${measured}. ${pays}; ${crossing}${tail}.`;
  });
  return { legs, off, on, ratio, lengthPs, breakEvenPs, thermal, finding: { text, flagged: unfinished.length > 0 || tainted > 0 || excluded > 0 } };
}

// ---- method -------------------------------------------------------------------------------------

/** How the MD numbers were taken: the sentence of the story's last scene. */
export function methodFinding(data: Dashboard): Finding {
  const { md } = data;
  if (!md) return plain("这个数据集里没有 demo2 的结果，所以无法从中读出基准测试的做法。", "There is no demo2 result in this data set, so the benchmark procedure cannot be read from it.");
  const settings = md.settings ?? {};
  const runs = sortedSystems(md).flatMap((s) => (["nvt", "npt"] as const).map((e) => s.runs?.[e]).filter(hasBothArms));
  const planned = isNum(settings.repeats) ? settings.repeats : null;
  const flaggedRuns = runs.filter((run) => runFlagItems(run, planned).length > 0).length;
  const blocks = isNum(settings.n_blocks) ? settings.n_blocks : isNum(settings.min_blocks) ? settings.min_blocks : null;
  const kinds = Array.from(new Set(runs.flatMap((run) => [armBounds(run.off).kind, armBounds(run.on).kind]).filter(Boolean)));
  const gpu = data.environment?.gpu?.name ?? md.environment?.gpu?.name;
  const locked = (data.environment ?? md.environment)?.gpu_clocks_locked;
  const order = typeof settings.order === "string" ? settings.order : null;
  const text = biMap((lang) => {
    const zh = lang === "zh";
    const pool =
      blocks !== null && planned !== null
        ? zh
          ? `${int(blocks * planned)} 个计时块（每次重复 ${int(blocks)} 个，共 ${int(planned)} 次重复${order ? `，顺序 ${order}` : ""}）`
          : `${int(blocks * planned)} timed blocks (${int(blocks)} per repeat, ${int(planned)} repeats${order ? `, order ${order}` : ""})`
        : zh
          ? "所有重复的计时块"
          : "the pooled timed blocks of all repeats";
    const bounds = kinds.length === 1 ? (kinds[0] === "min-max" ? (zh ? "上下界是最慢和最快的一块" : "its slowest and fastest block as bounds") : zh ? "上下界是 p05 和 p95" : "its p05 and p95 as bounds") : zh ? "上下界按文件记录" : "its recorded bounds";
    const machine = gpu ? (zh ? `，在一块 ${gpu} 上测得${locked === false ? "（GPU 频率没有锁定）" : ""}` : `, taken on one ${gpu}${locked === false ? " with unlocked clocks" : ""}`) : "";
    const stopped = md.incomplete ? (zh ? "测量没有跑完" : "the run did not finish") : settings.quick === true ? (zh ? "--quick 运行，不是测量" : "a --quick run, not a measurement") : null;
    const quality = flaggedRuns ? (zh ? `${runs.length} 次测量里有 ${flaggedRuns} 次带数据质量标记` : runs.length === 1 ? "the one run carries a data-quality flag" : `${flaggedRuns} of ${runs.length} runs ${flaggedRuns === 1 ? "carries" : "carry"} a data-quality flag`) : zh ? `${runs.length} 次测量都没有数据质量标记` : runs.length === 1 ? "the one run carries no data-quality flag" : `none of the ${runs.length} runs carries a data-quality flag`;
    return zh ? `每个 MD 数字都是 ${pool}的中位数，${bounds}${machine}；${[stopped, quality].filter(Boolean).join("；")}。` : `Every MD number is the median of ${pool} with ${bounds}${machine}; ${[stopped, quality].filter(Boolean).join("; ")}.`;
  });
  // the name of the GPU is the result file's own string
  return { text, flagged: flaggedRuns > 0 || Boolean(md.incomplete) || settings.quick === true, ...(gpu ? { quotes: [gpu] } : {}) };
}

// ---- counting flags -----------------------------------------------------------------------------

/**
 * The two things "flags" can count, kept apart: the runs of the MD benchmark that carry a flag, and
 * the single flags those runs carry. A place that prints one number says which of the two it is.
 */
export function flagCounts(md: MdBlock | null | undefined): { runs: number; flaggedRuns: number; flags: number } {
  const planned = isNum(md?.settings?.repeats) ? md.settings.repeats : null;
  const runs = sortedSystems(md).flatMap((system) => ENSEMBLES.map((ensemble) => system.runs?.[ensemble]).filter(hasBothArms));
  const perRun = runs.map((run) => runFlagItems(run, planned).length);
  return { runs: runs.length, flaggedRuns: perRun.filter((count) => count > 0).length, flags: perRun.reduce((sum, count) => sum + count, 0) };
}

/** "N flagged runs (M flags)" / "N 次带标记的测量（共 M 条标记）", or null when no run of the MD benchmark is flagged. */
export function flaggedRunsWords(md: MdBlock | null | undefined): Bi | null {
  const counts = flagCounts(md);
  if (!counts.flaggedRuns) return null;
  return bi(`${counts.flaggedRuns} 次带标记的测量（共 ${counts.flags} 条标记）`, `${counts.flaggedRuns} flagged ${counts.flaggedRuns === 1 ? "run" : "runs"} (${counts.flags} ${counts.flags === 1 ? "flag" : "flags"})`);
}
