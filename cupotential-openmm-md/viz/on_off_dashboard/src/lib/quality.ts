/**
 * Data-quality flags of the whole data object, in one list.
 *
 * A flag is a condition the demos themselves recorded under which a number is not a clean
 * measurement: a run that demo2 marked as not clean, a disturbed window, a run that did not
 * finish, a wait budget that ran out, a simulated run. This module only collects them; it judges
 * nothing. The list is what the verdict, every scene of the presenter and the method section
 * show, so that a flagged number is never printed without its flag. Flags of a single MD run (one
 * system under one ensemble) come from runFlagItems() in derive.ts and travel with that run's row,
 * point, lane and table line as well. Every sentence exists in both languages of the page.
 */
import { ENSEMBLES, flagText, hasBothArms, isSimulated, legsOf, olderBlocks, runFlagItems, sortedSystems, systemName } from "./derive";
import { int, isNum } from "./format";
import type { ArmKey, Dashboard, FepBlock, FepEngine, FepWindow, MdBlock, MdValidationBlock } from "./types";
import { bi } from "./words";
import type { Bi } from "./words";

export interface Flag {
  /** stable key for React */
  id: string;
  /** "crit": the numbers of the block are not a measurement at all; "warn": a measurement with a known blemish */
  severity: "warn" | "crit";
  /** the block the flag belongs to, as shown in front of it */
  scope: "page" | "MD" | "FEP" | "demo1";
  /** anchor of the report section that shows the flagged numbers */
  section: "verdict" | "throughput" | "physics" | "fep";
  /** one sentence, complete on its own */
  text: Bi;
  /** strings of a result file that the sentence quotes word for word (the last step an interrupted run recorded) */
  quotes?: string[];
}

const BUDGET = bi(
  "等待 GPU 空闲的时间预算用完了：此后被干扰作废的测量不再重测，所以带标记的可能更多。",
  "The wait for a quiet GPU used up its budget: measurements voided by a disturbance after that were not repeated, so more of them may be flagged.",
);

/** Flags of demo2 that hold for the whole file, not for one run. */
export function mdBlockFlags(md: MdBlock | null | undefined): Flag[] {
  if (!md) return [];
  const flags: Flag[] = [];
  if (md.incomplete) {
    const step = md.incomplete.last_step;
    flags.push({
      id: "md-incomplete",
      severity: "crit",
      scope: "MD",
      section: "throughput",
      text: bi(
        `demo2 没有跑完：结果文件里还带着 "incomplete" 标记${step ? `（最后完成的一步：${step}）` : ""}。这一步之后的体系、系综或重复都缺失。`,
        `demo2 did not finish: its result file still carries the "incomplete" marker${step ? ` (last finished step: ${step})` : ""}. Systems, ensembles or repeats after that step are missing.`,
      ),
      quotes: typeof step === "string" && step ? [step] : undefined,
    });
  }
  if (md.settings?.quick === true) {
    flags.push({ id: "md-quick", severity: "crit", scope: "MD", section: "throughput", text: bi("demo2 用了 --quick：只检查流程，计时块极短，这些数字不是测量结果。", "demo2 ran with --quick: a check of the control flow with very short blocks. Its numbers are not measurements.") });
  }
  if (md.quiet_wait_budget_exhausted === true) flags.push({ id: "md-budget", severity: "warn", scope: "MD", section: "throughput", text: bi(`demo2：${BUDGET.zh}`, `demo2: ${BUDGET.en}`) });
  return flags;
}

/** One flag per MD run (system and ensemble) that carries any of the conditions of runFlagItems(). */
export function mdRunFlags(md: MdBlock | null | undefined): Flag[] {
  const planned = isNum(md?.settings?.repeats) ? md.settings.repeats : null;
  const flags: Flag[] = [];
  for (const system of sortedSystems(md)) {
    for (const ensemble of ENSEMBLES) {
      const run = system.runs?.[ensemble];
      if (!hasBothArms(run)) continue;
      const own = runFlagItems(run, planned);
      if (!own.length) continue;
      flags.push({
        id: `md-${systemName(system)}-${ensemble}`,
        severity: own.some((flag) => flag.critical) ? "crit" : "warn",
        scope: "MD",
        section: "throughput",
        text: bi(`${systemName(system, "zh")}，${ensemble.toUpperCase()}：${own.map((flag) => flagText(flag, "zh")).join("；")}。`, `${systemName(system, "en")}, ${ensemble.toUpperCase()}: ${own.map((flag) => flagText(flag, "en")).join("; ")}.`),
      });
    }
  }
  return flags;
}

/** The arm summaries of demo3 that hold windows: the final ones, or the partial ones of an unfinished run. */
export function fepArms(fep: FepBlock | null | undefined): Partial<Record<ArmKey, FepEngine>> {
  if (!fep) return {};
  const final = fep.engines ?? {};
  return Object.keys(final).length ? final : (fep.engines_partial ?? {});
}

/** True when demo3's file does not hold a finished run. */
export function fepUnfinished(fep: FepBlock | null | undefined): boolean {
  return Boolean(fep?.stage && fep.stage !== "complete");
}

/** Windows of an arm that were sampled while another job used the GPU. */
export function disturbedWindows(engine: FepEngine | undefined): number {
  const counted = (engine?.windows ?? []).filter((w) => w.disturbed === true).length;
  return isNum(engine?.disturbed_windows) ? Math.max(engine.disturbed_windows, counted) : counted;
}

/** Why a window's timing is not clean, in words; null for a clean window. */
export function windowBlemish(window: FepWindow | undefined, lang: "zh" | "en" = "en"): string | null {
  if (!window) return null;
  const zh = lang === "zh";
  if (window.finite === false) return zh ? "约化势不是有限值" : "reduced potentials not finite";
  if (window.disturbed === true) return zh ? "GPU 被别的任务占用" : "GPU shared with another job";
  if (window.disturbed === null) return zh ? "没有 GPU 空闲检查" : "quiet-GPU check unavailable";
  return null;
}

/** Flags of one leg of demo3; `leg` ([id, label in both languages]) names the leg in front of each flag when the data set has more than one. */
export function fepFlags(fep: FepBlock | null | undefined, leg?: [string, Bi]): Flag[] {
  if (!fep) return [];
  const flags: Flag[] = [];
  const push = (id: string, severity: Flag["severity"], text: Bi) =>
    flags.push({ id: `fep-${leg ? `${leg[0]}-` : ""}${id}`, severity, scope: "FEP", section: "fep", text: leg ? bi(`${leg[1].zh}：${text.zh}`, `${leg[1].en}: ${text.en}`) : text });
  if (fepUnfinished(fep)) {
    push(
      "stage",
      "crit",
      bi(`demo3 没有跑完：文件是在 "${fep.stage}" 阶段写下的。自由能和 ON 与 OFF 的比较缺失，或者只包含已完成的窗口。`, `demo3 did not finish: the file was written at stage "${fep.stage}". Free energies and the ON to OFF comparison are missing or cover only the windows finished so far.`),
    );
  }
  if (fep.on_refused) push("refused", "crit", bi(`cuPotential 拒绝了这个 FEP 体系，所以没有 ON 路径：${fep.on_refused}`, `cuPotential refused the FEP system, so there is no ON arm: ${fep.on_refused}`));
  if (fep.on_failed) {
    const [stage, error] = [fep.on_failed.stage, fep.on_failed.error];
    push("failed", "crit", bi(`ON 路径在 ${stage ?? "未知阶段"} 失败：${error ?? "没有记录错误信息"}`, `The ON arm failed at ${stage ?? "an unknown stage"}: ${error ?? "no error text recorded"}`));
  }
  if (fep.hamiltonian_check_ok === false) push("hamiltonian", "crit", bi("哈密顿量检查超出了所采样分解方式的限值：ON 的自由能不可信。", "The Hamiltonian check is outside its limits for the sampled splitting: the ON free energy is not to be trusted."));
  const comparison = fep.comparison;
  if (comparison?.void_reason) push("void", "crit", bi(`ON 与 OFF 的比较无效，各个比值为空：${comparison.void_reason}`, `The ON to OFF comparison is void, its ratios are empty: ${comparison.void_reason}`));
  if (fep.comparison_error) push("comparison-error", "warn", bi(`demo3 完成了测量，但没能生成比较：${fep.comparison_error}`, `demo3 finished its measurement but could not build the comparison: ${fep.comparison_error}`));
  const excluded = comparison?.windows_excluded ?? [];
  if (excluded.length > 0) {
    const lambdas = fep.lambdas ?? [];
    const list = excluded.map((e) => `${isNum(e.index) && isNum(lambdas[e.index]) ? `λ ${lambdas[e.index]}` : `window ${isNum(e.index) ? e.index : "?"}`}${e.reason ? ` (${e.reason})` : ""}`).join(", ");
    const used = isNum(comparison?.n_windows_used) ? int(comparison.n_windows_used) : null;
    push(
      "excluded",
      "warn",
      bi(`计时比较只用了 ${int(fep.n_windows)} 个窗口里的 ${used ?? "一部分"}；因为不是两条路径都干净而剔除的：${list}。`, `The timing comparison uses ${used ?? "only some"} of ${int(fep.n_windows)} windows; left out as not clean in both arms: ${list}.`),
    );
  }
  if (fep.quiet_wait_budget_exhausted === true) push("budget", "warn", bi(`demo3：${BUDGET.zh}`, `demo3: ${BUDGET.en}`));
  const arms = fepArms(fep);
  for (const key of ["off", "on"] as const) {
    const engine = arms[key];
    if (!engine) continue;
    const label = key.toUpperCase();
    const windows = engine.windows ?? [];
    const disturbed = disturbedWindows(engine);
    if (disturbed > 0) {
      push(`disturbed-${key}`, "warn", bi(`${label}：${windows.length || "若干"} 个窗口里有 ${disturbed} 个采样时 GPU 被别的任务占用，计时不干净。`, `${label}: ${disturbed} of ${windows.length || "its"} windows were sampled while another job used the GPU, so their timings are not clean.`));
    }
    const unknown = windows.filter((w) => w.disturbed === null).length;
    if (unknown > 0) {
      push(`unknown-${key}`, "warn", bi(`${label}：${windows.length} 个窗口里有 ${unknown} 个没能做 GPU 空闲检查，不能排除外来负载。`, `${label}: the quiet-GPU check could not run for ${unknown} of ${windows.length} windows, so a foreign load is not ruled out for them.`));
    }
    const nonFinite = windows.filter((w) => w.finite === false).length;
    if (nonFinite > 0) push(`nonfinite-${key}`, "crit", bi(`${label}：${windows.length} 个窗口里有 ${nonFinite} 个的约化势能不是有限值。`, `${label}: the reduced potentials of ${nonFinite} of ${windows.length} windows are not finite.`));
    if (engine.note) push(`note-${key}`, "warn", bi(`${label}：${engine.note}。`, `${label}: ${engine.note}.`));
    else if (fep.stage === "complete" && !isNum(engine.dg_kcal_mol)) push(`nodg-${key}`, "warn", bi(`${label}：分析没有给出自由能估计。`, `${label}: no free-energy estimate came out of the analysis.`));
  }
  return flags;
}

/** Flags of demo1. */
export function demo1Flags(demo1: MdValidationBlock | null | undefined): Flag[] {
  if (!demo1) return [];
  const flags: Flag[] = [];
  const push = (id: string, severity: Flag["severity"], text: Bi) => flags.push({ id: `demo1-${id}`, severity, scope: "demo1", section: "physics", text });
  for (const key of ["off", "on"] as const) {
    const label = key.toUpperCase();
    const disturbed = demo1.results?.[key]?.disturbed;
    if (disturbed === true) push(`disturbed-${key}`, "warn", bi(`${label} 轨迹：运行前后 GPU 被别的任务占用，它的 ns/day 不是干净的计时。`, `${label} trajectory: another job used the GPU around the run, so its ns/day is not a clean timing.`));
    if (disturbed === null) push(`unknown-${key}`, "warn", bi(`${label} 轨迹：GPU 空闲检查没能运行，它的 ns/day 不能排除外来负载。`, `${label} trajectory: the quiet-GPU check could not run, so a foreign load is not ruled out for its ns/day.`));
    const error = demo1.errors?.[key];
    if (error) push(`error-${key}`, "crit", bi(`${label} 轨迹失败：${error}`, `${label} trajectory failed: ${error}`));
  }
  if (demo1.quiet_wait_budget_exhausted === true) push("budget", "warn", bi(`demo1：${BUDGET.zh}`, `demo1: ${BUDGET.en}`));
  return flags;
}

/** Flags of the page as a whole: what kind of data it shows. */
export function pageFlags(data: Dashboard): Flag[] {
  if (data.source !== "measured") {
    return [{ id: "page-sample", severity: "crit", scope: "page", section: "verdict", text: bi("合成的样例数据（scripts/make_sample.py）：页面上没有一个数字是测量结果。", "Synthetic sample data (scripts/make_sample.py): no number on this page is a measurement.") }];
  }
  if (isSimulated(data)) {
    return [{ id: "page-simulated", severity: "crit", scope: "page", section: "verdict", text: bi("模拟运行（--simulate）：ON 路径是套着插件名字的原版 OpenMM，加速比没有意义。", "Simulated run (--simulate): the ON arm is stock OpenMM behind the plugin's names, so the speedups mean nothing.") }];
  }
  return [];
}

/** The flags of every FEP leg of the data set. */
export function allFepFlags(data: Dashboard): Flag[] {
  const legs = legsOf(data);
  return legs.flatMap((leg) => fepFlags(leg.fep, legs.length > 1 ? [leg.id, leg.labelBi] : undefined));
}

/** Every data-quality flag of the data object, in page order: the page itself, the MD file, its runs, FEP, demo1. */
export function allFlags(data: Dashboard): Flag[] {
  return [...pageFlags(data), ...mdBlockFlags(data.md), ...mdRunFlags(data.md), ...allFepFlags(data), ...demo1Flags(data.md_validation)];
}

export interface Notice {
  id: string;
  kind: "crit" | "warn" | "info";
  /** a short heading, then one sentence */
  head: Bi;
  text: Bi;
}

/**
 * What the application shell says under its top bar, in every mode: a run that did not finish, a
 * wait budget that ran out, what the collector reported about the files, and a result file in the
 * older format. (Sample data and simulated runs have their own banner, which stays on screen.)
 */
export function pageNotices(data: Dashboard): Notice[] {
  const notices: Notice[] = [];
  const { md } = data;
  const legs = legsOf(data);
  if (md?.incomplete) {
    const step = md.incomplete.last_step;
    notices.push({
      id: "md-incomplete",
      kind: "crit",
      head: bi("MD 测量没有跑完", "MD run not finished"),
      text: bi(
        `demo2 的结果文件还带着 "incomplete" 标记${step ? `（最后完成的一步：${step}）` : ""}：下面的 MD 数字只包含运行停下之前测到的部分。`,
        `demo2's result file still carries its "incomplete" marker${step ? ` (last finished step: ${step})` : ""}: the MD numbers below cover only what was measured before the run stopped.`,
      ),
    });
  }
  for (const leg of legs) {
    if (!fepUnfinished(leg.fep)) continue;
    notices.push({
      id: `fep-stage-${leg.id}`,
      kind: "crit",
      head: legs.length > 1 ? bi(`FEP ${leg.labelBi.zh}没有跑完`, `FEP ${leg.label.toLowerCase()} not finished`) : bi("FEP 没有跑完", "FEP run not finished"),
      text: bi(
        `demo3${legs.length > 1 ? `（${leg.labelBi.zh}）` : ""}的结果文件写于 "${leg.fep.stage}" 阶段，不是 "complete"：它的 FEP 数字只包含已完成的窗口。`,
        `demo3's result file${legs.length > 1 ? ` of the ${leg.label.toLowerCase()}` : ""} was written at stage "${leg.fep.stage}", not "complete": its FEP numbers below cover only the windows finished so far.`,
      ),
    });
  }
  if (md?.settings?.quick === true) notices.push({ id: "md-quick", kind: "crit", head: bi("快速模式", "Quick mode"), text: bi("demo2 用了 --quick，只检查流程：这些数字不是测量结果。", "demo2 ran with --quick, a check of the control flow: its numbers are not measurements.") });
  const exhausted = [md?.quiet_wait_budget_exhausted === true ? "demo2" : null, legs.some((leg) => leg.fep.quiet_wait_budget_exhausted === true) ? "demo3" : null, data.md_validation?.quiet_wait_budget_exhausted === true ? "demo1" : null].filter(Boolean);
  if (exhausted.length) notices.push({ id: "budget", kind: "warn", head: bi("等待 GPU 空闲的预算用完", "Quiet-GPU wait budget used up"), text: bi(`${exhausted.join("、")}：${BUDGET.zh}`, `${exhausted.join(", ")}: ${BUDGET.en}`) });
  // what the collector has to say about the files it read: a stale file it left out, a leg that is missing. A notice that
  // only puts a field of the data into words (`restates`: md.incomplete, a leg's stage, simulated) is left out, because the
  // page announces those fields itself, above or in its banner; an older collector wrote English only.
  for (const [index, note] of (data.notices ?? []).entries()) {
    if (!note || typeof note.text !== "string" || !note.text || (typeof note.restates === "string" && note.restates)) continue;
    const head = typeof note.head === "string" && note.head ? note.head : "Result files";
    const headZh = typeof note.head_zh === "string" && note.head_zh ? note.head_zh : head;
    const textZh = typeof note.text_zh === "string" && note.text_zh ? note.text_zh : note.text;
    notices.push({ id: `collector-${note.id ?? index}`, kind: note.kind === "crit" || note.kind === "warn" ? note.kind : "info", head: bi(headZh, head), text: bi(textZh, note.text) });
  }
  const older = olderBlocks(data);
  if (older.length) {
    notices.push({
      id: "older-format",
      kind: "info",
      head: bi("旧版结果格式", "Older result format"),
      text: bi(
        `${older.join("、")} 写于数据契约 v2 之前。页面照样画出其中的内容；每次重复的数据、运行标记、收敛参考、启动开销的拆分和演示用的帧都没有，上下界是很少几个计时块的 p05 和 p95。`,
        `${older.join(", ")} ${older.length === 1 ? "was" : "were"} written before data contract v2. The page draws what ${older.length === 1 ? "it holds" : "they hold"}; per-repeat data, run flags, the converged reference, the set-up split and the frames of the live demo are absent, and bounds are the p05 and p95 of few blocks.`,
      ),
    });
  }
  return notices;
}
