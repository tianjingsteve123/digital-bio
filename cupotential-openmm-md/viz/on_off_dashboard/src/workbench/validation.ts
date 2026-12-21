/**
 * The rows of the VALIDATION panel, computed from the data for the selection on show.
 *
 * A row is a check with a value, the limit it is held against and a verdict. The rules:
 *   - a limit comes from the result file where the file records one (demo2's flag thresholds,
 *     demo3's Hamiltonian limits); a limit this page brings itself (2 sigma, the overlap rule of
 *     thumb, "ON no worse than OFF") is worded so that a reader sees whose limit it is;
 *   - PASS needs both a measured value and a limit. A value without a limit is a NOTE (reported,
 *     no verdict); a check whose numbers are not in the data is "not measured" with the reason;
 *   - where the result file carries its own flag for the condition, the verdict follows the file;
 *     and a number that is past its limit is a FLAG even when the file did not flag it, so that a
 *     row never reads PASS beside a value that breaks the limit printed next to it.
 */
import type { Bi } from "@/i18n";
import { armGpu, clockNote } from "@/lib/derive";
import { fixed, isNum, sci, signed } from "@/lib/format";
import type { Arm, ArmKey, FepBlock, HamiltonianEntry, MdBlock, Num } from "@/lib/types";
import { experimentGaps, resolutionWords } from "@/lib/verdict";
import type { Trajectory } from "@/mol/frames";

import { ARM_KEYS, OVERLAP_RULE, bi, kcal, legArms } from "./model";
import type { EdgeItem, LegItem, SystemItem, TrajectoryItem } from "./model";
import type { Verdict } from "./ui";

export interface ValidationRow {
  id: string;
  name: Bi;
  value: Bi;
  limit: Bi;
  verdict: Verdict;
  /** a line under the row: what the check is, or why it has no verdict */
  detail?: Bi;
  /**
   * The value as a share of its limit (1 = at the limit), for the small bar under the row; for a
   * row held against 2 sigma, |z| / 2. Absent where the limit is not an upper bound of one number.
   */
  gauge?: number;
}

/** A value as a share of its upper limit, or undefined when either is missing. */
function share(value: Num, limit: Num): number | undefined {
  return isNum(value) && isNum(limit) && limit > 0 ? Math.max(0, value / limit) : undefined;
}

const same = (text: string): Bi => bi(text, text);
const NOT_MEASURED = bi("数据里没有", "not in the data");

function record(source: unknown): Record<string, unknown> {
  return source && typeof source === "object" ? (source as Record<string, unknown>) : {};
}

/** A threshold the result file records under settings.flag_thresholds (or settings itself), else the contract's value. */
function threshold(md: MdBlock | null | undefined, name: string, fallback: number): number {
  const settings = record(md?.settings);
  const value = record(settings.flag_thresholds)[name] ?? settings[name];
  return isNum(value) ? value : fallback;
}

function worst(values: Num[]): number | null {
  const finite = values.filter(isNum);
  return finite.length ? Math.max(...finite) : null;
}

function perArm(run: SystemItem["run"], text: (arm: Arm, key: ArmKey) => string | null): string | null {
  const parts = ARM_KEYS.map((key) => {
    const arm = run?.[key];
    const value = arm ? text(arm, key) : null;
    return value === null ? null : `${key.toUpperCase()} ${value}`;
  }).filter(Boolean);
  return parts.length ? parts.join(" · ") : null;
}

// ---- a system of the MD benchmark ----------------------------------------------------------------

export function systemValidation(item: SystemItem, md: MdBlock | null | undefined): ValidationRow[] {
  const run = item.run;
  const rows: ValidationRow[] = [];
  const flagged = (code: string) => ARM_KEYS.some((key) => (run?.flags?.[key] ?? []).includes(code)) || (run?.flags?.run ?? []).includes(code);
  const hasRepeats = ARM_KEYS.some((key) => (run?.[key]?.repeats ?? []).length > 0);
  const quiet = record(record(md?.settings).quiet_check).utilization_limit_pct ?? md?.environment?.quiet_check?.utilization_limit_pct;

  // 0. both arms: without one of them there is nothing to compare
  {
    const present = ARM_KEYS.filter((key) => isNum(run?.[key]?.ns_per_day));
    const missing = ARM_KEYS.filter((key) => !present.includes(key));
    rows.push({
      id: "arms",
      name: bi("两条路径都测到", "Both arms measured"),
      value: missing.length ? bi(`缺 ${missing.map((k) => k.toUpperCase()).join("、")}`, `${missing.map((k) => k.toUpperCase()).join(", ")} missing`) : bi("OFF 和 ON", "OFF and ON"),
      limit: bi("同一起始态上的两条路径", "both arms from one starting state"),
      verdict: missing.length || flagged("missing_arm") ? "fail" : "pass",
      detail: missing.length && item.missing ? same(item.missing) : undefined,
    });
  }
  // 1. quiet GPU
  {
    const value = perArm(run, (arm) => (isNum(arm.disturbed_repeats) ? `${arm.disturbed_repeats}/${isNum(arm.n_repeats) ? arm.n_repeats : "?"}` : null));
    const disturbed = ARM_KEYS.some((key) => (run?.[key]?.disturbed_repeats ?? 0) > 0);
    const unavailable = flagged("quiet_check_unavailable");
    rows.push({
      id: "quiet",
      name: bi("GPU 空闲", "Quiet GPU"),
      value: value ? bi(`${value} 次重复受干扰`, `${value} repeats disturbed`) : NOT_MEASURED,
      limit: isNum(quiet) ? bi(`外来负载 ≤ ${fixed(quiet, 0)} %`, `foreign load ≤ ${fixed(quiet, 0)} %`) : bi("没有别的任务", "no other job"),
      verdict: unavailable || disturbed || flagged("disturbed") ? "flag" : value ? "pass" : "none",
      detail: unavailable ? bi("GPU 空闲检查没能运行，不能排除外来负载。", "The quiet-GPU check could not run, so a foreign load is not ruled out.") : bi("每次重复前后各查一次别的进程对 GPU 的占用。", "Checked before and after every repeat: the GPU load of other processes."),
    });
  }
  // 2. stable blocks
  {
    const tolerance = threshold(md, "unstable_block_tolerance", threshold(md, "block_tolerance", 0.05));
    const value = perArm(run, (arm) => {
      const repeats = arm.repeats ?? [];
      return repeats.length ? `${repeats.filter((r) => r.stable === false).length}/${repeats.length}` : arm.stable === undefined ? null : arm.stable ? "0" : "≥1";
    });
    rows.push({
      id: "stable",
      name: bi("计时块稳定", "Stable blocks"),
      value: value ? bi(`${value} 次重复不稳定`, `${value} repeats unstable`) : NOT_MEASURED,
      limit: bi(`最后两块相差 ≤ ${fixed(tolerance * 100, 0)} %`, `last two blocks within ${fixed(tolerance * 100, 0)} %`),
      verdict: flagged("unstable") || ARM_KEYS.some((key) => run?.[key]?.stable === false || (run?.[key]?.repeats ?? []).some((r) => r.stable === false)) ? "flag" : value ? "pass" : "none",
    });
  }
  // 3. repeats agree
  {
    const limit = threshold(md, "repeats_disagree_pct", 10);
    const spread = (arm: Arm): number | null => {
      const given = (arm as Arm & { repeats_disagreement_pct?: Num }).repeats_disagreement_pct;
      if (isNum(given)) return given;
      const per = (arm.ns_per_day_per_repeat ?? []).filter(isNum).sort((a, b) => a - b);
      if (per.length < 2) return null;
      const mid = per.length % 2 ? per[per.length >> 1] : (per[per.length / 2 - 1] + per[per.length / 2]) / 2;
      return mid > 0 ? (100 * (per[per.length - 1] - per[0])) / mid : null;
    };
    const value = perArm(run, (arm) => (isNum(spread(arm)) ? `${fixed(spread(arm), 1)} %` : null));
    const over = ARM_KEYS.some((key) => {
      const s = run?.[key] ? spread(run[key] as Arm) : null;
      return isNum(s) && s > limit;
    });
    rows.push({
      id: "repeats",
      name: bi("各次重复一致", "Repeats agree"),
      value: value ? same(value) : NOT_MEASURED,
      limit: bi(`中位数跨度 ≤ ${fixed(limit, 0)} %`, `span of the medians ≤ ${fixed(limit, 0)} %`),
      verdict: flagged("repeats_disagree") || over ? "flag" : value ? "pass" : "none",
      gauge: share(worst(ARM_KEYS.map((key) => (run?.[key] ? spread(run[key] as Arm) : null))), limit),
    });
  }
  // 4. block noise
  {
    const limit = threshold(md, "noisy_spread_pct", 10);
    const value = perArm(run, (arm) => {
      const w = worst((arm.repeats ?? []).map((r) => r.spread_pct));
      return isNum(w) ? `${fixed(w, 1)} %` : null;
    });
    const over = ARM_KEYS.some((key) => (worst((run?.[key]?.repeats ?? []).map((r) => r.spread_pct)) ?? 0) > limit);
    rows.push({
      id: "noise",
      name: bi("块内散布", "Block spread"),
      value: value ? same(value) : NOT_MEASURED,
      limit: bi(`一次重复内 ≤ ${fixed(limit, 0)} %`, `within one repeat ≤ ${fixed(limit, 0)} %`),
      verdict: flagged("noisy") || over ? "flag" : value ? "pass" : "none",
      detail: bi("每条路径取散布最大的那次重复。", "The widest repeat of each arm."),
      gauge: share(worst(ARM_KEYS.flatMap((key) => (run?.[key]?.repeats ?? []).map((r) => r.spread_pct))), limit),
    });
  }
  // 5. CPU canary
  {
    const limit = threshold(md, "cpu_contention_ratio", 1.3);
    const value = perArm(run, (arm) => {
      const w = worst((arm.repeats ?? []).map((r) => r.host?.cpu_canary_ratio));
      return isNum(w) ? `${fixed(w, 2)}×` : null;
    });
    const over = ARM_KEYS.some((key) => (worst((run?.[key]?.repeats ?? []).map((r) => r.host?.cpu_canary_ratio)) ?? 0) > limit);
    rows.push({
      id: "canary",
      name: bi("CPU 探针", "CPU canary"),
      value: value ? same(value) : NOT_MEASURED,
      limit: bi(`≤ ${fixed(limit, 1)}× 最快值`, `≤ ${fixed(limit, 1)}× the fastest`),
      verdict: flagged("cpu_contention") || over ? "flag" : value ? "pass" : "none",
      gauge: share(worst(ARM_KEYS.flatMap((key) => (run?.[key]?.repeats ?? []).map((r) => r.host?.cpu_canary_ratio))), limit),
      detail: bi("每次重复前跑一段固定的纯 Python 循环：比最快一次慢多少。", "One fixed pure-Python loop before every repeat: how much slower than the fastest one seen."),
    });
  }
  // 6. finite energies
  {
    const known = ARM_KEYS.filter((key) => typeof run?.[key]?.finite === "boolean");
    const bad = known.filter((key) => run?.[key]?.finite === false);
    rows.push({
      id: "finite",
      name: bi("能量有限", "Finite energies"),
      value: known.length ? (bad.length ? bi(`${bad.map((k) => k.toUpperCase()).join("、")} 不是有限值`, `${bad.map((k) => k.toUpperCase()).join(", ")} not finite`) : bi("两条路径都是", "both arms")) : NOT_MEASURED,
      limit: bi("每个计时块后读一次势能", "potential read after every block"),
      verdict: bad.length || flagged("non_finite") ? "fail" : known.length ? "pass" : "none",
    });
  }
  // 7. ON against OFF at identical coordinates
  {
    const prolate = item.system.accuracy?.prolate;
    const has = isNum(prolate?.rel_energy_diff) || isNum(prolate?.rel_force_rmse);
    rows.push({
      id: "single-point",
      name: bi("ON 对 OFF：能量与力", "ON vs OFF: energy and forces"),
      value: has ? bi(`ΔE/E ${sci(prolate?.rel_energy_diff)} · 力 ${sci(prolate?.rel_force_rmse)}`, `ΔE/E ${sci(prolate?.rel_energy_diff)} · forces ${sci(prolate?.rel_force_rmse)}`) : NOT_MEASURED,
      limit: bi("demo2 没有设限", "no limit set by demo2"),
      verdict: has ? "note" : "none",
      detail: bi("同一组坐标上 ON（Prolate 分裂）对原版 PME 的相对差；只报告，不判定。", "Relative difference of ON (Prolate splitting) to stock PME at identical coordinates; reported, not judged."),
    });
  }
  // 8. each engine against the converged reference
  {
    const reference = item.system.accuracy?.reference;
    const [off, on] = [reference?.off_rel_force_rmse, reference?.on_prolate_rel_force_rmse];
    const has = isNum(off) && isNum(on);
    rows.push({
      id: "reference",
      name: bi("对收敛参考的力误差", "Force error vs converged reference"),
      value: has ? same(`ON ${sci(on)} · OFF ${sci(off)}`) : NOT_MEASURED,
      limit: bi("ON 不大于 OFF（本页的判据）", "ON no larger than OFF (this page's criterion)"),
      verdict: has ? (on <= off * 1.0001 ? "pass" : "flag") : "none",
      detail: has
        ? bi(`参考：${reference?.description ?? "收敛的 PME"}。看的是：如果有加速，它是不是用力的误差换来的。`, `Reference: ${reference?.description ?? "a converged PME"}. The question is whether a speedup, where there is one, was bought with force error.`)
        : item.system.accuracy?.reference_error
          ? bi(`参考计算没有完成：${item.system.accuracy.reference_error}`, `The reference did not complete: ${item.system.accuracy.reference_error}`)
          : bi("这个体系没有做收敛参考。", "No converged reference was computed for this system."),
    });
  }
  // 9. the clocks: a note, not a defect
  {
    const ratio = run?.clock_ratio_on_over_off;
    const tolerance = threshold(md, "clock_mismatch_tolerance", 0.05);
    const within = isNum(ratio) && Math.abs(ratio - 1) <= tolerance;
    rows.push({
      id: "clock",
      name: bi("GPU 时钟，ON ÷ OFF", "GPU clock, ON ÷ OFF"),
      value: isNum(ratio) ? same(fixed(ratio, 2)) : NOT_MEASURED,
      limit: bi(`1 ± ${fixed(tolerance, 2)}`, `1 ± ${fixed(tolerance, 2)}`),
      verdict: !isNum(ratio) ? "none" : within ? "pass" : "note",
      // computed from the clocks and the board power of both arms (src/lib/derive.ts clockNote): no cause is named
      detail: within || !isNum(ratio) ? undefined : bi(`${clockNote(run).zh}。`, `${clockNote(run).en}.`),
    });
  }
  // 10. how busy each arm kept the GPU: reported, not judged
  {
    const [off, on] = [armGpu(run?.off), armGpu(run?.on)];
    const has = isNum(off.utilizationPct) || isNum(on.utilizationPct);
    const part = (label: string, gpu: ReturnType<typeof armGpu>) => (isNum(gpu.utilizationPct) ? `${label} ${fixed(gpu.utilizationPct, 0)} %${isNum(gpu.powerW) ? ` (${fixed(gpu.powerW, 0)} W)` : ""}` : null);
    rows.push({
      id: "utilisation",
      name: bi("GPU 利用率，OFF · ON", "GPU utilisation, OFF · ON"),
      value: has ? same([part("OFF", off), part("ON", on)].filter(Boolean).join(" · ")) : NOT_MEASURED,
      limit: bi("没有设限", "no limit set"),
      verdict: has ? "note" : "none",
      detail: bi(
        "计时段内 nvidia-smi 采样的中位利用率（括号里是整板功率），各次重复再取中位数。这一行按记录写出两条路径的数，不解释原因；这次运行的速率和加速比是在它自己的主机上得到的，换一台主机的情况没有测过。",
        "Median utilisation of the nvidia-smi samples in the timed section (board power in brackets), then the median over the repeats. The row states both arms as recorded and names no cause; the rates and the speedup of this run were obtained on its own host, and another host was not measured.",
      ),
    });
  }
  return hasRepeats || run ? rows : [];
}

// ---- the trajectory (demo1) ----------------------------------------------------------------------

export function trajectoryValidation(item: TrajectoryItem, trajectory: Trajectory | null): ValidationRow[] {
  const demo1 = item.demo1;
  const rows: ValidationRow[] = [];
  const states = ARM_KEYS.map((key) => [key, demo1.results?.[key]?.disturbed] as const).filter(([key]) => demo1.results?.[key]);
  const disturbed = states.filter(([, d]) => d === true);
  const unknown = states.filter(([, d]) => d === null);
  const known = states.filter(([, d]) => typeof d === "boolean");
  rows.push({
    id: "quiet",
    name: bi("GPU 空闲", "Quiet GPU"),
    value: !states.length ? NOT_MEASURED : disturbed.length ? bi(`${disturbed.map(([k]) => k.toUpperCase()).join("、")} 受干扰`, `${disturbed.map(([k]) => k.toUpperCase()).join(", ")} disturbed`) : unknown.length ? bi(`${unknown.map(([k]) => k.toUpperCase()).join("、")} 无法检查`, `${unknown.map(([k]) => k.toUpperCase()).join(", ")}: check unavailable`) : known.length ? bi("两条路径都空闲", "quiet for both arms") : NOT_MEASURED,
    limit: bi("运行前后都没有别的任务", "no other job before and after"),
    verdict: disturbed.length || unknown.length ? "flag" : known.length ? "pass" : "none",
  });
  const comparison = record(demo1.comparison);
  const observables: [string, Bi, string, string, string, number][] = [
    ["temperature", bi("温度，ON − OFF", "Temperature, ON − OFF"), "temperature_diff_k", "temperature_diff_sigma", "K", 2],
    ["density", bi("密度，ON − OFF", "Density, ON − OFF"), "density_diff_g_ml", "density_diff_sigma", "g/mL", 4],
    ["potential", bi("势能，ON − OFF", "Potential energy, ON − OFF"), "potential_diff_kj_mol", "potential_diff_sigma", "kJ/mol", 0],
  ];
  const statKey: Record<string, "temperature_k" | "density_g_ml" | "potential_kj_mol"> = { temperature: "temperature_k", density: "density_g_ml", potential: "potential_kj_mol" };
  for (const [id, name, diffKey, sigmaKey, unit, digits] of observables) {
    const [diff, sigma] = [comparison[diffKey], comparison[sigmaKey]];
    // the resolution of the test: twice the combined block standard error of the two arms, from their own sem_block values
    const sems = ARM_KEYS.map((key) => demo1.results?.[key]?.[statKey[id]]?.sem_block);
    const combined = isNum(sems[0]) && isNum(sems[1]) ? Math.hypot(sems[0], sems[1]) : isNum(diff) && isNum(sigma) && sigma !== 0 ? Math.abs(diff / sigma) : null;
    const blocks = demo1.results?.off?.[statKey[id]]?.n_blocks ?? demo1.results?.on?.[statKey[id]]?.n_blocks;
    const resolution = isNum(combined) ? bi(`（这里 2 σ = ${fixed(2 * combined, digits)} ${unit}；更小的差别看不出来）`, ` (2 σ = ${fixed(2 * combined, digits)} ${unit} here; a smaller difference would not be seen)`) : bi("", "");
    rows.push({
      id,
      name,
      value: isNum(diff) && isNum(sigma) ? same(`${signed(diff, digits)} ${unit} = ${fixed(Math.abs(sigma), 1)} σ`) : isNum(diff) ? same(`${signed(diff, digits)} ${unit}`) : NOT_MEASURED,
      limit: bi(`|Δ| ≤ 2 σ${resolution.zh}`, `|Δ| ≤ 2 σ${resolution.en}`),
      verdict: isNum(sigma) ? (Math.abs(sigma) <= 2 ? "pass" : "flag") : isNum(diff) ? "note" : "none",
      detail: bi(
        `后半段的均值之差，除以两条路径块标准误的合成值${isNum(blocks) ? `（每条路径 ${fixed(blocks, 0)} 个块均值）` : ""}。2 σ 是本页的判据，不是结果文件的。`,
        `Difference of the second-half means over the combined block standard error of the two arms${isNum(blocks) ? ` (${fixed(blocks, 0)} block means per arm)` : ""}. The 2 σ criterion is this page's, not the result file's.`,
      ),
      gauge: isNum(sigma) ? Math.abs(sigma) / 2 : undefined,
    });
  }
  {
    const ends = ARM_KEYS.map((key) => {
      const values = trajectory?.arms[key]?.rmsdCa;
      return values?.length ? `${key.toUpperCase()} ${fixed(Math.max(...values), 2)} Å` : null;
    }).filter(Boolean);
    rows.push({
      id: "rmsd",
      name: bi("Cα RMSD，最大值", "C-alpha RMSD, largest"),
      value: ends.length ? same(ends.join(" · ")) : NOT_MEASURED,
      limit: bi("没有设限", "no limit set"),
      verdict: ends.length ? "note" : "none",
      detail: ends.length ? bi("相对第一帧；只报告。两条路径的随机数流不同，轨迹不会逐点重合。", "To the first stored frame; reported only. The arms use different random streams, so the trajectories do not coincide point by point.") : bi("结果里没有轨迹帧。", "The result set holds no frames."),
    });
  }
  rows.push({
    id: "basis",
    name: bi("速率的依据", "Basis of the rates"),
    value: bi("每条路径一次运行", "one run per arm"),
    limit: bi("基准测试看 demo2", "demo2 is the benchmark"),
    verdict: "note",
    detail: demo1.comparison?.speed_ratio_note ? same(demo1.comparison.speed_ratio_note) : undefined,
  });
  return rows;
}

// ---- the FEP edge --------------------------------------------------------------------------------

function limitsOf(fep: FepBlock, method: "pme" | "prolate"): [Num, Num, Num] {
  const given = fep.hamiltonian_check_limits?.[method];
  if (Array.isArray(given)) return [given[0], given[1], given[2]];
  const named = record(given);
  return [named.rel_energy_diff as Num, named.rel_force_rmse as Num, named.rel_force_diff_alchemical as Num];
}

export function edgeValidation(edge: EdgeItem, leg: LegItem): ValidationRow[] {
  const fep = leg.fep;
  const rows: ValidationRow[] = [];
  const arms = legArms(fep);
  const legName = leg.label;

  // 1. the Hamiltonian check at every lambda state
  {
    const method = fep.hamiltonian_check_method === "pme" ? "pme" : "prolate";
    const entries = (fep.hamiltonian_check ?? []).map((row) => row[method]).filter((entry): entry is HamiltonianEntry => Boolean(entry));
    const [limitE, limitF, limitA] = limitsOf(fep, method);
    const [maxE, maxF, maxA] = [worst(entries.map((e) => e.rel_energy_diff)), worst(entries.map((e) => e.rel_force_rmse)), worst(entries.map((e) => e.rel_force_diff_alchemical))];
    const has = entries.length > 0;
    const limited = isNum(limitE) || isNum(limitF) || isNum(limitA);
    rows.push({
      id: "hamiltonian",
      name: bi(`哈密顿量检查，${entries.length || "全部"} 个 λ 态`, `Hamiltonian check, ${entries.length || "all"} λ states`),
      value: has ? bi(`最大 ΔE/E ${sci(maxE)} · 力 ${sci(maxF)} · 配体 ${sci(maxA)}`, `max ΔE/E ${sci(maxE)} · forces ${sci(maxF)} · ligand ${sci(maxA)}`) : NOT_MEASURED,
      limit: limited ? same(`≤ ${sci(limitE, 0)} · ${sci(limitF, 0)} · ${sci(limitA, 0)}`) : bi("文件里没有限值", "no limits in the file"),
      verdict: fep.hamiltonian_check_ok === false ? "fail" : has && fep.hamiltonian_check_ok === true ? "pass" : has ? "note" : "none",
      gauge: worst([share(maxE, limitE), share(maxF, limitF), share(maxA, limitA)]) ?? undefined,
      detail: bi(
        `${legName.zh}：在同一组坐标上，ON 的融合炼金势对原版 OpenMM 在每个 λ 态的相对差${isNum(fep.hamiltonian_check_coordinates?.lambda) ? `（坐标取自 λ ${fixed(fep.hamiltonian_check_coordinates?.lambda, 2)}）` : ""}。`,
        `${legName.en}: the ON arm's fused alchemical potential against stock OpenMM at identical coordinates, at every λ state${isNum(fep.hamiltonian_check_coordinates?.lambda) ? ` (coordinates of λ ${fixed(fep.hamiltonian_check_coordinates?.lambda, 2)})` : ""}.`,
      ),
    });
  }
  // 2. overlap of neighbouring windows
  {
    const mins = ARM_KEYS.map((key) => [key, arms[key]?.min_neighbour_overlap] as const).filter(([, v]) => isNum(v));
    rows.push({
      id: "overlap",
      name: bi("相邻窗口重叠", "Neighbour overlap"),
      value: mins.length ? bi(`最小 ${mins.map(([k, v]) => `${k.toUpperCase()} ${fixed(v, 3)}`).join(" · ")}`, `min ${mins.map(([k, v]) => `${k.toUpperCase()} ${fixed(v, 3)}`).join(" · ")}`) : NOT_MEASURED,
      limit: bi(`≥ ${OVERLAP_RULE}（经验值）`, `≥ ${OVERLAP_RULE} (rule of thumb)`),
      verdict: mins.length ? (mins.every(([, v]) => (v as number) >= OVERLAP_RULE) ? "pass" : "flag") : "none",
      detail: bi(`${legName.zh}：MBAR 重叠矩阵的次对角线。`, `${legName.en}: the first off-diagonal of the MBAR overlap matrix.`),
    });
  }
  // 3. quiet GPU during the windows
  {
    const parts = ARM_KEYS.map((key) => {
      const engine = arms[key];
      const windows = engine?.windows ?? [];
      if (!engine || !windows.length) return null;
      const disturbed = Math.max(isNum(engine.disturbed_windows) ? engine.disturbed_windows : 0, windows.filter((w) => w.disturbed === true).length);
      return { key, disturbed, unknown: windows.filter((w) => w.disturbed === null).length, n: windows.length };
    }).filter((p): p is { key: ArmKey; disturbed: number; unknown: number; n: number } => p !== null);
    const bad = parts.some((p) => p.disturbed > 0 || p.unknown > 0);
    rows.push({
      id: "quiet",
      name: bi("GPU 空闲", "Quiet GPU"),
      value: parts.length ? bi(`${parts.map((p) => `${p.key.toUpperCase()} ${p.disturbed}/${p.n}`).join(" · ")} 个窗口受干扰`, `${parts.map((p) => `${p.key.toUpperCase()} ${p.disturbed}/${p.n}`).join(" · ")} windows disturbed`) : NOT_MEASURED,
      limit: bi("每个窗口前后都没有别的任务", "no other job around any window"),
      verdict: bad ? "flag" : parts.length ? "pass" : "none",
      detail: parts.some((p) => p.unknown > 0) ? bi("有窗口没能做空闲检查，不能排除外来负载。", "The quiet-GPU check could not run for some windows, so a foreign load is not ruled out for them.") : undefined,
    });
  }
  // 4. finite reduced potentials
  {
    const windows = ARM_KEYS.flatMap((key) => arms[key]?.windows ?? []);
    const known = windows.filter((w) => typeof w.finite === "boolean");
    const bad = known.filter((w) => w.finite === false).length;
    rows.push({
      id: "finite",
      name: bi("约化势有限", "Finite reduced potentials"),
      value: known.length ? bi(`${known.length - bad}/${known.length} 个窗口`, `${known.length - bad}/${known.length} windows`) : NOT_MEASURED,
      limit: bi("全部", "all"),
      verdict: bad ? "fail" : known.length ? "pass" : "none",
    });
  }
  // 5. ON minus OFF, this leg
  {
    const [diff, sigma] = [fep.comparison?.dg_difference_kcal_mol, fep.comparison?.dg_combined_sigma_kcal_mol];
    const z = isNum(diff) && isNum(sigma) && sigma > 0 ? Math.abs(diff) / sigma : null;
    const resolution = resolutionWords(sigma, "kcal/mol");
    rows.push({
      id: "leg-sigma",
      name: bi(`ON − OFF，${legName.zh} ΔG`, `ON − OFF, ΔG of the ${legName.en.toLowerCase()}`),
      value: isNum(diff) ? same(`${kcal(diff)} kcal/mol${isNum(z) ? ` = ${fixed(z, 1)} σ` : ""}`) : NOT_MEASURED,
      limit: resolution ? bi(`≤ 2 σ（${resolution.zh}）`, `≤ 2 σ (${resolution.en})`) : bi("≤ 2 σ", "≤ 2 σ"),
      verdict: isNum(z) ? (z <= 2 ? "pass" : "flag") : isNum(diff) ? "note" : "none",
      detail: bi("σ：两条路径 MBAR 标准误的平方和开方。", "σ: the MBAR standard errors of the two arms in quadrature."),
      gauge: isNum(z) ? z / 2 : undefined,
    });
  }
  // 6. ON minus OFF, the binding free energy
  {
    const comparison = edge.binding?.comparison;
    const [diff, z] = [comparison?.on_minus_off_kcal_mol, comparison?.on_minus_off_sigma];
    const combined = isNum(comparison?.on_minus_off_combined_sigma_kcal_mol) ? comparison.on_minus_off_combined_sigma_kcal_mol : isNum(diff) && isNum(z) && z !== 0 ? Math.abs(diff / z) : null;
    const resolution = resolutionWords(combined, "kcal/mol");
    rows.push({
      id: "bind-sigma",
      name: bi("ON − OFF，结合 ΔΔG", "ON − OFF, ΔΔG of binding"),
      value: isNum(diff) ? same(`${kcal(diff)} kcal/mol${isNum(z) ? ` = ${fixed(Math.abs(z), 1)} σ` : ""}`) : NOT_MEASURED,
      limit: resolution ? bi(`≤ 2 σ（${resolution.zh}）`, `≤ 2 σ (${resolution.en})`) : bi("≤ 2 σ", "≤ 2 σ"),
      verdict: isNum(z) ? (Math.abs(z) <= 2 ? "pass" : "flag") : isNum(diff) ? "note" : "none",
      detail: edge.binding ? bi("σ：两个引擎 ΔΔG 标准误的平方和开方。", "σ: the standard errors of the two engines' ΔΔG in quadrature.") : bi("没有结合汇总文件：它要两支都跑完才会写出。", "No binding summary in the data: it is written only when both legs finished."),
      gauge: isNum(z) ? Math.abs(z) / 2 : undefined,
    });
  }
  // 6b. how many independent samples a window holds, and whether the first and the second half agree: reported, not judged
  {
    const smallest = ARM_KEYS.map((key) => {
      const values = (arms[key]?.n_decorrelated_per_window ?? []).filter(isNum);
      return values.length ? ([key, Math.min(...values), values.indexOf(Math.min(...values))] as const) : null;
    }).filter((entry): entry is readonly [ArmKey, number, number] => entry !== null);
    const samples = ARM_KEYS.map((key) => (arms[key]?.n_samples_per_window ?? []).filter(isNum)).find((list) => list.length);
    rows.push({
      id: "decorrelated",
      name: bi("每个窗口的去相关样本数，最少的窗口", "Decorrelated samples per window, smallest"),
      value: smallest.length ? same(smallest.map(([key, n]) => `${key.toUpperCase()} ${fixed(n, 0)}`).join(" · ")) : NOT_MEASURED,
      limit: bi("没有设限", "no limit set"),
      verdict: smallest.length ? "note" : "none",
      detail: bi(
        `MBAR 只用去相关之后的样本${samples?.length ? `（每个窗口采了 ${fixed(Math.min(...samples), 0)}${Math.min(...samples) === Math.max(...samples) ? "" : `–${fixed(Math.max(...samples), 0)}`} 个）` : ""}；样本越少，报告的标准误越不可靠。${smallest.map(([key, , at]) => `${key.toUpperCase()} 最少的是 λ ${fixed(fep.lambdas?.[at], 2)}`).join("，")}。`,
        `MBAR uses the decorrelated samples only${samples?.length ? ` (${fixed(Math.min(...samples), 0)}${Math.min(...samples) === Math.max(...samples) ? "" : ` to ${fixed(Math.max(...samples), 0)}`} were drawn per window)` : ""}; the fewer there are, the less the reported standard error can be trusted. ${smallest.map(([key, , at]) => `${key.toUpperCase()}: fewest at λ ${fixed(fep.lambdas?.[at], 2)}`).join("; ")}.`,
      ),
    });
    const halves = ARM_KEYS.map((key) => {
      const convergence = arms[key]?.convergence;
      const fractions = (convergence?.fraction ?? []).map((value) => (isNum(value) ? value : NaN));
      if (!fractions.length) return null;
      let at = 0;
      for (let i = 1; i < fractions.length; i++) if (Math.abs(fractions[i] - 0.5) < Math.abs(fractions[at] - 0.5)) at = i;
      const [forward, reverse] = [convergence?.forward_dg?.[at], convergence?.reverse_dg?.[at]];
      return isNum(forward) && isNum(reverse) ? { key, gap: forward - reverse, fraction: fractions[at], se: arms[key]?.ddg_kcal_mol } : null;
    }).filter((entry): entry is { key: ArmKey; gap: number; fraction: number; se: Num } => entry !== null);
    rows.push({
      id: "forward-reverse",
      name: bi("正向 − 反向，取一半样本时", "Forward − reverse at half the samples"),
      value: halves.length ? same(`${halves.map((h) => `${h.key.toUpperCase()} ${kcal(h.gap)}`).join(" · ")} kcal/mol`) : NOT_MEASURED,
      limit: halves.length ? same(`SE ${halves.map((h) => `${h.key.toUpperCase()} ${fixed(h.se, 2)}`).join(" · ")}`) : bi("没有设限", "no limit set"),
      verdict: halves.length ? "note" : "none",
      detail: bi(
        "只用每个窗口前一半样本和只用后一半样本各算一次 ΔG，两者之差。如果它比标准误（SE）大，说明这一支在这个窗口长度下还没有收敛；本页只报告，不判定。",
        "ΔG from the first half of each window's samples minus ΔG from the second half. A gap larger than the standard error (SE) says the leg has not converged at this window length; reported, not judged.",
      ),
    });
  }
  // 7. against experiment: a plausibility check, never a verdict
  {
    const gap = experimentGaps(edge.binding);
    rows.push({
      id: "experiment",
      name: bi("预测 − 实验", "Predicted − experiment"),
      value: gap ? gap.text : NOT_MEASURED,
      limit: bi("不判定", "not judged"),
      verdict: gap ? "note" : "none",
      detail: bi("一条边、短窗口：只是对实验值的合理性检查，谈不上通过或不通过。", "One edge with short windows: a plausibility check against experiment, not something to pass or fail."),
    });
  }
  // 8. the windows the timing comparison uses
  {
    const used = fep.comparison?.n_windows_used;
    const excluded = fep.comparison?.windows_excluded ?? [];
    rows.push({
      id: "windows",
      name: bi("计时比较用到的窗口", "Windows in the timing comparison"),
      value: isNum(used) ? same(`${used}/${isNum(fep.n_windows) ? fep.n_windows : "?"}`) : NOT_MEASURED,
      limit: bi("全部（两条路径都干净且有限）", "all (clean and finite in both arms)"),
      verdict: fep.comparison?.void_reason ? "fail" : isNum(used) ? (excluded.length ? "flag" : "pass") : "none",
      detail: fep.comparison?.void_reason ? same(String(fep.comparison.void_reason)) : undefined,
    });
  }
  return rows;
}

/** How many rows carry each verdict, for the heading of the panel. */
export function tally(rows: ValidationRow[]): Record<Verdict, number> {
  const out: Record<Verdict, number> = { pass: 0, flag: 0, fail: 0, note: 0, none: 0 };
  for (const row of rows) out[row.verdict]++;
  return out;
}
