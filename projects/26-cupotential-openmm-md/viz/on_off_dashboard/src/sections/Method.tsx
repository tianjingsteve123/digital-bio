/**
 * 09 Method and provenance: where the numbers come from (environment, code fingerprint), how
 * they were taken (benchmark discipline of the MD and of the FEP timings), what the two arms
 * share and what differs, how to reproduce them, and what they do not show (caveats).
 *
 * The procedure is described as the demos carry it out under data contract v2, and every number
 * that the result files record (blocks, steps, seconds, repeats, order, wait budget, thresholds,
 * versions, commands) is printed from them. Where a file does not record a threshold, the value
 * of the contract is printed and marked as such. A file in the older format gets the older
 * procedure described, from its own settings.
 */
import type { ReactNode } from "react";

import { pick, useLang } from "@/i18n";
import { clockCaveat, offArmCaveat } from "@/lib/caveats";
import { fepProtocol } from "@/lib/fepProtocol";
import { mixedCode, recordedRuns } from "@/lib/provenance";
import { flaggedRunsWords } from "@/lib/verdict";
import { CONTRACT, ENSEMBLES, blockSteps, boundsKinds, contextSeconds, demo1Format, fepFormat, hasBothArms, legsOf, mdFormat, minMax, sortedSystems, threshold } from "@/lib/derive";
import type { Leg } from "@/lib/derive";
import { contextWords, timeModel } from "@/lib/fepTime";
import { fixed, int, isNum, simLength } from "@/lib/format";
import { allFlags, disturbedWindows, fepArms } from "@/lib/quality";
import type { Arm, Dashboard, Ensemble, Environment, FepBlock, SimNotes } from "@/lib/types";
import { edgeCaveat } from "@/lib/verdict";
import { Command, FlagList, KeyValues, Quoted, Section, Status, Verbatim } from "./kit";

/** "nvrtc 13.4.92 · cudart 13.4.92" from a {name: version} map; `joiner` sits between a name and its value. */
function versions(map: Record<string, string> | undefined, joiner = " "): string {
  const entries = Object.entries(map ?? {});
  return entries.length ? entries.map(([name, version]) => `${name}${joiner}${version}`).join(" · ") : "n/a";
}

/** "a" or "a to b" over the finite values, or null. */
function span(values: (number | null | undefined)[], format: (v: number) => string): string | null {
  const range = minMax(values);
  return range ? (format(range[0]) === format(range[1]) ? format(range[0]) : `${format(range[0])} to ${format(range[1])}`) : null;
}

/** True when both arms sit, on average, at the same position of the measurement order ("off,on,on,off"). */
function isBalanced(order: unknown): boolean {
  if (typeof order !== "string") return false;
  const names = order.split(",").map((name) => name.trim());
  const mean = (arm: string) => {
    const positions = names.map((name, index) => (name === arm ? index : -1)).filter((index) => index >= 0);
    return positions.length ? positions.reduce((a, b) => a + b, 0) / positions.length : NaN;
  };
  return Math.abs(mean("off") - mean("on")) < 1e-9;
}

function environmentRows(env: Environment, zh: boolean): [string, ReactNode][] {
  const limits = env.gpu_limits;
  const quiet = env.quiet_check;
  const w = (cn: string, en: string) => (zh ? cn : en);
  const none = w("没有记录", "not recorded");
  return [
    ["GPU", env.gpu?.name ? <Verbatim key="gpu">{env.gpu.name}</Verbatim> : "n/a"],
    [w("驱动", "Driver"), env.gpu?.driver ?? "n/a"],
    [w("显存", "GPU memory"), isNum(env.gpu?.memory_total_mib) ? `${int(env.gpu.memory_total_mib)} MiB` : "n/a"],
    [
      w("GPU 的上限", "GPU limits"),
      limits
        ? [isNum(limits.power_limit_w) ? `${w("功率", "power")} ${fixed(limits.power_limit_w, 0)} W` : null, isNum(limits.clock_max_graphics_mhz) ? `${w("核心频率", "core clock")} ${int(limits.clock_max_graphics_mhz)} MHz` : null, isNum(limits.clock_max_memory_mhz) ? `${w("显存频率", "memory clock")} ${int(limits.clock_max_memory_mhz)} MHz` : null]
            .filter(Boolean)
            .join(" · ") || w("nvidia-smi 没有给出", "nvidia-smi reports none")
        : none,
    ],
    [w("GPU 频率是否锁定", "GPU clocks locked"), env.gpu_clocks_locked === true ? w("是", "yes") : env.gpu_clocks_locked === false ? w("否（官方基准测试会锁定）", "no (the official benchmark locks them)") : none],
    ["CPU", env.cpu ? <Verbatim key="cpu">{env.cpu}</Verbatim> : "n/a"],
    [w("操作系统", "OS"), `${env.os ?? "n/a"}${env.wsl === true ? w(" · WSL2（GPU 驱动是 Windows 的驱动）", " · WSL2 (the GPU driver is the Windows driver)") : ""}`],
    ["Python", env.python ?? "n/a"],
    ["OpenMM", `${env.openmm ?? "n/a"}${env.openmm_git_revision ? ` · ${w("版本", "revision")} ${env.openmm_git_revision.slice(0, 12)}` : ""}`],
    [w("插件", "Plugin"), env.plugin ?? "n/a"],
    [w("平台 · 精度", "Platform · precision"), `${env.platform ?? "n/a"} · ${env.precision ?? "n/a"}`],
    [w("CUDA 运行库", "CUDA runtime"), <Verbatim key="cuda">{versions(env.cuda_runtime)}</Verbatim>],
    [w("软件包", "Packages"), <Verbatim key="packages">{versions(env.packages)}</Verbatim>],
    [w("环境变量", "Environment variables"), <Verbatim key="vars">{versions(env.env_vars, "=")}</Verbatim>],
    [w("驱动的 JIT 缓存", "Driver JIT cache"), env.cuda_cache_disabled === true ? w("已关闭（CUDA_CACHE_DISABLE=1）", "disabled (CUDA_CACHE_DISABLE=1)") : env.cuda_cache_disabled === false ? w("开启", "enabled") : "n/a"],
    [
      w("GPU 空闲检查", "Quiet-GPU check"),
      quiet
        ? w(
            `${int(quiet.samples)} 次读数、间隔 ${fixed(quiet.pause_s, 1)} s，利用率不超过 ${fixed(quiet.utilization_limit_pct, 0)} %${isNum(quiet.wait_budget_s) ? ` · 等待预算 ${int(quiet.wait_budget_s)} s` : ""}`,
            `at most ${fixed(quiet.utilization_limit_pct, 0)} % utilisation in ${int(quiet.samples)} readings ${fixed(quiet.pause_s, 1)} s apart${isNum(quiet.wait_budget_s) ? ` · wait budget ${int(quiet.wait_budget_s)} s` : ""}`,
          )
        : none,
    ],
    [w("开始时的负载均值", "Load average at start"), isNum(env.loadavg_1m) ? fixed(env.loadavg_1m, 2) : none],
    [w("代码指纹", "Code fingerprint"), env.code && Object.keys(env.code).length ? <span className="break-all">{versions(env.code)}</span> : w("没有记录（测量脚本的 sha256，数据契约 v2 起才有）", "not recorded (sha256 of the measuring scripts, from data contract v2 on)")],
  ];
}

/** A two-arm settings table: shared rows span both columns, differing rows are marked. */
function ArmTable({ rows }: { rows: { label: string; off: string; on: string; /** the values are strings of the result file, quoted as they are */ verbatim?: boolean }[] }) {
  const { t } = useLang();
  return (
    <table className="w-full min-w-[560px] border-collapse text-[12.5px]">
      <thead>
        <tr>
          <th className="label border-b border-rule py-2 text-left font-normal">{t("设置", "Setting")}</th>
          <th className="label border-b border-rule py-2 pl-4 text-left font-normal">
            <span className="mr-1.5 inline-block h-2 w-2 rounded-[1px] bg-off" />
            {t("OFF，原版 OpenMM", "OFF, stock OpenMM")}
          </th>
          <th className="label border-b border-rule py-2 pl-4 text-left font-normal">
            <span className="mr-1.5 inline-block h-2 w-2 rounded-[1px] bg-on" />
            {t("ON，cuPotential", "ON, cuPotential")}
          </th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => {
          const same = row.off === row.on;
          return (
            <tr key={row.label} className={same ? "border-b border-grid" : "border-b border-grid bg-surface-2"}>
              <td className="py-1.5 pr-2 text-ink-2">
                {row.label}
                {!same && <span className="label ml-2 border border-ink-3 px-1 py-0.5 text-ink">{t("不同", "differs")}</span>}
              </td>
              {same ? (
                <td colSpan={2} className="num py-1.5 pl-4 text-ink">
                  {row.verbatim ? <Verbatim>{row.off}</Verbatim> : row.off}
                </td>
              ) : (
                <>
                  <td className="num py-1.5 pl-4 font-semibold text-ink">{row.off}</td>
                  <td className="num py-1.5 pl-4 font-semibold text-ink">{row.on}</td>
                </>
              )}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

/** One block of the method section. The heading is in the language of the page; the body may stay English, and `zh` then summarises it in one Chinese line. */
function Block({ title, zhTitle, zh, children, className }: { title: string; zhTitle: string; zh: string; children: ReactNode; className?: string }) {
  const { lang } = useLang();
  return (
    <div className={`panel min-w-0 px-4 pb-4 pt-3.5 ${className ?? ""}`}>
      <h3 className="mb-3 text-[15px] font-semibold text-ink">{lang === "zh" ? zhTitle : title}</h3>
      {lang === "zh" && (
        <p lang="zh-Hans" className="-mt-2 mb-3 text-[12.5px] leading-snug text-ink-2">
          {zh}
        </p>
      )}
      {children}
    </div>
  );
}

/** What the result files record about how the MD numbers were taken, as rows of words; shared by the section and the presenter. */
function mdProcedure(data: Dashboard): [string, string][] {
  const { md } = data;
  if (!md) return [];
  const env = md.environment ?? data.environment;
  const settings = md.settings ?? {};
  const setting = (key: string, unit = ""): string => {
    const value = settings[key];
    return value === undefined || value === null ? "n/a" : `${String(value)}${unit}`;
  };
  const v2 = mdFormat(md) === 2;
  const armsOf = (key: "off" | "on"): Arm[] => (md.systems ?? []).flatMap((s) => ENSEMBLES.map((e) => s.runs?.[e]?.[key])).filter((arm): arm is Arm => arm !== undefined);
  const arms = [...armsOf("off"), ...armsOf("on")];
  const runs = sortedSystems(md).flatMap((s) => ENSEMBLES.map((e) => s.runs?.[e]).filter(hasBothArms));
  const seconds = (key: "off" | "on", pick: (arm: Arm) => number | null | undefined) => span(armsOf(key).map(pick), (v) => fixed(v, v < 10 ? 2 : 1));
  const blockRange = span(arms.flatMap(blockSteps), int);
  const minSeconds = isNum(settings.min_block_seconds) && settings.min_block_seconds > 0 ? settings.min_block_seconds : null;
  const nBlocks = isNum(settings.n_blocks) ? settings.n_blocks : isNum(settings.min_blocks) && settings.min_blocks === settings.max_blocks ? settings.min_blocks : null;
  const quiet = (env?.quiet_check ?? {}) as Record<string, unknown>;
  const limit = threshold({ ...quiet, ...settings }, ["utilization_limit_pct", "quiet_gpu_utilization_pct"], CONTRACT.quietUtilizationPct);
  const samples = threshold({ ...quiet, ...settings }, ["samples"], 4);
  const pause = threshold({ ...quiet, ...settings }, ["pause_s"], 0.5);
  const mark = (t: { recorded: boolean }) => (t.recorded ? "" : " (the contract's value; this file does not record it)");
  const disturbedArms = arms.filter((arm) => isNum(arm.disturbed_repeats) && arm.disturbed_repeats > 0).length;
  const disturbedKnown = arms.some((arm) => isNum(arm.disturbed_repeats));
  const kinds = boundsKinds(md);
  const timedTelemetry = arms.some((arm) => Array.isArray(arm.gpu?.timed_window_s));
  const reference = (md.systems ?? []).map((s) => s.accuracy?.reference).find((r) => r);
  const firstUse = [seconds("off", (arm) => arm.first_use_seconds), seconds("on", (arm) => arm.first_use_seconds)];
  const context = [seconds("off", contextSeconds), seconds("on", contextSeconds)];
  const tolerance = isNum(settings.block_tolerance) ? `${+(settings.block_tolerance * 100).toFixed(2)} %` : "the tolerance";
  return [
    [
      "First use",
      v2
        ? `the first step and energy read-out of every repeat are timed on their own, because the plugin defers its device set-up to the first use. ${firstUse[0] && firstUse[1] ? `In this file: OFF ${firstUse[0]} s, ON ${firstUse[1]} s.` : ""} It is never part of a ns/day.`
        : "this file does not time the first use on its own; whatever the plugin defers to it fell into the untimed warm-up.",
    ],
    [
      "Warm-up",
      `${setting("warmup_steps")} untimed steps${v2 ? " (the first use included), then one untimed calibration block of the timed length: it brings both arms to a loaded GPU, and a block that lasted less than 0.9 times the minimum block time is lengthened from it. It never enters the statistics" : " before the first block"}.`,
    ],
    [
      "Timed blocks",
      `${nBlocks !== null ? `${int(nBlocks)} timed blocks per repeat, a fixed number (no stopping rule, so every repeat carries the same weight)` : `at least ${setting("min_blocks")}${isNum(settings.max_blocks) ? ` and at most ${settings.max_blocks}` : ""} blocks per repeat, continued until the last two agree within ${tolerance}`}; each block is one step(n) call of at least ${setting("block_steps")} steps${minSeconds ? ` and at least ${minSeconds} s` : ""}.${blockRange ? ` Steps per block in this file: ${blockRange}.` : ""}`,
    ],
    ["Synchronisation", "every block ends with getState(getEnergy=True), so the GPU has finished before the clock is read."],
    [
      "Repeats · order",
      `${setting("repeats")} repeats per arm in the order ${setting("order")}${isBalanced(settings.order) ? ": balanced, both arms sit at the same mean position, so a slow thermal drift does not fall on one arm" : ""}. Every repeat builds a fresh Context and starts from the same state.`,
    ],
    [
      "Quiet-GPU check",
      `before and after every repeat, ${int(samples.value)} nvidia-smi readings ${fixed(pause.value, 1)} s apart (the first is ignored) must stay at or below ${fixed(limit.value, 0)} % utilisation${mark(limit)}. ${isNum(settings.wait_quiet_s) ? `The run waits up to ${int(settings.wait_quiet_s)} s for a quiet GPU` : "The run waits for a quiet GPU"}${isNum(settings.max_total_wait_s) ? `, and all waits together may use ${int(settings.max_total_wait_s)} s (the wait budget)` : ""}. A disturbed repeat is voided and taken again${isNum(settings.disturbed_retries) ? ` up to ${int(settings.disturbed_retries)} times` : ""}${isNum(settings.max_total_wait_s) ? " while the budget lasts" : ""}; one that is still disturbed is kept and flags its run. ${disturbedKnown ? (disturbedArms ? `In this file ${disturbedArms} of ${arms.length} arms hold a disturbed repeat.` : `In this file none of the ${arms.length} arms holds a disturbed repeat.`) : "This file records no disturbed repeats: it was written before the check existed."}${md.quiet_wait_budget_exhausted === true ? " The wait budget was used up in this run." : ""}`,
    ],
    [
      "Reported value",
      `the median of the pooled timed blocks of all repeats of an arm${nBlocks !== null && isNum(settings.repeats) ? ` (${int(nBlocks * settings.repeats)} blocks)` : ""}; its bounds are ${kinds.length === 1 ? (kinds[0] === "min-max" ? "the slowest and the fastest block (min-max)" : kinds[0] === "p05-p95" ? "the p05 and p95 of the blocks" : kinds[0]) : "the ones each arm records"}${v2 ? `: min and max below ${CONTRACT.pooledBlocksForPercentiles} pooled blocks, p05 and p95 from there on` : ", which with so few blocks lie close to the two most extreme ones"}.`,
    ],
    [
      "Speedup",
      `ON median ÷ OFF median. The envelope sets opposite bounds against each other (ON low ÷ OFF high to ON high ÷ OFF low): it is not a confidence interval.${runs.some((run) => Array.isArray(run.speedup_per_repeat)) ? " Per repeat, the i-th repeat of ON is divided by the i-th of OFF; their smallest and largest value are in the tooltips and tables." : ""}`,
    ],
    [
      "Set-up",
      `building the Context and the first use lie outside every timed section and are reported separately${context[0] && context[1] ? `: Context OFF ${context[0]} s, ON ${context[1]} s` : ""}${firstUse[0] && firstUse[1] ? `; first use OFF ${firstUse[0]} s, ON ${firstUse[1]} s` : ""} (table of section 02).`,
    ],
    [
      "GPU telemetry",
      `one nvidia-smi process samples in the background, from before the Context is built. ${timedTelemetry ? "Power, utilisation, temperature and clock statistics count only the samples inside the timed section, the first of them excepted (gpu.timed_window_s, shaded in section 03); a throttle flag is taken at face value on those samples" : "This file records no timed section: a sample counts as under load at a utilisation of 50 % or more"}. Power readings outside 0 to 300 W are dropped.`,
    ],
    [
      "Converged reference",
      reference
        ? `one single point per system at the start coordinates: ${reference.description ?? "stock PME at a tight tolerance in double precision"}. OFF, ON with Prolate and ON with PME are each compared with it (section 04).`
        : "this file holds none; section 04 then shows only ON against OFF.",
    ],
    [
      "Stock DeterministicForces",
      settings.stock_deterministic_forces === true
        ? "on, as in the official benchmark."
        : settings.stock_deterministic_forces === false
          ? "off, OpenMM's default. The upstream benchmark sample switches it on (upstream/plugins/openmm/samples/solvated_systems/sample.py); what the property does is described in upstream/plugins/openmm/python/nv_openmm_plugin/_deterministic_forces.py. What it costs either engine was not measured here."
          : "n/a",
    ],
  ];
}

/** As mdProcedure, for the FEP timings of one leg. */
function fepProcedure(data: Dashboard, fep: FepBlock | null | undefined): [string, string][] {
  if (!fep) return [];
  const env = fep.environment ?? data.environment;
  const v2 = fepFormat(fep) === 2;
  const engines = fepArms(fep);
  const windows = Object.values(engines).flatMap((engine) => engine?.windows ?? []);
  const split = windows.some((w) => isNum(w.first_use_s));
  const chunked = windows.some((w) => isNum(w.dynamics_ms_per_step_p50));
  const disturbedKnown = windows.some((w) => typeof w.disturbed === "boolean" || w.disturbed === null);
  const disturbed = Object.values(engines).reduce((sum, engine) => sum + disturbedWindows(engine), 0);
  const resampled = windows.filter((w) => isNum(w.attempts) && w.attempts > 1).length;
  const model = timeModel(fep);
  const cmp = fep.comparison;
  const thermal = isNum(fep.settings?.thermal_warmup_s) ? fep.settings.thermal_warmup_s : minMax(windows.map((w) => w.thermal_warmup_s))?.[0];
  const length = fep.production_ps_actual ?? fep.production_ps;
  const shared = model?.mode === "shared";
  const other = model?.modes.find((mode) => mode !== model.mode);
  const otherBreakEven = model && other ? (model.breakEven[other] ?? null) : null;
  return [
    [
      "Windows",
      `${int(fep.n_windows)} lambda windows of ${simLength(length)}${isNum(fep.production_ps_actual) && isNum(fep.production_ps) && Math.abs(fep.production_ps_actual - fep.production_ps) > 1e-9 ? ` (asked for: ${simLength(fep.production_ps)})` : ""}, one sample every ${fixed(fep.sample_ps, 1)} ps, after ${fixed(fep.equilibration_ps, 0)} ps of equilibration on stock OpenMM. OFF and ON alternate window by window, and both arms start a window from the same equilibrated state. ${shared ? "Each arm keeps one Context for the leg and moves it from window to window (the window's lambda parameters, positions, velocities and box)." : "Each window gets a fresh Context."}${fep.resumed ? " This run was resumed: the windows an interrupted run had finished were loaded and not sampled again." : ""}`,
    ],
    [
      "Before the sampling",
      split
        ? `timed in its parts. What a Context costs before its first timed sample: building it (context_s), the first use (first_use_s: the plugin defers its device set-up to here, upstream/plugins/openmm/tests/test_compact_policy.py) and one untimed energy sweep (first_sweep_s)${shared ? "; with one Context per arm these are recorded once per arm (one_off_s)" : ""}. What every window pays: ${shared ? "moving the Context to its state (state_switch_s), " : ""}the warm-up (warmup_s) and ${isNum(thermal) ? `an untimed thermal warm-up of about ${fixed(thermal, 0)} s of dynamics` : "an untimed thermal warm-up of dynamics"} that both arms run so that both start the timed loop from a loaded GPU (thermal_warmup_s).`
        : windows.some((w) => isNum(w.setup_s))
          ? "timed per window as one number, from the start of building the arm to the first timed sample (windows[i].setup_s); this file does not split it into its parts."
          : "this file records no set-up time per window (it was written by an earlier demo3).",
    ],
    [
      "Dynamics",
      `each sample is ${fixed(fep.sample_ps, 1)} ps of MD (one chunk), closed by an energy read-out before the clock is read (dynamics_s is their sum).${chunked ? " The chunks are kept: ns/day of a window is the median chunk, and ms per step is given with its p05 and p95 over the chunks of that window." : " The ns/day of a window comes from this sum alone."}`,
    ],
    ["Energy re-evaluation", `after each sample its energy is evaluated at all ${int(fep.n_windows)} lambda states (energy_s); ms per sweep is that time divided by the number of samples.`],
    [
      "Quiet-GPU check",
      `as for MD, per window: a disturbed window is voided and sampled again; one that is still disturbed after the retries is kept and flagged. ${disturbedKnown ? `In this file ${disturbed} of ${windows.length} windows are flagged as disturbed${resampled ? `, and ${resampled} ${resampled === 1 ? "window was" : "windows were"} sampled more than once` : ""}.` : "This file records no such flag: it was written before the check existed."}${fep.quiet_wait_budget_exhausted === true ? " The wait budget was used up in this run." : ""}`,
    ],
    [
      "Comparison",
      v2 || Array.isArray(cmp?.windows_excluded)
        ? `built only from the windows that are clean and finite in both arms, paired by index${isNum(cmp?.n_windows_used) ? `: ${int(cmp.n_windows_used)} of ${int(fep.n_windows)} here` : ""}${cmp?.windows_excluded?.length ? ` (left out: ${cmp.windows_excluded.map((e) => `window ${isNum(e.index) ? e.index : "?"}${e.reason ? `, ${e.reason}` : ""}`).join("; ")})` : ""}${cmp?.void_reason ? `. Void in this file: ${cmp.void_reason}` : ""}.`
        : "in this older file the comparison was built from every window, disturbed ones included; the page flags them.",
    ],
    [
      "Ratios",
      `every ratio is OFF wall time ÷ ON wall time, summed over the windows used: above 1, ON needed less time. The ratio of the whole leg divides the two wall times with everything paid before the sampling${model?.includes ? ` (included: ${model.includes})` : ""}${model?.excludes ? `; left out: ${model.excludes}` : ""}. Wherever the page prints such a ratio beside two wall times, it is the quotient of those two numbers. Per window pair the speedup of the dynamics is given with its median, smallest and largest value.`,
    ],
    [
      "Break-even",
      model
        ? `the model is wall time = one-off cost of a Context × (1 with one Context per arm, n with one per window) + n × (per-window overhead + sampling seconds per ps × window length), with the ${int(model.n)} windows used; the break-even is the window length at which the two arms' model times are equal: ${model.breakEvenPs ? `${simLength(model.breakEvenPs)} per window` : "none"}${model.reason ? ` (${model.reason.replace(/_/g, " ")})` : ""} for ${contextWords(model)}, the way this run was made${other ? `; ${isNum(otherBreakEven) && otherBreakEven > 0 ? simLength(otherBreakEven) : "none"} for ${contextWords(model, other)}, which was not run` : ""}. A linear extrapolation from one window length, not a measurement at other lengths${model.conditions.cudaCacheDisabled === true ? "; the driver's JIT cache was switched off" : ""}.`
        : "needs what each arm pays before sampling and its sampling cost per ps, which this file does not hold for both arms.",
    ],
    ["Free energy", `MBAR on decorrelated samples${env?.packages?.pymbar ? ` (pymbar ${env.packages.pymbar})` : ""}; the alchemical system comes from ${fep.system_source ? fep.system_source : `OpenFE${env?.packages?.openfe ? ` ${env.packages.openfe}` : ""}`}.`],
  ];
}

/** The caveats of the page, each a heading and a sentence built from the data. */
function caveats(data: Dashboard, fep: FepBlock | null | undefined): [string, string][] {
  const { md } = data;
  const env = data.environment ?? md?.environment ?? fep?.environment;
  const gpuName = env?.gpu?.name ?? "the GPU of this machine";
  const model = timeModel(fep);
  const rows: [string, string][] = [
    ["One GPU.", `All numbers are for ${gpuName}. They say nothing about the server GPUs of the published chart, and nothing about systems of other sizes than the ones that were run.`],
    [
      // three states, as the file has them: locked, not locked, not recorded (an older file): nothing is assumed where it does not say
      env?.gpu_clocks_locked === true ? "Locked GPU clocks." : env?.gpu_clocks_locked === false ? "Unlocked GPU clocks." : "GPU clocks: locking not recorded.",
      env?.gpu_clocks_locked === true
        ? "The clocks were locked for these runs, as in the official benchmark."
        : `The official benchmark locks the clocks with nvidia-smi before timing; ${env?.gpu_clocks_locked === false ? "here they are left alone" : "the result files do not record whether they were locked here"}. ${clockCaveat(data).text.en.replace(/^[^:]*: /, "In this data set ")} Temperature, power, clock and the share of throttled samples are recorded with every run (section 03).`,
    ],
    ...(offArmCaveat(data) ? ([[`${offArmCaveat(data)?.head.en}.`, offArmCaveat(data)?.text.en ?? ""]] as [string, string][]) : []),
    [
      "The first use is paid per Context.",
      model
        ? model.mode === "shared"
          ? `This run kept one Context per arm for the leg, so each arm paid the first use once. With one Context per window it would be paid ${int(model.n)} times; the model extrapolates that, but it was not run.`
          : `This run built one Context per window, so each arm paid its first use ${int(model.n)} times. A workflow that keeps one Context for all windows would pay it once; that was not measured.`
        : "How often the first use is paid depends on how many Contexts a workflow builds; this data set holds no FEP timing to show it.",
    ],
    ["One window length.", `${isNum(fep?.production_ps) ? `${simLength(fep.production_ps_actual ?? fep.production_ps)} per window` : "One window length"} was run. The windows compare ON with OFF on equal terms; whether a free energy has converged at that length is what the forward and reverse curves of section 07 show, and every other window length on this page is a linear extrapolation.`],
    ...(legsOf(data).length
      ? ([
          ["One edge, short windows.", `${edgeCaveat(legsOf(data)).en} A statement about the accuracy of the force field or of the protocol needs converged sampling and the whole ligand series.`],
          [
            "Independent windows, no replica exchange.",
            `demo3 samples every lambda window on its own and analyses the samples with MBAR${fep?.settings?.openfe_protocol === "none" ? " (the OpenFE protocol itself is not run: openfe_protocol = none)" : ""}. Hamiltonian replica exchange, which production FEP workflows use to speed up convergence, was not run with either engine.`,
          ],
        ] as [string, string][])
      : []),
    ...(env?.wsl === true ? ([["WSL2, not native Linux.", "The runs were made under WSL2 on Windows, where the GPU driver is the Windows driver. Native Linux was not measured, so these numbers say nothing about it."]] as [string, string][]) : []),
    [
      "Licence.",
      "cuPotential is pre-release software (an early-access version). Under section 2.12 of its licence, its performance, benchmark, accuracy or functionality data must not be distributed or disclosed to third parties without NVIDIA's prior written permission; that binds whoever runs it, each from their own side. The results directory, this page's data file and the built bundle.html are kept out of git, and a page built from measured results is not passed to a third party without that permission.",
    ],
  ];
  if (env?.cuda_cache_disabled === true) {
    rows.push([
      "Driver JIT cache disabled.",
      "The runs set CUDA_CACHE_DISABLE=1 (cupo_common.py sets it at import). The variable switches off the CUDA driver's disk cache of just-in-time compiled kernels, so every Context compiles its kernels afresh, outside every timed section; whether the cache would shorten the first use was not measured.",
    ]);
  }
  return rows;
}

/** The sentence of a caveat in Chinese, where the page computes it in both languages; null for one that stays English (the declared exception of this section). */
function caveatBodyZh(head: string, data: Dashboard): string | null {
  if (head === "GPU utilisation and board power of the two arms.") return offArmCaveat(data)?.text.zh ?? null;
  if (head === "Unlocked GPU clocks." || head === "GPU clocks: locking not recorded.")
    return `官方基准测试在计时前用 nvidia-smi 锁定频率；${head === "Unlocked GPU clocks." ? "这里没有锁" : "结果文件没有记录这里是否锁定"}。${clockCaveat(data).text.zh.replace(/^[^：]*：/, "这个数据集里")}每次测量都记录了温度、功率、频率和被降频采样的比例（第 03 节）。`;
  if (head === "One edge, short windows.") return `${edgeCaveat(legsOf(data)).zh}要判断力场或流程的精度，需要收敛的采样和整个配体系列。`;
  // the licence sentence is one wording in each language, here as everywhere else on the page
  if (head === "Licence.")
    return "cuPotential 是预发布软件（早期试用版）。按它的许可证第 2.12 条，未经 NVIDIA 事先书面许可，不得向第三方分发或披露它的性能、基准、精度或功能数据；谁运行它，谁就受这一条约束，各自从自己这一边算起。结果目录、本页的数据文件和构建出来的 bundle.html 都不进 git；用实测结果构建的页面，未经上述许可不交给第三方。";
  return null;
}

/** The heading of a caveat in Chinese (the sentence after it stays English); an unknown heading is shown as it is. */
function caveatZh(head: string): string {
  const words: Record<string, string> = {
    "One GPU.": "只有一块 GPU。",
    "Locked GPU clocks.": "GPU 频率已锁定。",
    "Unlocked GPU clocks.": "GPU 频率没有锁定。",
    "GPU clocks: locking not recorded.": "GPU 频率是否锁定：没有记录。",
    "GPU utilisation and board power of the two arms.": "两条路径的 GPU 利用率和整板功率。",
    "The first use is paid per Context.": "首次使用的开销按 Context 计。",
    "One window length.": "只跑了一个窗口长度。",
    "One edge, short windows.": "只有一条边，窗口很短。",
    "Independent windows, no replica exchange.": "各窗口独立采样，没有副本交换。",
    "WSL2, not native Linux.": "WSL2，不是原生 Linux。",
    "Licence.": "许可证（第 2.12 条）。",
    "Driver JIT cache disabled.": "驱动的 JIT 缓存已关闭。",
  };
  return words[head] ?? head;
}

/** The procedure in a few short rows for the presenter: the same facts as mdProcedure and fepProcedure, without the prose, in the page's language. */
function digestRows(data: Dashboard, zh: boolean): [string, string][] {
  const { md } = data;
  const rows: [string, string][] = [];
  const w = (cn: string, en: string) => (zh ? cn : en);
  if (md) {
    const settings = md.settings ?? {};
    const env = md.environment ?? data.environment;
    const armsOf = (key: "off" | "on"): Arm[] => (md.systems ?? []).flatMap((s) => ENSEMBLES.map((e) => s.runs?.[e]?.[key])).filter((arm): arm is Arm => arm !== undefined);
    const arms = [...armsOf("off"), ...armsOf("on")];
    const nBlocks = isNum(settings.n_blocks) ? settings.n_blocks : isNum(settings.min_blocks) && settings.min_blocks === settings.max_blocks ? settings.min_blocks : null;
    const firstUse = (key: "off" | "on") => span(armsOf(key).map((arm) => arm.first_use_seconds), (v) => fixed(v, 2));
    const quiet = (env?.quiet_check ?? {}) as Record<string, unknown>;
    const limit = threshold({ ...quiet, ...settings }, ["utilization_limit_pct", "quiet_gpu_utilization_pct"], CONTRACT.quietUtilizationPct);
    const disturbed = arms.filter((arm) => isNum(arm.disturbed_repeats) && arm.disturbed_repeats > 0).length;
    const kinds = boundsKinds(md);
    const firstRange = (key: "off" | "on") => firstUse(key)?.replace(" to ", w(" 到 ", " to "));
    rows.push([
      w("计时块", "Timed blocks"),
      `${nBlocks !== null && isNum(settings.repeats) ? w(`每条路径 ${int(nBlocks)} × ${int(settings.repeats)} 次重复 = ${int(nBlocks * settings.repeats)} 个`, `${int(nBlocks)} × ${int(settings.repeats)} repeats = ${int(nBlocks * settings.repeats)} per arm`) : w("所有重复的计时块合并", "the pooled blocks of all repeats")}${w(`，每块至少 ${String(settings.block_steps ?? "n/a")} 步`, `, each at least ${String(settings.block_steps ?? "n/a")} steps`)}${isNum(settings.min_block_seconds) && settings.min_block_seconds > 0 ? w(`、${settings.min_block_seconds} s`, ` and ${settings.min_block_seconds} s`) : ""}`,
    ]);
    rows.push([w("顺序", "Order"), `${String(settings.order ?? "n/a")}${isBalanced(settings.order) ? w("（平衡）", " (balanced)") : ""}`]);
    rows.push([w("不计时的", "Not timed"), `${w("建立 Context、首次使用", "Context, first use")}${firstRange("off") && firstRange("on") ? ` (OFF ${firstRange("off")} s, ON ${firstRange("on")} s)` : ""}${w("、预热", ", warm-up")}${mdFormat(md) === 2 ? w("、一个校准块", ", a calibration block") : ""}`]);
    rows.push([w("GPU 空闲", "Quiet GPU"), w(`每次重复前后利用率不超过 ${fixed(limit.value, 0)} %；${arms.length} 条路径里 ${disturbed} 条受干扰${md.quiet_wait_budget_exhausted === true ? "；等待预算用完了" : ""}`, `at most ${fixed(limit.value, 0)} % utilisation around each repeat; ${disturbed} of ${arms.length} arms disturbed${md.quiet_wait_budget_exhausted === true ? "; the wait budget ran out" : ""}`)]);
    rows.push([w("报告的数值", "Reported"), `${w("合并计时块的中位数；上下界：", "median of the pooled blocks; bounds: ")}${kinds.length === 1 ? (kinds[0] === "min-max" ? w("最慢和最快的一块", "slowest and fastest block") : kinds[0] === "p05-p95" ? w("p05 和 p95", "p05 and p95") : kinds[0]) : w("按各路径的记录", "as recorded per arm")}`]);
  }
  const legs = legsOf(data);
  for (const leg of legs) {
    const fep = leg.fep;
    const cmp = fep.comparison;
    const model = timeModel(fep);
    const pairs = isNum(cmp?.n_windows_used) ? int(cmp.n_windows_used) : model ? int(model.off.used) : "n/a";
    const reason = model?.reason ? ` (${model.reason.replace(/_/g, " ")})` : "";
    rows.push([
      legs.length > 1 ? `FEP · ${zh ? leg.labelBi.zh : leg.id}` : "FEP",
      `${int(fep.n_windows)} × ${simLength(fep.production_ps_actual ?? fep.production_ps)}${model ? (model.mode === "shared" ? w("，每条路径一个 Context", ", one Context per arm") : w("，每个窗口一个 Context", ", one Context per window")) : ""}${w(`；比较了 ${pairs} 对窗口；持平点 `, `; ${pairs} pairs compared; break-even `)}${model ? (model.breakEvenPs ? `${simLength(model.breakEvenPs)}${w("（外推）", " (extrapolated)")}` : `${w("无", "none")}${reason}`) : "n/a"}`,
    ]);
  }
  return rows;
}

/** How many flags the digest of the presenter lists before it points at the report. */
const DIGEST_FLAGS = 3;

/** Scene 7 of the presenter: the machine, the procedure in short, the flags and the caveats, all read from the data. It fills the box it is given. */
export function MethodDigest({ data }: { data: Dashboard }) {
  const { t, lang } = useLang();
  const first = legsOf(data)[0]?.fep;
  const env = data.environment ?? data.md?.environment ?? data.md_validation?.environment ?? first?.environment;
  // what is not a measurement first, so that a list cut short never hides it
  const flags = [...allFlags(data)].sort((a, b) => Number(b.severity === "crit") - Number(a.severity === "crit"));
  const procedure = digestRows(data, lang === "zh");
  const title = "text-[14px] font-semibold text-ink";
  const limits = env?.gpu_limits;
  // the machine in rows short enough for one line each
  const machine: [string, ReactNode][] = env
    ? [
        ["GPU", env.gpu?.name ? <Verbatim key="gpu">{env.gpu.name}</Verbatim> : "n/a"],
        [t("驱动", "Driver"), env.gpu?.driver ?? "n/a"],
        [t("上限", "Limits"), limits ? [isNum(limits.power_limit_w) ? `${fixed(limits.power_limit_w, 0)} W` : null, isNum(limits.clock_max_graphics_mhz) ? `${t("核心", "core")} ${int(limits.clock_max_graphics_mhz)} MHz` : null].filter(Boolean).join(" · ") || t("没有给出", "none reported") : t("没有记录", "not recorded")],
        [t("频率锁定", "Clocks locked"), env.gpu_clocks_locked === true ? t("是", "yes") : env.gpu_clocks_locked === false ? t("否", "no") : t("没有记录", "not recorded")],
        ["CPU", env.cpu ? <Verbatim key="cpu">{env.cpu}</Verbatim> : "n/a"],
        [t("系统", "OS"), `${env.os ?? "n/a"}${env.wsl === true ? " · WSL2" : ""}`],
        ["OpenMM", env.openmm ?? "n/a"],
        [t("插件", "Plugin"), env.plugin ?? "n/a"],
        [t("精度", "Precision"), `${env.platform ?? "n/a"} · ${env.precision ?? "n/a"}`],
      ]
    : [];
  return (
    <div className="grid h-full grid-cols-[minmax(0,10fr)_minmax(0,13fr)_minmax(0,11fr)] items-stretch gap-4">
      <div className="panel min-h-0 overflow-hidden px-4 pb-3 pt-3">
        <h3 className={title}>{t("机器", "The machine")}</h3>
        {env ? (
          <KeyValues compact prose className="mt-1.5" rows={machine} />
        ) : (
          <p className="mt-2 text-[13px] text-ink-2">{t("结果文件里没有环境信息。", "No environment block in the result files.")}</p>
        )}
      </div>
      <div className="panel min-h-0 overflow-hidden px-4 pb-3 pt-3">
        <h3 className={title}>{t("这些数字是怎么测的", "How the numbers were taken")}</h3>
        {procedure.length ? <KeyValues compact prose className="mt-1.5" rows={procedure} /> : <p className="mt-2 text-[13px] text-ink-2">{t("做法是从结果文件里读出来的，而结果文件缺失。", "The procedure is read from the result files, which are missing.")}</p>}
      </div>
      <div className="flex min-h-0 flex-col gap-4">
        <div className="panel shrink-0 px-4 pb-2 pt-3">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h3 className={title}>{t("数据质量标记", "Data-quality flags")}</h3>
            {flags.length ? (
              // what the number counts is said: entries of the list below, of which so many are flagged runs of the MD benchmark with so many flags
              <Status kind="warn">
                {t(`${flags.length} 项`, `${flags.length} ${flags.length === 1 ? "entry" : "entries"}`)}
                {flaggedRunsWords(data.md) ? `${t("，其中 ", ", of them ")}${pick(flaggedRunsWords(data.md) as { zh: string; en: string }, lang)}` : ""}
              </Status>
            ) : (
              <Status kind="good">{t("没有标记", "no flag raised")}</Status>
            )}
          </div>
          {flags.length > 0 ? (
            <>
              {/* whole items only: each at most two lines, then a pointer to the report for the rest */}
              <FlagList flags={flags.slice(0, DIGEST_FLAGS)} link={false} clamp className="mt-1" />
              {flags.length > DIGEST_FLAGS && <p className="border-t border-rule py-1.5 text-[12px] font-semibold text-ink">{t(`另有 ${flags.length - DIGEST_FLAGS} 条，见报告第 01 节“数据质量”`, `+ ${flags.length - DIGEST_FLAGS} more in the report (section 01, Data quality)`)}</p>}
            </>
          ) : (
            <p className="py-2 text-[12.5px] text-ink-2">{t("每次运行都跑完了，没有一次记录下让数字不干净的情况。", "Every run finished and none recorded a condition under which a number is not clean.")}</p>
          )}
        </div>
        <div className="panel min-h-0 flex-1 overflow-hidden px-4 pb-3 pt-3">
          <h3 className={title}>{t("这些数字不能说明什么", "What the numbers do not show")}</h3>
          {/* the headings only, two columns: every caveat is on screen at any height of the stage; the report has the sentences */}
          <ul className="mt-2 grid grid-cols-2 gap-x-5 gap-y-1.5 text-[12px] leading-snug text-ink-2">
            {caveats(data, first)
              // the scene has room for six: what was not checked comes first, the report holds the rest
              .filter(([head]) => !/first use|One window length|JIT cache|Independent windows/.test(head))
              .slice(0, 6)
              .map(([head, text]) => (
                <li key={head} className="border-l-2 border-rule pl-2 font-medium text-ink" title={text}>
                  {(lang === "zh" ? caveatZh(head) : head).replace(/[.。]$/, "")}
                </li>
              ))}
          </ul>
        </div>
      </div>
    </div>
  );
}

export function Method({ data, ensemble, leg }: { data: Dashboard; ensemble: Ensemble; leg: Leg | null }) {
  const { t, lang } = useLang();
  const { md, md_validation: demo1 } = data;
  const legs = legsOf(data);
  const fep = leg?.fep ?? null;
  const env = data.environment ?? md?.environment ?? demo1?.environment ?? fep?.environment;
  const settings = md?.settings ?? {};
  const setting = (key: string, unit = ""): string => {
    const value = settings[key];
    return value === undefined || value === null ? "n/a" : `${String(value)}${unit}`;
  };
  const run = sortedSystems(md)
    .map((s) => s.runs?.[ensemble])
    .find(hasBothArms);
  const off: SimNotes = run?.off.notes ?? {};
  const on: SimNotes = run?.on.notes ?? {};
  const text = (value: unknown): string => (value === undefined || value === null ? "none" : String(value));
  const shared = (label: string, value: string) => ({ label, off: value, on: value });
  const every = (steps: string) => t(`每 ${steps} 步`, `every ${steps} steps`);
  const armRows = [
    { label: t("非键力", "Nonbonded force"), off: text(off.force), on: text(on.force) },
    { label: t("积分器", "Integrator"), off: text(off.integrator), on: text(on.integrator) },
    ...(ensemble === "npt" ? [{ label: t("恒压器", "Barostat"), off: text(off.barostat), on: text(on.barostat) }] : []),
    { label: t("精度", "Precision"), off: text(off.precision ?? env?.precision), on: text(on.precision ?? env?.precision) },
    { label: t("去除质心运动", "Centre-of-mass removal"), off: every(text(off.com_removal_every_steps ?? settings.com_removal_every_steps)), on: every(text(on.com_removal_every_steps ?? settings.com_removal_every_steps)) },
    shared(t("时间步长", "Time step"), setting("timestep_fs", " fs")),
    shared(t("非键截断", "Nonbonded cutoff"), setting("cutoff_nm", " nm")),
    shared(t("Ewald 误差容差", "Ewald error tolerance"), setting("ewald_tolerance")),
    shared(t("氢原子质量", "Hydrogen mass"), setting("hydrogen_mass_amu", " amu")),
    shared(t("约束容差", "Constraint tolerance"), setting("constraint_tolerance")),
    shared(t("温度 · 摩擦系数", "Temperature · friction"), `${setting("temperature_k", " K")} · ${setting("friction_per_ps", " /ps")}`),
    shared(t("压强 · 恒压器间隔", "Pressure · barostat interval"), `${setting("pressure_bar", " bar")} · ${every(setting("barostat_frequency"))}`),
    { ...shared(t("起始状态", "Starting state"), setting("start")), verbatim: typeof settings.start === "string" },
  ];
  // files of the measuring code that the recorded runs fingerprint differently: the data set is then a mix of code versions
  const mixed = mixedCode(data);
  const runs = recordedRuns(data);
  const legName = (entry: Leg) => (legs.length > 1 ? `demo3 · ${entry.id}` : "demo3");
  const recorded: [string, Environment | undefined, 1 | 2 | null, FepBlock | null][] = [
    ["demo1", demo1?.environment, demo1Format(demo1), null],
    ["demo2", md?.environment, mdFormat(md), null],
    ...(legs.length ? legs.map((entry): [string, Environment | undefined, 1 | 2 | null, FepBlock | null] => [legName(entry), entry.fep.environment, fepFormat(entry.fep), entry.fep]) : [["demo3", undefined, null, null] as [string, Environment | undefined, 1 | 2 | null, FepBlock | null]]),
  ];
  // one command per distinct text: the two legs of one demo3 run record the same command
  const commands: [string, unknown][] = [["demo1", demo1?.settings?.reproduce], ["demo2", settings.reproduce], ...legs.map((entry): [string, unknown] => [legName(entry), entry.fep.settings?.reproduce])];
  const reproduce = commands.filter((entry, index) => typeof entry[1] === "string" && commands.findIndex((other) => other[1] === entry[1]) === index);
  // a recorded command that carries options: the plain command of that demo does not reproduce this page's numbers
  const withOptions = (demo: string): string => {
    const given = runs.filter((entry) => entry.name.startsWith(demo)).map((entry) => entry.env?.command?.trim().split(/\s+/).slice(1).join(" ") ?? "");
    const options = given.find((text) => text.length > 0);
    return options ? `  (this page's run used other options: ${options}; the spelled-out command is below)` : "";
  };
  const flags = allFlags(data);
  // the thresholds behind the flags: the file's own where it records them, the contract's otherwise
  const disagree = threshold(settings, ["repeats_disagree_pct", "repeats_disagree"], CONTRACT.repeatsDisagreePct);
  const noisy = threshold(settings, ["noisy_spread_pct", "noisy"], CONTRACT.noisySpreadPct);
  const canary = threshold(settings, ["cpu_contention_ratio", "cpu_contention"], CONTRACT.cpuContentionRatio);
  const clock = threshold(settings, ["clock_mismatch_tolerance", "clock_mismatch"], CONTRACT.clockMismatch);
  const tolerance = isNum(settings.block_tolerance) ? `${+(settings.block_tolerance * 100).toFixed(2)} %` : "the tolerance";
  const mark = (value: { recorded: boolean }) => (value.recorded ? "" : "*");
  const anyUnrecorded = [disagree, noisy, canary, clock].some((value) => !value.recorded);

  return (
    <Section
      id="method"
      no="09"
      title={t("方法与出处", "Method and provenance")}
      lead={t(
        "判断上面这些数字、或者重新测一遍所需要的一切：机器、计时方法、两条路径的设置、命令，以及测量的边界。数字和阈值都取自结果文件；较长的说明保留英文，每块前面有一句中文概括。",
        "Everything needed to judge the numbers above or to take them again: the machine, the timing procedure, the settings of the two arms, the commands, and the limits of what was measured. Numbers and thresholds are read from the result files.",
      )}
    >
      {/* two columns of unequal blocks: provenance and flags on the left, the two timing procedures on the right */}
      <div className="grid gap-5 lg:grid-cols-2 lg:items-start">
        <div className="space-y-5">
          <Block title="Environment and code fingerprints" zhTitle="测量环境与代码指纹" zh="测量环境和每个测量脚本的 sha256 指纹，全部取自结果文件。">
            {env ? <KeyValues rows={environmentRows(env, lang === "zh")} /> : <p className="text-[13px] text-ink-2">{t("结果文件里没有环境信息。", "No environment block in the result files.")}</p>}
            <div className="label mt-4">{t("记录在案的各次运行", "Recorded runs")}</div>
            <KeyValues
              className="mt-1"
              rows={recorded.map(([name, e, format, block]) => [
                name,
                e
                  ? <Quoted quotes={[e.command]} text={`${e.date ?? t("没有日期", "date n/a")}${e.utc_offset ? ` (UTC${e.utc_offset})` : ""} · ${e.command ?? t("没有记录命令", "command not recorded")}${format === 1 ? t(" · 旧格式（数据契约 v2 之前）", " · OLDER FORMAT (before data contract v2)") : ""}${e.simulated ? t(" · 模拟运行", " · SIMULATED") : ""}${name === "demo2" && md?.incomplete ? t(" · 没有跑完（文件里还带着 incomplete 标记）", " · unfinished (the incomplete marker is still in the file)") : ""}${name === "demo2" && settings.quick === true ? t(" · 快速模式", " · QUICK MODE") : ""}${block?.stage && block.stage !== "complete" ? t(` · 没有跑完（阶段：${block.stage}）`, ` · unfinished (stage: ${block.stage})`) : ""}${block?.resumed ? t(" · 续跑", " · resumed") : ""}`} />
                  : t("没有结果文件", "no result file"),
              ])}
            />
            {/* a data set can be a mix: when the runs fingerprint a shared file differently, each run's fingerprints are listed and the mix is named */}
            {Object.keys(mixed).length > 0 && (
              <div className="mt-4 border-l-2 pl-3" style={{ borderColor: "var(--warn-ink)" }} data-mixed-code>
                <div className="label" style={{ color: "var(--ink)" }}>
                  {t("这些运行用的不是同一版代码", "These runs were not measured with one version of the code")}
                </div>
                <p className="mt-1 text-[12.5px] leading-snug text-ink-2">
                  {t(
                    `上面的“代码指纹”是其中一次运行的。${Object.keys(mixed).join("、")} 在各次运行里的指纹不同：`,
                    `The code fingerprint above is that of one run. ${Object.keys(mixed).join(", ")} ${Object.keys(mixed).length === 1 ? "has" : "have"} different fingerprints in different runs:`,
                  )}
                </p>
                <KeyValues
                  className="mt-1"
                  rows={runs.map((entry) => [entry.name, <span key={entry.name} className="break-all">{`${entry.env?.date?.slice(0, 16) ?? "n/a"} · ${Object.keys(mixed).map((file) => `${file} ${entry.env?.code?.[file] ?? "n/a"}`).join(" · ")}`}</span>])}
                />
              </div>
            )}
          </Block>

          <Block title="Data-quality flags and notes" zhTitle="数据质量标记与备注" zh="每一种标记的含义和阈值，以及这些结果文件里实际出现的标记。两条路径 GPU 频率不同是备注（运行在数字旁边记下的条件），不是标记。">
            <div data-english-prose>
            <KeyValues
              prose
              rows={[
                ["Disturbed", "another job used the GPU around a repeat (MD) or a window (FEP), even after it was taken again. A window that is disturbed in either arm is left out of the FEP comparison."],
                ["No quiet check", "nvidia-smi could not answer, so a foreign load is not ruled out (quiet_check_unavailable; disturbed = null)."],
                ["Repeats disagree", `the repeat medians of an arm span more than ${fixed(disagree.value, 0)} %${mark(disagree)} of their median.`],
                ["Noisy", `the timed blocks of one repeat spread by more than ${fixed(noisy.value, 0)} %${mark(noisy)}.`],
                ["Not stable", `the last two timed blocks of a repeat differ by more than ${tolerance} (stable = false).`],
                [
                  "CPU contention",
                  `the CPU canary before a repeat took more than ${fixed(canary.value, 1)}×${mark(canary)} the fastest canary of the process. The canary is a fixed pure-Python loop; one reading is the fastest of five loops run back to back (cupo_common.CPU_CANARY_LOOPS), so that a single preempted loop does not raise the flag.`,
                ],
                [
                  "Clock mismatch (a note)",
                  `the median GPU core clock of the two arms differs by more than ${fixed(clock.value * 100, 0)} %${mark(clock)}. demo2 records it under the notes of a run, not under its flags, and the run stays clean. An older file that lists it among the flags is read the same way.`,
                ],
                ["Not finite", "a potential energy (MD) or a reduced potential (FEP) was not a finite number. Such an arm or window is an error, not a result."],
                ["Unfinished", 'demo2 still carries its "incomplete" marker, or demo3 stopped at a stage other than "complete": the file does not hold the whole run.'],
                ["Wait budget", "the wait for a quiet GPU used up its budget, so voided measurements were no longer repeated (quiet_wait_budget_exhausted)."],
                ["Not a measurement", "a --quick run (control flow only), a --simulate run (stock OpenMM behind the plugin's names) or the synthetic sample."],
              ]}
            />
            {anyUnrecorded && <p className="mt-2 text-[12px] text-ink-3">* the value of the data contract; this result file does not record the threshold itself.</p>}
            <p className="mt-2 text-[12px] leading-snug text-ink-3">
              Throttling is not a data-quality flag: a throttle flag of nvidia-smi describes the state of the GPU under load, not a blemish of a measurement. It is shown with the clocks and the board power in section 03.
            </p>
            </div>
            <div className="mt-4 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 border-t border-rule pt-3">
              <span className="label">{t("这些结果文件里", "In these result files")}</span>
              {flags.length ? (
                <Status kind="warn">
                  {t(`下面列了 ${flags.length} 项`, `${flags.length} ${flags.length === 1 ? "entry" : "entries"} in the list below`)}
                  {flaggedRunsWords(md) ? `${t("；MD 基准里 ", "; in the MD benchmark ")}${pick(flaggedRunsWords(md) as { zh: string; en: string }, lang)}` : ""}
                </Status>
              ) : (
                <Status kind="good">{t("没有标记", "no flag raised")}</Status>
              )}
            </div>
            {flags.length > 0 && <FlagList flags={flags} className="mt-1" />}
          </Block>
        </div>

        <div className="space-y-5">
          <Block title="Benchmark discipline: MD (demo2)" zhTitle="基准测试的做法：MD（demo2）" zh="首次使用单独计时；预热之后有一个不计时的校准块；每次重复固定数目的计时块，每块结束先读能量再读时钟；两条路径按平衡的顺序交替；每次重复前后检查 GPU 是否空闲，被干扰的重测，等待有总预算；每个数字是所有计时块的中位数。">
            {md ? (
              <div data-english-prose>
                <KeyValues prose rows={mdProcedure(data)} />
              </div>
            ) : (
              <p className="text-[13px] text-ink-2">{t("计时的做法取自 demo2 结果文件的 settings，而这个文件缺失。", "The timing procedure is read from the settings block of the demo2 result file, which is missing.")}</p>
            )}
          </Block>

          <Block
            title={`Benchmark discipline: FEP (demo3${legs.length > 1 && leg ? `, ${leg.label.toLowerCase()}` : ""})`}
            zhTitle={`基准测试的做法：FEP（demo3${legs.length > 1 && leg ? `，${leg.labelBi.zh}` : ""}）`}
            zh="采样之前的开销（建立 Context、首次使用、第一次能量扫描）、动力学和能量重算分别计时；默认每条路径每支共用一个 Context；只用两条路径都干净的窗口做比较；持平窗口长度来自线性模型，是外推。"
          >
            {fep ? (
              <div data-english-prose>
                <KeyValues prose rows={fepProcedure(data, fep)} />
              </div>
            ) : (
              <p className="text-[13px] text-ink-2">{t("FEP 的计时做法取自 demo3 的结果文件，而这个文件缺失。", "The FEP timing procedure is read from the demo3 result file, which is missing.")}</p>
            )}
          </Block>
        </div>
      </div>

      <Block
        title={`Settings of the two arms, plain MD (demo1 and demo2), ${ensemble.toUpperCase()}`}
        zhTitle={`两条路径的设置，普通 MD（demo1 和 demo2），${ensemble.toUpperCase()}`}
        zh="这是普通 MD 的设置，不是 FEP 各支的（FEP 的方案在下面单独列出）。标了“不同”的行是唯一的差别（谁来算非键力、谁来积分），其余完全相同。"
      >
        {run ? (
          <div className="overflow-x-auto">
            <ArmTable rows={armRows} />
          </div>
        ) : (
          <p className="text-[13px] text-ink-2">{t(`${ensemble.toUpperCase()} 下没有可以读出设置的测量。`, `No measured run under ${ensemble.toUpperCase()} to read the settings from.`)}</p>
        )}
        {lang === "en" && (
          <p className="mt-3 text-[12.5px] leading-relaxed text-ink-2">
            These are the settings of plain MD (demo2; demo1 runs the same system builder), not of the FEP legs, whose protocol is listed below. Rows marked{" "}
            <span className="label border border-ink-3 px-1 py-0.5 text-ink">differs</span> are the experiment: the classes that compute the nonbonded force and take the step, as each arm recorded
            them when it built its Context. Every other row is identical in both arms.
          </p>
        )}
      </Block>

      {/* the protocol of the FEP legs, read only from their result files: another temperature and another hydrogen mass than plain MD */}
      {legs.length > 0 && (
        <Block title="FEP protocol, per leg (demo3)" zhTitle="FEP 方案，逐支列出（demo3）" zh="每一行都取自那一支的结果文件；文件里没有的键写“没有记录”。两条路径（OFF 和 ON）用同一套方案。">
          <div className="grid gap-x-8 gap-y-4 lg:grid-cols-2" data-fep-protocol-block>
            {legs.map((entry) => (
              <div key={entry.id} className="min-w-0">
                <div className="label mb-1">{pick(entry.labelBi, lang)}</div>
                <KeyValues
                  prose
                  rows={fepProtocol(entry.fep).map((row) => [pick(row.label, lang), row.verbatim ? <Verbatim key={row.key}>{pick(row.value, lang)}</Verbatim> : pick(row.value, lang)])}
                />
              </div>
            ))}
          </div>
          {lang === "en" && <p className="mt-3 text-[12.5px] leading-relaxed text-ink-2">Every row is read from the result file of its leg; a key the file does not carry reads "not recorded". Both arms (OFF and ON) run the same protocol.</p>}
        </Block>
      )}

      <div className="grid gap-5 lg:grid-cols-2">
        <Block title="Reproduce" zhTitle="复现" zh="在 WSL 里、项目目录下执行；下面还列出了产生本页数字的完整命令，可以一键复制。">
          {/*
            The plain commands run each demo with its defaults. Whether the run on this page did so is
            read from the command it recorded (environment.command): a run that was given options says
            so on its line, because the plain command then reproduces other numbers.
          */}
          <Command>
            {[
              "# inside WSL, in the project directory",
              "bash in_env.sh python check_env.py          # self-test",
              `bash in_env.sh python demo1_simple_md.py    # same physics, section 05${withOptions("demo1")}`,
              `bash in_env.sh python demo2_md_on_off.py    # throughput, scaling, accuracy: sections 01-04${withOptions("demo2")}`,
              `bash in_env.sh python demo3_fep_on_off.py   # binding free energy, legs, time to solution: sections 06-08${withOptions("demo3")}`,
              "bash viz/on_off_dashboard/build.sh          # this page",
            ].join("\n")}
          </Command>
          {reproduce
            .filter((entry): entry is [string, string] => typeof entry[1] === "string")
            .map(([name, command]) => (
              <div key={name}>
                <div className="label mb-1.5 mt-4">{t(`本页的 ${name} 运行，每个选项都写出来`, `The ${name} run on this page, with every option spelled out`)}</div>
                <Command>{command}</Command>
              </div>
            ))}
          <p className="mt-3 text-[12.5px] leading-relaxed text-ink-2" data-english-prose>
            in_env.sh activates the project's conda environment. The commands that produced the numbers on this page are listed under Recorded runs; home directories in them are written as "~". All
            three demos run on the real GPU with the real plugin; a banner at the top of the page says so if a result came from simulation mode instead.
          </p>
        </Block>

        <Block title="Caveats: what these numbers do not show" zhTitle="边界：这些数字不能说明什么" zh={`一块 GPU、${env?.gpu_clocks_locked === true ? "频率已锁定" : env?.gpu_clocks_locked === false ? "频率没有锁定" : "频率是否锁定没有记录"}、一条边、很短的窗口、没有副本交换${env?.wsl === true ? "、WSL2 而不是原生 Linux" : ""}；以及许可证第 2.12 条：未经 NVIDIA 事先书面许可，不得向第三方分发或披露它的性能、基准、精度或功能数据。`}>
          <ul className="space-y-2.5 text-[12.5px] leading-relaxed text-ink-2">
            {caveats(data, fep).map(([head, body]) => {
              const bodyZh = lang === "zh" ? caveatBodyZh(head, data) : null;
              return (
                <li key={head} data-caveat={head.replace(/[^a-z]+/gi, "-").toLowerCase()}>
                  <strong className="font-semibold text-ink">{lang === "zh" ? caveatZh(head) : head}</strong> {bodyZh ? <Quoted text={bodyZh} quotes={offArmCaveat(data)?.quotes} /> : <span data-english-prose>{body}</span>}
                </li>
              );
            })}
          </ul>
          <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 border-t border-rule pt-3">
            <Status kind={data.source !== "measured" || flags.length ? "warn" : "good"}>
              {data.source !== "measured"
                ? t("样例数据，不是测量结果", "sample data, not a measurement")
                : flags.length
                  ? `${t("实测数据", "measured data")}${flaggedRunsWords(md) ? `${t("：MD 基准里 ", ": in the MD benchmark ")}${pick(flaggedRunsWords(md) as { zh: string; en: string }, lang)}` : ""}${t(`；数据质量列表共 ${flags.length} 项`, `; ${flags.length} ${flags.length === 1 ? "entry" : "entries"} in the data-quality list`)}`
                  : t("实测数据，没有数据质量标记", "measured data, no data-quality flag")}
            </Status>
            <Status kind="none">
              {t("页面生成于", "page generated")} {data.generated ?? "n/a"}
            </Status>
          </div>
        </Block>
      </div>
    </Section>
  );
}
