/**
 * 07 FEP, leg by leg: the evidence behind the binding free energy, for the leg on show.
 * Order: the Hamiltonian check at every lambda state against its limits; the free energy of the
 * leg with both arms and its profile along lambda; throughput per window with the speedup of
 * every window pair; which windows the comparison uses and how many decorrelated samples each
 * gave; MBAR overlap; forward / reverse convergence on a robust axis; what the timings show, in
 * plain words. The binding summary is section 06 (FepBinding.tsx), the time to solution section
 * 08 (FepTime.tsx).
 *
 * The timing comparison rests on the windows that are clean and finite in both arms; the ones
 * demo3 left out are named wherever a number depends on them. Every sentence about performance
 * states a number of the result file. None explains why a number is what it is: the result file
 * does not carry a cause.
 */
import type { ReactNode } from "react";

import { Figure, TipFlags, TipGrid, TipRow, TipTitle } from "@/components/chart/Figure";
import type { TableSpec } from "@/components/chart/Figure";
import { HeatScale, Heatmap } from "@/components/chart/Heatmap";
import { IntervalPlot } from "@/components/chart/IntervalPlot";
import { LineChart } from "@/components/chart/LineChart";
import { pick, useLang } from "@/i18n";
import { ARMS, COLOR, HAMILTONIAN_LIMITS, edgeText, minMax, systemName } from "@/lib/derive";
import type { Leg } from "@/lib/derive";
import { breakEvenWords, contextWords, measuredRatio, timeModel } from "@/lib/fepTime";
import type { TimeModel } from "@/lib/fepTime";
import { duration, finite, fixed, int, isNum, nsPerDay, sci, signed, simLength, times } from "@/lib/format";
import { fepFlags, windowBlemish } from "@/lib/quality";
import { median, robustDomain } from "@/lib/scale";
import type { ArmKey, FepBlock, FepEngine, FepWindow, HamiltonianEntry, MdBlock, Num } from "@/lib/types";
import { Empty, FlagList, FlagTag, LegSwitch, Section, Status, Verbatim } from "./kit";
import { convolutionText } from "./Throughput";

const KCAL = "kcal/mol";
const RUN = "bash in_env.sh python demo3_fep_on_off.py";

/** "3.42 ± 0.11" */
function pm(value: Num, sigma: Num, digits = 2): string {
  return isNum(value) ? `${fixed(value, digits)} ± ${fixed(sigma, digits)}` : "n/a";
}

/** The arms that actually have a result in this file. */
function armsOf(fep: FepBlock) {
  return ARMS.filter((a) => fep.engines?.[a.key]);
}

function FreeEnergy({ fep }: { fep: FepBlock }) {
  const { t } = useLang();
  const arms = armsOf(fep);
  const cmp = fep.comparison ?? {};
  const sigma = cmp.dg_combined_sigma_kcal_mol;
  const difference = cmp.dg_difference_kcal_mol;
  const notes = arms.filter((a) => fep.engines?.[a.key]?.note);
  const table: TableSpec = {
    head: ["", `ΔG, ${KCAL}`, t("标准误", "Std. error"), t("全部样本的 ΔG", "All samples ΔG"), t("全部样本的误差", "All samples error")],
    rows: [
      ...arms.map((a) => {
        const e = fep.engines?.[a.key];
        return [a.long, fixed(e?.dg_kcal_mol, 3), fixed(e?.ddg_kcal_mol, 3), fixed(e?.dg_all_samples_kcal_mol, 3), fixed(e?.ddg_all_samples_kcal_mol, 3)];
      }),
      ["ON − OFF", signed(difference, 3), fixed(sigma, 3), "", ""],
    ],
  };
  return (
    <Figure
      title={t("这一支的自由能，两条路径", "Free energy of the leg, both arms")}
      noteZh={
        <span className="flex flex-col gap-1.5">
          <span>
            {isNum(difference) && isNum(sigma) && sigma > 0 ? (
              <>
                两条路径本应采样同一个哈密顿量，差值应当与零相容：这里是 <strong className="font-semibold text-ink">{fixed(Math.abs(difference) / sigma, 1)} 个合并标准误</strong>。窗口这么短时，误差本身也定不准。
              </>
            ) : (
              "要算差值，两条路径都得有有限的自由能。"
            )}
          </span>
          {notes.map((a) => (
            <Status key={a.key} kind="warn">
              {a.label}: <Verbatim>{fep.engines?.[a.key]?.note}</Verbatim>
            </Status>
          ))}
        </span>
      }
      subtitle={t(
        `由去相关样本得到的 MBAR 估计，${KCAL}。粗条：一个标准误；细线：两个。下图：差值，背景带是一个和两个合并标准误`,
        `MBAR estimate from decorrelated samples, ${KCAL}. Thick bar: one standard error; thin line: two. Lower plot: the difference over bands of one and two combined standard errors`,
      )}
      table={table}
      note={
        <span className="flex flex-col gap-1.5">
          <span>
            {isNum(difference) && isNum(sigma) && sigma > 0 ? (
              <>
                The two arms are meant to sample the same Hamiltonian, so their difference should be compatible with zero: here it is{" "}
                <strong className="font-semibold text-ink">{fixed(Math.abs(difference) / sigma, 1)} combined standard errors</strong>. With windows this short the error
                itself is poorly determined.
              </>
            ) : (
              "The difference needs a finite free energy from both arms."
            )}
          </span>
          {notes.map((a) => (
            <Status key={a.key} kind="warn">
              {a.label}: <Verbatim>{fep.engines?.[a.key]?.note}</Verbatim>
            </Status>
          ))}
        </span>
      }
    >
      {(width) => (
        <div className="space-y-3">
          <IntervalPlot
            width={width}
            xTitle={`ΔG, ${KCAL}`}
            format={(v) => fixed(v, 2)}
            rows={arms.map((a) => {
              const e = fep.engines?.[a.key];
              return {
                key: a.key,
                label: a.label,
                color: a.color,
                value: e?.dg_kcal_mol,
                sigma: e?.ddg_kcal_mol,
                text: isNum(e?.dg_kcal_mol) ? pm(e?.dg_kcal_mol, e?.ddg_kcal_mol) : t("没有估计", "no estimate"),
                tip: (
                  <>
                    <TipTitle>{a.long}</TipTitle>
                    <TipRow color={a.color} value={`${pm(e?.dg_kcal_mol, e?.ddg_kcal_mol, 3)} ${KCAL}`} label={t("去相关样本", "decorrelated samples")} />
                    <TipRow value={`${pm(e?.dg_all_samples_kcal_mol, e?.ddg_all_samples_kcal_mol, 3)} ${KCAL}`} label={t("全部样本（误差偏小）", "all samples (error too small)")} />
                    {e?.note && (
                      <div className="mt-1 max-w-[260px]">
                        <Verbatim>{e.note}</Verbatim>
                      </div>
                    )}
                  </>
                ),
              };
            })}
          />
          {isNum(difference) && isNum(sigma) && (
            <IntervalPlot
              width={width}
              xTitle={`ΔG(ON) − ΔG(OFF), ${KCAL}`}
              format={(v) => signed(v, 2)}
              zeroLine
              symmetric
              bands={[
                { low: -2 * sigma, high: 2 * sigma },
                { low: -sigma, high: sigma },
              ]}
              rows={[
                {
                  key: "difference",
                  label: "Δ",
                  color: COLOR.ink,
                  value: difference,
                  text: `${signed(difference, 2)} ${KCAL}`,
                  tip: (
                    <>
                      <TipTitle>{t("ON 减 OFF", "ON minus OFF")}</TipTitle>
                      <TipRow color={COLOR.ink} value={`${signed(difference, 3)} ${KCAL}`} label={t("两个估计之差", "difference of the two estimates")} />
                      <TipRow value={`${fixed(sigma, 3)} ${KCAL}`} label={t("合并标准误", "combined standard error")} />
                    </>
                  ),
                },
              ]}
            />
          )}
        </div>
      )}
    </Figure>
  );
}

function Profile({ fep }: { fep: FepBlock }) {
  const { t } = useLang();
  const arms = armsOf(fep).filter((a) => fep.engines?.[a.key]?.free_energy_profile?.length);
  if (!arms.length) return <Empty what={t("这个结果文件里没有自由能剖面。", "No free-energy profile in this result file.")} command={RUN} />;
  const profile = (key: ArmKey) => fep.engines?.[key]?.free_energy_profile ?? [];
  const lambdas = profile(arms[0].key).map((p) => p.lambda);
  const table: TableSpec = {
    head: ["λ", ...arms.flatMap((a) => [`${a.label} ΔG, ${KCAL}`, t(`${a.label} 标准误`, `${a.label} std. error`)])],
    rows: lambdas.map((lambda, i) => [fixed(lambda, 2), ...arms.flatMap((a) => [fixed(profile(a.key)[i]?.dg_kcal_mol, 3), fixed(profile(a.key)[i]?.ddg_kcal_mol, 3)])]),
  };
  return (
    <Figure
      title={t("沿 λ 的自由能剖面", "Free-energy profile along lambda")}
      subtitle={t(`从 λ = 0 的态到每个 λ 态的 ΔG，${KCAL}；色带是一个标准误`, `ΔG from state 0 to each lambda state, ${KCAL}; the band is one standard error`)}
      legend={arms.map((a) => ({ label: a.long, color: a.color, shape: "line" as const }))}
      table={table}
    >
      {(width) => (
        <LineChart
          width={width}
          height={250}
          series={arms.map((a) => {
            const p = profile(a.key);
            return {
              key: a.key,
              label: a.label,
              color: a.color,
              x: p.map((v) => v.lambda),
              y: p.map((v) => v.dg_kcal_mol),
              lo: p.map((v) => (isNum(v.dg_kcal_mol) && isNum(v.ddg_kcal_mol) ? v.dg_kcal_mol - v.ddg_kcal_mol : null)),
              hi: p.map((v) => (isNum(v.dg_kcal_mol) && isNum(v.ddg_kcal_mol) ? v.dg_kcal_mol + v.ddg_kcal_mol : null)),
              marker: "dot" as const,
            };
          })}
          xDomain={[0, 1]}
          xTicks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
          xTitle="λ"
          yTitle={t(`从 λ 0 起的 ΔG，${KCAL}`, `ΔG from lambda 0, ${KCAL}`)}
          ariaLabel={t("两条路径从 λ 0 到每个 λ 态的自由能", "Free energy from lambda 0 to each lambda state for both arms")}
          renderTip={(x) => {
            const i = lambdas.findIndex((l) => l === x);
            return (
              <>
                <TipTitle>λ {fixed(x, 2)}</TipTitle>
                {arms.map((a) => (
                  <TipRow key={a.key} color={a.color} value={`${pm(profile(a.key)[i]?.dg_kcal_mol, profile(a.key)[i]?.ddg_kcal_mol, 3)} ${KCAL}`} label={a.label} />
                ))}
              </>
            );
          }}
        />
      )}
    </Figure>
  );
}

/** The throughput of a window's dynamics: the median over its timed chunks when the file has it, else the whole window. */
function windowRate(w: FepWindow | undefined): Num {
  return isNum(w?.ns_per_day_p50) ? w.ns_per_day_p50 : w?.ns_per_day;
}

function WindowThroughput({ fep, model, partial = false }: { fep: FepBlock; model: TimeModel | null; partial?: boolean }) {
  const { t, lang } = useLang();
  const shared = (w: FepWindow | undefined) => (w?.disturbed === true ? t("是", "yes") : w?.disturbed === false ? t("否", "no") : w?.disturbed === null ? t("未知", "unknown") : "n/a");
  const arms = armsOf(fep).filter((a) => fep.engines?.[a.key]?.windows?.length);
  if (!arms.length) return <Empty what={t("这个结果文件里没有逐窗口的计时。", "No per-window timing in this result file.")} command={RUN} />;
  const windows = (key: ArmKey) => fep.engines?.[key]?.windows ?? [];
  const all = arms.flatMap((a) => windows(a.key));
  const disturbedKnown = all.some((w) => typeof w.disturbed === "boolean" || w.disturbed === null);
  const blemished = arms.map((a) => ({ arm: a, count: windows(a.key).filter((w) => windowBlemish(w) !== null).length, of: windows(a.key).length })).filter((d) => d.count > 0);
  const resampled = all.filter((w) => isNum(w.attempts) && w.attempts > 1 && w.disturbed !== true).length;
  const chunked = all.some((w) => isNum(w.dynamics_ms_per_step_p50));
  const split = all.some((w) => isNum(w.first_use_s));
  const convolved = windows("on").some((w) => w.plugin_convolution);
  // the arm with the most windows gives the rows (an unfinished run can hold one window more of OFF than of ON)
  const longest = arms.reduce((a, b) => (windows(a.key).length >= windows(b.key).length ? a : b));
  const at = (key: ArmKey, lambda: Num) => windows(key).find((w) => w.lambda === lambda);
  // the speedup of the dynamics of every window pair the comparison uses: OFF time ÷ ON time
  const cmp = fep.comparison;
  const used = model ? model.off.each.filter((w) => w.excluded === null).map((w) => w.index) : [];
  const recorded = Array.isArray(cmp?.dynamics_speedup_per_window) && cmp.dynamics_speedup_per_window.length === used.length ? cmp.dynamics_speedup_per_window : null;
  const pairRatio = (index: number, position: number): Num => {
    if (recorded) return recorded[position];
    const [o, n] = [windows("off")[index]?.dynamics_s, windows("on")[index]?.dynamics_s];
    return isNum(o) && isNum(n) && n > 0 ? o / n : null;
  };
  const ratios = used.map((index, position) => ({ lambda: windows("off")[index]?.lambda ?? windows("on")[index]?.lambda, value: pairRatio(index, position) }));
  const ratioSpan = minMax(ratios.map((r) => r.value));
  const ratioMedian = cmp?.dynamics_speedup_per_window_median ?? median(ratios.map((r) => r.value));
  const table: TableSpec = {
    head: [
      "λ",
      ...arms.flatMap((a) => [
        `${a.label} ns/day${chunked ? t("，各段的中位数", ", chunk median") : ""}`,
        ...(chunked ? [`${a.label} ms/step p05 / p50 / p95`, t(`${a.label} 计时段数`, `${a.label} chunks`)] : []),
        ...(split ? [`${a.label} Context, s`, t(`${a.label} 首次使用，s`, `${a.label} first use, s`), t(`${a.label} 预热 + 热身，s`, `${a.label} warm-up + thermal, s`)] : []),
        t(`${a.label} 准备，s`, `${a.label} set-up, s`),
        t(`${a.label} 动力学，s`, `${a.label} dynamics, s`),
        t(`${a.label} 能量重算，s`, `${a.label} energy, s`),
        t(`${a.label} 每次能量扫描，ms`, `${a.label} ms per sweep`),
        t(`${a.label} GPU 被占用`, `${a.label} GPU shared`),
        t(`${a.label} 采样次数`, `${a.label} times sampled`),
        ...(a.key === "on" && convolved ? [t("ON 插件选的卷积方式", "ON plugin convolution picked")] : []),
      ]),
      t("动力学，OFF ÷ ON", "Dynamics, OFF ÷ ON"),
    ],
    rows: windows(longest.key).map((row, index) => [
      fixed(row.lambda, 2),
      ...arms.flatMap((a) => {
        const w = at(a.key, row.lambda);
        return [
          nsPerDay(windowRate(w)),
          ...(chunked ? [`${fixed(w?.dynamics_ms_per_step_p05, 3)} / ${fixed(w?.dynamics_ms_per_step_p50, 3)} / ${fixed(w?.dynamics_ms_per_step_p95, 3)}`, int(w?.n_chunks)] : []),
          ...(split ? [fixed(w?.context_s, 2), fixed(w?.first_use_s, 2), isNum(w?.warmup_s) ? fixed(w.warmup_s + (w.thermal_warmup_s ?? 0), 2) : "n/a"] : []),
          fixed(w?.setup_s, 1),
          fixed(w?.dynamics_s, 2),
          fixed(w?.energy_s, 2),
          fixed(w?.energy_ms_per_sweep, 2),
          shared(w),
          int(w?.attempts),
          ...(a.key === "on" && convolved ? [convolutionText(w?.plugin_convolution, lang === "zh")] : []),
        ];
      }),
      used.includes(index) ? fixed(pairRatio(index, used.indexOf(index)), 2) : model ? t("剔除", "left out") : "n/a",
    ]),
  };
  return (
    <Figure
      title={partial ? t("每个 λ 窗口的吞吐量（已完成的窗口）", "Throughput per lambda window, windows finished so far") : t("每个 λ 窗口的吞吐量和加速比", "Throughput and speedup per lambda window")}
      noteZh={
        <span className="flex flex-col items-start gap-1.5">
          {ratioSpan && (
            <span>
              {listedUse(fep, model, "zh")}的 {ratios.length} 对窗口的动力学：OFF ÷ ON 在 <strong className="font-semibold text-ink">{times(ratioSpan[0])}</strong> 和{" "}
              <strong className="font-semibold text-ink">{times(ratioSpan[1])}</strong> 之间，中位数 {times(ratioMedian)}。这是 {ratios.length} 个值里最小和最大的，不是分位数。
            </span>
          )}
          {disturbedKnown &&
            (blemished.length ? (
              <FlagTag>带标记的窗口：{blemished.map((d) => `${d.arm.label} ${d.of} 个里的 ${d.count} 个`).join("，")}（GPU 被别的任务占用、没有空闲检查，或者不是有限值）：它们的计时不干净</FlagTag>
            ) : (
              <Status kind="good">没有窗口是在 GPU 被别的任务占用时采样的</Status>
            ))}
          {resampled > 0 && <Status kind="none">有 {resampled} 个窗口在一次被打扰的尝试之后重新采样；保留的那次是干净的</Status>}
        </span>
      }
      subtitle={t(
        `两次能量扫描之间的动力学的 ns/day${chunked ? "（一个窗口各计时段的中位数）" : ""}，每个窗口一个点；下面是同一段动力学的 OFF ÷ ON，每对窗口一个点`,
        `ns/day of the dynamics between two energy sweeps${chunked ? " (median over the timed chunks of a window)" : ""}, one point per window; below it the same dynamics as OFF ÷ ON of every window pair`,
      )}
      legend={[
        ...arms.map((a) => ({ label: a.long, color: a.color, shape: "line" as const })),
        ...(ratios.length ? [{ label: t("动力学，OFF 用时 ÷ ON 用时，每对窗口", "dynamics, OFF time ÷ ON time, per window pair"), color: COLOR.ink, shape: "dot" as const }] : []),
        ...(blemished.length ? [{ label: t("带标记的窗口（空心）：不计入比较", "window flagged (hollow mark): not in the comparison"), color: COLOR.muted, shape: "ring" as const }] : []),
      ]}
      table={table}
      note={
        <span className="flex flex-col items-start gap-1.5">
          {ratioSpan && (
            <span>
              Dynamics of the {ratios.length} window pairs {listedUse(fep, model)}: OFF ÷ ON between <strong className="font-semibold text-ink">{times(ratioSpan[0])}</strong> and{" "}
              <strong className="font-semibold text-ink">{times(ratioSpan[1])}</strong>, median {times(ratioMedian)}. These are the smallest and the largest of {ratios.length} values, not percentiles.
            </span>
          )}
          {disturbedKnown &&
            (blemished.length ? (
              <FlagTag>flagged windows: {blemished.map((d) => `${d.arm.label} ${d.count} of ${d.of}`).join(", ")} (GPU shared with another job, no quiet-GPU check, or not finite): their timings are not clean</FlagTag>
            ) : (
              <Status kind="good">no window was sampled while another job used the GPU</Status>
            ))}
          {resampled > 0 && (
            <Status kind="none">
              {resampled} {resampled === 1 ? "window was" : "windows were"} sampled again after a disturbed attempt; the kept attempt is clean
            </Status>
          )}
        </span>
      }
    >
      {(width) => (
        <div className="space-y-1">
          <LineChart
            width={width}
            height={230}
            series={arms.map((a) => ({
              key: a.key,
              label: a.label,
              color: a.color,
              x: windows(a.key).map((w) => w.lambda),
              y: windows(a.key).map(windowRate),
              marker: "dot" as const,
              hollow: windows(a.key).map((w) => windowBlemish(w) !== null),
              warn: windows(a.key).map((w) => windowBlemish(w, lang)),
            }))}
            xDomain={[0, 1]}
            xTicks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
            yZero
            xTitle="λ"
            yTitle="ns/day"
            yFormat={(v) => int(v)}
            ariaLabel={t("两条路径每个 λ 窗口的吞吐量", "Throughput of each lambda window for both arms")}
            renderTip={(x) => (
              <>
                <TipTitle>{t(`λ ${fixed(x, 2)} 的窗口`, `window at lambda ${fixed(x, 2)}`)}</TipTitle>
                <TipGrid
                  head={arms.map((a) => ({ label: a.label, color: a.color }))}
                  rows={[
                    [chunked ? t("ns/day，各段的中位数", "ns/day, median of the chunks") : "ns/day", ...arms.map((a) => nsPerDay(windowRate(at(a.key, x))))],
                    ...(chunked
                      ? [
                          ["ms/step p05 · p50 · p95", ...arms.map((a) => `${fixed(at(a.key, x)?.dynamics_ms_per_step_p05, 3)} · ${fixed(at(a.key, x)?.dynamics_ms_per_step_p50, 3)} · ${fixed(at(a.key, x)?.dynamics_ms_per_step_p95, 3)}`)] as [string, ...string[]],
                          [t("计时段数", "timed chunks"), ...arms.map((a) => int(at(a.key, x)?.n_chunks))] as [string, ...string[]],
                        ]
                      : []),
                    ...(split
                      ? [
                          [t("建立 Context，s", "building the Context, s"), ...arms.map((a) => fixed(at(a.key, x)?.context_s, 2))] as [string, ...string[]],
                          [t("首次使用，s", "first use, s"), ...arms.map((a) => fixed(at(a.key, x)?.first_use_s, 2))] as [string, ...string[]],
                        ]
                      : []),
                    [t("准备合计，s", "set-up in all, s"), ...arms.map((a) => fixed(at(a.key, x)?.setup_s, 1))],
                    [t("动力学，s", "dynamics, s"), ...arms.map((a) => fixed(at(a.key, x)?.dynamics_s, 2))],
                    [t("能量重算，s", "energy re-evaluation, s"), ...arms.map((a) => fixed(at(a.key, x)?.energy_s, 2))],
                    [t("每次能量扫描，ms", "ms per energy sweep"), ...arms.map((a) => fixed(at(a.key, x)?.energy_ms_per_sweep, 2))],
                    [t("样本数", "samples"), ...arms.map((a) => int(at(a.key, x)?.n_samples))],
                    ...(disturbedKnown ? [[t("GPU 被别的任务占用", "GPU shared with another job"), ...arms.map((a) => shared(at(a.key, x)))] as [string, ...string[]]] : []),
                    ...(all.some((w) => isNum(w.attempts)) ? [[t("采样次数", "times sampled"), ...arms.map((a) => int(at(a.key, x)?.attempts))] as [string, ...string[]]] : []),
                  ]}
                />
                <TipFlags flags={arms.map((a) => (windowBlemish(at(a.key, x)) ? `${a.label}: ${windowBlemish(at(a.key, x), lang)}` : null)).filter((f): f is string => f !== null)} />
              </>
            )}
          />
          {ratios.length > 0 && ratioSpan && (
            <LineChart
              width={width}
              height={170}
              series={[{ key: "ratio", label: "OFF ÷ ON", color: COLOR.ink, x: ratios.map((r) => r.lambda), y: ratios.map((r) => r.value), marker: "dot" as const }]}
              xDomain={[0, 1]}
              xTicks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
              yDomain={[Math.min(1, ratioSpan[0]) * 0.96, Math.max(1, ratioSpan[1]) * 1.04]}
              xTitle="λ"
              yTitle={t("动力学，OFF 用时 ÷ ON 用时", "dynamics, OFF time ÷ ON time")}
              yFormat={(v) => `${fixed(v, 2)}×`}
              refLines={[...(isNum(ratioMedian) ? [{ y: ratioMedian, label: t(`中位数 ${times(ratioMedian)}`, `median ${times(ratioMedian)}`), side: "right" as const }] : []), ...(ratioSpan[0] < 1.15 ? [{ y: 1, label: t("1× 持平", "1× parity") }] : [])]}
              ariaLabel={t("比较用到的每对窗口的动力学加速比", "Speedup of the dynamics of every window pair used in the comparison")}
              renderTip={(x) => (
                <>
                  <TipTitle>{t(`λ ${fixed(x, 2)} 的一对窗口`, `window pair at lambda ${fixed(x, 2)}`)}</TipTitle>
                  <TipRow color={COLOR.ink} value={times(ratios.find((r) => r.lambda === x)?.value)} label={t("动力学，OFF 用时 ÷ ON 用时", "dynamics, OFF time ÷ ON time")} />
                </>
              )}
            />
          )}
        </div>
      )}
    </Figure>
  );
}

/** "used in the comparison (N of M; λ x left out: arm: reason)": which windows a figure is about. */
function listedUse(fep: FepBlock, model: TimeModel | null, lang: "zh" | "en" = "en"): string {
  if (!model) return "";
  // the reason is the one the result file gives, word for word
  if (lang === "zh") {
    const out = model.excluded.map((e) => `λ ${e.lambda ?? e.index} 被剔除：${e.reason}`).join("；");
    return `比较用到（${int(fep.n_windows)} 对里的 ${model.off.used} 对${out ? `；${out}` : ""}）`;
  }
  const out = model.excluded.map((e) => `λ ${e.lambda ?? e.index} left out: ${e.reason}`).join("; ");
  return `used in the comparison (${model.off.used} of ${int(fep.n_windows)}${out ? `; ${out}` : ""})`;
}

/** What the timings show, in plain words. Every sentence states a number of the result file; none gives a reason. */
function Reading({ fep, md, model }: { fep: FepBlock; md: MdBlock | null | undefined; model: TimeModel | null }) {
  const { t, lang } = useLang();
  const zh = lang === "zh";
  const cmp = fep.comparison;
  const on = fep.engines?.on;
  const off = fep.engines?.off;
  if (!cmp || !on || !off || !isNum(cmp.dynamics_speedup)) return null;
  const reference = cmp.plain_md_npt_speedup_reference;
  const referenceSystem = md?.systems?.find((s) => s.name === reference?.system);
  // the plain-MD system is named as the rest of the page names it, not by the id of the result file
  const referenceName = referenceSystem ? systemName(referenceSystem, lang) : (reference?.system ?? "");
  const mdReplays = referenceSystem?.runs?.npt?.on?.wholeStepGraphReplayCount;
  const sweep = (e: FepEngine) => median((e.windows ?? []).map((w) => w.energy_ms_per_sweep));
  const share = (part: Num, whole: Num) => (isNum(part) && isNum(whole) && whole > 0 ? (part / whole) * 100 : null);
  const energyRatio = cmp.energy_sweep_ratio_off_over_on;
  const stockIntegrators = (on.integrators ?? []).filter((name) => !name.startsWith("nv."));
  const firstUse = (key: ArmKey) => model?.[key].oneOffParts.find((p) => p.key === "first_use_s")?.seconds;
  const items: { key: string; body: ReactNode }[] = [];
  items.push({
    key: "dynamics",
    body: zh ? (
      <>
        <strong>动力学。</strong>
        {model ? `两次采样之间的 MD，每个窗口 OFF 用了 ${duration(model.off.dynamics)}，ON 用了 ${duration(model.on.dynamics)}：` : ""}OFF ÷ ON = <strong>{times(cmp.dynamics_speedup)}</strong>
        {isNum(cmp.dynamics_speedup_per_window_min) && isNum(cmp.dynamics_speedup_per_window_max) && (
          <>
            （用到的窗口合计）；单对窗口在 {times(cmp.dynamics_speedup_per_window_min)} 和 {times(cmp.dynamics_speedup_per_window_max)} 之间
          </>
        )}
        {isNum(off.ns_per_day_median) && isNum(on.ns_per_day_median) && (
          <>
            （各窗口的中位数：{nsPerDay(off.ns_per_day_median)} 对 {nsPerDay(on.ns_per_day_median)} ns/day）
          </>
        )}
        。
      </>
    ) : (
      <>
        <strong>Dynamics.</strong> {model ? `The MD between samples took ${duration(model.off.dynamics)} per window with OFF and ${duration(model.on.dynamics)} with ON: ` : ""}OFF ÷ ON ={" "}
        <strong>{times(cmp.dynamics_speedup)}</strong>
        {isNum(cmp.dynamics_speedup_per_window_min) && isNum(cmp.dynamics_speedup_per_window_max) && (
          <>
            {" "}
            over the windows used; the single window pairs lie between {times(cmp.dynamics_speedup_per_window_min)} and {times(cmp.dynamics_speedup_per_window_max)}
          </>
        )}
        {isNum(off.ns_per_day_median) && isNum(on.ns_per_day_median) && (
          <>
            {" "}
            (median over the windows: {nsPerDay(off.ns_per_day_median)} against {nsPerDay(on.ns_per_day_median)} ns/day)
          </>
        )}
        .
      </>
    ),
  });
  if (isNum(energyRatio)) {
    items.push({
      key: "energy",
      body: zh ? (
        <>
          <strong>能量重算。</strong>把一个样本在全部 {int(fep.n_windows)} 个 λ 态上重算一遍，OFF 用了 {fixed(sweep(off), 2)} ms，ON 用了 {fixed(sweep(on), 2)} ms（各窗口的中位数）。OFF ÷ ON = <strong>{times(energyRatio)}</strong>
          ：这一步{energyRatio >= 1 ? `OFF 用的时间是 ON 的 ${times(energyRatio)}` : `ON 用的时间是 OFF 的 ${times(1 / energyRatio)}`}。它占 ON 采样时间的 {fixed(share(on.wall_energy_s, on.wall_total_s), 1)} %，占 OFF 的{" "}
          {fixed(share(off.wall_energy_s, off.wall_total_s), 1)} %。
        </>
      ) : (
        <>
          <strong>Energy re-evaluation.</strong> Re-evaluating one sample at all {int(fep.n_windows)} lambda states took {fixed(sweep(off), 2)} ms with OFF and {fixed(sweep(on), 2)} ms with ON (median over
          the windows). OFF ÷ ON = <strong>{times(energyRatio)}</strong>: {energyRatio >= 1 ? `OFF took ${times(energyRatio)} as long as ON` : `ON took ${times(1 / energyRatio)} as long as OFF`} at this step.
          It is {fixed(share(on.wall_energy_s, on.wall_total_s), 1)} % of ON's sampling time and {fixed(share(off.wall_energy_s, off.wall_total_s), 1)} % of OFF's.
        </>
      ),
    });
  }
  if (model) {
    const before = (key: ArmKey) => model[key].totals.oneOff + model[key].totals.overhead;
    items.push({
      key: "setup",
      body: zh ? (
        <>
          <strong>采样之前。</strong>在第一个计时样本之前，一个 Context 在 OFF 上花了 {duration(model.off.oneOff)}，在 ON 上花了 <strong>{duration(model.on.oneOff)}</strong>
          {isNum(firstUse("on")) && isNum(firstUse("off")) ? (
            <>
              ；其中首次使用（插件把推迟的设备初始化放在这里）ON 用了 <strong>{duration(firstUse("on"))}</strong>，OFF 用了 {duration(firstUse("off"))}
            </>
          ) : null}
          。这次运行{contextWords(model, model.mode, "zh")}。加上每个窗口的额外开销，在每窗口 {simLength(model.productionPs)} 时，采样之前和采样之间付出的时间占 ON 墙钟时间的{" "}
          {fixed(share(before("on"), model.on.totals.all), 0)} %，占 OFF 的 {fixed(share(before("off"), model.off.totals.all), 0)} %。外推的两条线{breakEvenWords(model, simLength, model.mode, "zh")}。
        </>
      ) : (
        <>
          <strong>Before the sampling.</strong> One Context cost {duration(model.off.oneOff)} with OFF and <strong>{duration(model.on.oneOff)}</strong> with ON before its first timed sample
          {isNum(firstUse("on")) && isNum(firstUse("off")) ? (
            <>
              ; of that, the first use (where the plugin does the device set-up it defers) took <strong>{duration(firstUse("on"))}</strong> with ON against {duration(firstUse("off"))} with OFF
            </>
          ) : null}
          . This run used {contextWords(model)}. With the per-window overhead, what was paid before and between the sampling is {fixed(share(before("on"), model.on.totals.all), 0)} % of ON's wall time and{" "}
          {fixed(share(before("off"), model.off.totals.all), 0)} % of OFF's at {simLength(model.productionPs)} per window. The extrapolated lines {breakEvenWords(model, simLength)}.
        </>
      ),
    });
  }
  if (isNum(cmp.whole_step_graph_replays_on)) {
    items.push({
      key: "graph",
      body: zh ? (
        <>
          <strong>整步 CUDA 图。</strong>ON 路径在它的全部窗口里一共报告了 <strong>{int(cmp.whole_step_graph_replays_on)}</strong> 次整步图重放
          {isNum(mdReplays) && (
            <>
              ；普通 MD（{referenceName}，NPT）的 ON 路径在第 02 节保留的那次重复里报告了 <strong>{int(mdReplays)}</strong> 次
            </>
          )}
          。
        </>
      ) : (
        <>
          <strong>Whole-step CUDA graph.</strong> Over all its windows the ON arm reported <strong>{int(cmp.whole_step_graph_replays_on)}</strong> whole-step graph replays
          {isNum(mdReplays) && (
            <>
              ; the ON arm of plain MD ({referenceName}, NPT) reported <strong>{int(mdReplays)}</strong> in the repeat that section 02 keeps
            </>
          )}
          .
        </>
      ),
    });
  }
  if (isNum(reference?.speedup)) {
    items.push({
      key: "md",
      body: zh ? (
        <>
          <strong>旁边的普通 MD。</strong>大小相近的普通 MD（{referenceName}，{int(reference.n_atoms)} 原子，NPT，一次干净的测量）在第 02 节里 ON 是 OFF 的 {times(reference.speedup)}；FEP 的动力学是 {times(cmp.dynamics_speedup)}。
        </>
      ) : (
        <>
          <strong>Plain MD beside it.</strong> Plain MD of similar size ({referenceName}, {int(reference.n_atoms)} atoms, NPT, a clean run) ran {times(reference.speedup)} as fast with ON in section 02;
          the FEP dynamics ran {times(cmp.dynamics_speedup)} as fast.
        </>
      ),
    });
  } else if (typeof cmp.plain_md_reference_rejected === "string") {
    items.push({
      key: "md",
      body: (
        <>
          <strong>{t("旁边的普通 MD。", "Plain MD beside it.")}</strong> {t("demo3 没有引用普通 MD 的加速比来对照，它记录的原因：", "demo3 did not quote a plain-MD speedup for comparison; the reason it recorded: ")}
          <Verbatim>{cmp.plain_md_reference_rejected}</Verbatim>
          {t("。", ".")}
        </>
      ),
    });
  }
  if (isNum(cmp.clock_ratio_on_over_off)) {
    items.push({
      key: "clock",
      body: zh ? (
        <>
          <strong>GPU 的状态。</strong>各窗口核心频率的中位数，ON ÷ OFF = {fixed(cmp.clock_ratio_on_over_off, 3)}
          {isNum(on.clock_mhz_p50_median) && isNum(off.clock_mhz_p50_median) ? `（${int(on.clock_mhz_p50_median)} 对 ${int(off.clock_mhz_p50_median)} MHz）` : ""}
          {isNum(on.temperature_c_p50_median) && isNum(off.temperature_c_p50_median) ? `；温度的中位数 ${fixed(on.temperature_c_p50_median, 1)} 对 ${fixed(off.temperature_c_p50_median, 1)} °C` : ""}。
        </>
      ) : (
        <>
          <strong>GPU state.</strong> Median core clock of the windows, ON ÷ OFF = {fixed(cmp.clock_ratio_on_over_off, 3)}
          {isNum(on.clock_mhz_p50_median) && isNum(off.clock_mhz_p50_median) ? ` (${int(on.clock_mhz_p50_median)} against ${int(off.clock_mhz_p50_median)} MHz)` : ""}
          {isNum(on.temperature_c_p50_median) && isNum(off.temperature_c_p50_median) ? `; median temperature ${fixed(on.temperature_c_p50_median, 1)} against ${fixed(off.temperature_c_p50_median, 1)} °C` : ""}.
        </>
      ),
    });
  }
  if (stockIntegrators.length > 0)
    items.push({
      key: "integrator",
      body: zh ? (
        <>
          <strong>积分器。</strong>ON 路径至少在一个窗口里记录的积分器是 {stockIntegrators.join("、")}。
        </>
      ) : (
        <>
          <strong>Integrator.</strong> The ON arm recorded {stockIntegrators.join(", ")} as its integrator in at least one window.
        </>
      ),
    });
  const item = "grid grid-cols-[28px_minmax(0,1fr)]";
  const value = (name: "off" | "on" | "value", text: string) => (
    <strong>
      <span data-ratio={name}>{text}</span>
    </strong>
  );
  return (
    <div className="panel grid gap-x-10 gap-y-4 px-5 py-5 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
      <div>
        <div className="label">{t("怎么读这些计时", "Reading the timings")}</div>
        <h3 className="mt-2 text-[19px] font-bold leading-tight text-ink">{t("这一支的 FEP 计时说明了什么", "What the FEP timings of this leg show")}</h3>
        <p className="mt-1 text-[12.5px] text-ink-3">{t("下面每一句都只陈述结果文件里的数字，不解释原因。", "Every sentence below states a number of the result file; none gives a reason.")}</p>
        <p className="prose-note mt-3">
          {model ? (
            zh ? (
              <span data-ratio-row="fep-reading">
                {int(model.n)} 个 {simLength(model.productionPs)} 的窗口，连同第一个样本之前的一切，OFF 用了 {value("off", duration(model.off.totals.all))} 的墙钟时间，ON 用了 {value("on", duration(model.on.totals.all))}：OFF ÷ ON ={" "}
                {value("value", times(measuredRatio(model)))}。只算采样是 <strong>{times(cmp.total_speedup)}</strong>。{model.excluded.length > 0 ? `这些数字来自两条路径都干净的 ${model.off.used} 对窗口。` : ""}
              </span>
            ) : (
              <span data-ratio-row="fep-reading">
                The {int(model.n)} windows of {simLength(model.productionPs)} took {value("off", duration(model.off.totals.all))} of wall time with OFF and {value("on", duration(model.on.totals.all))} with ON, everything before the first
                sample included: OFF ÷ ON = {value("value", times(measuredRatio(model)))}. The sampling alone gives <strong>{times(cmp.total_speedup)}</strong>.
                {model.excluded.length > 0 ? ` These numbers are from the ${model.off.used} window pairs that are clean in both arms.` : ""}
              </span>
            )
          ) : zh ? (
            <>
              动力学和能量重算合计：OFF ÷ ON = <strong>{times(cmp.total_speedup)}</strong>。这个结果文件没有准备阶段的时间。
            </>
          ) : (
            <>
              Dynamics and energy re-evaluation together: OFF ÷ ON = <strong>{times(cmp.total_speedup)}</strong>. This result file holds no set-up times.
            </>
          )}
        </p>
      </div>
      <ol className="prose-note max-w-none space-y-3">
        {items.map((entry, index) => (
          <li key={entry.key} className={item}>
            <span className="num pt-px text-ink-3">{index + 1}</span>
            <span>{entry.body}</span>
          </li>
        ))}
        <li className={item}>
          <span className="num pt-px text-ink-3">!</span>
          <span>
            {t(
              `这是一条边的一支里每条路径 ${int(fep.n_windows)} 个 ${simLength(model?.productionPs ?? fep.production_ps)} 的窗口。它们在同等条件下比较 ON 和 OFF；自由能在这个长度上有没有收敛，要看上面的正向和反向曲线。`,
              `These are ${int(fep.n_windows)} windows of ${simLength(model?.productionPs ?? fep.production_ps)} per arm in one leg of one edge. They compare ON with OFF on equal terms; whether the free energy has converged at this length is what the forward and reverse curves above show.`,
            )}
          </span>
        </li>
      </ol>
    </div>
  );
}

function Overlap({ fep }: { fep: FepBlock }) {
  const { t } = useLang();
  const arms = armsOf(fep).filter((a) => fep.engines?.[a.key]?.overlap_matrix?.length);
  if (!arms.length) return <Empty what={t("这个结果文件里没有 MBAR 重叠矩阵。", "No MBAR overlap matrix in this result file.")} command={RUN} />;
  const labels = (fep.lambdas ?? []).map((l) => fixed(l, 1).replace(/^0\./, "."));
  const matrix = (key: ArmKey) => fep.engines?.[key]?.overlap_matrix ?? [];
  const max = Math.max(1e-9, ...arms.flatMap((a) => matrix(a.key).flatMap((row) => finite(row))));
  const table: TableSpec = {
    head: [t("路径 · 行所在的态", "Arm · row state"), ...labels.map((l) => t(`到 ${l}`, `to ${l}`))],
    rows: arms.flatMap((a) => matrix(a.key).map((row, i) => [`${a.label} · ${labels[i] ?? i}`, ...row.map((v) => fixed(v, 3))])),
  };
  return (
    <Figure
      title={t("λ 态之间的 MBAR 重叠", "MBAR overlap between lambda states")}
      noteZh={`对角线两侧一串明显非零的格子，说明相邻窗口共享构型，这是 MBAR 需要的。相邻窗口重叠的最小值：${arms.map((a) => `${a.label} ${fixed(fep.engines?.[a.key]?.min_neighbour_overlap ?? minMax(fep.engines?.[a.key]?.neighbour_overlap ?? [])?.[0], 3)}`).join("，")}。`}
      subtitle={t("在行所在的态里抽到的样本被归到列所在的态的概率；全部样本", "probability that a sample drawn in the row state is attributed to the column state; all samples")}
      table={table}
      note={
        <>
          A chain of clearly non-zero cells next to the diagonal means neighbouring windows share configurations, which MBAR needs. Smallest neighbour overlap:{" "}
          {arms.map((a) => `${a.label} ${fixed(fep.engines?.[a.key]?.min_neighbour_overlap ?? minMax(fep.engines?.[a.key]?.neighbour_overlap ?? [])?.[0], 3)}`).join(", ")}.
        </>
      }
    >
      {(width) => {
        const each = width >= 760 ? Math.floor((width - 40) / 2) : width;
        return (
          <div className="space-y-3">
            <HeatScale max={max} label={t("重叠", "overlap")} />
            <div className="flex flex-wrap gap-x-10 gap-y-4">
              {arms.map((a) => (
                <Heatmap key={a.key} width={each} matrix={matrix(a.key)} labels={labels.length ? labels : matrix(a.key).map((_, i) => String(i))} max={max} title={a.long} color={a.color} />
              ))}
            </div>
          </div>
        );
      }}
    </Figure>
  );
}

function Convergence({ fep }: { fep: FepBlock }) {
  const { t } = useLang();
  const arms = armsOf(fep).filter((a) => fep.engines?.[a.key]?.convergence?.fraction?.length);
  if (!arms.length) return <Empty what={t("这个结果文件里没有正向 / 反向收敛数据。", "No forward / reverse convergence data in this result file.")} command={RUN} />;
  const conv = (key: ArmKey) => fep.engines?.[key]?.convergence ?? {};
  const band = (values: Num[] | undefined, errors: Num[] | undefined, sign: 1 | -1) => (values ?? []).map((v, i) => (isNum(v) && isNum(errors?.[i]) ? v + sign * (errors?.[i] as number) : null));
  /**
   * The y range: around each arm's final estimate, four of its standard errors wide (or three
   * times the typical distance of the curve from it, if that is more); the range of the figure
   * spans those of both arms. One early subset that is far off, or an error bar many times wider
   * than the range, then leaves through the edge of the plot instead of flattening everything else.
   */
  const ranges = arms.map((a) => {
    const c = conv(a.key);
    const e = fep.engines?.[a.key];
    return robustDomain([...(c.forward_dg ?? []), ...(c.reverse_dg ?? [])], e?.dg_kcal_mol, isNum(e?.ddg_kcal_mol) ? 4 * e.ddg_kcal_mol : null);
  });
  const known = ranges.filter((r): r is [number, number] => r !== null);
  const yDomain: [number, number] | undefined = known.length ? [Math.min(...known.map((r) => r[0])), Math.max(...known.map((r) => r[1]))] : undefined;
  const outside = arms.map((a) => {
    const c = conv(a.key);
    return yDomain ? finite([...(c.forward_dg ?? []), ...(c.reverse_dg ?? [])]).filter((v) => v < yDomain[0] || v > yDomain[1]).length : 0;
  });
  const table: TableSpec = {
    head: [t("路径", "Arm"), t("样本的比例", "Fraction of samples"), t(`正向 ΔG，${KCAL}`, `Forward ΔG, ${KCAL}`), t("正向的误差", "Forward error"), t(`反向 ΔG，${KCAL}`, `Reverse ΔG, ${KCAL}`), t("反向的误差", "Reverse error")],
    rows: arms.flatMap((a) => {
      const c = conv(a.key);
      return (c.fraction ?? []).map((f, i) => [a.label, isNum(f) ? `${fixed(f * 100, 0)} %` : "n/a", fixed(c.forward_dg?.[i], 3), fixed(c.forward_ddg?.[i], 3), fixed(c.reverse_dg?.[i], 3), fixed(c.reverse_ddg?.[i], 3)]);
    }),
  };
  const offScale = outside.reduce((a, b) => a + b, 0);
  return (
    <Figure
      title={t("正向与反向收敛", "Forward and reverse convergence")}
      noteZh={
        <span className="flex flex-col gap-1.5">
          <span>收敛的采样里，两条曲线在远早于 100 % 时就都落在灰带（最终估计 ± 一个标准误）之内。样本太少的子集没有估计，曲线在那里断开。纵轴围绕最终估计取四个标准误（曲线需要时更宽），所以它显示的是怎样接近最终值。</span>
          {offScale > 0 && (
            <Status kind="none">
              {arms.map((a, i) => (outside[i] ? `${a.label}：${outside[i]} 个` : null)).filter(Boolean).join("，")}值超出了纵轴，画成边缘的箭头；提示和表格视图里有完整的数
            </Status>
          )}
        </span>
      }
      subtitle={t(
        `只用每个窗口前 x % 的样本（正向）和只用后 x % 的样本（反向）得到的 ΔG（${KCAL}）；色带是一个标准误`,
        `ΔG (${KCAL}) from the first x % of each window's samples (forward) and from the last x % (reverse); bands are one standard error`,
      )}
      table={table}
      note={
        <span className="flex flex-col gap-1.5">
          <span>
            Converged sampling shows both curves inside the grey band (the final estimate, one standard error) well before 100 %. A subset with too few samples has no
            estimate and leaves a gap. The axis spans four standard errors around the final estimate (more where the curves need it), so that it shows the approach to
            the final value.
          </span>
          {offScale > 0 && (
            <Status kind="none">
              {arms.map((a, i) => (outside[i] ? `${a.label}: ${outside[i]}` : null)).filter(Boolean).join(", ")} {offScale === 1 ? "value lies" : "values lie"} beyond the axis and{" "}
              {offScale === 1 ? "is" : "are"} drawn as an arrow at the edge; the tooltip and the table view give {offScale === 1 ? "it" : "them"} in full
            </Status>
          )}
        </span>
      }
    >
      {(width) => {
        const each = width >= 760 ? Math.floor((width - 24) / 2) : width;
        return (
          <div className="flex flex-wrap gap-x-6 gap-y-4">
            {arms.map((a) => {
              const c = conv(a.key);
              const e = fep.engines?.[a.key];
              const empty = finite([...(c.forward_dg ?? []), ...(c.reverse_dg ?? [])]).length === 0;
              return (
                <div key={a.key} style={{ width: each }}>
                  <div className="mb-1 flex flex-wrap items-center gap-x-4 gap-y-1 text-[12px] text-ink-2">
                    <span className="font-semibold text-ink">{a.long}</span>
                    <span className="flex items-center gap-1.5">
                      <svg width="16" height="12" aria-hidden>
                        <circle cx="8" cy="6" r="4.5" fill={a.color} />
                      </svg>
                      {t("正向", "forward")}
                    </span>
                    <span className="flex items-center gap-1.5">
                      <svg width="16" height="12" aria-hidden>
                        <circle cx="8" cy="6" r="3.5" fill="var(--surface)" stroke={a.soft} strokeWidth="2" />
                      </svg>
                      {t("反向", "reverse")}
                    </span>
                  </div>
                  {empty ? (
                    <div className="flex h-[240px] flex-col justify-center border border-dashed border-rule px-5">
                      <div className="label">{t("没有估计", "no estimate")}</div>
                      <p className="mt-2 text-[13.5px] font-semibold text-ink">{t(`${a.label} 的样本没有哪个子集给出自由能。`, `No subset of the ${a.label} samples gave a free energy.`)}</p>
                      <p className="mt-1 text-[12.5px] text-ink-2">{e?.note ? <Verbatim>{e.note}</Verbatim> : t("这条路径的样本取任何比例，MBAR 都没有给出有限的估计。", "MBAR returned no finite estimate for any fraction of this arm's samples.")}</p>
                    </div>
                  ) : (
                    <LineChart
                      width={each}
                      height={240}
                      series={[
                        { key: "forward", label: t("正向", "forward"), color: a.color, x: c.fraction ?? [], y: c.forward_dg ?? [], lo: band(c.forward_dg, c.forward_ddg, -1), hi: band(c.forward_dg, c.forward_ddg, 1), marker: "dot" },
                        { key: "reverse", label: t("反向", "reverse"), color: a.soft, x: c.fraction ?? [], y: c.reverse_dg ?? [], lo: band(c.reverse_dg, c.reverse_ddg, -1), hi: band(c.reverse_dg, c.reverse_ddg, 1), marker: "ring" },
                      ]}
                      xDomain={[0.05, 1.02]}
                      xTicks={[0.2, 0.4, 0.6, 0.8, 1]}
                      yDomain={yDomain}
                      clampY
                      xTitle={t("每个窗口样本的比例", "fraction of each window's samples")}
                      yTitle={`ΔG, ${KCAL}`}
                      xFormat={(v) => `${Math.round(v * 100)} %`}
                      refBands={isNum(e?.dg_kcal_mol) && isNum(e?.ddg_kcal_mol) ? [{ y0: e.dg_kcal_mol - e.ddg_kcal_mol, y1: e.dg_kcal_mol + e.ddg_kcal_mol, label: t("最终估计", "final estimate") }] : []}
                      ariaLabel={t(`自由能的正向与反向收敛，${a.label}`, `Forward and reverse convergence of the free energy, ${a.label}`)}
                      renderTip={(x) => {
                        const i = (c.fraction ?? []).findIndex((f) => f === x);
                        return (
                          <>
                            <TipTitle>
                              {a.label} · {t(`${fixed(x * 100, 0)} % 的样本`, `${fixed(x * 100, 0)} % of the samples`)}
                            </TipTitle>
                            <TipRow color={a.color} value={`${pm(c.forward_dg?.[i], c.forward_ddg?.[i], 3)} ${KCAL}`} label={t("正向", "forward")} />
                            <TipRow color={a.soft} value={`${pm(c.reverse_dg?.[i], c.reverse_ddg?.[i], 3)} ${KCAL}`} label={t("反向", "reverse")} />
                            <TipRow value={`${pm(e?.dg_kcal_mol, e?.ddg_kcal_mol, 3)} ${KCAL}`} label={t("最终估计", "final estimate")} />
                          </>
                        );
                      }}
                    />
                  )}
                </div>
              );
            })}
          </div>
        );
      }}
    </Figure>
  );
}

const HAMILTONIAN_COLUMNS: { key: keyof HamiltonianEntry; en: string; zh: string }[] = [
  { key: "rel_energy_diff", en: "energy", zh: "能量" },
  { key: "rel_force_rmse", en: "forces, all atoms", zh: "力，全部原子" },
  { key: "rel_force_diff_alchemical", en: "forces, alchemical atoms", zh: "力，炼金原子" },
];

/** The limits demo3 applied for one splitting: [energy, forces, forces on the alchemical atoms], from the file when it records them. */
function hamiltonianLimits(fep: FepBlock, method: "pme" | "prolate"): [number, number, number] {
  const raw = fep.hamiltonian_check_limits?.[method];
  const recorded = Array.isArray(raw) ? finite(raw) : raw ? finite([raw.rel_energy_diff, raw.rel_force_rmse, raw.rel_force_diff_alchemical]) : [];
  return recorded.length === 3 ? [recorded[0], recorded[1], recorded[2]] : HAMILTONIAN_LIMITS[method];
}

/**
 * The Hamiltonian check: ON against OFF at identical coordinates with every lambda state set in
 * turn. Three small charts, one per quantity, each as a share of its limit, so that the limit is
 * the same line in all three; the table view holds every number of both splittings.
 */
function HamiltonianCheck({ fep }: { fep: FepBlock }) {
  const { t, lang } = useLang();
  const rows = fep.hamiltonian_check ?? [];
  if (!rows.length) return <Empty what={t("这个结果文件里没有哈密顿量检查。", "No Hamiltonian check in this result file.")} command={RUN} />;
  const sampled = (fep.hamiltonian_check_method ?? fep.on_method) as "pme" | "prolate" | undefined;
  const methods = (["prolate", "pme"] as const).filter((m) => rows.some((r) => r[m]));
  const main = sampled && methods.includes(sampled) ? sampled : methods[0];
  const other = methods.find((m) => m !== main);
  const name = (m: "pme" | "prolate") => (m === "prolate" ? t("C2 Prolate 分解", "C2 Prolate splitting") : t("PME 分解", "PME splitting"));
  const share = (m: "pme" | "prolate", column: number) => rows.map((r) => (isNum(r[m]?.[HAMILTONIAN_COLUMNS[column].key]) ? (r[m]?.[HAMILTONIAN_COLUMNS[column].key] as number) / hamiltonianLimits(fep, m)[column] : null));
  const worst = HAMILTONIAN_COLUMNS.map((_, column) => minMax(share(main, column))?.[1] ?? null);
  const outside = rows.filter((r) => r[main]?.within_limits === false).length;
  const table: TableSpec = {
    head: ["λ", ...methods.flatMap((m) => [...HAMILTONIAN_COLUMNS.map((c, i) => t(`${m}：${c.zh}（限值 ${sci(hamiltonianLimits(fep, m)[i], 0)}）`, `${m}: ${c.en} (limit ${sci(hamiltonianLimits(fep, m)[i], 0)})`)), t(`${m}：在限值之内`, `${m}: within limits`)])],
    rows: rows.map((r) => [fixed(r.lambda, 2), ...methods.flatMap((m) => [...HAMILTONIAN_COLUMNS.map((c) => sci(r[m]?.[c.key] as Num, 2)), r[m]?.within_limits === true ? t("是", "yes") : r[m]?.within_limits === false ? t("否", "NO") : "n/a"])]),
  };
  return (
    <Figure
      title={t("所有 λ 态上的哈密顿量检查", "Hamiltonian check at every lambda state")}
      subtitle={
        <span className="flex flex-wrap items-center justify-between gap-x-6 gap-y-1">
          <span>
            {t("相同坐标上 ON 对 OFF", "ON against OFF at identical coordinates")}
            {isNum(fep.hamiltonian_check_coordinates?.lambda) ? t(`（λ ${fixed(fep.hamiltonian_check_coordinates.lambda, 2)} 窗口平衡后的起点，依次设成每个 λ 态）`, ` (the equilibrated start of the λ ${fixed(fep.hamiltonian_check_coordinates.lambda, 2)} window, with each lambda state set in turn)`) : ""}
            {t("：每个量除以它的限值，1 就是限值", ": every quantity as a share of its limit, 1 is the limit")}
          </span>
          {fep.hamiltonian_check_ok === true ? (
            <Status kind="good">{t(`所采样的分解方式（${main}）下每个态都在限值之内`, `every state within the limits for the sampled splitting (${main})`)}</Status>
          ) : fep.hamiltonian_check_ok === false ? (
            <FlagTag severity="crit">{t(`所采样的分解方式（${main}）超出限值：ON 的自由能不可信`, `outside the limits for the sampled splitting (${main}): the ON free energy is not to be trusted`)}</FlagTag>
          ) : (
            <Status kind="none">{t("没有记录结论", "no verdict recorded")}</Status>
          )}
        </span>
      }
      legend={[
        { label: `${name(main)}${t("（实际采样用的）", " (the one that was sampled)")}`, color: COLOR.ink, shape: "dot" },
        ...(other ? [{ label: `${name(other)}${t("（对照）", " (for comparison)")}`, color: COLOR.muted, shape: "ring" as const }] : []),
      ]}
      table={table}
      noteZh={
        <>
          {rows.length} 个态里占限值的最大比例（{main}）：{HAMILTONIAN_COLUMNS.map((c, i) => `${c.zh} ${isNum(worst[i]) ? fixed(worst[i], 2) : "n/a"}`).join("，")}
          {outside ? `；有 ${outside} 个态超出限值` : ""}。限值是 demo3 用的那一组（{HAMILTONIAN_COLUMNS.map((c, i) => `${c.zh} ${sci(hamiltonianLimits(fep, main)[i], 0)}`).join("，")}）；结论是 demo3 写下的标志，只按实际采样的分解方式判断。炼金原子那一栏最敏感：融合表达式如果丢了一组相互作用，全原子平均几乎不动，但会在这几十个配体原子上显出来。
          {Object.entries(fep.hamiltonian_check_errors ?? {}).map(([method, error]) => (
            <span key={method} className="mt-1.5 block">
              <Status kind="none">
                没有采样的 {method} 分解的对照没有算完：<Verbatim>{error}</Verbatim>
              </Status>
            </span>
          ))}
        </>
      }
      note={
        <>
          Largest share of the limit over the {rows.length} states ({main}): {HAMILTONIAN_COLUMNS.map((c, i) => `${c.en} ${isNum(worst[i]) ? fixed(worst[i], 2) : "n/a"}`).join(", ")}
          {outside ? `; ${outside} ${outside === 1 ? "state is" : "states are"} outside` : ""}. The limits are those demo3 applies ({HAMILTONIAN_COLUMNS.map((c, i) => `${c.en} ${sci(hamiltonianLimits(fep, main)[i], 0)}`).join(", ")}); the
          verdict is the flag written by demo3 and is judged on the sampled splitting only. The column of the alchemical atoms is the sensitive one: a fused expression that lost an interaction group
          would hardly move the all-atom average but would show on the few dozen ligand atoms.
          {Object.entries(fep.hamiltonian_check_errors ?? {}).map(([method, error]) => (
            <span key={method} className="mt-1.5 block">
              <Status kind="none">
                the comparison for the {method} splitting, which was not sampled, did not complete: <Verbatim>{error}</Verbatim>
              </Status>
            </span>
          ))}
        </>
      }
    >
      {(width) => {
        const columns = width >= 720 ? 3 : 1;
        const each = Math.floor((width - (columns - 1) * 20) / columns);
        return (
          <div className="flex flex-wrap gap-x-5 gap-y-3">
            {HAMILTONIAN_COLUMNS.map((column, index) => {
              const series = [
                { key: main, label: main, color: COLOR.ink, x: rows.map((r) => r.lambda), y: share(main, index), marker: "dot" as const },
                ...(other ? [{ key: other, label: other, color: COLOR.muted, x: rows.map((r) => r.lambda), y: share(other, index), marker: "ring" as const, dim: true }] : []),
              ];
              const top = Math.max(1.15, ...series.flatMap((s) => s.y.filter(isNum)).map((v) => v * 1.1));
              return (
                <LineChart
                  key={column.key}
                  width={each}
                  height={190}
                  series={series}
                  xDomain={[0, 1]}
                  xTicks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
                  yDomain={[0, top]}
                  xTitle="λ"
                  yTitle={`${lang === "zh" ? column.zh : column.en} ÷ ${t("限值", "limit")}`}
                  yFormat={(v) => fixed(v, 1)}
                  refLines={[{ y: 1, label: `${t("限值", "limit")} ${sci(hamiltonianLimits(fep, main)[index], 0)}`, side: "right" }]}
                  ariaLabel={t(`${column.zh}：每个 λ 态上 ON 对 OFF，占限值的比例`, `${column.en}: ON against OFF as a share of the limit, at every lambda state`)}
                  renderTip={(x) => {
                    const row = rows.find((r) => r.lambda === x);
                    return (
                      <>
                        <TipTitle>
                          λ {fixed(x, 2)} · {lang === "zh" ? column.zh : column.en}
                        </TipTitle>
                        {methods.map((m) => (
                          <TipRow key={m} color={m === main ? COLOR.ink : COLOR.muted} value={sci(row?.[m]?.[column.key] as Num, 2)} label={`${m} (${t("限值", "limit")} ${sci(hamiltonianLimits(fep, m)[index], 0)})`} />
                        ))}
                      </>
                    );
                  }}
                />
              );
            })}
          </div>
        );
      }}
    </Figure>
  );
}

/** Which windows the timing comparison rests on, and how many decorrelated samples each window gave the free energy. */
function WindowsUsed({ fep, model }: { fep: FepBlock; model: TimeModel | null }) {
  const { t, lang } = useLang();
  const arms = armsOf(fep).filter((a) => fep.engines?.[a.key]?.windows?.length);
  if (!arms.length) return null;
  const lambdas = finite(fep.lambdas);
  const cmp = fep.comparison;
  const excluded = new Map((cmp?.windows_excluded ?? []).filter((e) => isNum(e.index)).map((e) => [e.index as number, e.reason ?? t("demo3 剔除，没有记录原因", "left out by demo3")]));
  const used = isNum(cmp?.n_windows_used) ? cmp.n_windows_used : model ? model.off.used : null;
  const max = Math.max(1, ...arms.flatMap((a) => finite(fep.engines?.[a.key]?.n_decorrelated_per_window)));
  const samples = fep.engines?.[arms[0].key]?.n_samples_per_window;
  return (
    <div className="panel">
      <header className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 border-b border-rule px-4 py-3">
        <h3 className="text-[15px] font-semibold text-ink">{t("用到的窗口和被剔除的窗口", "Windows used and excluded")}</h3>
        {used !== null &&
          (excluded.size ? (
            <FlagTag>{t(`计时比较用了 ${int(fep.n_windows)} 对窗口里的 ${int(used)} 对`, `the timing comparison uses ${int(used)} of ${int(fep.n_windows)} window pairs`)}</FlagTag>
          ) : (
            <Status kind="good">{t(`计时比较用了全部 ${int(used)} 对窗口：两条路径都干净、都是有限值`, `the timing comparison uses all ${int(used)} window pairs: clean and finite in both arms`)}</Status>
          ))}
      </header>
      <div className="overflow-x-auto px-4 pb-3 pt-2">
        <table className="w-full border-collapse text-[12px]">
          <thead>
            <tr>
              <th className="label border-b border-rule py-1.5 pr-3 text-left font-normal">λ</th>
              {lambdas.map((lambda, index) => (
                <th key={index} className="num border-b border-rule px-1 py-1.5 text-center text-[11px] font-normal text-ink-2">
                  {fixed(lambda, 1).replace(/^0\./, ".")}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {arms.map((arm) => {
              const engine = fep.engines?.[arm.key];
              return (
                <tr key={arm.key} className="border-b border-grid">
                  <td className="whitespace-nowrap py-1.5 pr-3 text-ink-2">
                    <span className="mr-1.5 inline-block h-2 w-2 rounded-[1px]" style={{ background: arm.color }} />
                    {arm.label} · {t("去相关样本数", "decorrelated samples")}
                  </td>
                  {lambdas.map((_, index) => {
                    const n = engine?.n_decorrelated_per_window?.[index];
                    const window = engine?.windows?.[index];
                    const blemish = windowBlemish(window, lang);
                    return (
                      <td
                        key={index}
                        className="px-1 py-1.5 text-center"
                        title={t(
                          `${arm.label}，λ ${lambdas[index]}：${isNum(n) ? `${int(samples?.[index])} 个样本里 ${n} 个去相关` : "n/a"}${blemish ? `；${blemish}` : ""}${isNum(window?.attempts) && window.attempts > 1 ? `；采样了 ${window.attempts} 次` : ""}`,
                          `${arm.label}, λ ${lambdas[index]}: ${isNum(n) ? `${n} decorrelated of ${int(samples?.[index])} samples` : "n/a"}${blemish ? `; ${blemish}` : ""}${isNum(window?.attempts) && window.attempts > 1 ? `; sampled ${window.attempts} times` : ""}`,
                        )}
                      >
                        <span className="num relative inline-block w-full max-w-[44px] px-0.5 py-0.5 text-[11.5px] text-ink" style={{ background: isNum(n) ? `color-mix(in srgb, ${arm.color} ${Math.round((n / max) * 34)}%, transparent)` : undefined, outline: blemish ? "1.5px dashed var(--warn-ink)" : undefined }}>
                          {isNum(n) ? int(n) : "–"}
                        </span>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
            <tr>
              <td className="whitespace-nowrap py-1.5 pr-3 text-ink-2">{t("计时比较", "timing comparison")}</td>
              {lambdas.map((_, index) => (
                <td key={index} className="px-1 py-1.5 text-center" title={excluded.get(index)}>
                  {excluded.has(index) ? <Status kind="warn">{t("剔除", "out")}</Status> : <Status kind="good">{t("用", "used")}</Status>}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      <p className="border-t border-rule px-4 py-2.5 text-[12.5px] leading-relaxed text-ink-2">
        {excluded.size > 0 && (
          <>
            {t("剔除的窗口：", "Left out: ")}
            {[...excluded.entries()].map(([index, reason]) => `λ ${lambdas[index] ?? index} (${reason})`).join(", ")}.{" "}
          </>
        )}
        {t(
          "自由能用每个窗口去相关之后的样本估计（MBAR）；这个数越小，该窗口对误差的贡献越大。计时比较只用两条路径都干净、都是有限值的窗口。",
          "The free energy is estimated from the decorrelated samples of every window (MBAR): the fewer a window has, the more it adds to the error. The timing comparison rests only on windows that are clean and finite in both arms.",
        )}
      </p>
    </div>
  );
}

export function FepLegs({ legs, leg, onLeg, md }: { legs: Leg[]; leg: Leg | null; onLeg: (id: string) => void; md: MdBlock | null | undefined }) {
  const { t, lang } = useLang();
  const fep = leg?.fep ?? null;
  const model = timeModel(fep);
  const lead = fep ? (
    <>
      {edgeText(fep.edge) ? <Verbatim>{edgeText(fep.edge)}</Verbatim> : t("一条炼金变换边", "One alchemical edge")}
      {legs.length > 1 && leg ? `. ${pick(leg.labelBi, lang)}${t("：", ", ")}${pick(leg.whatBi, lang)}` : ""}
      {t(
        `：${int(fep.n_atoms)} 原子，${int(fep.n_windows)} 个 λ 窗口，每个 ${simLength(fep.production_ps_actual ?? fep.production_ps)}，每 ${fixed(fep.sample_ps, 1)} ps 采一个样，${fixed(fep.temperature_k, 2)} K。两条路径的每个窗口都从同一个平衡态出发${model ? `，${contextWords(model, model.mode, "zh")}` : ""}。ON 用 ${fep.on_method ?? "默认"} 分解。`,
        `: ${int(fep.n_atoms)} atoms, ${int(fep.n_windows)} lambda windows of ${simLength(fep.production_ps_actual ?? fep.production_ps)} each, one sample every ${fixed(fep.sample_ps, 1)} ps, ${fixed(fep.temperature_k, 2)} K. Every window starts from the same equilibrated state in both arms${model ? `, with ${contextWords(model)}` : ""}. ON uses the ${fep.on_method ?? "default"} splitting.`,
      )}
      {fep.resumed ? t(" 这次运行接着一次被中断的运行继续。", " This run picked up the finished windows of an interrupted one.") : ""}
    </>
  ) : undefined;
  const final = fep ? armsOf(fep).length > 0 : false;
  // while demo3 is still sampling, `engines` is empty and the finished windows sit in `engines_partial`
  const running: FepBlock | null = fep && !final && Object.keys(fep.engines_partial ?? {}).length > 0 ? { ...fep, engines: fep.engines_partial } : null;
  const flags = fepFlags(fep);
  return (
    <Section id="fep" no="07" title={t("FEP：逐支的证据", "FEP, leg by leg")} lead={lead}>
      {!fep ? (
        <Empty what={t("结果目录里没有 demo3 的结果。", "No demo3 result in the results directory.")} command={RUN}>
          {t("前面的 MD 各节不依赖它。", "The MD sections above do not depend on it.")}
        </Empty>
      ) : (
        <>
          {legs.length > 1 && leg && (
            <div className="panel no-print flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3">
              <LegSwitch legs={legs} leg={leg.id} onLeg={onLeg} id="fep-leg" />
              <span className="text-[12.5px] text-ink-2">
                {pick(leg.labelBi, lang)}
                {t("：", ": ")}
                {pick(leg.whatBi, lang)}
                {t(`，${int(fep.n_atoms)} 原子。这一节从这里到结尾都是这一支。`, `, ${int(fep.n_atoms)} atoms. Everything from here to the end of this section is this leg.`)}
              </span>
            </div>
          )}
          {flags.length > 0 && (
            <div className="panel px-4 pb-1 pt-3">
              <FlagTag severity={flags.some((f) => f.severity === "crit") ? "crit" : "warn"}>{t(`这一支的 FEP 数字上有 ${flags.length} 条数据质量标记`, `${flags.length} data-quality ${flags.length === 1 ? "flag" : "flags"} on the FEP numbers of this leg`)}</FlagTag>
              <FlagList flags={flags} link={false} className="mt-1" />
            </div>
          )}
          <HamiltonianCheck fep={fep} />
          {running ? (
            <>
              <div className="panel flex flex-wrap items-baseline gap-x-3 gap-y-1 px-4 py-3">
                <span className="label">{t("已完成的窗口", "windows finished")}</span>
                <span className="text-[12.5px] text-ink-2">
                  {armsOf(running).map((a) => `${a.label} ${int(running.engines?.[a.key]?.windows?.length)} / ${int(fep.n_windows)}`).join(", ")}.{" "}
                  {t("自由能、重叠和收敛要等所有窗口采完才有；到时重建页面。下面的计时来自已完成的窗口。", "Free energies, overlap and convergence appear once every window is sampled; rebuild the page then. The timings below are those of the finished windows.")}
                </span>
              </div>
              <WindowThroughput fep={running} model={model} partial />
            </>
          ) : !final ? (
            <Empty what={t("demo3 写下了准备阶段，但还没有采样任何窗口。", "demo3 wrote its set-up, but no window has been sampled yet.")} command={RUN}>
              {fep.stage ? `stage: ${fep.stage}` : undefined}
            </Empty>
          ) : (
            <>
              <div className="grid gap-5 xl:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] xl:items-start">
                <FreeEnergy fep={fep} />
                <Profile fep={fep} />
              </div>
              <WindowThroughput fep={fep} model={model} />
              <WindowsUsed fep={fep} model={model} />
              <Overlap fep={fep} />
              <Convergence fep={fep} />
              <Reading fep={fep} md={md} model={model} />
            </>
          )}
        </>
      )}
    </Section>
  );
}
