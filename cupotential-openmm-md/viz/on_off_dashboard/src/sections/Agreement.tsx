/**
 * 04 Agreement and accuracy: is ON the same Hamiltonian as OFF, and does a speedup, if there is
 * one, come with a larger error?
 *   - single point: energy and forces of both arms at identical coordinates (demo2), for the
 *     plugin's two electrostatics splittings;
 *   - accuracy: the same single point of each engine (OFF, ON with Prolate, ON with PME) against
 *     one converged reference.
 * The free trajectories of demo1 (temperature and density over time with linked hover, their
 * distributions, and the difference of their means in units of the combined block standard
 * error) are drawn by Trajectories, which section 05 shows beside the structural checks.
 */
import { useState } from "react";

import { DataTable, Figure, TipGrid, TipRow, TipTitle } from "@/components/chart/Figure";
import type { TableSpec } from "@/components/chart/Figure";
import { Histogram } from "@/components/chart/Histogram";
import { LINE_MARGIN, LineChart, yScaleFor } from "@/components/chart/LineChart";
import { RowChart } from "@/components/chart/RowChart";
import type { ChartRow } from "@/components/chart/RowChart";
import { pick, useLang } from "@/i18n";
import type { Lang } from "@/i18n";
import { ARMS, COLOR, groupedSystems, minMax, setPointOf, systemName } from "@/lib/derive";
import { finite, fixed, int, isNum, nsPerDay, sci, signed } from "@/lib/format";
import { extent, nearestIndex } from "@/lib/scale";
import type { Demo1Series, MdBlock, MdSystem, MdValidationBlock, ReferenceAccuracy } from "@/lib/types";
import { rangeText } from "@/lib/words";
import { Empty, Section, Status, Verbatim } from "./kit";

type AccuracyKey = "rel_energy_diff" | "rel_force_rmse";

/** The systems that have a single-point comparison, the benchmark proteins first, each with the heading of its group (null in a file without groups). */
function accuracySystems(md: MdBlock | null | undefined, lang: Lang = "en"): { system: MdSystem; group: string | undefined }[] {
  const groups = groupedSystems(md);
  const heading = (title: { zh: string; en: string }) => (lang === "zh" ? title.zh.replace(/[（(]\d+ 个[）)]$/, "").replace(/的 \d+ 个蛋白$/, "") : title.en.replace(/:.*$/, "").replace(/ \(\d+\)$/, ""));
  return groups.flatMap((group) => group.systems.filter((system) => system.accuracy).map((system) => ({ system, group: groups.length > 1 ? heading(group.title) : undefined })));
}

/** The words of the two charts, in both languages. */
const WORDS = {
  energy: { zh: "相对能量差", en: "relative energy difference" },
  force: { zh: "相对力 RMSE", en: "relative force RMSE" },
  onProlate: { zh: "ON，C2 Prolate 分解，对比 OFF", en: "ON with C2 Prolate splitting, against OFF" },
  onPme: { zh: "ON，PME 分解，对比 OFF", en: "ON with PME splitting, against OFF" },
  energyOff: { zh: "OFF 的势能", en: "potential energy of OFF" },
  atoms: { zh: "原子", en: "atoms" },
} as const;

/** Single-point differences of one quantity, one row per system, both splittings. */
function accuracyRows(md: MdBlock | null | undefined, key: AccuracyKey, grouped: boolean, lang: Lang): ChartRow[] {
  return accuracySystems(md, lang).map(({ system, group }) => {
      const prolate = system.accuracy?.prolate?.[key];
      const pme = system.accuracy?.pme?.[key];
      return {
        id: systemName(system, lang),
        label: systemName(system, lang),
        sub: isNum(system.n_atoms) ? `${int(system.n_atoms)} ${pick(WORDS.atoms, lang)}` : undefined,
        group: grouped ? group : undefined,
        points: [
          { key: "pme", value: pme, color: COLOR.ink, shape: "ring" as const },
          { key: "prolate", value: prolate, color: COLOR.ink },
        ],
        tip: (
          <>
            <TipTitle>
              {systemName(system, lang)} · {key === "rel_energy_diff" ? pick(WORDS.energy, lang) : pick(WORDS.force, lang)}
            </TipTitle>
            <TipRow color={COLOR.ink} value={sci(prolate, 2)} label={pick(WORDS.onProlate, lang)} />
            <TipRow color={COLOR.muted} value={sci(pme, 2)} label={pick(WORDS.onPme, lang)} />
            {key === "rel_energy_diff" && (
              <TipRow value={`${fixed(system.accuracy?.prolate?.energy_off_kj_mol, 1)} kJ/mol`} label={pick(WORDS.energyOff, lang)} />
            )}
          </>
        ),
      };
  });
}

/** The height of a chart row when `count` rows have to fit `room` pixels (a scene of the presenter); 40 px where nothing limits it. */
function rowHeightFor(room: number, count: number): number {
  return room > 0 ? Math.max(15, Math.min(40, Math.floor((room - 62) / Math.max(1, count)))) : 40;
}

export function SinglePoint({ md, forcesOnly = false, fill = false }: { md: MdBlock | null | undefined; forcesOnly?: boolean; fill?: boolean }) {
  const { t, lang } = useLang();
  const systems = accuracySystems(md).map((entry) => entry.system);
  if (!systems.length) return <Empty what={t("这个数据集里没有单点比较。", "No single-point comparison in this data set.")} command="bash in_env.sh python demo2_md_on_off.py" />;
  const table: TableSpec = {
    head: [t("体系", "System"), t("原子数", "Atoms"), t("能量，Prolate", "Energy, Prolate"), t("能量，PME", "Energy, PME"), t("力 RMSE，Prolate", "Force RMSE, Prolate"), t("力 RMSE，PME", "Force RMSE, PME"), "E(OFF) kJ/mol", "E(ON, Prolate) kJ/mol"],
    rows: systems.map((s) => [
      systemName(s, lang),
      int(s.n_atoms),
      sci(s.accuracy?.prolate?.rel_energy_diff, 2),
      sci(s.accuracy?.pme?.rel_energy_diff, 2),
      sci(s.accuracy?.prolate?.rel_force_rmse, 2),
      sci(s.accuracy?.pme?.rel_force_rmse, 2),
      fixed(s.accuracy?.prolate?.energy_off_kj_mol, 1),
      fixed(s.accuracy?.prolate?.energy_on_kj_mol, 1),
    ]),
  };
  const largest = (method: "prolate" | "pme", key: AccuracyKey) => {
    const values = systems.map((s) => s.accuracy?.[method]?.[key]).filter(isNum);
    return values.length ? Math.max(...values) : null;
  };
  // No reference line: the "typical" differences an earlier page drew here had no public source to cite, so they are gone.
  const legend = [
    { label: fill ? t("ON，C2 Prolate 分解（计时用的那个）", "ON, C2 Prolate splitting (the one that is timed)") : t("ON，C2 Prolate 分解（默认，也是计时用的那个）", "ON with C2 Prolate splitting (the default, the one that is timed)"), color: COLOR.ink, shape: "dot" as const },
    { label: fill ? t("ON，PME 分解", "ON, PME splitting") : t("ON，PME 分解", "ON with PME splitting"), color: COLOR.ink, shape: "ring" as const },
  ];
  const tolerance = md?.settings?.ewald_tolerance;
  return (
    <Figure
      title={fill ? t("相同坐标上的 ON 对 OFF", "ON against OFF at identical coordinates") : t("单点：相同坐标上的 ON 对 OFF", "Single point: ON against OFF at identical coordinates")}
      noteZh={
        fill
          ? undefined
          : `${systems.length} 个体系里最大的差别：C2 Prolate 分解下，ON 的力与 OFF 相差 ${sci(largest("prolate", "rel_force_rmse"))}，能量相差 ${sci(largest("prolate", "rel_energy_diff"))}；PME 分解下分别是 ${sci(largest("pme", "rel_force_rmse"))} 和 ${sci(largest("pme", "rel_energy_diff"))}。原版 PME 和 Prolate 分解是库仑求和的两种不同分解${isNum(tolerance) ? `，都按 ${sci(tolerance)} 的 Ewald 容差运行` : ""}：这些标记说的是两条路径相差多远，不说明哪一条更接近收敛的力；后者见下一张图。`
      }
      subtitle={
        fill
          ? t("ON 的力相对 OFF 的相对 RMSE；对数轴", "relative RMSE of the forces of ON against those of OFF; log scale")
          : forcesOnly
            ? t("ON 的力相对 OFF 的相对 RMSE；无量纲，对数轴（能量在表格视图里）", "relative RMSE of the forces of ON against those of OFF; dimensionless, log scale (the energies are in the table view)")
            : t("势能的相对差 |E(ON) − E(OFF)| / |E(OFF)|，以及力的相对 RMSE；无量纲，对数轴", "relative difference of the potential energy, |E(ON) − E(OFF)| / |E(OFF)|, and relative RMSE of the forces; dimensionless, log scale")
      }
      legend={legend}
      table={table}
      fill={fill}
      note={
        fill ? undefined : (
          <>
            Largest difference over {systems.length} {systems.length === 1 ? "system" : "systems"}: with the C2 Prolate splitting the forces of ON differ from those of OFF by{" "}
            <strong className="font-semibold text-ink">{sci(largest("prolate", "rel_force_rmse"))}</strong> and the energy by {sci(largest("prolate", "rel_energy_diff"))}; with PME splitting by{" "}
            {sci(largest("pme", "rel_force_rmse"))} and {sci(largest("pme", "rel_energy_diff"))}. Stock PME and the Prolate splitting are two different decompositions of the Coulomb sum
            {isNum(tolerance) ? `, both run at an Ewald tolerance of ${sci(tolerance)}` : ""}: these marks say how far the two arms are apart, not which of them is closer
            to the converged forces. The next figure does that.
          </>
        )
      }
    >
      {(width, room) => {
        const half = width >= 820 && !forcesOnly ? Math.floor((width - 32) / 2) : width;
        const rowHeight = rowHeightFor(room, systems.length);
        return (
          <div className="flex flex-wrap gap-x-8 gap-y-4">
            {!forcesOnly && (
              <RowChart
                width={half}
                rows={accuracyRows(md, "rel_energy_diff", !fill, lang)}
                xTitle={pick(WORDS.energy, lang)}
                format={(v) => sci(v, 0)}
                labelWidth={132}
                rowHeight={rowHeight}
                decades
              />
            )}
            <RowChart
              width={half}
              rows={accuracyRows(md, "rel_force_rmse", !fill, lang)}
              xTitle={pick(WORDS.force, lang)}
              format={(v) => sci(v, 0)}
              labelWidth={fill ? 150 : 132}
              rowHeight={rowHeight}
              decades
            />
          </div>
        );
      }}
    </Figure>
  );
}

const REFERENCE_SERIES = [
  { key: "off", label: "OFF, stock OpenMM (PME)", zh: "OFF，原版 OpenMM（PME）", short: "OFF, stock PME", shortZh: "OFF，原版 PME", color: COLOR.off, shape: "dot" as const, force: "off_rel_force_rmse", energy: "off_rel_energy_diff" },
  { key: "on-prolate", label: "ON, C2 Prolate splitting (the default, the one that is timed)", zh: "ON，C2 Prolate 分解（默认，也是计时用的那个）", short: "ON, C2 Prolate splitting", shortZh: "ON，C2 Prolate 分解", color: COLOR.on, shape: "dot" as const, force: "on_prolate_rel_force_rmse", energy: "on_prolate_rel_energy_diff" },
  // an open ring: two series of a row can land on the same spot, and both marks have to stay visible then
  { key: "on-pme", label: "ON, PME splitting", zh: "ON，PME 分解", short: "ON, PME splitting", shortZh: "ON，PME 分解", color: COLOR.on, shape: "open" as const, force: "on_pme_rel_force_rmse", energy: "on_pme_rel_energy_diff" },
] as const;

/** Each engine against one converged reference at identical coordinates: one row per system, three marks. */
export function ReferenceFigure({ md, forcesOnly = false, fill = false }: { md: MdBlock | null | undefined; forcesOnly?: boolean; fill?: boolean }) {
  const { t, lang } = useLang();
  const entries = accuracySystems(md, lang);
  const all = entries.map((entry) => entry.system);
  const systems = all.filter((s) => s.accuracy?.reference);
  if (!systems.length) {
    const errors = all.map((s) => s.accuracy?.reference_error).filter((e): e is string => typeof e === "string" && e.length > 0);
    return (
      <Empty what={t("这个结果文件里没有收敛参考，无法分别给出两条路径各自的精度。", "No converged reference in this result file, so the accuracy of each arm on its own cannot be shown.")}>
        {t(
          `demo2 从数据契约 v2 起才写出 accuracy.reference（双精度、很紧的 Ewald 容差下的原版 PME）。${errors.length ? `文件记录的原因：${errors[0]}。` : ""}没有它，上面的图仍然说明 ON 与 OFF 相差多远，但说明不了哪一个更接近收敛的力。`,
          `demo2 writes accuracy.reference (stock PME at a tight Ewald tolerance in double precision) from data contract v2 on.${errors.length ? ` Recorded reason: ${errors[0]}.` : ""} Without it the figure above still shows how far ON is from OFF, but not which of the two is closer to the converged forces.`,
        )}
      </Empty>
    );
  }
  const seriesLabel = (series: (typeof REFERENCE_SERIES)[number], short = false) => (lang === "zh" ? (short ? series.shortZh : series.zh) : short ? series.short : series.label);
  // the error of the timed ON arm over that of OFF, per system: the one number each row is about
  const ratioOf = (reference: ReferenceAccuracy, kind: "force" | "energy"): number | null => {
    const [off, on] = kind === "force" ? [reference.off_rel_force_rmse, reference.on_prolate_rel_force_rmse] : [reference.off_rel_energy_diff, reference.on_prolate_rel_energy_diff];
    return isNum(off) && isNum(on) && off > 0 ? on / off : null;
  };
  const rows = (kind: "force" | "energy"): ChartRow[] =>
    systems.map((system) => {
      const reference = system.accuracy?.reference as ReferenceAccuracy;
      const ratio = ratioOf(reference, kind);
      return {
        id: systemName(system, lang),
        label: systemName(system, lang),
        sub: isNum(system.n_atoms) ? `${int(system.n_atoms)} ${pick(WORDS.atoms, lang)}` : undefined,
        group: fill ? undefined : entries.find((entry) => entry.system === system)?.group,
        points: REFERENCE_SERIES.map((series) => ({ key: series.key, value: reference[series[kind]], color: series.color, shape: series.shape })),
        result: ratio !== null ? `${fixed(ratio, 2)}×` : undefined,
        tip: (
          <>
            <TipTitle>
              {systemName(system, lang)} · {kind === "force" ? pick(WORDS.force, lang) : pick(WORDS.energy, lang)}
              {t("，对比参考", " against the reference")}
            </TipTitle>
            {REFERENCE_SERIES.map((series) => (
              <TipRow key={series.key} color={series.color} value={sci(reference[series[kind]], 2)} label={seriesLabel(series)} />
            ))}
            {ratio !== null && <TipRow value={`${fixed(ratio, 2)}×`} label={t("ON（Prolate）÷ OFF", "ON with Prolate ÷ OFF")} />}
          </>
        ),
      };
    });
  const worst = (key: "off_rel_force_rmse" | "on_prolate_rel_force_rmse" | "on_pme_rel_force_rmse") => {
    const values = systems.map((s) => s.accuracy?.reference?.[key]).filter(isNum);
    return values.length ? Math.max(...values) : null;
  };
  const [off, prolate, pme] = [worst("off_rel_force_rmse"), worst("on_prolate_rel_force_rmse"), worst("on_pme_rel_force_rmse")];
  // The energy panel in one sentence, so that the ON ÷ OFF ratios at the right of its rows do not
  // stand there without a word: in how many systems the timed ON arm is closer to the reference
  // than OFF and in how many further, the span of the ratio, and the size of the largest value of
  // all three series.
  const energyRatios = systems.flatMap((system) => {
    const ratio = ratioOf(system.accuracy?.reference as ReferenceAccuracy, "energy");
    return ratio !== null ? [{ system, ratio }] : [];
  });
  const energyValues = systems.flatMap((s) => REFERENCE_SERIES.map((series) => s.accuracy?.reference?.[series.energy])).filter(isNum);
  const energyWords = ((): { zh: string; en: string } | null => {
    if (!energyRatios.length || !energyValues.length) return null;
    const n = energyRatios.length;
    const [closer, further] = [energyRatios.filter((entry) => entry.ratio < 1).length, energyRatios.filter((entry) => entry.ratio > 1).length];
    const same = n - closer - further;
    const span = `${rangeText(minMax(energyRatios.map((entry) => entry.ratio)))}×`;
    const largest = energyRatios.reduce((a, b) => (b.ratio > a.ratio ? b : a));
    const bound = sci(Math.max(...energyValues), 2);
    if (n === 1) {
      const [zh, en] = closer ? ["比 OFF 更接近参考", "closer to it than OFF"] : further ? ["比 OFF 离参考更远", "further from it than OFF"] : ["和 OFF 一样接近参考", "as close to it as OFF"];
      return { zh: `对参考的能量差：这一个体系里 ON（Prolate）${zh}（ON ÷ OFF = ${span}）；三个系列里最大的值是 ${bound}。`, en: `Energy against the reference: in the one system ON with Prolate is ${en} (ON ÷ OFF = ${span}); the largest value of the three series is ${bound}.` };
    }
    return {
      zh: `对参考的能量差：${n} 个体系里，ON（Prolate）有 ${closer} 个比 OFF 更接近参考、${further} 个更远${same ? `、${same} 个相同` : ""}（ON ÷ OFF 为 ${span}，最大的是${systemName(largest.system, "zh")}）；三个系列里没有一个值超过 ${bound}。`,
      en: `Energy against the reference: ON with Prolate is closer than OFF in ${closer} and further in ${further}${same ? ` (the same in ${same})` : ""} of ${n} systems (ON ÷ OFF ${span}, largest for ${systemName(largest.system, "en")}); no value of the three series is larger than ${bound}.`,
    };
  })();
  const table: TableSpec = {
    head: [t("体系", "System"), t("原子数", "Atoms"), t("力 RMSE，OFF", "Force RMSE, OFF"), t("力 RMSE，ON Prolate", "Force RMSE, ON Prolate"), "ON Prolate ÷ OFF (×)", t("力 RMSE，ON PME", "Force RMSE, ON PME"), t("能量，OFF", "Energy, OFF"), t("能量，ON Prolate", "Energy, ON Prolate"), t("能量，ON PME", "Energy, ON PME")],
    rows: systems.map((s) => {
      const r = s.accuracy?.reference;
      const ratio = r ? ratioOf(r, "force") : null;
      return [
        systemName(s, lang),
        int(s.n_atoms),
        sci(r?.off_rel_force_rmse, 2),
        sci(r?.on_prolate_rel_force_rmse, 2),
        ratio !== null ? fixed(ratio, 2) : "n/a",
        sci(r?.on_pme_rel_force_rmse, 2),
        sci(r?.off_rel_energy_diff, 2),
        sci(r?.on_prolate_rel_energy_diff, 2),
        sci(r?.on_pme_rel_energy_diff, 2),
      ];
    }),
  };
  const tolerance = md?.settings?.ewald_tolerance;
  // ticks of a linear axis that starts at zero: "0", "2e-4", "4e-4"
  const tick = (v: number) => (v === 0 ? "0" : sci(v, 2).replace(/\.?0+e/, "e"));
  return (
    <Figure
      title={t("对收敛参考的精度", "Accuracy against a converged reference")}
      noteZh={
        fill
          ? undefined
          : `${systems.length} 个体系里最大的力误差：OFF ${sci(off, 2)}，ON（Prolate）${sci(prolate, 2)}，ON（PME）${sci(pme, 2)}${isNum(off) && isNum(prolate) && off > 0 ? `；计时用的 ON 路径的误差是 OFF 的 ${fixed(prolate / off, 2)} 倍` : ""}。横轴从零开始：标记离左边缘的距离就是它的误差，两个标记之间的距离就是它们的差；每行右端的数是 ON（Prolate）÷ OFF。${energyWords ? energyWords.zh : ""}${isNum(tolerance) ? `两条计时的路径名义上都用 ${sci(tolerance)} 的 Ewald 容差，参考是同一个原版力收敛到远低于它的结果。` : ""}这张图回答“第 02 节里如果有加速，它是不是用更大的力误差换来的”。${systems.length < all.length ? `${all.length} 个体系里有 ${all.length - systems.length} 个没有参考，不在图里。` : ""}`
      }
      subtitle={
        fill
          ? t(`各引擎的力相对同一个收敛参考的相对 RMSE；线性轴，从零开始`, `relative RMSE of the forces of each engine against one converged reference; linear axis from zero`)
          : t(
              `同一组坐标上，各引擎对比同一个收敛参考：${forcesOnly ? "力的相对 RMSE；无量纲，线性轴，从零开始（能量在表格视图里）" : "力的相对 RMSE 和能量的相对差；无量纲，线性轴，从零开始"}`,
              `each engine at the same coordinates against one converged reference: ${forcesOnly ? "relative RMSE of the forces; dimensionless, linear axis from zero (the energies are in the table view)" : "relative RMSE of the forces and relative difference of the energy; dimensionless, linear axes from zero"}`,
            )
      }
      legend={REFERENCE_SERIES.map((series) => ({ label: seriesLabel(series, fill), color: series.color, shape: series.shape === "open" ? ("ring" as const) : series.shape }))}
      table={table}
      fill={fill}
      note={
        fill ? undefined : (
          <span className="flex flex-col gap-1.5">
            <span>
              Largest force error over {systems.length} {systems.length === 1 ? "system" : "systems"}: <strong className="font-semibold text-ink">OFF {sci(off, 2)}</strong>,{" "}
              <strong className="font-semibold text-ink">ON with Prolate {sci(prolate, 2)}</strong>, ON with PME {sci(pme, 2)}
              {isNum(off) && isNum(prolate) && off > 0 ? `; the error of the timed ON arm is ${fixed(prolate / off, 2)} times that of OFF` : ""}. The axes start at zero, so the distance of a mark from the
              left edge is its error and the gap between two marks is their difference; the number at the right of each row is ON with Prolate ÷ OFF.
              {energyWords ? <span data-energy-words>{` ${energyWords.en}`}</span> : ""}
              {isNum(tolerance) ? ` Both timed arms run at a nominal Ewald tolerance of ${sci(tolerance)}; the reference is the same stock force converged far below it.` : ""} This is the figure that
              says whether a speedup in section 02, if there is one, comes with a larger force error. The reference, in the words of the result file: <Verbatim>{systems[0].accuracy?.reference?.description ?? "not described"}</Verbatim>.
            </span>
            {systems.length < all.length && (
              <Status kind="none">
                {all.length - systems.length} of {all.length} systems have no reference; they are not in this figure
              </Status>
            )}
          </span>
        )
      }
    >
      {(width, room) => {
        const half = width >= 820 && !forcesOnly ? Math.floor((width - 32) / 2) : width;
        const rowHeight = rowHeightFor(room, systems.length);
        return (
          <div className="flex flex-wrap gap-x-8 gap-y-4">
            <RowChart width={half} rows={rows("force")} scale="linear" fromZero xTitle={fill ? t("对参考的力误差", "force error against the reference") : t("对参考的相对力 RMSE", "relative force RMSE against the reference")} format={tick} labelWidth={fill ? 150 : 132} rowHeight={rowHeight} resultTitle={fill ? "ON ÷ OFF" : "ON Prolate ÷ OFF"} />
            {!forcesOnly && <RowChart width={half} rows={rows("energy")} scale="linear" fromZero xTitle={t("对参考的相对能量差", "relative energy difference against the reference")} format={tick} labelWidth={132} rowHeight={rowHeight} resultTitle="ON Prolate ÷ OFF" />}
          </div>
        );
      }}
    </Figure>
  );
}

const OBSERVABLES = [
  { key: "temperature_k", title: "temperature, K", zh: "温度，K", unit: "K", digits: 1, tipDigits: 2 },
  { key: "density_g_ml", title: "density, g/mL", zh: "密度，g/mL", unit: "g/mL", digits: 3, tipDigits: 4 },
] as const;

export function Trajectories({ demo1 }: { demo1: MdValidationBlock }) {
  const { t, lang } = useLang();
  const [hoverX, setHoverX] = useState<number | null>(null);
  const series = demo1.series ?? {};
  const arms = ARMS.filter((a) => finite(series[a.key]?.time_ps).length > 0);
  if (!arms.length) return <Empty what={t("demo1 写了汇总，但时间序列（demo1_off.csv、demo1_on.csv）缺失。", "demo1 wrote its summary, but the time series (demo1_off.csv, demo1_on.csv) are missing.")} command="bash in_env.sh python demo1_simple_md.py" />;
  const results = demo1.results ?? {};
  // the table twin of the chart: every plotted sample (both arms report at the same times)
  const times = series[arms[0].key]?.time_ps ?? [];
  const table: TableSpec = {
    head: [t("时间，ps", "Time, ps"), ...arms.flatMap((a) => [`${a.label} ${t("温度，K", "temperature, K")}`, `${a.label} ${t("密度，g/mL", "density, g/mL")}`, `${a.label} ${t("势能，kJ/mol", "potential, kJ/mol")}`])],
    rows: times.map((t, i) => [
      fixed(t, 1),
      ...arms.flatMap((a) => [fixed(series[a.key]?.temperature_k?.[i], 2), fixed(series[a.key]?.density_g_ml?.[i], 4), fixed(series[a.key]?.potential_kj_mol?.[i], 1)]),
    ]),
  };
  // the averages demo1 reports, always on show under the charts; the error is the block standard error when the file has it
  const cmp = demo1.comparison;
  const blockErrors = arms.some((a) => isNum(results[a.key]?.temperature_k?.sem_block));
  const nBlocks = results[arms[0].key]?.temperature_k?.n_blocks;
  // demo1 records the difference of every observable in combined standard errors: the potential energy as well
  const sigmaOf = { temperature_k: cmp?.temperature_diff_sigma, density_g_ml: cmp?.density_diff_sigma, potential_kj_mol: cmp?.potential_diff_sigma } as const;
  // the set point, when one can be had (demo1's own record, or demo2's from the same cupo_common.py): both arms are then also read against it, not only against each other
  const setPoint = setPointOf(demo1);
  const summary: TableSpec = {
    head: [t("物理量（运行的后半段）", "Quantity (second half of the run)"), ...arms.map((a) => `${a.label}${t("，均值 ± ", ", mean ± ")}${blockErrors ? t("块标准误", "block SE") : t("朴素标准误", "naive SE")}`), "ON − OFF", t("相当于几个合并标准误", "In combined standard errors")],
    rows: (
      [
        [t("温度，K", "Temperature, K"), "temperature_k", 2],
        [t("密度，g/mL", "Density, g/mL"), "density_g_ml", 4],
        // whole kJ/mol, as the workbench prints it; the ± beside it, from the reader's own run, says how much of that is significant
        [t("势能，kJ/mol", "Potential energy, kJ/mol"), "potential_kj_mol", 0],
      ] as const
    ).map(([label, key, digits]) => [
      label,
      ...arms.map((a) => `${fixed(results[a.key]?.[key]?.mean, digits)} ± ${fixed(results[a.key]?.[key]?.sem_block ?? results[a.key]?.[key]?.sem_naive, digits)}`),
      isNum(results.on?.[key]?.mean) && isNum(results.off?.[key]?.mean) ? signed((results.on?.[key]?.mean as number) - (results.off?.[key]?.mean as number), digits) : "n/a",
      isNum(sigmaOf[key]) ? fixed(Math.abs(sigmaOf[key] as number), 1) : "n/a",
    ]),
  };
  if (setPoint) summary.rows.splice(1, 0, [t(`恒温器的设定值，K（${setPoint.source.zh}）`, `Set point of the thermostat, K (${setPoint.source.en})`), ...arms.map(() => fixed(setPoint.kelvin, 2)), "", ""]);
  const twoRates = arms.some((a) => isNum(results[a.key]?.ns_per_day_p50));
  if (twoRates) summary.rows.push([t("ns/day，各报告区间的中位数（p05–p95）", "ns/day, median over the report intervals (p05–p95)"), ...arms.map((a) => `${nsPerDay(results[a.key]?.ns_per_day_p50)} (${nsPerDay(results[a.key]?.ns_per_day_p05)}–${nsPerDay(results[a.key]?.ns_per_day_p95)})`), "", ""]);
  summary.rows.push([t("整段运行的 ns/day，含每个报告区间的一次读数", "ns/day of the whole run, one read-out per report interval included"), ...arms.map((a) => nsPerDay(results[a.key]?.ns_per_day_including_reporting)), "", ""]);
  summary.rows.push([t("参与平均的样本数", "Samples averaged"), ...arms.map((a) => int(results[a.key]?.samples)), "", ""]);
  summary.rows.push([
    t("运行前后 GPU 被别的任务占用", "GPU shared with another job around the run"),
    ...arms.map((a) => (results[a.key]?.disturbed === true ? t("是（带标记）", "yes (flagged)") : results[a.key]?.disturbed === false ? t("否", "no") : results[a.key]?.disturbed === null ? t("未知（带标记）", "unknown (flagged)") : t("没有记录", "not recorded"))),
    "",
    "",
  ]);
  const value = (s: Demo1Series | undefined, key: keyof Demo1Series, x: number) => {
    const i = nearestIndex(s?.time_ps ?? [], x);
    const column = s?.[key];
    return i >= 0 && Array.isArray(column) ? column[i] : null;
  };
  return (
    <Figure
      title={t("自由轨迹：两条路径的温度和密度", "Free trajectories: temperature and density of both arms")}
      noteZh={`两条路径从同一个平衡态出发，但随机数流不同，所以两条曲线不会逐点重合；应该一致的是它们涨落的范围，右边的分布图显示的就是这一点（边缘的短线是后半段的均值）。${blockErrors ? `图下的 ± 是后半段 ${isNum(nBlocks) ? nBlocks : 5} 个块均值给出的标准误；最后一列把两个均值之差除以两条路径的合并标准误。` : "这个文件只有朴素标准误，它忽略时间相关，是个下界，也就给不出“相当于几个合并标准误”。"}${setPoint ? setPoint.full.zh : ""}`}
      subtitle={t(
        `${int(demo1.n_atoms)} 个原子 · ${(demo1.ensemble ?? "").toUpperCase()} · 每条路径 ${fixed(demo1.settings?.ps, 0)} ps，每 ${fixed(demo1.settings?.report_ps, 1)} ps 一个样本`,
        `${int(demo1.n_atoms)} atoms · ${(demo1.ensemble ?? "").toUpperCase()} · ${fixed(demo1.settings?.ps, 0)} ps per arm, one sample every ${fixed(demo1.settings?.report_ps, 1)} ps`,
      )}
      legend={arms.map((a) => ({ label: a.long, color: a.color, shape: "line" as const }))}
      table={table}
      note={
        <>
          Both arms start from the same equilibrated state but use different random-number streams, so the two traces are not expected to coincide point by point: what
          must agree is where they fluctuate, which the distributions on the right show (the short ticks at their edge mark the means of the second half).{" "}
          {blockErrors
            ? `The ± under the charts is the standard error from ${isNum(nBlocks) ? nBlocks : 5} block means over the second half; the last column sets the difference of the two means against the combined error of both arms.`
            : "This file has only the naive standard error, which ignores time correlation and is therefore a lower bound; it gives no difference in units of a combined error."}
          {cmp?.speed_ratio_note ? ` On speed: ${cmp.speed_ratio_note}.` : ""}
          {setPoint ? <span data-set-point={setPoint.borrowed ? "demo2" : "demo1"}>{` ${setPoint.full.en}`}</span> : ""}
        </>
      }
    >
      {(width) => {
        const histW = width >= 720 ? 170 : 0;
        const lineW = width - histW - (histW ? 12 : 0);
        const height = 210;
        return (
          <div className="space-y-2">
            {OBSERVABLES.map((obs) => {
              const domain = extent(arms.flatMap((a) => series[a.key]?.[obs.key] ?? [])) ?? [0, 1];
              const pad = (domain[1] - domain[0]) * 0.05;
              const yDomain: [number, number] = [domain[0] - pad, domain[1] + pad];
              const scale = yScaleFor(yDomain, height);
              return (
                <div key={obs.key} className="print-stack flex items-start gap-3">
                  <LineChart
                    width={lineW}
                    height={height}
                    series={arms.map((a) => ({ key: a.key, label: a.label, color: a.color, x: series[a.key]?.time_ps ?? [], y: series[a.key]?.[obs.key] ?? [] }))}
                    yScale={scale}
                    xTitle={t("时间，ps", "time, ps")}
                    yTitle={lang === "zh" ? obs.zh : obs.title}
                    yFormat={(v) => fixed(v, obs.digits)}
                    refLines={obs.key === "temperature_k" && setPoint ? [{ y: setPoint.kelvin, label: pick(setPoint.label, lang) }] : undefined}
                    hoverX={hoverX}
                    onHover={setHoverX}
                    ariaLabel={`${obs.title} over time for both arms`}
                    renderTip={(x) => (
                      <>
                        <TipTitle>t = {fixed(x, 1)} ps</TipTitle>
                        <TipGrid
                          head={arms.map((a) => ({ label: a.label, color: a.color }))}
                          rows={OBSERVABLES.map((o) => [lang === "zh" ? o.zh : o.title, ...arms.map((a) => fixed(value(series[a.key], o.key, x), o.tipDigits))])}
                        />
                      </>
                    )}
                  />
                  {histW > 0 && (
                    <Histogram
                      width={histW}
                      height={height}
                      top={LINE_MARGIN.top}
                      scale={scale}
                      unit={obs.unit}
                      digits={obs.tipDigits}
                      series={arms.map((a) => ({ key: a.key, label: a.label, color: a.color, values: series[a.key]?.[obs.key] ?? [], mean: results[a.key]?.[obs.key]?.mean }))}
                    />
                  )}
                </div>
              );
            })}
            <DataTable table={summary} className="mt-2" />
          </div>
        );
      }}
    </Figure>
  );
}

export function Agreement({ md }: { md: MdBlock | null | undefined }) {
  const { t } = useLang();
  return (
    <Section
      id="agreement"
      no="04"
      title={t("一致性与精度", "Agreement and accuracy")}
      lead={t(
        "加速只有在物理不变时才算数。先做严格的检验：同一组坐标分别交给两条路径，比较能量和力。再把每条路径单独和一个收敛参考比较，看如果有加速，它是不是用力的误差换来的。",
        "A speedup only counts if the physics is unchanged. First the strict test: the same coordinates go through both arms and the energies and forces are compared. Then each arm on its own against one converged reference, which says whether a speedup, if there is one, was bought with force error.",
      )}
    >
      <SinglePoint md={md} />
      <ReferenceFigure md={md} />
    </Section>
  );
}
