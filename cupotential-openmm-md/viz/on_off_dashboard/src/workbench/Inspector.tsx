/**
 * The right rail: what the selection is worth. A result card (for the FEP edge, a card in the
 * manner of FEP+: both ligands in 2D, the predicted relative binding free energy of both engines
 * against experiment, the thermodynamic cycle, ON minus OFF in sigma, the wall time of the edge),
 * then VALIDATION (value, limit, verdict), NOT CHECKED (what this run does not show, and why),
 * THIS RUN (machine, versions, code fingerprints, the command that reproduces it) and DOWNLOADS.
 */
import { AlertTriangle, ArrowRight, Check, FileJson, FileSpreadsheet, FileText, Image as ImageIcon, Info } from "lucide-react";
import { useState } from "react";
import type { ReactNode } from "react";

import { useLang } from "@/i18n";
import type { Bi } from "@/i18n";
import { PUBLISHED, armGpu, setPointOf } from "@/lib/derive";
import { fepProtocol } from "@/lib/fepProtocol";
import type { ProtocolRow } from "@/lib/fepProtocol";
import { compactAtoms, duration, fixed, int, isNum, nsPerDay, simLength, times } from "@/lib/format";
import type { Arm, ArmKey, BindingLigand, Dashboard, Environment, MeanSem } from "@/lib/types";
import { resolutionWords, timeVerdict } from "@/lib/verdict";
import type { MolContact } from "@/mol/api";
import { interactionLegend } from "@/mol/engine";
import type { Trajectory } from "@/mol/frames";
import type { ThemeName } from "@/mol/palette";
import { Depiction as LigandDepiction, ThermoCycle, uniqueGroup } from "@/sections/FepBinding";
import { Quoted, Verbatim } from "@/sections/kit";

import { downloadDataUrl, downloadText, edgeJson, legCsv, systemCsv, systemJson, trajectoryCsv, trajectoryJson } from "./downloads";
import { ARM_KEYS, edgeCaveat, kcal, legArms, referenceTitle, span } from "./model";
import type { EdgeItem, LegItem, Mark, Project, Selection, SystemItem, TrajectoryItem } from "./model";
import { notChecked } from "./notChecked";
import { raceModel } from "./race";
import type { StageApi } from "./stage";
import { ArmChip, CopyButton, Panel, VerdictBadge, useBox } from "./ui";
import { edgeValidation, systemValidation, tally, trajectoryValidation } from "./validation";
import type { ValidationRow } from "./validation";

/** "Val981" from "VAL" and 981: a residue as a chemist writes it. */
export function residueLabel(resname: string, resid: number): string {
  return `${resname.charAt(0).toUpperCase()}${resname.slice(1).toLowerCase()}${resid}`;
}

function usePick(): (text: Bi) => string {
  const { lang } = useLang();
  return (text) => (lang === "zh" ? text.zh : text.en);
}

/** A two-arm table: one row per quantity, OFF and ON side by side. */
function ArmTable({ rows }: { rows: [string, ReactNode, ReactNode][] }) {
  return (
    <table className="arm-table">
      <thead>
        <tr>
          <th />
          <th>
            <span className="inline-flex items-center gap-1.5">
              <ArmChip arm="off" /> OFF
            </span>
          </th>
          <th>
            <span className="inline-flex items-center gap-1.5">
              <ArmChip arm="on" /> ON
            </span>
          </th>
        </tr>
      </thead>
      <tbody>
        {rows.map(([name, off, on]) => (
          <tr key={name}>
            <th scope="row">{name}</th>
            <td>{off}</td>
            <td>{on}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Marks({ marks }: { marks: Mark[] }) {
  const pick = usePick();
  const { t } = useLang();
  if (!marks.length) return null;
  return (
    <ul className="marks">
      {marks.map((mark, i) => (
        <li key={`${mark.code}-${mark.scope}-${i}`} className={mark.kind === "note" ? "mark-note" : "mark-flag"} data-mark-code={mark.code} data-mark-scope={mark.scope || "run"}>
          {mark.kind === "note" ? <Info size={12} strokeWidth={2.4} aria-label={t("说明", "note")} /> : <AlertTriangle size={12} strokeWidth={2.6} aria-label={t("标记", "flag")} />}
          <span>
            {mark.scope && <b>{mark.scope} </b>}
            {pick(mark.text)}
          </span>
        </li>
      ))}
    </ul>
  );
}

// ---- result cards --------------------------------------------------------------------------------

/**
 * The like-for-like figure beside NVIDIA's published range. The published numbers are the largest
 * speedup per GPU over systems of 24k to 409k atoms; a single system of this page is not set against
 * them. What compares is the largest speedup on this GPU among the systems of at least that size.
 * The published sizes are stated to the thousand ("24k"), so a system counts by its size to the
 * thousand as well: the list beside this card prints the same rounded number.
 */
function publishedContext(project: Project): { best: SystemItem; size: string } | null {
  const thousands = (atoms: number) => Math.round(atoms / 1000);
  const eligible = [...project.proteins, ...project.references].filter((s) => isNum(s.speedup) && isNum(s.atoms) && thousands(s.atoms) >= thousands(PUBLISHED.atomsLow));
  if (!eligible.length) return null;
  return { best: eligible.reduce((a, b) => ((b.speedup as number) > (a.speedup as number) ? b : a)), size: compactAtoms(PUBLISHED.atomsLow) };
}

function SystemCard({ item, project }: { item: SystemItem; project: Project }) {
  const { t, lang } = useLang();
  const run = item.run;
  const title = item.group === "protein" ? item.title : lang === "zh" ? referenceTitle(item).zh : referenceTitle(item).en;
  const arm = (key: ArmKey): Arm | undefined => run?.[key];
  const cellOf = (text: (arm: Arm) => string): [ReactNode, ReactNode] => [arm("off") ? text(arm("off") as Arm) : "n/a", arm("on") ? text(arm("on") as Arm) : "n/a"];
  const envelope = span(run?.speedup_low, run?.speedup_high);
  const perRepeat = span(run?.speedup_per_repeat_min, run?.speedup_per_repeat_max);
  const context = publishedContext(project);
  return (
    <div className="card">
      <div className="card-head">
        <div className="min-w-0">
          <div className="card-title">{title}</div>
          <div className="card-sub">
            {item.group === "protein" ? t("JACS / FEP+ 基准集", item.system.group ?? "benchmark protein") : t("参考体系", "reference system")}
            {isNum(item.atoms) ? ` · ${int(item.atoms)} ${t("个原子", "atoms")}` : ""}
            {item.ensemble ? ` · ${item.ensemble.toUpperCase()}` : ""}
          </div>
        </div>
        {item.quality === "clean" ? (
          <span className="quality quality-clean">
            <Check size={11} strokeWidth={3} aria-hidden /> {t("干净", "clean")}
          </span>
        ) : item.quality === "flagged" ? (
          <span className="quality quality-flagged">
            <AlertTriangle size={11} strokeWidth={2.6} aria-hidden /> {t("带标记", "flagged")}
          </span>
        ) : null}
      </div>
      {isNum(run?.speedup) ? (
        <>
          <div className="card-hero">
            <span className="card-hero-number">{times(run.speedup)}</span>
            <span className="card-hero-what">
              ON ÷ OFF
              <br />
              <span className="text-ink-3">{t("两条路径合并中位数之比", "ratio of the pooled medians")}</span>
            </span>
          </div>
          <dl className="card-facts">
            {envelope && (
              <>
                <dt>{t("包络", "envelope")}</dt>
                <dd>
                  {envelope}× <span className="text-ink-3">{t("（两条路径取相反的界，不是置信区间）", "(opposite bounds of the arms, not a confidence interval)")}</span>
                </dd>
              </>
            )}
            {perRepeat && (
              <>
                <dt>{t("逐次重复", "per repeat")}</dt>
                <dd>{perRepeat}×</dd>
              </>
            )}
          </dl>
          {context && (
            <p className="card-note" data-published-context>
              {t(
                `和公布的数字可比的是：这块 GPU 上、至少 ${context.size} 原子（按公布时的千位取整）的体系里最大的加速比是 ${times(context.best.speedup)}（${context.best.name.zh}，${context.best.quality === "clean" ? "干净" : context.best.quality === "flagged" ? "带标记" : "没有判定"}）；NVIDIA 公布的是另外七种 GPU 上每种 GPU 的最大加速比，${PUBLISHED.low}–${PUBLISHED.high}×。`,
                `Like for like with the published numbers: the largest speedup on this GPU among systems of at least ${context.size} atoms (sizes to the thousand, as published) is ${times(context.best.speedup)} (${context.best.name.en}, ${context.best.quality === "clean" ? "clean" : context.best.quality === "flagged" ? "flagged" : "no verdict"}); published is the largest speedup per GPU on seven other GPUs, ${PUBLISHED.low}–${PUBLISHED.high}×.`,
              )}
            </p>
          )}
          <ArmTable
            rows={[
              ["ns/day", ...cellOf((a) => nsPerDay(a.ns_per_day))],
              [run?.on?.bounds_kind === "p05-p95" ? "p05–p95" : t("最慢–最快", "min–max"), ...cellOf((a) => (isNum(a.ns_per_day_low) && isNum(a.ns_per_day_high) ? `${nsPerDay(a.ns_per_day_low)}–${nsPerDay(a.ns_per_day_high)}` : "n/a"))],
              ["ms/step", ...cellOf((a) => fixed(a.ms_per_step, 3))],
              [t("ns/day 每瓦 GPU 整板功率", "ns/day per W of GPU board power"), ...cellOf((a) => fixed(a.ns_per_day_per_gpu_board_watt, 1))],
              [t("GPU 核心频率", "GPU core clock"), ...cellOf((a) => (isNum(armGpu(a).clockMhz) ? `${int(armGpu(a).clockMhz)} MHz` : "n/a"))],
              [t("GPU 整板功率", "GPU board power"), ...cellOf((a) => (isNum(armGpu(a).powerW) ? `${fixed(armGpu(a).powerW, 1)} W` : "n/a"))],
              [t("GPU 利用率", "GPU utilisation"), ...cellOf((a) => (isNum(armGpu(a).utilizationPct) ? `${fixed(armGpu(a).utilizationPct, 0)} %` : "n/a"))],
              [t("首次使用", "first use"), ...cellOf((a) => duration(a.first_use_seconds))],
              [t("计时块", "timed blocks"), ...cellOf((a) => (isNum(a.n_blocks) ? `${a.n_blocks}${isNum(a.n_repeats) ? ` (${a.n_repeats} × ${Math.round(a.n_blocks / Math.max(1, a.n_repeats))})` : ""}` : "n/a"))],
            ]}
          />
        </>
      ) : (
        <p className="card-note">{item.missing ?? t("这个体系没有两条路径齐全的测量。", "No measurement with both arms for this system.")}</p>
      )}
      {isNum(run?.speedup) && <p className="card-note">{t("频率、功率和利用率：计时段内采样的中位数，再取各次重复的中位数。", "Clock, power and utilisation: median of the samples in the timed section, then the median over the repeats.")}</p>}
      <Marks marks={item.marks} />
    </div>
  );
}

function TrajectoryCard({ item, trajectory }: { item: TrajectoryItem; trajectory: Trajectory | null }) {
  const { t } = useLang();
  const demo1 = item.demo1;
  const race = raceModel(demo1);
  const result = (key: ArmKey) => demo1.results?.[key];
  const stat = (key: ArmKey, name: "temperature_k" | "density_g_ml" | "potential_kj_mol", digits: number): ReactNode => {
    const value: MeanSem | undefined = result(key)?.[name];
    return isNum(value?.mean) ? `${fixed(value.mean, digits)} ± ${fixed(value.sem_block ?? value.sem_naive, digits)}` : "n/a";
  };
  const arm = (key: ArmKey) => race?.arms.find((a) => a.key === key);
  const ratio = race && race.first !== race.last ? race.first.nsPerDay / race.last.nsPerDay : null;
  const frames = ARM_KEYS.map((key) => trajectory?.arms[key]?.frames.length).filter(isNum);
  // the set point of the thermostat, when one can be had (demo1's own record, or demo2's from the same cupo_common.py): both arms are then read against it as well
  const setPoint = setPointOf(demo1);
  const pick = usePick();
  return (
    <div className="card">
      <div className="card-head">
        <div className="min-w-0">
          <div className="card-title">
            {item.target} {simLength(item.lengthPs)}
          </div>
          <div className="card-sub">
            {demo1.system ? <Verbatim>{demo1.system}</Verbatim> : "demo1"}
            {isNum(item.atoms) ? ` · ${int(item.atoms)} ${t("个原子", "atoms")}` : ""}
            {demo1.ensemble ? ` · ${demo1.ensemble.toUpperCase()}` : ""}
          </div>
        </div>
      </div>
      {isNum(ratio) && (
        <div className="card-hero">
          <span className="card-hero-number">{times(ratio)}</span>
          <span className="card-hero-what">
            {race?.first.label} ÷ {race?.last.label}
            <br />
            <span className="text-ink-3">{t("每条路径只跑一次；基准测试看 demo2", "one run per arm; demo2 is the benchmark")}</span>
          </span>
        </div>
      )}
      <ArmTable
        rows={[
          [t("ns/day（中位数）", "ns/day (median)"), nsPerDay(arm("off")?.nsPerDay), nsPerDay(arm("on")?.nsPerDay)],
          ["p05–p95", isNum(arm("off")?.low) ? `${nsPerDay(arm("off")?.low)}–${nsPerDay(arm("off")?.high)}` : "n/a", isNum(arm("on")?.low) ? `${nsPerDay(arm("on")?.low)}–${nsPerDay(arm("on")?.high)}` : "n/a"],
          [t("按中位速率所需的 GPU 时间", "GPU time at the median rate"), duration(arm("off")?.seconds), duration(arm("on")?.seconds)],
          [t("实测墙钟（含输出）", "measured wall, with reporting"), duration(result("off")?.wall_seconds), duration(result("on")?.wall_seconds)],
        ]}
      />
      <div className="card-section">{t("同样的物理？后半段的均值 ± 块标准误", "Same physics? Second-half mean ± block standard error")}</div>
      <ArmTable
        rows={[
          [t("温度，K", "T, K"), stat("off", "temperature_k", 2), stat("on", "temperature_k", 2)],
          ...(setPoint ? ([[t("设定值，K", "set point, K"), fixed(setPoint.kelvin, 2), fixed(setPoint.kelvin, 2)]] as [string, ReactNode, ReactNode][]) : []),
          [t("密度，g/mL", "ρ, g/mL"), stat("off", "density_g_ml", 4), stat("on", "density_g_ml", 4)],
          [t("势能，kJ/mol", "U, kJ/mol"), stat("off", "potential_kj_mol", 0), stat("on", "potential_kj_mol", 0)],
        ]}
      />
      {setPoint && (
        <p className="card-note" data-set-point={setPoint.borrowed ? "demo2" : "demo1"}>
          {pick(setPoint.text)}
          {t("偏差背后的原因没有考察，见“没有检查的”。", " What lies behind an offset is not examined: see Not checked.")}
        </p>
      )}
      <p className="card-note">
        {frames.length
          ? <Quoted quotes={[trajectory?.selection]} text={t(`每条路径 ${Math.min(...frames)} 帧（${trajectory?.selection || "保存的原子"}；水没有保存）。播放时在相邻两帧之间线性插值；所有帧都叠合到第一帧上。`, `${Math.min(...frames)} stored frames per arm (${trajectory?.selection || "the stored atoms"}; the water is not stored). Playback blends linearly between stored frames; every frame is superposed on the first one.`)} />
          : t("结果里没有轨迹帧，所以没有三维播放；时钟和图表照常。", "The result set holds no frames, so there is no 3D playback; the clocks and charts work as usual.")}
      </p>
    </div>
  );
}

/** One ligand of the pair: its 2D depiction (the report's own, themed), its name and its experimental ΔG with the unit. */
function Depiction({ ligand, fallback }: { ligand: BindingLigand | undefined; fallback: string }) {
  const { t } = useLang();
  const name = ligand?.name ?? fallback;
  return (
    <figure className="ligand">
      <div className="ligand-chip">
        <LigandDepiction ligand={ligand} className="h-full w-full" />
      </div>
      <figcaption>
        <span className="ligand-name">{name}</span>
        <span className="ligand-exp">
          {isNum(ligand?.exp_dg_kcal_mol) ? (
            <>
              {t("实验", "exp.")} ΔG <span className="whitespace-nowrap">{fixed(ligand.exp_dg_kcal_mol, 2)} kcal/mol</span>
            </>
          ) : (
            t("没有实验值", "no experimental value")
          )}
        </span>
      </figcaption>
    </figure>
  );
}

/** ΔΔG of binding of both engines against the experiment, on one kcal/mol axis: a dot and ±1 sigma each. */
function DdgPlot({ edge }: { edge: EdgeItem }) {
  const { t } = useLang();
  const binding = edge.binding;
  const rows: { key: string; label: string; value: number; sigma: number | null; color: string }[] = [];
  const experiment = binding?.experiment?.ddg_bind_kcal_mol;
  if (isNum(experiment)) rows.push({ key: "exp", label: t("实验", "experiment"), value: experiment, sigma: null, color: "var(--ink)" });
  for (const key of ARM_KEYS) {
    const engine = binding?.engines?.[key];
    if (isNum(engine?.ddg_bind_kcal_mol)) rows.push({ key, label: key.toUpperCase(), value: engine.ddg_bind_kcal_mol, sigma: isNum(engine.ddg_bind_sigma) ? engine.ddg_bind_sigma : null, color: key === "off" ? "var(--off)" : "var(--on)" });
  }
  if (!rows.length) return null;
  const lows = rows.map((r) => r.value - (r.sigma ?? 0));
  const highs = rows.map((r) => r.value + (r.sigma ?? 0));
  const reach = Math.max(1, Math.abs(Math.min(...lows, 0)), Math.abs(Math.max(...highs, 0))) * 1.12;
  const W = 316;
  const [left, right] = [82, 96];
  const plot = W - left - right;
  const sx = (value: number) => left + ((value + reach) / (2 * reach)) * plot;
  const H = rows.length * 20 + 22;
  const tick = reach > 3 ? 2 : 1;
  const tickValues: number[] = [];
  for (let value = -Math.floor(reach / tick) * tick; value <= reach; value += tick) tickValues.push(value);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart block w-full" role="img" aria-label={t("结合 ΔΔG：两个引擎的预测与实验值", "ΔΔG of binding: the prediction of both engines and the experiment")}>
      {tickValues.map((value) => (
        <g key={value}>
          <line x1={sx(value)} x2={sx(value)} y1={2} y2={H - 18} stroke={value === 0 ? "var(--axis)" : "var(--grid)"} />
          <text className="axis-text" x={sx(value)} y={H - 6} textAnchor="middle">
            {value > 0 ? `+${value}` : value === 0 ? "0" : `−${Math.abs(value)}`}
          </text>
        </g>
      ))}
      <text className="axis-text" x={W - 2} y={H - 6} textAnchor="end">
        kcal/mol
      </text>
      {rows.map((row, i) => {
        const y = 12 + i * 20;
        return (
          <g key={row.key}>
            <text className="axis-text" x={left - 8} y={y} dy="0.32em" textAnchor="end" style={{ fill: "var(--ink)", fontWeight: row.key === "exp" ? 400 : 600 }}>
              {row.label}
            </text>
            {row.sigma !== null && (
              <g stroke={row.color} strokeWidth={2}>
                <line x1={sx(row.value - row.sigma)} x2={sx(row.value + row.sigma)} y1={y} y2={y} />
                <line x1={sx(row.value - row.sigma)} x2={sx(row.value - row.sigma)} y1={y - 4} y2={y + 4} />
                <line x1={sx(row.value + row.sigma)} x2={sx(row.value + row.sigma)} y1={y - 4} y2={y + 4} />
              </g>
            )}
            {row.key === "exp" ? <path d={`M${sx(row.value)},${y - 5} l5,5 l-5,5 l-5,-5 z`} fill={row.color} /> : <circle cx={sx(row.value)} cy={y} r={4.5} fill={row.color} stroke="var(--surface)" strokeWidth={1.5} />}
            <text className="mark-value" x={W - right + 8} y={y} dy="0.32em" style={{ fontSize: 11 }}>
              {kcal(row.value)}
              {row.sigma !== null ? ` ± ${fixed(row.sigma, 2)}` : ""}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

/**
 * The thermodynamic cycle of a relative binding free energy when the data holds no binding summary
 * (one leg only, or no summary file); the leg on show is drawn heavier. It is laid out as
 * ThermoCycle lays it out with a summary: the ligands in water on top, bound below, so the dashed
 * binding arrows point down in both and the same panel does not turn over when a leg is missing.
 */
function CycleFallback({ edge, legId, onLeg }: { edge: EdgeItem; legId: string; onLeg: (id: string) => void }) {
  const { t } = useLang();
  const has = (id: string) => edge.legs.some((leg) => leg.id === id);
  // Sizes in the units of the viewBox. A node holds two lines that do not touch ("ejm_31 · TYK2"
  // over "bound"), and the gap between the nodes holds the longest arrow label ("ΔG complex leg").
  const W = 316;
  const H = 134;
  const box = { w: 100, h: 34 };
  const [x1, x2, y1, y2] = [4, W - 4 - box.w, 6, H - 4 - box.h];
  const node = (x: number, y: number, text: string, sub: string) => (
    <g>
      <rect x={x} y={y} width={box.w} height={box.h} fill="var(--surface-2)" stroke="var(--rule)" />
      <text x={x + box.w / 2} y={y + 14} textAnchor="middle" className="mark-label" style={{ fill: "var(--ink)", fontWeight: 600, fontSize: 11.5 }}>
        {text}
      </text>
      <text x={x + box.w / 2} y={y + 27} textAnchor="middle" className="axis-text">
        {sub}
      </text>
    </g>
  );
  const legArrow = (id: string, y: number, label: string) => {
    const active = legId === id;
    const present = has(id);
    return (
      <g
        className={present ? "cycle-leg" : undefined}
        role={present ? "button" : undefined}
        tabIndex={present ? 0 : undefined}
        aria-label={present ? t(`显示${id === "complex" ? "复合物" : "溶剂"}支`, `Show the ${id} leg`) : undefined}
        aria-pressed={present ? active : undefined}
        onClick={present ? () => onLeg(id) : undefined}
        onKeyDown={present ? (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); event.stopPropagation(); onLeg(id); } } : undefined}
      >
        <rect x={x1 + box.w} y={y - 16} width={x2 - x1 - box.w} height={32} fill="transparent" />
        <line x1={x1 + box.w + 4} x2={x2 - 9} y1={y + 7} y2={y + 7} stroke="var(--ink)" strokeWidth={active ? 2.4 : 1.2} strokeDasharray={present ? undefined : "3 3"} opacity={present ? 1 : 0.5} />
        <path d={`M${x2 - 4},${y + 7} l-7,-4 v8 z`} fill="var(--ink)" opacity={present ? 1 : 0.5} />
        <text x={W / 2} y={y - 3} textAnchor="middle" className="axis-text" style={{ fill: "var(--ink)", fontWeight: active ? 700 : 400 }}>
          {label}
        </text>
      </g>
    );
  };
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart block w-full" role="group" aria-label={t("热力学循环：相对结合自由能 = 复合物支 − 溶剂支", "Thermodynamic cycle: the relative binding free energy is the complex leg minus the solvent leg")}>
      {node(x1, y1, edge.ligandA, t("水中", "in water"))}
      {node(x2, y1, edge.ligandB, t("水中", "in water"))}
      {node(x1, y2, `${edge.ligandA} · ${edge.target || "P"}`, t("结合态", "bound"))}
      {node(x2, y2, `${edge.ligandB} · ${edge.target || "P"}`, t("结合态", "bound"))}
      {legArrow("solvent", y1 + box.h / 2, t("ΔG 溶剂支", "ΔG solvent leg"))}
      {legArrow("complex", y2 + box.h / 2, t("ΔG 复合物支", "ΔG complex leg"))}
      {/* the two binding steps, water -> bound, are what experiment measures; no simulation of this page computes them */}
      {[x1 + box.w / 2, x2 + box.w / 2].map((x) => (
        <g key={x}>
          <line x1={x} x2={x} y1={y1 + box.h + 3} y2={y2 - 9} stroke="var(--ink-3)" strokeDasharray="2 3" />
          <path d={`M${x},${y2 - 2} l-4,-7 h8 z`} fill="var(--ink-3)" />
        </g>
      ))}
    </svg>
  );
}

/** The contacts between the ligand and the protein as the 3D view found and drew them: kind, the two atoms, the distance. */
function Interactions({ contacts, theme }: { contacts: MolContact[] | null; theme: ThemeName }) {
  const { t, lang } = useLang();
  const legend = interactionLegend(theme);
  if (contacts === null) return <p className="card-note">{t("相互作用由三维视图计算：打开“相互作用”显示选项后列在这里。", "The interactions are computed by the 3D view: switch on the display option “interactions” to list them here.")}</p>;
  if (!contacts.length) return <p className="card-note">{t("三维视图在制备好的结构里没有找到氢键、卤键、盐桥、π-π 或阳离子-π 接触。", "The 3D view found no hydrogen bond, halogen bond, salt bridge, pi-pi or cation-pi contact in the prepared structure.")}</p>;
  return (
    <>
      <table className="contact-table" data-contacts>
        <tbody>
          {contacts.map((contact, index) => {
            const kind = legend.find((item) => item.kind === contact.kind);
            return (
              <tr key={`${contact.kind}-${contact.residueKey}-${contact.atomName}-${index}`} data-contact-row={contact.kind}>
                <td>
                  <i style={{ borderColor: kind?.color ?? "var(--ink-3)" }} aria-hidden />
                  {kind ? (lang === "zh" ? kind.label.zh : kind.label.en) : contact.kind}
                </td>
                <td className="num">
                  {contact.ligandAtom} ··· {residueLabel(contact.resname, contact.resid)} {contact.atomName}
                </td>
                <td className="num">{fixed(contact.distanceA, 1)} Å</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="card-note">{t("配体原子 ··· 残基原子，以及两者在制备好的结构里的距离（不是模拟过程中的平均）。弱的 C-H···O 和疏水接触没有列。", "Ligand atom ··· residue atom, and their distance in the prepared structure (not an average over a simulation). Weak C-H···O and hydrophobic contacts are not listed.")}</p>
    </>
  );
}

function EdgeCard({ data, edge, leg, onLeg, contacts, theme }: { data: Dashboard; edge: EdgeItem; leg: LegItem; onLeg: (id: string) => void; contacts: MolContact[] | null; theme: ThemeName }) {
  const { t } = useLang();
  const pick = usePick();
  const [boxRef, box] = useBox<HTMLDivElement>();
  const binding = edge.binding;
  const engine = (key: ArmKey) => binding?.engines?.[key];
  const pm = (value: number | null | undefined, sigma: number | null | undefined, sign = false): string => (isNum(value) ? `${sign ? kcal(value) : fixed(value, 2)}${isNum(sigma) ? ` ± ${fixed(sigma, 2)}` : ""}` : "n/a");
  // without a binding summary the legs' own free energies still fill the table
  const legDg = (id: string, key: ArmKey): [number | null | undefined, number | null | undefined] => {
    const fromBinding = id === "complex" ? [engine(key)?.dg_complex_kcal_mol, engine(key)?.dg_complex_sigma] : id === "solvent" ? [engine(key)?.dg_solvent_kcal_mol, engine(key)?.dg_solvent_sigma] : [null, null];
    if (isNum(fromBinding[0])) return fromBinding as [number, number | null | undefined];
    const arms = edge.legs.find((l) => l.id === id);
    const own = arms ? legArms(arms.fep)[key] : undefined;
    return [own?.dg_kcal_mol, own?.ddg_kcal_mol];
  };
  const comparison = binding?.comparison;
  const sigma = comparison?.on_minus_off_sigma;
  const combined = isNum(comparison?.on_minus_off_combined_sigma_kcal_mol) ? comparison.on_minus_off_combined_sigma_kcal_mol : isNum(comparison?.on_minus_off_kcal_mol) && isNum(sigma) && sigma !== 0 ? Math.abs(comparison.on_minus_off_kcal_mol / sigma) : null;
  const resolution = resolutionWords(combined, "kcal/mol");
  const [wallOff, wallOn, speedup] = [comparison?.wall_s_off, comparison?.wall_s_on, comparison?.time_to_solution_speedup];
  const thermal = timeVerdict(data).thermal;
  // the one-off parts of the ON arm's Context per leg (time_to_solution.one_off_s_on, one_off_parts_on), as the result file records them
  const oneOff = edge.legs.flatMap((entry) => {
    const tts = entry.fep.comparison?.time_to_solution;
    const parts = tts?.one_off_parts_on;
    return isNum(tts?.one_off_s_on) ? [{ leg: entry, total: tts.one_off_s_on, firstUse: parts?.first_use_s, sweep: parts?.first_sweep_s, context: parts?.context_s }] : [];
  });
  const contexts = leg.fep.contexts;
  const [gone, come] = [uniqueGroup(binding?.edge?.ligand_a), uniqueGroup(binding?.edge?.ligand_b)];
  const isComplex = leg.id === "complex" || (leg.id !== "solvent" && edge.legs.length === 1);
  return (
    <div className="card" ref={boxRef}>
      <div className="card-head">
        <div className="min-w-0">
          <div className="card-title">
            {edge.ligandA} <ArrowRight size={13} strokeWidth={2.4} className="inline -translate-y-px" aria-label="→" /> {edge.ligandB}
          </div>
          <div className="card-sub">
            {edge.target ? `${edge.target} · ` : ""}
            {t("相对结合自由能，MBAR", "relative binding free energy, MBAR")}
          </div>
        </div>
      </div>
      {binding?.edge?.ligand_a?.svg || binding?.edge?.ligand_b?.svg ? (
        <div className="ligands">
          <Depiction ligand={binding?.edge?.ligand_a} fallback={edge.ligandA} />
          <div className="ligand-change">
            <ArrowRight size={16} strokeWidth={2} className="text-ink-3" aria-hidden />
            {(gone || come) && (
              <span className="num" data-ligand-change>
                {gone ?? "∅"} → {come ?? "∅"}
              </span>
            )}
          </div>
          <Depiction ligand={binding?.edge?.ligand_b} fallback={edge.ligandB} />
        </div>
      ) : (
        <p className="card-note">{t("数据里没有两个配体的二维结构式（它们随结合汇总文件一起来）。", "The data holds no 2D depiction of the two ligands (they come with the binding summary).")}</p>
      )}
      {binding?.edge?.ligand_a?.svg && <p className="card-note !mt-1">{t("高亮的是两个配体不同的原子（RDKit 绘制）；箭头下面是变化的基团。", "Highlighted: the atoms in which the two ligands differ (drawn with RDKit); under the arrow, the group that changes.")}</p>}

      <div className="card-section">{t("结合 ΔΔG，预测对实验", "ΔΔG of binding, predicted against experiment")}</div>
      {binding ? <DdgPlot edge={edge} /> : <p className="card-note">{t("数据里没有结合汇总（demo3_fep_binding.json 要两支都完成才写出），所以没有 ΔΔG。下面是各支自己的 ΔG。", "The data holds no binding summary (demo3_fep_binding.json is written only when both legs finished), so there is no ΔΔG. The legs' own ΔG values are below.")}</p>}
      {binding && (
        <p className="card-note" data-ddg-definition>
          {t(
            `ΔΔG = ΔG 结合(${edge.ligandB}) − ΔG 结合(${edge.ligandA})；负值：${edge.ligandB} 结合得更紧。`,
            `ΔΔG = ΔG bind(${edge.ligandB}) − ΔG bind(${edge.ligandA}); negative: ${edge.ligandB} binds more tightly.`,
          )}
        </p>
      )}
      {isNum(comparison?.on_minus_off_kcal_mol) && (
        <div className="card-hero !mt-2">
          <span className="card-hero-number !text-[26px]">{isNum(sigma) ? `${fixed(Math.abs(sigma), 1)} σ` : kcal(comparison.on_minus_off_kcal_mol)}</span>
          <span className="card-hero-what">
            ON − OFF = {kcal(comparison.on_minus_off_kcal_mol)} kcal/mol
            <br />
            <span className="text-ink-3" data-sigma-size>
              {resolution ? pick(resolution) : t("σ：两个引擎标准误的合成", "σ: the two engines' standard errors combined")}
            </span>
          </span>
        </div>
      )}
      <p className="card-caveat">
        <AlertTriangle size={12} strokeWidth={2.6} aria-hidden />
        <span>{pick(edgeCaveat(edge))}</span>
      </p>

      <div className="card-section">{t("热力学循环 · 点箭头切换到那一支", "Thermodynamic cycle · click an arrow for its leg")}</div>
      {binding ? box.width > 0 && <ThermoCycle width={box.width} binding={binding} legId={leg.id} onLeg={onLeg} legs={edge.legs.map((entry) => entry.id)} /> : <CycleFallback edge={edge} legId={leg.id} onLeg={onLeg} />}
      <ArmTable
        rows={[
          [t("ΔG 复合物支", "ΔG complex"), pm(...legDg("complex", "off")), pm(...legDg("complex", "on"))],
          [t("ΔG 溶剂支", "ΔG solvent"), pm(...legDg("solvent", "off")), pm(...legDg("solvent", "on"))],
          [t("ΔΔG 结合", "ΔΔG bind"), pm(engine("off")?.ddg_bind_kcal_mol, engine("off")?.ddg_bind_sigma, true), pm(engine("on")?.ddg_bind_kcal_mol, engine("on")?.ddg_bind_sigma, true)],
        ]}
      />
      <p className="card-note">kcal/mol · ± {t("MBAR 标准误", "MBAR standard error")}</p>

      {isComplex && (
        <>
          <div className="card-section">{t("相互作用（制备好的结构）", "Interactions (prepared structure)")}</div>
          <Interactions contacts={contacts} theme={theme} />
        </>
      )}

      <div className="card-section">{t("这条边的墙钟时间（两支合计），按基准测试计", "Wall time of the edge (both legs), as benchmarked")}</div>
      {isNum(wallOff) || isNum(wallOn) ? (
        <>
          <ArmTable rows={[[t("按基准测试计的墙钟时间", "wall time as benchmarked"), duration(wallOff), duration(wallOn)]]} />
          <p className="card-note">
            {isNum(speedup)
              ? speedup >= 1
                ? t(`OFF ÷ ON = ${times(speedup)}：这条边上 ON 更快出结果。`, `OFF ÷ ON = ${times(speedup)}: ON reached the result sooner on this edge.`)
                : t(`OFF ÷ ON = ${times(speedup)}：这条边上 ON 更慢出结果。`, `OFF ÷ ON = ${times(speedup)}: ON took longer to reach the result on this edge.`)
              : ""}
            {thermal ? ` ${pick(thermal.text).replace(/^./, (c) => c.toUpperCase())}${t("。", ".")}` : ""}
          </p>
          {oneOff.length > 0 && (
            <p className="card-note" data-one-off>
              {t("ON 每支在第一个计时样本之前的一次性部分（取自结果文件）：", "One-off parts of the ON arm before its first timed sample, per leg, as the result file records them: ")}
              {oneOff
                .map((entry) => {
                  const parts = [isNum(entry.firstUse) ? t(`首次使用 ${duration(entry.firstUse)}`, `first use ${duration(entry.firstUse)}`) : null, isNum(entry.sweep) ? t(`第一次能量扫描 ${duration(entry.sweep)}`, `first energy sweep ${duration(entry.sweep)}`) : null, isNum(entry.context) ? t(`建立 Context ${duration(entry.context)}`, `Context ${duration(entry.context)}`) : null].filter(Boolean);
                  return `${pick(entry.leg.label)} ${duration(entry.total)}${parts.length ? t(`（${parts.join("，")}）`, ` (${parts.join(", ")})`) : ""}`;
                })
                .join(t("；", "; "))}
              {t(
                `。插件把设备初始化推迟到第一次使用（upstream/plugins/openmm/tests/test_compact_policy.py）${contexts === "shared" ? "；这次运行每条路径每支共用一个 Context" : ""}。`,
                `. The plugin defers its device set-up to the first use (upstream/plugins/openmm/tests/test_compact_policy.py)${contexts === "shared" ? "; this run used one shared Context per arm and leg" : ""}.`,
              )}
            </p>
          )}
        </>
      ) : (
        <p className="card-note">{t("没有结合汇总，所以没有整条边的时间。", "No binding summary, so no time for the whole edge.")}</p>
      )}
    </div>
  );
}

// ---- validation ----------------------------------------------------------------------------------

function Validation({ rows }: { rows: ValidationRow[] }) {
  const { t } = useLang();
  const pick = usePick();
  const [open, setOpen] = useState<string | null>(null);
  const counts = tally(rows);
  // every kind of verdict is counted: a heading that left the notes out would read cleaner than the rows under it
  const aside = rows.length ? [counts.pass ? `${counts.pass} PASS` : null, counts.flag ? `${counts.flag} FLAG` : null, counts.fail ? `${counts.fail} FAIL` : null, counts.note ? `${counts.note} ${t("说明", "NOTE")}` : null, counts.none ? `${counts.none} ${t("未测", "N/M")}` : null].filter(Boolean).join(" · ") : undefined;
  return (
    <Panel title={t("验证", "Validation")} aside={aside} id="validation">
      {rows.length === 0 ? (
        <p className="card-note">{t("这个选择没有可验证的测量。", "No measurement to validate for this selection.")}</p>
      ) : (
        <ul className="val-list">
          {rows.map((row) => (
            <ValidationItem key={row.id} row={row} open={open === row.id} onToggle={() => setOpen(open === row.id ? null : row.id)} pick={pick} limitWord={t("限值", "limit")} />
          ))}
        </ul>
      )}
      <p className="card-note">{t("PASS 需要测到的数值和限值同时存在；没有限值的是“说明”，数据里没有的是“未测”。细条：数值占限值的多少，竖线是限值。点一行看这项检查是什么。", "PASS needs a measured value and a limit; a value without a limit is a NOTE, a check whose numbers are not in the data is N/M (not measured). The thin bar: the value as a share of its limit, the tick is the limit. Click a row for what the check is.")}</p>
    </Panel>
  );
}

function ValidationItem({ row, open, onToggle, pick, limitWord }: { row: ValidationRow; open: boolean; onToggle: () => void; pick: (text: Bi) => string; limitWord: string }) {
  return (
    <li className="val-row" data-verdict={row.verdict} data-check={row.id}>
      <div className="val-top">
        {row.detail ? (
          <button type="button" className="val-name" aria-expanded={open} onClick={onToggle}>
            {pick(row.name)}
          </button>
        ) : (
          <span className="val-name-plain">{pick(row.name)}</span>
        )}
        <VerdictBadge verdict={row.verdict} />
      </div>
      <div className="val-numbers">
        <span className="val-value">{pick(row.value)}</span>
        {/* a row without a verdict has no limit to name: its second text says why */}
        <span className="val-limit">{row.verdict === "note" || row.verdict === "none" ? pick(row.limit) : `${limitWord} ${pick(row.limit)}`}</span>
      </div>
      {isNum(row.gauge) && (
        // the value against its limit: the bar ends where the value is, the tick stands at the limit (two thirds of the track, so an overshoot stays on it)
        <div className="val-gauge" aria-hidden data-over={row.gauge > 1 ? "true" : undefined}>
          <span style={{ width: `${Math.min(1.5, row.gauge) * (100 / 1.5)}%` }} />
          <i />
        </div>
      )}
      {open && row.detail && <p className="val-detail">{pick(row.detail)}</p>}
    </li>
  );
}

// ---- this run ------------------------------------------------------------------------------------

function ThisRun({ env, reproduce, protocol, protocolOf }: { env: Environment | null | undefined; reproduce: string | null; protocol?: ProtocolRow[]; protocolOf?: string }) {
  const { t } = useLang();
  const pick = usePick();
  const runtime = env?.cuda_runtime ?? {};
  const packages = env?.packages ?? {};
  const rows: [string, ReactNode][] = [
    ["GPU", env?.gpu?.name ? <Quoted key="gpu" text={`${env.gpu.name}${isNum(env.gpu.memory_total_mib) ? ` · ${fixed(env.gpu.memory_total_mib / 1024, 0)} GB` : ""}`} quotes={[env.gpu.name]} /> : "n/a"],
    [t("驱动", "driver"), env?.gpu?.driver ?? "n/a"],
    ["CPU", env?.cpu ? <Verbatim key="cpu">{env.cpu}</Verbatim> : "n/a"],
    [t("系统", "OS"), env?.os ? `${env.os}${env.wsl ? " (WSL2)" : ""}` : "n/a"],
    ["OpenMM", env?.openmm ?? "n/a"],
    [t("插件", "plugin"), env?.plugin ?? "n/a"],
    ["CUDA", runtime.cudart ? `runtime ${runtime.cudart}` : "n/a"],
    [t("精度", "precision"), env?.precision ?? "n/a"],
    ...(packages.openfe ? ([["openfe", packages.openfe]] as [string, ReactNode][]) : []),
    [t("测量时间", "measured"), env?.date ? `${env.date.slice(0, 16)}${env.utc_offset ? ` UTC${env.utc_offset}` : ""}` : "n/a"],
  ];
  const code = Object.entries(env?.code ?? {});
  return (
    <Panel title={t("这次运行", "This run")} id="this-run">
      <dl className="kv">
        {rows.map(([key, value]) => (
          <div key={key} className="contents">
            <dt>{key}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      {protocol && protocol.length > 0 && (
        <>
          <div className="card-section" data-fep-protocol>
            {t(`FEP 方案，${protocolOf ?? ""}（取自这一支的结果文件）`, `FEP protocol, ${protocolOf ?? ""} (from this leg's result file)`)}
          </div>
          <dl className="kv kv-protocol">
            {protocol.map((row) => (
              <div key={row.key} className="contents">
                <dt>{pick(row.label)}</dt>
                <dd lang={row.verbatim ? "en" : undefined} data-verbatim={row.verbatim ? "" : undefined}>
                  {pick(row.value)}
                </dd>
              </div>
            ))}
          </dl>
        </>
      )}
      {code.length > 0 && (
        <>
          <div className="card-section">{t("代码指纹（sha256 的前 16 位）", "Code fingerprints (first 16 hex digits of the sha256)")}</div>
          <dl className="kv kv-code">
            {code.map(([file, hash]) => (
              <div key={file} className="contents">
                <dt>{file}</dt>
                <dd>{hash}</dd>
              </div>
            ))}
          </dl>
        </>
      )}
      <div className="card-section flex items-center justify-between gap-2">
        <span>{t("复现命令", "Reproduce")}</span>
      </div>
      {reproduce ? (
        <div className="repro" data-copy-scope>
          <pre data-copy-source>{reproduce}</pre>
          <CopyButton text={reproduce} label={t("复制复现命令", "Copy the reproduce command")} />
        </div>
      ) : (
        <p className="card-note">{t("结果文件没有记录复现命令。", "The result file records no reproduce command.")}</p>
      )}
    </Panel>
  );
}

// ---- downloads -----------------------------------------------------------------------------------

function Downloads({ api, csv, json, stem, measured, reproduce }: { api: StageApi | null; csv: (() => string) | null; json: (() => string) | null; stem: string; measured: boolean; reproduce: string | null }) {
  const { t } = useLang();
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const pdb = () => {
    const files = api?.pdb() ?? [];
    if (!files.length) setNote(t("这个选择没有可下载的结构。", "No structure to download for this selection."));
    for (const file of files) downloadText(file.name, file.text, "chemical/x-pdb");
  };
  const png = async () => {
    if (!api) return;
    setBusy(true);
    try {
      const files = await api.png();
      if (!files.length) setNote(t("三维视图还没有画面。", "The 3D view has no picture yet."));
      for (const file of files) downloadDataUrl(file.name, file.dataUrl);
    } catch (error) {
      setNote(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  };
  const what = t("PDB：现在显示的结构（比赛：两条路径各自的当前帧）。PNG：三维视图的 2 倍图。CSV / JSON：这个选择的数字。全部来自页面自带的数据，不联网。", "PDB: the structure on show (the race: the current frame of each arm). PNG: the 3D view at twice its size. CSV / JSON: the numbers of this selection. All from the page's own data, no network.");
  const licence = measured ? t(" 这些是实测结果：按 cuPotential 许可证第 2.12 条，未经 NVIDIA 事先书面许可，不得向第三方分发或披露它的性能、基准、精度或功能数据。", " These are measured results: under section 2.12 of the cuPotential licence, its performance, benchmark, accuracy or functionality data must not be distributed or disclosed to third parties without NVIDIA's prior written permission.") : "";
  return (
    <div className="wb-rail-foot" role="group" aria-label={t("下载这个选择", "Downloads of this selection")} id="downloads">
      <span className="wb-rail-foot-label" title={`${what}${licence}`}>
        {t("下载", "Download")}
      </span>
      <button type="button" className="btn btn-xs" onClick={pdb} disabled={!api} data-download="pdb" title={t("现在显示的结构", "the structure on show")}>
        <FileText size={12} aria-hidden /> PDB
      </button>
      <button type="button" className="btn btn-xs" onClick={() => void png()} disabled={!api || busy} data-download="png" title={t("三维视图的 2 倍图，带一行说明", "the 3D view at twice its size, with a caption line")}>
        <ImageIcon size={12} aria-hidden /> PNG
      </button>
      <button type="button" className="btn btn-xs" onClick={() => csv && downloadText(`${stem}.csv`, csv(), "text/csv")} disabled={!csv} data-download="csv" title={t("这个选择的数字", "the numbers of this selection")}>
        <FileSpreadsheet size={12} aria-hidden /> CSV
      </button>
      <button type="button" className="btn btn-xs" onClick={() => json && downloadText(`${stem}.json`, json(), "application/json")} disabled={!json} data-download="json" title={t("这个选择的结果块", "the result block of this selection")}>
        <FileJson size={12} aria-hidden /> JSON
      </button>
      {reproduce && (
        <span className="ml-auto" data-copy-scope>
          <span data-copy-source className="sr-only">
            {reproduce}
          </span>
          <CopyButton text={reproduce} label={t("复制复现命令", "Copy the reproduce command")} word={t("命令", "command")} />
        </span>
      )}
      {note && (
        <span className="wb-rail-foot-note" role="status">
          {note}
        </span>
      )}
    </div>
  );
}

// ---- the rail ------------------------------------------------------------------------------------

export function Inspector({ data, project, selection, trajectory, api, onLeg, contacts, theme, open, onClose }: { data: Dashboard; project: Project; selection: Selection | null; trajectory: Trajectory | null; api: StageApi | null; onLeg: (id: string) => void; /** the contacts of the binding site as the 3D view found them; null while it has not computed any */ contacts: MolContact[] | null; theme: ThemeName; /** on a narrow window the inspector is a drawer over the stage: whether it is open, and how it closes */ open: boolean; onClose: () => void }) {
  const { t } = useLang();
  const pick = usePick();
  const system = selection?.kind === "system" ? ([...project.proteins, ...project.references].find((s) => s.id === selection.id) ?? null) : null;
  const leg = selection?.kind === "edge" ? (project.edge?.legs.find((l) => l.id === selection.leg) ?? null) : null;

  let card: ReactNode = null;
  let rows: ValidationRow[] = [];
  let env: Environment | null | undefined = data.environment;
  let reproduce: string | null = null;
  let csv: (() => string) | null = null;
  let json: (() => string) | null = null;
  let stem = "selection";
  let protocol: ProtocolRow[] | undefined;
  let protocolOf: string | undefined;
  const text = (value: unknown): string | null => (typeof value === "string" && value ? value : null);
  if (system) {
    card = <SystemCard item={system} project={project} />;
    rows = systemValidation(system, data.md);
    env = data.md?.environment ?? env;
    reproduce = text(data.md?.settings?.reproduce);
    csv = system.run ? () => systemCsv(system) : null;
    json = () => systemJson(system);
    stem = `demo2_${system.id}`;
  } else if (selection?.kind === "trajectory" && project.trajectory) {
    const item = project.trajectory;
    card = <TrajectoryCard item={item} trajectory={trajectory} />;
    rows = trajectoryValidation(item, trajectory);
    env = item.demo1.environment ?? env;
    reproduce = text(item.demo1.settings?.reproduce);
    csv = () => trajectoryCsv(item.demo1);
    json = () => trajectoryJson(item);
    stem = `demo1_${item.target.toLowerCase()}`;
  } else if (leg && project.edge) {
    const edge = project.edge;
    card = <EdgeCard data={data} edge={edge} leg={leg} onLeg={onLeg} contacts={contacts} theme={theme} />;
    protocol = fepProtocol(leg.fep);
    protocolOf = pick(leg.label);
    rows = edgeValidation(edge, leg);
    env = leg.fep.environment ?? edge.binding?.environment ?? env;
    reproduce = text((edge.binding as { reproduce?: Record<string, unknown> } | null)?.reproduce?.[leg.id]) ?? text(leg.fep.settings?.reproduce);
    csv = () => legCsv(leg.fep, leg.id);
    json = () => edgeJson(edge, leg);
    stem = `demo3_${edge.ligandA}_${edge.ligandB}_${leg.id}`;
  }

  return (
    <aside className="wb-rail wb-rail-right" aria-label={t("检查器", "Inspector")} data-open={open ? "true" : "false"}>
      <div className="wb-rail-title">
        <span>{t("检查器", "Inspector")}</span>
        <button type="button" className="btn btn-xs wb-drawer-close" onClick={onClose} aria-label={t("关闭检查器", "Close the inspector")}>
          {t("关闭", "close")}
        </button>
      </div>
      <div className="wb-rail-scroll">
        {card ?? <p className="card-note px-3 py-3">{t("左边选一项。", "Select something on the left.")}</p>}
        <Validation rows={rows} />
        <Panel title={t("没有检查的", "Not checked")} id="not-checked">
          <ul className="not-checked">
            {notChecked(data, project, selection).map((entry) => (
              <li key={entry.id} data-not-checked={entry.id}>
                <b>{pick(entry.what)}</b>
                <span>
                  <Quoted text={pick(entry.why)} quotes={entry.quotes} />
                </span>
              </li>
            ))}
          </ul>
        </Panel>
        <ThisRun env={env} reproduce={reproduce} protocol={protocol} protocolOf={protocolOf} />
      </div>
      <Downloads api={api} csv={csv} json={json} stem={stem} measured={data.source === "measured"} reproduce={reproduce} />
    </aside>
  );
}
