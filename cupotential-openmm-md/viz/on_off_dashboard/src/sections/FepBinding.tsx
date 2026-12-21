/**
 * 06 The relative binding free energy of the FEP edge (demo3_fep_binding.json), the way an FEP
 * report shows an edge: both ligands in 2D with the atoms that differ marked, the predicted ddG
 * of both engines with their errors on one axis against the experiment, the thermodynamic cycle
 * with the dG of each leg per engine, ON minus OFF in combined standard errors, the wall time of
 * the edge, and the plain statement of what one edge with short windows is.
 *
 * EdgeCard and ThermoCycle are exported: the story shows the card beside the binding site, and
 * the workbench can reuse both. A 2D depiction is an SVG document from the result file; it is
 * shown as an image (a data URI in <img>) and never inserted as markup.
 */
import { ArrowRight } from "lucide-react";

import { Figure, TipRow, TipTitle } from "@/components/chart/Figure";
import type { TableSpec } from "@/components/chart/Figure";
import { IntervalPlot } from "@/components/chart/IntervalPlot";
import { pick, useLang } from "@/i18n";
import { ARMS, legsOf } from "@/lib/derive";
import { duration, fixed, formula, int, isNum, signed, times } from "@/lib/format";
import type { BindingBlock, BindingLigand, Dashboard, Num } from "@/lib/types";
import { bindingVerdict, edgeCaveat, edgeName, ratioWords, resolutionWords, samplingWords, timeVerdict } from "@/lib/verdict";
import { cn } from "@/lib/utils";
import { Empty, FindingLine, Section, Status, Verbatim } from "./kit";

const KCAL = "kcal/mol";

/** The atoms of a ligand that only this end state has, as a formula ("H", "CH₃"), or null. */
export function uniqueGroup(ligand: BindingLigand | undefined): string | null {
  const elements = (ligand?.atoms ?? []).filter((atom) => atom.role === "unique").map((atom) => String(atom.element ?? "?"));
  return elements.length ? formula(elements) : null;
}

/** The 2D depiction of a ligand as an image; a quiet placeholder when the file has none. */
export function Depiction({ ligand, className }: { ligand: BindingLigand | undefined; className?: string }) {
  const { t } = useLang();
  const svg = typeof ligand?.svg === "string" && ligand.svg.includes("<svg") ? ligand.svg : null;
  if (!svg) {
    return (
      <div className={cn("flex items-center justify-center border border-dashed border-rule text-[11px] text-ink-3", className)}>
        {t("没有 2D 结构图", "no 2D depiction")}
      </div>
    );
  }
  return <img src={`data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`} alt={t(`${ligand?.name ?? "配体"} 的 2D 结构图，变化的原子已标出`, `2D depiction of ${ligand?.name ?? "the ligand"}, the atoms that differ highlighted`)} className={cn("depiction object-contain", className)} draggable={false} />;
}

const pm = (value: Num, sigma: Num, digits = 2) => (isNum(value) ? `${signed(value, digits)} ± ${fixed(sigma, digits)}` : "n/a");

/**
 * The edge as an FEP report shows it: ligand A, ligand B, what changes, the predicted ddG of both
 * engines beside the experiment, ON minus OFF in combined standard errors, the wall time of the
 * edge, and what this result is not. `compact` tightens it for a scene of the story.
 */
export function EdgeCard({ data, compact = false, className }: { data: Dashboard; compact?: boolean; className?: string }) {
  const { t, lang } = useLang();
  const binding = data.fep_binding;
  const legs = legsOf(data);
  const verdict = bindingVerdict(data);
  const [a, b] = [binding?.edge?.ligand_a, binding?.edge?.ligand_b];
  const [gone, come] = [uniqueGroup(a), uniqueGroup(b)];
  const cmp = binding?.comparison;
  const wall = isNum(cmp?.wall_s_off) && isNum(cmp?.wall_s_on) && cmp.wall_s_on > 0 ? { off: cmp.wall_s_off, on: cmp.wall_s_on } : null;
  const sigmas = cmp as { off_minus_experiment_sigma?: Num; on_minus_experiment_sigma?: Num } | null | undefined;
  const minus = (key: "off" | "on") => {
    if (!verdict[key] || verdict.experiment === null) return "n/a";
    const inSigma = sigmas?.[`${key}_minus_experiment_sigma`];
    return `${signed(verdict[key].value - verdict.experiment, 2)}${isNum(inSigma) ? ` (${fixed(Math.abs(inSigma), 1)} σ)` : ""}`;
  };
  const size = compact ? "h-[74px]" : "h-[150px]";
  const resolution = resolutionWords(verdict.combinedSigma, KCAL);
  const thermal = timeVerdict(data).thermal;
  return (
    <div className={cn("flex min-w-0 flex-col", className)}>
      <div className={cn("flex items-baseline justify-between gap-3 border-b border-rule", compact ? "px-3 py-1.5" : "px-4 py-2.5")}>
        <div className="label">
          {binding?.edge?.target ?? "FEP"} · {t("一条边", "edge")}
        </div>
        <div className="num text-[11px] text-ink-3">{samplingWords(legs, lang)}</div>
      </div>
      {/* ligand A -> ligand B, with the group that goes and the group that comes */}
      <div className={cn("grid grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-center gap-x-2", compact ? "px-3 pt-2" : "px-4 pt-3")}>
        {[a, b].map((ligand, index) => (
          <div key={index} className={cn("min-w-0", index === 1 && "order-3")}>
            <Depiction ligand={ligand} className={cn("w-full", size)} />
            {/* the name and the experimental value: side by side where they fit, the value under the name where they do not (never cut) */}
            <div className="mt-1 flex flex-wrap items-baseline justify-between gap-x-2">
              <span className={cn("font-semibold text-ink", compact ? "text-[12.5px]" : "text-[14px]")}>{ligand?.name ?? (index === 0 ? "A" : "B")}</span>
              <span className="num whitespace-nowrap text-[11px] text-ink-2">
                {t("实验", "exp.")} ΔG {isNum(ligand?.exp_dg_kcal_mol) ? `${fixed(ligand.exp_dg_kcal_mol, 2)} ${KCAL}` : "n/a"}
              </span>
            </div>
          </div>
        ))}
        <div className="order-2 flex flex-col items-center gap-1 px-1 text-ink-2">
          <ArrowRight size={compact ? 18 : 22} strokeWidth={1.6} aria-hidden />
          {(gone || come) && (
            <span className="num whitespace-nowrap text-[11px] text-ink">
              {gone ?? "∅"} → {come ?? "∅"}
            </span>
          )}
        </div>
      </div>
      <div className={cn("text-[11.5px] leading-snug text-ink-3", compact ? "hidden" : "px-4 pb-3 pt-1.5")}>
        {t(
          `高亮的是两个配体之间不同的原子${isNum(binding?.edge?.n_mapped) ? `；${int(binding.edge.n_mapped)} 个原子一一对应` : ""}。`,
          `Highlighted: the atoms that differ between the two ligands${isNum(binding?.edge?.n_mapped) ? `; ${int(binding.edge.n_mapped)} atoms are mapped one to one` : ""}.`,
        )}
      </div>
      {/* predicted against experimental ddG */}
      <table className={cn("w-full border-collapse border-t border-rule", compact ? "mt-2 text-[12px]" : "text-[13px]")}>
        <thead>
          <tr>
            <th className={cn("label py-1.5 text-left font-normal", compact ? "pl-3" : "pl-4")}>ΔΔG {t("结合", "of binding")}</th>
            <th className="label py-1.5 pl-3 text-right font-normal">
              {t("预测 ± 标准误", "predicted ± s.e.")}
            </th>
            <th className={cn("label py-1.5 pl-3 text-right font-normal", compact ? "pr-3" : "pr-4")}>{t("减实验值", "minus exp.")}</th>
          </tr>
        </thead>
        <tbody>
          {ARMS.map((arm) => (
            <tr key={arm.key} className="border-t border-grid">
              <td className={cn("text-ink-2", compact ? "py-1 pl-3" : "py-1.5 pl-4")}>
                <span className="mr-1.5 inline-block h-2 w-2 rounded-[1px]" style={{ background: arm.color }} />
                {compact ? arm.label : lang === "zh" ? arm.longZh : arm.long}
              </td>
              <td className={cn("num whitespace-nowrap py-1.5 pl-3 text-right font-semibold text-ink", !compact && "text-[15px]")}>{verdict[arm.key] ? pm(verdict[arm.key]?.value, verdict[arm.key]?.sigma) : "n/a"}</td>
              <td className={cn("num whitespace-nowrap py-1.5 pl-3 text-right text-ink-2", compact ? "pr-3" : "pr-4")}>{minus(arm.key)}</td>
            </tr>
          ))}
          <tr className="border-t border-grid">
            <td className={cn("py-1.5 text-ink-2", compact ? "pl-3" : "pl-4")}>
              <span className="mr-1.5 inline-block h-2 w-2 rounded-[1px] bg-ink" />
              {t("实验", "experiment")}
            </td>
            <td className={cn("num whitespace-nowrap py-1.5 pl-3 text-right font-semibold text-ink", !compact && "text-[15px]")}>{verdict.experiment !== null ? signed(verdict.experiment, 2) : "n/a"}</td>
            <td className={cn("py-1.5 pl-3 text-right text-[11px] text-ink-3", compact ? "pr-3" : "pr-4")}>{KCAL}</td>
          </tr>
        </tbody>
      </table>
      <dl className={cn("grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 border-t border-rule text-[12px] text-ink-2", compact ? "px-3 py-2" : "px-4 py-3")}>
        <dt className="label self-center">ON − OFF</dt>
        <dd className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
          <span className="num text-ink">
            {verdict.difference !== null ? `${signed(verdict.difference, 2)} ${KCAL}` : "n/a"}
            {verdict.differenceSigma !== null && (
              <>
                {" = "}
                <strong className={cn("font-semibold", !compact && "text-[15px]")}>{fixed(verdict.differenceSigma, 1)} σ</strong>
              </>
            )}
          </span>
          {verdict.agree !== null && <Status kind={verdict.agree ? "good" : "warn"}>{verdict.agree ? t("在 2 σ 之内", "within 2 σ") : t("超过 2 σ", "beyond 2 σ")}</Status>}
          {/* a sigma count never stands without the size of sigma: what this run could and could not have seen */}
          {resolution && <span className="basis-full text-[11.5px] leading-snug text-ink-2">{pick(resolution, lang)}</span>}
        </dd>
        {/* the wall time never stands without what it includes (the benchmark's thermal warm-up). A scene of the story has no room for both: its card leaves the time to the next scene, which is about nothing else */}
        {!compact && (
          <>
            <dt className="label self-center">{t("这条边的墙钟时间，按基准测试计", "wall time per edge, as benchmarked")}</dt>
            <dd className="num text-ink" data-ratio-row="edge-card">
              {wall ? (
                <>
                  OFF <span data-ratio="off">{duration(wall.off)}</span> · ON <span data-ratio="on">{duration(wall.on)}</span>{" "}
                  <span className="font-sans text-ink-2">
                    (OFF ÷ ON <span data-ratio="value">{times(wall.off / wall.on)}</span>, {ratioWords(wall.off / wall.on, lang)})
                  </span>
                </>
              ) : (
                "n/a"
              )}
              {wall && thermal && <span className="mt-0.5 block font-sans text-[11.5px] leading-snug text-ink-2">{pick(thermal.text, lang)}</span>}
            </dd>
          </>
        )}
      </dl>
      <p className={cn("mt-auto border-t border-rule leading-snug text-ink-2", compact ? "px-3 py-1.5 text-[11.5px]" : "px-4 py-2.5 text-[12.5px]")}>{pick(edgeCaveat(legs), lang)}</p>
    </div>
  );
}

/** The two engines' ddG of binding on one axis with the experiment as a line. */
export function DdgAxis({ width, data }: { width: number; data: Dashboard }) {
  const { t, lang } = useLang();
  const verdict = bindingVerdict(data);
  const arms = ARMS.filter((arm) => verdict[arm.key]);
  if (!arms.length) return null;
  return (
    <IntervalPlot
      width={width}
      xTitle={t(`相对结合自由能 ΔΔG，${KCAL}；粗条 ±1 个标准误，细线 ±2 个`, `ΔΔG of binding, ${KCAL}; thick bar ±1 standard error, thin line ±2`)}
      format={(v) => signed(v, 1)}
      right={118}
      zeroLine
      refLines={verdict.experiment !== null ? [{ value: verdict.experiment, label: `${t("实验", "experiment")} ${signed(verdict.experiment, 2)}` }] : []}
      rows={arms.map((arm) => {
        const own = verdict[arm.key]!;
        return {
          key: arm.key,
          label: arm.label,
          color: arm.color,
          value: own.value,
          sigma: own.sigma,
          text: pm(own.value, own.sigma),
          tip: (
            <>
              <TipTitle>{lang === "zh" ? arm.longZh : arm.long}</TipTitle>
              <TipRow color={arm.color} value={`${pm(own.value, own.sigma, 3)} ${KCAL}`} label={t("ΔΔG = 复合物支 − 溶剂支", "ΔΔG = complex leg − solvent leg")} />
              {verdict.experiment !== null && <TipRow value={`${signed(own.value - verdict.experiment, 2)} ${KCAL}`} label={t("减去实验值", "minus experiment")} />}
            </>
          ),
        };
      })}
    />
  );
}

/**
 * The thermodynamic cycle of the edge, the one drawing every mode uses. Horizontal: the two
 * alchemical legs that were simulated (A -> B in water, A -> B bound to the protein), with the dG
 * of each engine. Vertical, dashed, with heads: the physical binding of each ligand, which is what
 * the experiment measures. The cycle closes, so ddG of binding = dG(complex) - dG(solvent) =
 * dG_bind(B) - dG_bind(A); the identity and the meaning of its sign stand under the drawing, where
 * they cross nothing.
 *
 * With `onLeg` the two horizontal arrows are buttons that show their leg (the workbench), and the
 * leg on show (`legId`) is drawn heavier.
 */
export function ThermoCycle({ width, binding, legId, onLeg, legs }: { width: number; binding: BindingBlock; legId?: string; onLeg?: (id: string) => void; /** the legs that exist; an arrow whose leg is missing is drawn broken and is no button */ legs?: string[] }) {
  const { t } = useLang();
  const [a, b] = [binding.edge?.ligand_a, binding.edge?.ligand_b];
  const target = binding.edge?.target ?? t("蛋白", "protein");
  const [nameA, nameB] = [a?.name ?? "A", b?.name ?? "B"];
  const w = Math.max(300, width);
  const narrow = w < 470;
  const nodeW = Math.max(84, Math.min(168, Math.round(w * 0.27)));
  const nodeH = 34;
  const [x0, x1] = [4, w - nodeW - 4];
  const [y0, y1] = [30, narrow ? 196 : 172];
  const height = y1 + nodeH + (narrow ? 52 : 30);
  const mid = (x0 + nodeW + x1) / 2;
  const engines = ARMS.map((arm) => ({ arm, own: binding.engines?.[arm.key] })).filter((entry) => entry.own);
  const legRow = (y: number, pick: (own: NonNullable<(typeof engines)[number]["own"]>) => [Num, Num]) =>
    engines.map(({ arm, own }, index) => {
      const [value, sigma] = pick(own!);
      // side by side under the arrow where there is room; in a narrow drawing one above the other under the row of nodes, where nothing else stands
      const [x, dy] = narrow ? [mid, nodeH / 2 - 2 + index * 15] : [mid + (index - (engines.length - 1) / 2) * 132, 0];
      return (
        <g key={arm.key} transform={`translate(${x},${y + dy})`}>
          <rect x={narrow ? -49 : -56} y={-5} width={8} height={8} rx={1} fill={arm.color} />
          <text className="mark-value" x={narrow ? -37 : -43} y={0} dy="0.32em" style={{ fontSize: 11.5 }}>
            {arm.label} {isNum(value) ? `${fixed(value, 2)} ± ${fixed(sigma, 2)}` : "n/a"}
          </text>
        </g>
      );
    });
  const node = (x: number, y: number, top: string, bottom: string) => (
    <g transform={`translate(${x},${y})`}>
      <rect width={nodeW} height={nodeH} fill="var(--surface-2)" stroke="var(--rule)" />
      <text className="mark-label" x={nodeW / 2} y={13} textAnchor="middle" style={{ fontWeight: 600, fill: "var(--ink)", fontSize: nodeW < 110 ? 11 : undefined }}>
        {top}
      </text>
      <text className="axis-text" x={nodeW / 2} y={26} textAnchor="middle">
        {bottom}
      </text>
    </g>
  );
  const experiment = binding.experiment?.ddg_bind_kcal_mol;
  const alchemical = (id: "solvent" | "complex", y: number, label: string, pick: (own: NonNullable<(typeof engines)[number]["own"]>) => [Num, Num]) => {
    const present = !legs || legs.includes(id);
    const button = Boolean(onLeg) && present;
    const active = legId === id;
    return (
      <g
        className={button ? "cycle-leg" : undefined}
        role={button ? "button" : undefined}
        tabIndex={button ? 0 : undefined}
        aria-label={button ? t(`显示${id === "complex" ? "复合物" : "溶剂"}支`, `Show the ${id} leg`) : undefined}
        aria-pressed={button ? active : undefined}
        data-leg={id}
        onClick={button ? () => onLeg?.(id) : undefined}
        onKeyDown={
          button
            ? (event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  event.stopPropagation();
                  onLeg?.(id);
                }
              }
            : undefined
        }
      >
        {button && <rect x={x0 + nodeW} y={y - 4} width={x1 - x0 - nodeW} height={nodeH + (narrow ? 40 : 24)} fill="transparent" />}
        <line x1={x0 + nodeW} x2={x1 - 9} y1={y + nodeH / 2} y2={y + nodeH / 2} stroke="var(--ink)" strokeWidth={active ? 2.8 : 1.5} strokeDasharray={present ? undefined : "3 3"} opacity={present ? 1 : 0.5} />
        <path d="M0,0l-8,-4.5v9Z" transform={`translate(${x1 - 1},${y + nodeH / 2})`} fill="var(--ink)" opacity={present ? 1 : 0.5} />
        <text className="axis-title" x={mid} y={y + nodeH / 2 - 9} textAnchor="middle" style={active ? { fill: "var(--ink)", fontWeight: 700 } : undefined}>
          {label}
        </text>
        {legRow(y + nodeH / 2 + 16, pick)}
      </g>
    );
  };
  return (
    <div data-cycle>
      <svg width={w} height={height} viewBox={`0 0 ${w} ${height}`} className="chart block select-none" role={onLeg ? "group" : "img"} aria-label={t(`${nameA} → ${nameB} 的热力学循环：溶剂支和复合物支的 ΔG，以及两个配体各自的结合自由能`, `Thermodynamic cycle of ${nameA} → ${nameB}: the dG of the solvent leg and of the complex leg, and the binding free energy of each ligand`)}>
        {/* the two alchemical legs: computed by this project's runs. Not "simulated": on this page that word marks a run that is not a measurement */}
        {alchemical("solvent", y0, `ΔG ${narrow ? t("溶剂支", "solvent leg") : t("溶剂支（本页计算）", "solvent leg (computed here)")}`, (own) => [own.dg_solvent_kcal_mol, own.dg_solvent_sigma])}
        {alchemical("complex", y1, `ΔG ${narrow ? t("复合物支", "complex leg") : t("复合物支（本页计算）", "complex leg (computed here)")}`, (own) => [own.dg_complex_kcal_mol, own.dg_complex_sigma])}
        {/* the physical binding of each ligand, water -> bound: measured by experiment, not simulated */}
        {[
          [x0 + nodeW / 2, a, "start"],
          [x1 + nodeW / 2, b, "end"],
        ].map(([x, ligand, anchor], index) => (
          <g key={index}>
            <line x1={x as number} x2={x as number} y1={y0 + nodeH} y2={y1 - 9} stroke="var(--ink-3)" strokeWidth={1.2} strokeDasharray="4 4" />
            <path d="M0,0l-8,-4.5v9Z" transform={`translate(${x},${y1 - 1}) rotate(90)`} fill="var(--ink-3)" />
            <text className="axis-text" x={(x as number) + (anchor === "start" ? 9 : -9)} y={(y0 + nodeH + y1) / 2 + (narrow ? 26 : -7)} textAnchor={anchor as "start" | "end"}>
              ΔG {t("结合", "bind")}
            </text>
            <text className="mark-value" x={(x as number) + (anchor === "start" ? 9 : -9)} y={(y0 + nodeH + y1) / 2 + (narrow ? 41 : 8)} textAnchor={anchor as "start" | "end"} style={{ fontSize: 11.5 }}>
              {t("实验", "exp.")} {isNum((ligand as BindingLigand | undefined)?.exp_dg_kcal_mol) ? fixed((ligand as BindingLigand).exp_dg_kcal_mol, 2) : "n/a"}
            </text>
          </g>
        ))}
        {node(x0, y0, nameA, t("在水中", "in water"))}
        {node(x1, y0, nameB, t("在水中", "in water"))}
        {node(x0, y1, `${nameA} · ${target}`, t("结合态", "bound"))}
        {node(x1, y1, `${nameB} · ${target}`, t("结合态", "bound"))}
      </svg>
      {/* the cycle closes: the identity, what its sign means, and how to read the two kinds of arrow; under the drawing, crossing nothing */}
      <p className="cycle-identity num">
        ΔΔG {t("结合", "bind")} = ΔG {t("复合物", "complex")} − ΔG {t("溶剂", "solvent")} = ΔG {t("结合", "bind")}({nameB}) − ΔG {t("结合", "bind")}({nameA})
      </p>
      <p className="cycle-reading">
        {t(`负值：${nameB} 结合得比 ${nameA} 更紧。`, `Negative: ${nameB} binds more tightly than ${nameA}.`)} {t("实线：本页计算的炼金变换；虚线：结合本身，由实验测得，本页没有计算。", "Solid arrows: the alchemical legs that were computed here. Dashed arrows: binding itself, measured by experiment and not computed on this page.")} {KCAL}
        {isNum(experiment) ? ` · ΔΔG ${t("实验", "exp.")} = ${signed(experiment, 2)} ${KCAL}` : ""}
      </p>
    </div>
  );
}

export function Binding({ data }: { data: Dashboard }) {
  const { t, lang } = useLang();
  const binding = data.fep_binding;
  const legs = legsOf(data);
  const verdict = bindingVerdict(data);
  const has = Boolean(binding && (verdict.off || verdict.on));
  const cmp = binding?.comparison;
  const table: TableSpec = {
    head: ["", `ΔG ${t("复合物支", "complex leg")}, ${KCAL}`, `ΔG ${t("溶剂支", "solvent leg")}, ${KCAL}`, `ΔΔG ${t("结合", "of binding")}, ${KCAL}`, t("减实验值", "Minus experiment")],
    rows: [
      ...ARMS.filter((arm) => binding?.engines?.[arm.key]).map((arm) => {
        const e = binding?.engines?.[arm.key];
        return [lang === "zh" ? arm.longZh : arm.long, `${fixed(e?.dg_complex_kcal_mol, 3)} ± ${fixed(e?.dg_complex_sigma, 3)}`, `${fixed(e?.dg_solvent_kcal_mol, 3)} ± ${fixed(e?.dg_solvent_sigma, 3)}`, pm(e?.ddg_bind_kcal_mol, e?.ddg_bind_sigma, 3), signed(arm.key === "off" ? cmp?.off_minus_experiment_kcal_mol : cmp?.on_minus_experiment_kcal_mol, 2)];
      }),
      [t("实验", "Experiment"), "", "", verdict.experiment !== null ? signed(verdict.experiment, 2) : "n/a", ""],
      ["ON − OFF", "", "", verdict.difference !== null ? `${signed(verdict.difference, 3)}${verdict.differenceSigma !== null ? ` (${fixed(verdict.differenceSigma, 2)} σ)` : ""}` : "n/a", ""],
    ],
  };
  return (
    <Section
      id="binding"
      no="06"
      title={t("FEP：相对结合自由能", "FEP: the binding free energy")}
      lead={t(
        "一条相对结合自由能的边：把配体 A 在蛋白口袋里和在水里分别“变”成配体 B，两支的 ΔG 之差就是结合自由能之差。两个引擎各算一遍，再和实验值比较。",
        "One relative binding free energy edge: ligand A is turned into ligand B once in the binding pocket and once in water, and the difference of the two legs is the difference in binding free energy. Both engines compute it, and both are set against the experiment.",
      )}
    >
      <div className="panel px-4 py-3">
        <FindingLine finding={verdict.finding} className="max-w-[112ch] text-[14.5px]" />
      </div>
      {!has || !binding ? (
        <Empty what={t("还没有相对结合自由能：需要两支都跑完，并且有 demo3_fep_binding.json。", "No relative binding free energy yet: it needs both legs finished and demo3_fep_binding.json.")} command="bash in_env.sh python demo3_fep_on_off.py">
          {legs.length ? t(`已有的各支（${legs.map((leg) => pick(leg.labelBi, lang)).join("、")}）在下一节单独给出。`, `The legs that exist (${legs.map((leg) => leg.id).join(", ")}) are shown on their own in the next section.`) : undefined}
        </Empty>
      ) : (
        <div className="grid gap-5 xl:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] xl:items-start">
          <EdgeCard data={data} className="panel registered" />
          <Figure
            title={t(`预测的 ΔΔG 与实验值：${edgeName(binding, legs, lang)}`, `Predicted against experimental ΔΔG: ${edgeName(binding, legs, lang)}`)}
            subtitle={t(`ΔΔG = ΔG（复合物支）− ΔG（溶剂支），${KCAL}，两个引擎；竖线是实验值。下面是热力学循环，标着每一支、每个引擎的 ΔG`, `ΔΔG = ΔG(complex leg) − ΔG(solvent leg), ${KCAL}, both engines; the vertical line is the experiment. Below it the thermodynamic cycle with the ΔG of each leg per engine`)}
            table={table}
            noteZh={
              <>
                {pick(edgeCaveat(legs), "zh")}误差条是两支的 MBAR 标准误按平方和合成的；窗口这么短时它们低估了真实的不确定度，和实验值的距离也说明不了力场的好坏。这张图能说明的是：两个引擎采样同一个哈密顿量，给出的数是否一致。
                {binding.experiment?.source ? (
                  <>
                    实验值和原子映射的来源：<Verbatim>{binding.experiment.source}</Verbatim>。
                  </>
                ) : null}
              </>
            }
            note={
              <>
                {pick(edgeCaveat(legs), "en")} The error bars are MBAR standard errors of the two legs added in quadrature; with windows this short they understate the true uncertainty, and the distance from the
                experiment says little about the force field. What the figure does show: whether the two engines, sampling the same Hamiltonian, give the same number.{" "}
                {binding.experiment?.source ? (
                  <>
                    Experimental values and atom map: <Verbatim>{binding.experiment.source}</Verbatim>.
                  </>
                ) : null}
              </>
            }
          >
            {(width) => (
              <div className="space-y-4">
                <DdgAxis width={width} data={data} />
                <div className="border-t border-rule pt-3">
                  <ThermoCycle width={width} binding={binding} />
                </div>
              </div>
            )}
          </Figure>
        </div>
      )}
    </Section>
  );
}
