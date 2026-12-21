/**
 * 05 Same physics: the two free trajectories of demo1, one per arm, started from the same
 * equilibrated state. Temperature and density over time with their distributions, block standard
 * errors and the difference of the means in units of the combined error; then the structural
 * checks a simulation-quality report shows: C-alpha RMSD against time and C-alpha RMSF per residue
 * for both arms (lib/structure.ts).
 */
import { Figure, TipRow, TipTitle } from "@/components/chart/Figure";
import type { TableSpec } from "@/components/chart/Figure";
import { LineChart } from "@/components/chart/LineChart";
import { pick, useLang } from "@/i18n";
import { ARMS } from "@/lib/derive";
import { fixed, int, isNum } from "@/lib/format";
import { demo1Flags } from "@/lib/quality";
import { nearestIndex } from "@/lib/scale";
import type { StructureSeries } from "@/lib/structure";
import { correlation, tailMean } from "@/lib/structure";
import type { MdValidationBlock, StructuresBlock } from "@/lib/types";
import { physicsVerdict } from "@/lib/verdict";
import { numberingOf } from "@/workbench/model";
import type { Numbering } from "@/workbench/model";
import { Trajectories } from "./Agreement";
import { Empty, FindingLine, FlagList, FlagTag, Section } from "./kit";

/** C-alpha RMSD of both arms against simulated time. `fill`: take the height of the box (a scene of the story). */
export function RmsdFigure({ structure, fill = false, height = 250 }: { structure: StructureSeries; fill?: boolean; height?: number }) {
  const { t, lang } = useLang();
  const arms = ARMS.filter((arm) => structure.arms[arm.key]);
  const own = (key: "off" | "on") => structure.arms[key]!;
  const longest = arms.reduce((a, b) => (own(a.key).timePs.length >= own(b.key).timePs.length ? a : b));
  const table: TableSpec = {
    head: [t("时间，ps", "Time, ps"), ...arms.map((arm) => `${arm.label} Cα RMSD, Å`)],
    rows: own(longest.key).timePs.map((time, i) => [fixed(time, 0), ...arms.map((arm) => fixed(own(arm.key).rmsd[i], 2))]),
  };
  return (
    <Figure
      title={t("Cα RMSD 随时间的变化", "Cα RMSD against time")}
      subtitle={
        fill
          ? t(`Å，横轴是模拟时间（ps）· 后半段平均 ${arms.map((arm) => `${arm.label} ${fixed(tailMean(own(arm.key).rmsd), 2)}`).join("，")}`, `Å against simulated time (ps) · mean of the second half: ${arms.map((arm) => `${arm.label} ${fixed(tailMean(own(arm.key).rmsd), 2)}`).join(", ")}`)
          : t(`每一帧与参考结构（${pick(structure.reference, lang)}）叠合后 Cα 原子的均方根偏差，Å`, `root mean square deviation of the Cα atoms after superposition on ${pick(structure.reference, lang)}, Å`)
      }
      // in a scene of the story the plot takes the height: the lines are named at their ends, the axes in the subtitle
      legend={fill ? undefined : arms.map((arm) => ({ label: t(arm.longZh, arm.long), color: arm.color, shape: "line" as const }))}
      table={table}
      fill={fill}
      noteZh={fill ? undefined : `后半段的平均值：${arms.map((arm) => `${arm.label} ${fixed(tailMean(own(arm.key).rmsd), 2)} Å`).join("，")}。每条路径只保存了 ${own(longest.key).timePs.length} 帧，这是粗略的曲线${structure.source === "computed" ? "，由本页从保存的重原子帧算出" : "，取自数据对象"}：一条一直爬升不走平的曲线说明结构在离开起点，两条走平在不同高度的曲线说明两条路径停在不同的结构上；它用来看两个引擎是否保持同一个折叠，不是收敛的结构分析。`}
      note={
        fill ? undefined : (
          <>
            Mean over the second half: {arms.map((arm) => `${arm.label} ${fixed(tailMean(own(arm.key).rmsd), 2)} Å`).join(", ")}. A curve that climbs without levelling off would mean the structure drifts away from its start; two arms that
            level off at different heights would mean they hold different structures. {own(longest.key).timePs.length} stored frames per arm make this a coarse curve
            {structure.source === "computed" ? ", computed on this page from the stored heavy-atom frames" : ", as recorded in the data object"}.
          </>
        )
      }
    >
      {(width, room) => (
        <LineChart
          width={width}
          height={room > 0 ? room : height}
          series={arms.map((arm) => ({ key: arm.key, label: arm.label, color: arm.color, x: own(arm.key).timePs, y: own(arm.key).rmsd, endLabel: arm.label }))}
          yZero
          xTitle={t("模拟时间，ps", "simulated time, ps")}
          yTitle="Cα RMSD, Å"
          yFormat={(v) => fixed(v, 1)}
          tight={fill}
          ariaLabel={t("两条路径的 Cα RMSD 随时间的变化", "Cα RMSD of both arms against time")}
          renderTip={(x) => (
            <>
              <TipTitle>t = {fixed(x, 0)} ps</TipTitle>
              {arms.map((arm) => {
                const i = nearestIndex(own(arm.key).timePs, x);
                return <TipRow key={arm.key} color={arm.color} value={`${fixed(own(arm.key).rmsd[i], 2)} Å`} label={arm.label} />;
              })}
            </>
          )}
        />
      )}
    </Figure>
  );
}

/** C-alpha RMSF of both arms per residue. `onResidue` reports the hovered residue key (the 3D views highlight it). */
export function RmsfFigure({ structure, fill = false, height = 250, onResidue, numbering = null }: { structure: StructureSeries; fill?: boolean; height?: number; onResidue?: (key: string | null) => void; /** the link to the numbering the binding site uses (workbench/model numberingOf), when the data gives one for this protein */ numbering?: Numbering | null }) {
  const { t } = useLang();
  const arms = ARMS.filter((arm) => structure.arms[arm.key]);
  const own = (key: "off" | "on") => structure.arms[key]!;
  // the x axis is the position along the chain: residue numbers can repeat between chains
  const index = structure.residueKeys.map((_, i) => i);
  // the number a residue is shown with: that of the prepared file, or shifted into the numbering of the binding site (the same kinase in the FEP stage)
  const shown = (i: number): number => {
    const file = structure.resid[i] ?? i + 1;
    const chain = String(structure.residueKeys[i] ?? "").split(":")[0];
    return numbering && (!numbering.chain || numbering.chain === chain) ? file + numbering.offset : file;
  };
  const label = (i: number) => `${structure.resname[i] ?? ""} ${shown(i)}`.trim();
  const r = correlation(structure.arms.off?.rmsf, structure.arms.on?.rmsf);
  const peak = (key: "off" | "on") => {
    const values = own(key).rmsf;
    const at = values.indexOf(Math.max(...values));
    return `${label(at)} (${fixed(values[at], 2)} Å)`;
  };
  const step = Math.max(1, Math.round(index.length / 8 / 10) * 10);
  const table: TableSpec = {
    head: [t("残基", "Residue"), ...arms.map((arm) => `${arm.label} Cα RMSF, Å`)],
    rows: index.map((i) => [label(i), ...arms.map((arm) => fixed(own(arm.key).rmsf[i], 2))]),
  };
  return (
    <Figure
      title={t("逐残基的 Cα RMSF", "Cα RMSF per residue")}
      subtitle={
        fill
          ? t(
              `Å，横轴是${numbering ? `${numbering.target} 编号的残基号` : "制备文件里的残基序号"} · 两条曲线的相关系数 r = ${isNum(r) ? fixed(r, 2) : "n/a"}`,
              `Å against the residue number (${numbering ? `${numbering.target} numbering` : "as in the prepared file"}) · the two profiles correlate with r = ${isNum(r) ? fixed(r, 2) : "n/a"}`,
            )
          : t("叠合之后每个 Cα 原子相对其平均位置的均方根涨落，Å；横轴是沿链的位置", "root mean square fluctuation of every Cα atom about its mean position after superposition, Å; the x axis is the position along the chain")
      }
      legend={arms.map((arm) => ({ label: fill ? arm.label : t(arm.longZh, arm.long), color: arm.color, shape: "line" as const }))}
      table={table}
      fill={fill}
      noteZh={fill ? undefined : `${isNum(r) ? `两条路径 RMSF 曲线的相关系数 r = ${fixed(r, 2)}；` : ""}涨落最大的残基：${arms.map((arm) => `${arm.label} ${peak(arm.key)}`).join("，")}。两条曲线如果在同样的位置出峰，就说明两个引擎里柔性的区域是同一批；每条路径只有 ${own(arms[0].key).timePs.length} 帧、一次很短的运行，峰的高度没有收敛。`}
      note={
        fill ? undefined : (
          <>
            {isNum(r) ? `The two profiles correlate with r = ${fixed(r, 2)} over ${int(index.length)} residues. ` : ""}Largest fluctuation: {arms.map((arm) => `${arm.label} ${peak(arm.key)}`).join(", ")}. Peaks at the same places would mean the same
            loops and termini are flexible with both engines; with {own(arms[0].key).timePs.length} stored frames over one short run per arm the heights of the peaks are not converged.
          </>
        )
      }
    >
      {(width, room) => (
        <LineChart
          width={width}
          height={room > 0 ? room : height}
          series={arms.map((arm) => ({ key: arm.key, label: arm.label, color: arm.color, x: index, y: own(arm.key).rmsf }))}
          yZero
          xDomain={[0, Math.max(1, index.length - 1)]}
          xTicks={index.filter((i) => shown(i) % step === 0)}
          xFormat={(i) => String(shown(Math.round(i)))}
          xTitle={numbering ? t(`残基编号，${numbering.target} 编号（文件里的序号 ${numbering.offset > 0 ? "+" : "−"} ${Math.abs(numbering.offset)}）`, `residue number, ${numbering.target} numbering (file number ${numbering.offset > 0 ? "+" : "−"} ${Math.abs(numbering.offset)})`) : t("制备文件里的残基序号", "residue number in the prepared file")}
          yTitle="Cα RMSF, Å"
          yFormat={(v) => fixed(v, 1)}
          tight={fill}
          onHover={onResidue ? (x) => onResidue(x === null ? null : (structure.residueKeys[Math.round(x)] ?? null)) : undefined}
          ariaLabel={t("两条路径逐残基的 Cα RMSF", "Cα RMSF per residue for both arms")}
          renderTip={(x) => (
            <>
              <TipTitle>{label(Math.round(x))}</TipTitle>
              {arms.map((arm) => (
                <TipRow key={arm.key} color={arm.color} value={`${fixed(own(arm.key).rmsf[Math.round(x)], 2)} Å`} label={arm.label} />
              ))}
            </>
          )}
        />
      )}
    </Figure>
  );
}

export function Physics({ demo1, structure, structures }: { demo1: MdValidationBlock | null | undefined; structure: StructureSeries | null; structures?: StructuresBlock | null }) {
  const { t } = useLang();
  const numbering = numberingOf(structures, typeof demo1?.settings?.system_spec === "string" ? demo1.settings.system_spec : null);
  const verdict = physicsVerdict(demo1, structure);
  const flags = demo1Flags(demo1);
  return (
    <Section
      id="physics"
      no="05"
      title={t("同样的物理：两条自由轨迹", "Same physics: the free trajectories")}
      lead={t(
        "实际的检验：两条路径从同一个平衡态出发各自自由地跑，比较温度和密度的平均值与分布，以及蛋白结构的 Cα RMSD 和 RMSF。",
        "The practical test: each arm runs freely from the same equilibrated state, and the averages and distributions of temperature and density are compared, then the structure of the protein: Cα RMSD and RMSF.",
      )}
    >
      {!demo1 ? (
        <Empty what={t("结果目录里没有 demo1 的结果。", "No demo1 result in the results directory.")} command="bash in_env.sh python demo1_simple_md.py" />
      ) : (
        <>
          <div className="panel px-4 py-3">
            <FindingLine finding={verdict.finding} className="max-w-[110ch] text-[14.5px]" />
          </div>
          {flags.length > 0 && (
            <div className="panel px-4 pb-1 pt-3">
              <FlagTag severity={flags.some((f) => f.severity === "crit") ? "crit" : "warn"}>{t("demo1 的数据质量标记", "data-quality flags of demo1")}</FlagTag>
              <FlagList flags={flags} link={false} className="mt-1" />
            </div>
          )}
          <Trajectories demo1={demo1} />
          {structure ? (
            <div className="grid gap-5 xl:grid-cols-2 xl:items-start">
              <RmsdFigure structure={structure} />
              <RmsfFigure structure={structure} numbering={numbering} />
            </div>
          ) : (
            <Empty what={t("没有可用于结构分析的帧：RMSD 和 RMSF 需要 demo1_frames.json（schema 2，带原子名和残基）。", "No frames for the structural checks: RMSD and RMSF need demo1_frames.json (schema 2, with atom names and residues).")} command="bash in_env.sh python demo1_simple_md.py">
              {t("温度和密度的比较不受影响。", "The comparison of temperature and density above does not depend on it.")}
            </Empty>
          )}
        </>
      )}
    </Section>
  );
}
