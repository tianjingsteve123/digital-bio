/**
 * The left rail: the project (what was measured, as a list to choose from) and the display
 * controls of the 3D view. The list is a listbox: one option has the focus, arrow keys move the
 * selection, and every row carries its data-quality mark as an icon with a title, never as a
 * colour alone.
 */
import { AlertTriangle, Camera, Check, Minus, RotateCcw } from "lucide-react";
import { useRef } from "react";
import type { ReactNode } from "react";

import { useLang } from "@/i18n";
import { compactAtoms, fixed, isNum, simLength, times } from "@/lib/format";
import type { ColorScheme, MolCapabilities, ProteinRepr } from "@/mol/api";
import { ENGINE_LABEL } from "@/mol/engine";

import { kcal, referenceTitle, selectionKey } from "./model";
import type { Project, Quality, Selection, SystemItem } from "./model";
import type { DisplayState, DisplayUses } from "./stage";
import { Check2, Segmented } from "./ui";

/**
 * The mark in front of a row. `reason` says what the mark rests on, in the words of the demo that
 * judged it: a tick on a trajectory or on an FEP leg does not mean what a tick on a benchmark run
 * means, and its tooltip and accessible name must not claim that it does.
 */
function QualityMark({ quality, count, reason }: { quality: Quality; count: number; reason?: string }) {
  const { t } = useLang();
  if (quality === "clean") {
    const why = reason ?? t("demo2 判定为干净：没有任何标记", "marked clean by demo2: no flag");
    return (
      <Check size={12} strokeWidth={3} className="text-good" aria-label={why}>
        <title>{why}</title>
      </Check>
    );
  }
  if (quality === "flagged") {
    const why = reason ?? t(`这次测量带 ${count} 个数据质量标记`, `this run carries ${count} data-quality ${count === 1 ? "flag" : "flags"}`);
    return (
      <AlertTriangle size={12} strokeWidth={2.6} style={{ color: "var(--warn-ink)" }} aria-label={why}>
        <title>{why}</title>
      </AlertTriangle>
    );
  }
  return <Minus size={12} strokeWidth={2.4} className="text-ink-3" aria-label={t("没有判定", "no verdict")} />;
}

interface Row {
  key: string;
  selection: Selection;
  mark: ReactNode;
  name: ReactNode;
  title?: string;
  atoms: string;
  value: string;
  indent?: boolean;
  /** ON ÷ OFF as a small bar under the value, on the scale all rows of the list share; `low` and `high` are the envelope */
  bar?: { value: number; low: number | null; high: number | null };
}

export function ProjectRail({
  project,
  selection,
  onSelect,
  display,
  onDisplay,
  uses,
  capabilities,
  onReset,
  onPng,
  open = false,
  onClose,
}: {
  project: Project;
  selection: Selection | null;
  onSelect: (selection: Selection) => void;
  display: DisplayState;
  onDisplay: (patch: Partial<DisplayState>) => void;
  uses: DisplayUses;
  capabilities: MolCapabilities | null;
  onReset: () => void;
  onPng: () => void;
  /** on a narrow window the rail is a drawer over the stage: whether it is open, and how it closes */
  open?: boolean;
  onClose?: () => void;
}) {
  const { t, lang } = useLang();
  const listRef = useRef<HTMLDivElement>(null);
  const current = selectionKey(selection);

  const systemRow = (item: SystemItem): Row => ({
    key: item.id,
    selection: { kind: "system", id: item.id },
    mark: <QualityMark quality={item.quality} count={item.marks.filter((m) => m.kind === "flag").length} />,
    name: item.group === "protein" ? item.title : lang === "zh" ? referenceTitle(item).zh : referenceTitle(item).en,
    title: item.description ?? undefined,
    atoms: isNum(item.atoms) ? compactAtoms(item.atoms) : "",
    value: isNum(item.speedup) ? times(item.speedup) : "n/a",
    bar: isNum(item.speedup) ? { value: item.speedup, low: isNum(item.run?.speedup_low) ? item.run.speedup_low : null, high: isNum(item.run?.speedup_high) ? item.run.speedup_high : null } : undefined,
  });
  // one scale for the small bars of every row: from zero to the largest value or envelope bound in the list
  const barMax = Math.max(1, ...[...project.proteins, ...project.references].flatMap((item) => [item.speedup, item.run?.speedup_high]).filter(isNum), ...(isNum(project.trajectory?.ratio) ? [project.trajectory.ratio] : []));
  const barHint = t(
    `数值下面的细条：ON ÷ OFF，所有行共用一个从 0 到 ${times(barMax)} 的刻度；深色细线是包络，竖线是 1×（持平）`,
    `the thin bar under a value: ON ÷ OFF on one scale for all rows, from 0 to ${times(barMax)}; the dark line is the envelope, the tick marks 1× (parity)`,
  );

  const groups: { id: string; title: string; /** the heading in full, as its tooltip, where the column is too narrow for it */ hint?: string; caption?: string; column: string; /** what the value column shows beside the number, as the tooltip of its heading */ columnHint?: string; /** the value column holds a number with its sigma: it takes the room of the atoms column too */ wide?: boolean; rows: Row[] }[] = [];
  if (project.proteins.length) groups.push({ id: "proteins", title: "JACS / FEP+", hint: t(`JACS / FEP+ 基准集的 ${project.proteins.length} 个蛋白`, `the ${project.proteins.length} proteins of the JACS / FEP+ benchmark set`), column: "ON÷OFF", columnHint: barHint, rows: project.proteins.map(systemRow) });
  if (project.references.length) groups.push({ id: "references", title: t("参考体系", "References"), hint: t("参考体系", "reference systems"), column: "ON÷OFF", columnHint: barHint, rows: project.references.map(systemRow) });
  if (project.trajectory) {
    const item = project.trajectory;
    const disturbed = (["off", "on"] as const).some((key) => item.demo1.results?.[key]?.disturbed !== false && item.demo1.results?.[key] !== undefined);
    groups.push({
      id: "trajectory",
      title: t("轨迹", "Trajectory"),
      column: "ON÷OFF",
      columnHint: barHint,
      rows: [{ key: "trajectory", bar: isNum(item.ratio) ? { value: item.ratio, low: null, high: null } : undefined, selection: { kind: "trajectory" }, mark: <QualityMark quality={disturbed ? "flagged" : "clean"} count={1} reason={disturbed ? t("demo1：有一条路径运行前后 GPU 被占用，或没能做空闲检查", "demo1: the GPU was shared around an arm's run, or the quiet-GPU check could not run") : t("demo1：两条路径运行前后 GPU 都空闲", "GPU quiet around both arms (demo1)")} />, name: `${item.target} · ${simLength(item.lengthPs)} ${t("比赛", "race")}`, atoms: isNum(item.atoms) ? compactAtoms(item.atoms) : "", value: isNum(item.ratio) ? times(item.ratio) : "n/a" }],
    });
  }
  if (project.edge) {
    const edge = project.edge;
    const rows: Row[] = edge.legs.map((leg) => {
      const unfinished = Boolean(leg.fep.stage && leg.fep.stage !== "complete");
      const dg = leg.fep.comparison?.dg_difference_kcal_mol;
      const combined = leg.fep.comparison?.dg_combined_sigma_kcal_mol;
      const z = isNum(dg) && isNum(combined) && combined > 0 ? Math.abs(dg) / combined : null;
      const failed = leg.fep.hamiltonian_check_ok === false;
      // what the mark of a leg rests on: that it finished and what demo3's Hamiltonian check said; nothing about convergence
      const reason = unfinished
        ? t(`这一支没有跑完（阶段：${leg.fep.stage}）`, `the leg did not finish (stage: ${leg.fep.stage})`)
        : failed
          ? t("哈密顿量检查超出了 demo3 的限值", "the Hamiltonian check is outside demo3's limits")
          : leg.fep.hamiltonian_check_ok === true
            ? t("这一支跑完了；所有 λ 态上的哈密顿量检查都在 demo3 的限值之内；这不说明收敛", "leg finished; Hamiltonian check within demo3's limits at all lambda states; says nothing about convergence")
            : t("这一支跑完了；文件没有记录哈密顿量检查的结论；这不说明收敛", "leg finished; the file records no verdict of the Hamiltonian check; says nothing about convergence");
      return {
        key: `edge:${leg.id}`,
        selection: { kind: "edge", leg: leg.id },
        mark: <QualityMark quality={unfinished || failed ? "flagged" : "clean"} count={1} reason={reason} />,
        name: lang === "zh" ? leg.label.zh : leg.label.en,
        title: lang === "zh" ? leg.what.zh : leg.what.en,
        atoms: isNum(leg.atoms) ? compactAtoms(leg.atoms) : "",
        // the difference never stands without how many combined standard errors it is
        value: isNum(dg) ? `${kcal(dg)}${isNum(z) ? ` · ${fixed(z, 1)} σ` : ""}` : "n/a",
      };
    });
    groups.push({ id: "edge", title: t("FEP 边", "FEP edge"), caption: edge.title, column: t("ON−OFF ΔG，kcal/mol", "ON−OFF ΔG, kcal/mol"), wide: true, rows });
  }
  const all = groups.flatMap((group) => group.rows);

  const onKey = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const at = all.findIndex((row) => row.key === current);
    let next = -1;
    if (event.key === "ArrowDown") next = Math.min(all.length - 1, at + 1);
    else if (event.key === "ArrowUp") next = Math.max(0, at - 1);
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = all.length - 1;
    if (next < 0 || next === at) {
      if (["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) {
        event.preventDefault();
        event.stopPropagation();
      }
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    onSelect(all[next].selection);
    window.requestAnimationFrame(() => (listRef.current?.querySelector(`[data-key="${all[next].key}"]`) as HTMLElement | null)?.focus());
  };

  // nothing to control without a structure on show, or while no 3D view exists (no WebGL): the panel is greyed out, not left live
  const noStructure = !uses.structure || capabilities === null;
  // a view of the ligand alone (the solvent leg) has no protein to style, but it turns, resets and saves like any other
  const noScene = !(uses.view ?? uses.structure) || capabilities === null;
  const noView = capabilities === null ? t("这个浏览器里没有三维视图", "no 3D view in this browser") : undefined;
  const reprChoices: { value: ProteinRepr; label: string }[] = [
    { value: "cartoon", label: t("卡通", "cartoon") },
    { value: "tube", label: t("管", "tube") },
    { value: "trace", label: t("线", "trace") },
    { value: "sticks", label: t("棍", "sticks") },
  ];
  const colors: { value: ColorScheme | "auto"; label: string; disabled?: boolean }[] = [
    { value: "auto", label: t("自动", "automatic") },
    { value: "secondary", label: t("二级结构", "secondary structure") },
    { value: "index", label: t("链上位置 N→C", "chain position N→C") },
    // offered where it says something: a structure of more than one chain
    ...(uses.chains ? [{ value: "chain" as const, label: t("按链", "by chain") }] : []),
    { value: "property", label: t("每残基 RMSF", "per-residue RMSF"), disabled: !uses.property },
    { value: "uniform", label: t("单色", "one colour") },
  ];

  return (
    <aside className="wb-rail wb-rail-left" aria-label={t("项目", "Project")} data-open={open ? "true" : "false"}>
      <div className="wb-rail-title">
        <span>{t("项目", "Project")}</span>
        <span className="text-ink-3">{all.length}</span>
        {onClose && (
          <button type="button" className="btn btn-xs wb-drawer-close" onClick={onClose} aria-label={t("关闭项目栏", "Close the project rail")}>
            {t("关闭", "close")}
          </button>
        )}
      </div>
      <div className="wb-rail-scroll">
        <div ref={listRef} role="listbox" aria-label={t("测量过的体系", "What was measured")} className="pl" onKeyDown={onKey}>
          {groups.map((group) => (
            <div key={group.id} role="group" aria-label={group.title} data-group={group.id}>
              <div className={`pl-head ${group.wide ? "pl-wide" : ""}`}>
                <span title={group.hint}>{group.title}</span>
                {!group.wide && <span>{t("原子", "atoms")}</span>}
                <span title={group.columnHint}>{group.column}</span>
              </div>
              {group.caption && <div className="pl-caption">{group.caption}</div>}
              {group.rows.map((row) => (
                <div
                  key={row.key}
                  role="option"
                  aria-selected={row.key === current}
                  tabIndex={row.key === current || (!current && row === all[0]) ? 0 : -1}
                  data-key={row.key}
                  className={`pl-row ${group.caption ? "pl-row-child" : ""} ${group.wide ? "pl-wide" : ""}`}
                  title={row.title ?? (typeof row.name === "string" ? row.name : undefined)}
                  onClick={() => onSelect(row.selection)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      event.stopPropagation();
                      onSelect(row.selection);
                    }
                  }}
                >
                  <span className="pl-mark">{row.mark}</span>
                  <span className="pl-name">{row.name}</span>
                  {!group.wide && <span className="pl-atoms num">{row.atoms}</span>}
                  <span className="pl-value num">
                    {row.value}
                    {row.bar && (
                      <span className="pl-bar" aria-hidden data-bar={fixed(row.bar.value / barMax, 3)}>
                        <i className="pl-bar-fill" style={{ width: `${Math.max(0, Math.min(1, row.bar.value / barMax)) * 100}%` }} />
                        {row.bar.low !== null && row.bar.high !== null && <i className="pl-bar-envelope" style={{ left: `${Math.max(0, Math.min(1, row.bar.low / barMax)) * 100}%`, width: `${Math.max(0, Math.min(1, row.bar.high / barMax) - Math.max(0, Math.min(1, row.bar.low / barMax))) * 100}%` }} />}
                        <i className="pl-bar-one" style={{ left: `${(1 / barMax) * 100}%` }} />
                      </span>
                    )}
                  </span>
                </div>
              ))}
            </div>
          ))}
          {all.length === 0 && <p className="card-note px-3 py-3">{t("数据里没有任何测量结果。先跑 demo，再运行 bash build.sh。", "The data holds no result. Run the demos, then bash build.sh.")}</p>}
        </div>

        <section className="wb-panel" aria-label={t("显示", "Display")}>
          <h3 className="wb-panel-head">
            <span className="wb-panel-toggle !cursor-default">{t("显示", "Display")}</span>
            {capabilities && <span className="wb-panel-aside">{ENGINE_LABEL}</span>}
          </h3>
          <div className="wb-panel-body space-y-2.5">
            <div>
              <div className="ctl-label">{t("蛋白表示", "Protein")}</div>
              <Segmented label={t("蛋白的表示方式", "Protein representation")} value={display.repr} choices={reprChoices.map((choice) => ({ ...choice, disabled: noStructure }))} onChange={(repr) => onDisplay({ repr })} className="w-full" />
            </div>
            <div>
              <label className="ctl-label" htmlFor="wb-color">
                {t("着色", "Colouring")}
              </label>
              <select id="wb-color" className="ctl-select" value={display.color} disabled={noStructure} onChange={(event) => onDisplay({ color: event.target.value as ColorScheme | "auto" })}>
                {colors.map((color) => (
                  <option key={color.value} value={color.value} disabled={color.disabled}>
                    {color.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="grid grid-cols-2 gap-x-2 gap-y-1.5">
              <Check2 checked={display.pocketSticks} onChange={(pocketSticks) => onDisplay({ pocketSticks })} disabled={!uses.pocket} title={uses.pocket ? undefined : t("只有带配体的结合口袋视图才有", "only for the binding site with its ligand")}>
                {t("口袋残基", "pocket sticks")}
              </Check2>
              <Check2 checked={display.interactions} onChange={(interactions) => onDisplay({ interactions })} disabled={!uses.pocket || capabilities?.interactions === false} title={capabilities?.interactions === false ? t("这个渲染引擎不画相互作用", "this engine does not draw interactions") : undefined}>
                {t("相互作用", "interactions")}
              </Check2>
              <Check2 checked={display.surface} onChange={(surface) => onDisplay({ surface })} disabled={!uses.pocket || capabilities?.surface !== true} title={capabilities?.surface !== true ? t("这个渲染引擎不画分子表面", "this engine does not draw a molecular surface") : undefined}>
                {t("口袋表面", "pocket surface")}
              </Check2>
              <Check2 checked={display.labels} onChange={(labels) => onDisplay({ labels })} disabled={noStructure || uses.labels === false} title={noView ?? (uses.labels === false ? t("这个选择没有可标注的东西", "nothing to label in this selection") : undefined)}>
                {t("标签", "labels")}
              </Check2>
              <Check2 checked={display.spin} onChange={(spin) => onDisplay({ spin })} disabled={noScene} title={noView ?? t("转一圈就停；在视图里按下鼠标也会停", "one turn, then it stops; a press in the view stops it too")}>
                {t("转一圈", "spin once")}
              </Check2>
            </div>
            <div className="flex gap-1.5">
              <button type="button" className="btn flex-1" onClick={onReset} disabled={noScene} title={noView}>
                <RotateCcw size={12} aria-hidden /> {t("复位视图", "reset view")}
              </button>
              <button type="button" className="btn flex-1" onClick={onPng} disabled={noScene} title={noView}>
                <Camera size={12} aria-hidden /> {t("保存 PNG", "save PNG")}
              </button>
            </div>
            <p className="ctl-hint">{t("拖动旋转 · 滚轮缩放 · Shift 拖动平移", "drag to turn · wheel to zoom · Shift-drag to pan")}</p>
          </div>
        </section>
      </div>
    </aside>
  );
}
