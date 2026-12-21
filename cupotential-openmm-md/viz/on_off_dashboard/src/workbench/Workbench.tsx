/**
 * The WORKBENCH mode: three panes that never scroll the page. Left, the project and the display
 * controls; centre, the stage of the selection (a benchmark protein, the race of the two
 * trajectories, the FEP edge in its pocket); right, the inspector. One selection drives all
 * three; the stage hands the rails what they need of it (files, a view reset, its keys).
 *
 * On a window too narrow for three panes the rails become drawers over the stage: the inspector
 * below 1180 px (opened from the stage head), the project rail below 900 px, where a select above
 * the stage picks the selection. The breakpoints are those of src/index.css.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { Boundary } from "@/components/kit";
import { useLang } from "@/i18n";
import { setAddress } from "@/lib/address";
import { useReducedMotion } from "@/lib/playback";
import type { MolCapabilities, MolContact } from "@/mol/api";
import { trajectoryOf } from "@/mol/frames";
import type { ThemeName } from "@/mol/palette";
import type { Dashboard } from "@/lib/types";

import { downloadDataUrl } from "./downloads";
import { EdgeStage } from "./EdgeStage";
import { Inspector } from "./Inspector";
import { buildProject, initialSelection, selectionKey } from "./model";
import type { Selection } from "./model";
import { ProjectRail } from "./ProjectRail";
import { RaceStage } from "./RaceStage";
import { DEFAULT_DISPLAY } from "./stage";
import type { DisplayState, DisplayUses, StageApi } from "./stage";
import { SystemStage } from "./SystemStage";

/** What the reader had on show when the workbench was last left for another mode: it comes back as it was (a spin excepted: it never outlives its stage). */
let remembered: { selection: Selection | null; display: DisplayState } | null = null;

export function Workbench({ data, theme, active }: { data: Dashboard; theme: ThemeName; /** false while another mode covers the workbench: its keys and players rest */ active: boolean }) {
  const { t, lang } = useLang();
  const project = useMemo(() => buildProject(data), [data]);
  const params = useMemo(() => new URLSearchParams(window.location.search), []);
  const [selection, setSelection] = useState<Selection | null>(() => remembered?.selection ?? initialSelection(project, params.get("sel")));
  const [display, setDisplay] = useState<DisplayState>(() => remembered?.display ?? DEFAULT_DISPLAY);
  useEffect(() => {
    remembered = { selection, display: { ...display, spin: false } };
  }, [selection, display]);
  const [api, setApi] = useState<StageApi | null>(null);
  const [capabilities, setCapabilities] = useState<MolCapabilities | null>(null);
  const [uses, setUses] = useState<DisplayUses>({ structure: false, pocket: false, property: false });
  const [contacts, setContacts] = useState<MolContact[] | null>(null);
  const [drawer, setDrawer] = useState<"inspector" | "project" | null>(null);
  const reduced = useReducedMotion();
  // ?autoplay=0: nothing starts by itself (a presenter who wants to press play)
  const autoplay = !reduced && params.get("autoplay") !== "0";
  const key = selectionKey(selection);

  // the address follows the selection, so that a reload or a link opens the same view
  useEffect(() => {
    if (active && key) setAddress({ mode: "workbench", sel: key, scene: null }, "");
  }, [active, key]);

  // a new selection: the spin of the old stage is over, the contacts are those of the new one, a drawer has done its job
  useEffect(() => {
    setDisplay((current) => (current.spin ? { ...current, spin: false } : current));
    setContacts(null);
    setDrawer(null);
  }, [key]);

  // decoding and superposing the frames costs a moment: done the first time the trajectory is shown, then kept (trajectoryOf caches it)
  const wantsFrames = selection?.kind === "trajectory";
  const trajectory = useMemo(() => (wantsFrames ? trajectoryOf(data.frames) : null), [wantsFrames, data.frames]);

  const apiRef = useRef<StageApi | null>(null);
  const onApi = useCallback((next: StageApi | null) => {
    apiRef.current = next;
    setApi(next);
  }, []);
  const onUses = useCallback((next: DisplayUses) => setUses((current) => (current.structure === next.structure && (current.view ?? current.structure) === (next.view ?? next.structure) && current.pocket === next.pocket && current.property === next.property && Boolean(current.chains) === Boolean(next.chains) && (current.labels ?? true) === (next.labels ?? true) ? current : next)), []);
  const onDisplay = useCallback((patch: Partial<DisplayState>) => setDisplay((current) => ({ ...current, ...patch })), []);
  const onLeg = useCallback((leg: string) => setSelection({ kind: "edge", leg }), []);
  const onSpinEnd = useCallback(() => setDisplay((current) => (current.spin ? { ...current, spin: false } : current)), []);
  const onInspector = useCallback(() => setDrawer("inspector"), []);

  // a colouring the selection cannot show (per-residue RMSF without a trajectory, chains of a one-chain protein) is shown, and listed, as the automatic one
  const shownDisplay = useMemo<DisplayState>(() => ((display.color === "property" && !uses.property) || (display.color === "chain" && !uses.chains) ? { ...display, color: "auto" } : display), [display, uses.property, uses.chains]);

  // the transport keys work wherever the focus is, except inside a control that needs the key itself
  useEffect(() => {
    if (!active) return;
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (event.key === "Escape" && drawer) {
        setDrawer(null);
        return;
      }
      if (target?.closest?.("input, select, textarea, [role=option], [role=radio], [contenteditable=true]")) return;
      if ((event.key === " " || event.key === "Enter") && target?.closest?.("button, a, summary, [role=button]")) return;
      // inside the inspector, space, Home and End scroll its text as they do anywhere else
      if ((event.key === " " || event.key === "Home" || event.key === "End") && target?.closest?.(".wb-rail-right")) return;
      if (apiRef.current?.key?.(event)) event.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [active, drawer]);

  const systems = [...project.proteins, ...project.references];
  const system = selection?.kind === "system" ? (systems.find((s) => s.id === selection.id) ?? null) : null;
  const leg = selection?.kind === "edge" ? (project.edge?.legs.find((l) => l.id === selection.leg) ?? project.edge?.legs[0] ?? null) : null;
  const common = { theme, display: shownDisplay, onApi, onCapabilities: setCapabilities, onUses, onSpinEnd, onInspector };

  // every selection as an option, for the select that stands in for the project rail on a narrow window
  const options: { group: string; items: { value: string; label: string; selection: Selection }[] }[] = [];
  if (project.proteins.length) options.push({ group: t("JACS / FEP+ 基准蛋白", "JACS / FEP+ proteins"), items: project.proteins.map((s) => ({ value: s.id, label: s.title, selection: { kind: "system", id: s.id } })) });
  if (project.references.length) options.push({ group: t("参考体系", "Reference systems"), items: project.references.map((s) => ({ value: s.id, label: lang === "zh" ? s.name.zh : s.name.en, selection: { kind: "system", id: s.id } })) });
  if (project.trajectory) options.push({ group: t("轨迹", "Trajectory"), items: [{ value: "trajectory", label: `${project.trajectory.target} · ${t("比赛", "race")}`, selection: { kind: "trajectory" } }] });
  if (project.edge) options.push({ group: `${t("FEP 边", "FEP edge")} · ${project.edge.title}`, items: project.edge.legs.map((entry) => ({ value: `edge:${entry.id}`, label: lang === "zh" ? entry.label.zh : entry.label.en, selection: { kind: "edge", leg: entry.id } })) });
  const flat = options.flatMap((group) => group.items);

  return (
    <div className="wb" data-selection={selection?.kind ?? "none"} data-drawer={drawer ?? undefined}>
      <ProjectRail
        project={project}
        selection={selection}
        onSelect={setSelection}
        display={shownDisplay}
        onDisplay={onDisplay}
        uses={uses}
        capabilities={capabilities}
        onReset={() => apiRef.current?.resetView()}
        onPng={() => void apiRef.current?.png().then((files) => files.forEach((file) => downloadDataUrl(file.name, file.dataUrl)))}
        open={drawer === "project"}
        onClose={() => setDrawer(null)}
      />
      <main className="wb-centre" aria-label={t("舞台", "Stage")}>
        <p className="wb-narrow-note" role="note">
          {t("这个窗口太窄，工作台放不下：请加宽窗口，或者改用“演示”或“报告”，它们会随宽度调整。", "This window is too narrow for the workbench: widen it, or use Story or Report, which adapt to the width.")}
        </p>
        {/* below 900 px the project rail is a drawer: this bar picks the selection and opens the drawers */}
        <div className="wb-select-bar">
          <label className="sr-only" htmlFor="wb-select">
            {t("选择", "Selection")}
          </label>
          <select id="wb-select" className="ctl-select" value={key} onChange={(event) => { const next = flat.find((item) => item.value === event.target.value); if (next) setSelection(next.selection); }}>
            {options.map((group) => (
              <optgroup key={group.group} label={group.group}>
                {group.items.map((item) => (
                  <option key={item.value} value={item.value}>
                    {item.label}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
          <button type="button" className="btn" onClick={() => setDrawer("project")}>
            {t("项目与显示", "Project & display")}
          </button>
        </div>
        {/* keyed by the selection: a stage that could not be drawn does not block the next one */}
        <Boundary key={key} name="Stage · 舞台">
          {system ? (
            <SystemStage key="system" item={system} md={data.md} structures={data.structures} {...common} />
          ) : selection?.kind === "trajectory" && project.trajectory ? (
            <RaceStage key="trajectory" item={project.trajectory} trajectory={trajectory} structures={data.structures} autoplay={autoplay} {...common} />
          ) : leg && project.edge ? (
            <EdgeStage key="edge" edge={project.edge} leg={leg} autoplay={autoplay} onContacts={setContacts} {...common} />
          ) : (
            <div className="wb-view-empty m-6">
              <span className="label">{t("没有数据", "no data")}</span>
              <p className="mt-2 max-w-[60ch] text-[14px] font-semibold text-ink">{t("数据里没有任何测量结果。", "The data object holds no result.")}</p>
              <p className="mt-1 max-w-[60ch] text-[12.5px] text-ink-2">{t("先跑三个 demo，再运行 bash build.sh 重建页面。", "Run the three demos, then rebuild the page with bash build.sh.")}</p>
            </div>
          )}
        </Boundary>
      </main>
      <Boundary key={`inspector:${key}`} name="Inspector · 检查器">
        <Inspector data={data} project={project} selection={selection} trajectory={trajectory} api={api} onLeg={onLeg} contacts={contacts} theme={theme} open={drawer === "inspector"} onClose={() => setDrawer(null)} />
      </Boundary>
      {drawer && <button type="button" className="wb-scrim" aria-label={t("关闭抽屉", "Close the drawer")} onClick={() => setDrawer(null)} />}
    </div>
  );
}
