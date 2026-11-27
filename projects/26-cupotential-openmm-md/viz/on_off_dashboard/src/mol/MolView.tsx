/**
 * One molecular view as a React component: it creates a view of the 3D engine
 * (src/mol/engine.ts) inside a box, shows the structure it is given, forwards the declarative part
 * of the view state, and disposes of the view when it goes away (a browser allows about sixteen
 * WebGL contexts, so a view that is no longer shown must not linger).
 *
 * Everything that changes on every animation frame (the trajectory frame, the opacity of the
 * alchemical groups, a linked camera) goes straight to the handle, which the parent receives
 * through `onHandle`: React renders only when the selection or a display option changes.
 *
 * When the engine rejects (the browser gives the page no WebGL), the box says so in words, with
 * the engine's own reason; the numbers, charts and downloads around it do not depend on the view.
 */
import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { useLang } from "@/i18n";

import type { MolContact, MolHit, MolStructure, MolViewHandle, MolViewState } from "./api";
import { ENGINE_LABEL, engine } from "./engine";

export interface MolViewProps {
  structure: MolStructure | null;
  state: MolViewState;
  /** what to frame once a structure is on screen */
  focus?: "all" | "ligand";
  /** the handle when the view is ready, null when it has gone */
  onHandle?: (handle: MolViewHandle | null) => void;
  /** after a structure is on screen (its id) */
  onShown?: (id: string) => void;
  onHover?: (hit: MolHit | null) => void;
  onPick?: (hit: MolHit | null) => void;
  /** the contacts the view draws between its hetero groups and the protein, whenever they change */
  onContacts?: (contacts: MolContact[]) => void;
  /** a spin ended by itself (one turn) or by a pointer press: the owner of the option unticks it */
  onSpinEnd?: () => void;
  /** how a hovered hetero group is named in the tooltip, by its residue name (the internal names LIG / LGA / LGB say nothing to a reader) */
  heteroNames?: Record<string, string>;
  /** the number a residue is shown with in the tooltip, when it differs from the number in the PDB text (another numbering of the same chain) */
  displayResid?: (hit: MolHit) => number;
  /** show the chain of a hovered residue in front of its name ("B:GLN 150"): for a structure of several chains */
  showChain?: boolean;
  /** what the view shows, for assistive technology */
  label: string;
  /** false: no tooltip on hover (the parent draws its own) */
  tooltip?: boolean;
  className?: string;
}

type Phase = { kind: "starting" } | { kind: "ready" } | { kind: "failed"; message: string };

/** The engine words its refusal in both languages, "中文 / English": the half of the page's language, or all of it when it is not of that form. */
function reason(message: string, lang: "zh" | "en"): string {
  const halves = message.split(" / ");
  return halves.length === 2 ? halves[lang === "zh" ? 0 : 1] : message;
}

const STATE_KEYS = ["theme", "protein", "ligand", "sticksFor", "showInteractions", "showPocketSurface", "highlight", "labels", "spin"] as const;

export function MolView({ structure, state, focus = "all", onHandle, onShown, onHover, onPick, onContacts, onSpinEnd, heteroNames, displayResid, showChain = false, label, tooltip = true, className }: MolViewProps) {
  const { t, lang } = useLang();
  const boxRef = useRef<HTMLDivElement>(null);
  const handleRef = useRef<MolViewHandle | null>(null);
  const [handle, setHandle] = useState<MolViewHandle | null>(null);
  const [phase, setPhase] = useState<Phase>({ kind: "starting" });
  /** the id of the structure that is on screen: while it differs from the one asked for, the view is loading */
  const [shown, setShown] = useState<string | null>(null);
  const [hit, setHit] = useState<MolHit | null>(null);
  // the latest props, for effects that must not re-run when a callback identity changes
  const latest = useRef({ state, onHandle, onShown, onHover, onPick, onContacts, onSpinEnd, focus });
  useLayoutEffect(() => {
    latest.current = { state, onHandle, onShown, onHover, onPick, onContacts, onSpinEnd, focus };
  });
  const sent = useRef<Partial<Record<(typeof STATE_KEYS)[number], string>>>({});

  // create and dispose
  useEffect(() => {
    const box = boxRef.current;
    if (!box) return;
    let alive = true;
    let created: MolViewHandle | null = null;
    setPhase({ kind: "starting" });
    sent.current = {};
    engine
      .create(box, latest.current.state)
      .then((view) => {
        if (!alive) {
          view.dispose();
          return;
        }
        created = view;
        handleRef.current = view;
        for (const key of STATE_KEYS) sent.current[key] = JSON.stringify(latest.current.state[key]);
        setHandle(view);
        setPhase({ kind: "ready" });
        latest.current.onHandle?.(view);
      })
      .catch((error: unknown) => {
        if (alive) setPhase({ kind: "failed", message: error instanceof Error ? error.message : String(error) });
      });
    return () => {
      alive = false;
      if (created) {
        latest.current.onHandle?.(null);
        handleRef.current = null;
        setHandle(null);
        try {
          created.dispose();
        } catch (error) {
          console.error("molecular view: dispose failed", error);
        }
      }
    };
  }, []);

  // the structure
  const structureId = structure?.id ?? null;
  useEffect(() => {
    if (!handle || !structure) return;
    let alive = true;
    handle
      .setStructure(structure)
      .then(() => {
        if (!alive) return;
        handle.focus(latest.current.focus === "ligand" ? { ligand: true } : { all: true });
        setShown(structure.id);
        latest.current.onShown?.(structure.id);
      })
      .catch((error: unknown) => {
        if (alive) setPhase({ kind: "failed", message: error instanceof Error ? error.message : String(error) });
      });
    return () => {
      alive = false;
    };
    // a structure is identified by its id (src/mol/api.ts): the object identity does not matter
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [handle, structureId]);

  const loading = structureId !== null && !(handle !== null && shown === structureId);

  // the declarative state: only the keys whose value changed are sent, so that what the parent sets imperatively (groupOpacity) is never overwritten
  useEffect(() => {
    if (!handle) return;
    const patch: Partial<MolViewState> = {};
    let changed = false;
    for (const key of STATE_KEYS) {
      const text = JSON.stringify(state[key]);
      if (sent.current[key] === text) continue;
      sent.current[key] = text;
      (patch as Record<string, unknown>)[key] = state[key];
      changed = true;
    }
    if (changed) handle.setState(patch);
  }, [handle, state]);

  // size, hover, pick
  useEffect(() => {
    const box = boxRef.current;
    if (!handle || !box) return;
    const observer = new ResizeObserver(() => handle.resize());
    observer.observe(box);
    const offHover = handle.onHover((next) => {
      setHit(next);
      latest.current.onHover?.(next);
    });
    const offPick = handle.onPick((next) => latest.current.onPick?.(next));
    const offContacts = handle.onContacts((next) => latest.current.onContacts?.(next));
    latest.current.onContacts?.(handle.contacts());
    const offSpin = handle.onSpinEnd(() => {
      // the engine has ended the spin: the declarative state it was last sent no longer holds
      sent.current.spin = JSON.stringify(false);
      latest.current.onSpinEnd?.();
    });
    return () => {
      observer.disconnect();
      offHover();
      offPick();
      offContacts();
      offSpin();
    };
  }, [handle]);

  return (
    <div className={`relative h-full min-h-0 w-full overflow-hidden ${className ?? ""}`} role="img" aria-label={label} data-mol-engine={handle?.capabilities.engine ?? ""} data-mol-phase={phase.kind === "ready" && loading ? "starting" : phase.kind}>
      {/* the engine owns this box: nothing of React's may live inside it */}
      <div ref={boxRef} className="absolute inset-0" />
      {(phase.kind === "starting" || loading) && structure && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
          <span className="label">{t("正在载入结构…", "loading the structure…")}</span>
        </div>
      )}
      {!structure && phase.kind !== "failed" && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center px-6 text-center">
          <span className="text-[12.5px] text-ink-3">{t("这个选择没有可显示的结构。", "No structure to show for this selection.")}</span>
        </div>
      )}
      {phase.kind === "failed" && (
        <div role="alert" className="absolute inset-0 flex flex-col items-start justify-center gap-2 bg-surface px-6">
          <span className="label">{t("三维视图不可用", "3D view not available")}</span>
          <p className="max-w-[46ch] text-[13.5px] font-semibold leading-snug text-ink">
            {t("这个浏览器无法为三维引擎提供 WebGL，所以这里画不出带光照的分子视图。", "This browser could not give the 3D engine a WebGL context, so the lit molecular view cannot be drawn here.")}
          </p>
          <p className="max-w-[60ch] break-words font-mono text-[11px] leading-snug text-ink-3">
            {ENGINE_LABEL}: {reason(phase.message, lang)}
          </p>
          <p className="max-w-[60ch] text-[12px] leading-snug text-ink-3">
            {t(
              "请在浏览器设置里打开硬件加速，或换用新版 Chrome、Edge、Firefox。页面上的数字、图表和下载（PDB、CSV、JSON）不受影响。",
              "Turn on hardware acceleration in the browser's settings, or open the page in a current Chrome, Edge or Firefox. The numbers, charts and downloads (PDB, CSV, JSON) of the page are not affected.",
            )}
          </p>
        </div>
      )}
      {tooltip && hit && phase.kind === "ready" && (
        <div className="mol-tip" style={{ left: Math.max(4, hit.x + 12), top: Math.max(4, hit.y - 30) }}>
          {hit.hetero ? (
            <>
              {/* a hetero group by what it is, never by its internal residue name */}
              <span className="font-semibold">{heteroNames?.[hit.resname] ?? hit.resname}</span>
              <span className="opacity-70"> · {hit.element.length > 1 ? hit.element[0] + hit.element.slice(1).toLowerCase() : hit.element}</span>
            </>
          ) : (
            <>
              <span className="font-semibold">
                {showChain && hit.chain ? `${hit.chain}:` : ""}
                {hit.resname} {displayResid ? displayResid(hit) : hit.resid}
              </span>
              <span className="opacity-70">
                {" "}
                · {hit.atomName}
                {!showChain && hit.chain ? ` · ${t("链", "chain")} ${hit.chain}` : ""}
              </span>
            </>
          )}
        </div>
      )}
    </div>
  );
}
