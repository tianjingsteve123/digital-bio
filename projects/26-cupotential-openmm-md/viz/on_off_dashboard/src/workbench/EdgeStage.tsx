/**
 * The FEP edge on stage: the binding site of the kinase with the hybrid ligand as balls and
 * sticks, the pocket residues as thin sticks and the polar contacts dashed. A lambda control turns
 * ligand A into ligand B in place (the atoms only A has fade out, the atoms only B has fade in)
 * while three charts of the leg on show follow the same lambda: the free-energy profile of both
 * engines, the overlap of neighbouring windows, and the throughput of each window.
 *
 * The solvent leg shows the ligand alone (its water is not stored). Without the site structure in
 * the data the ligand is rebuilt from the coordinates the leg's result file records.
 */
import { useEffect, useMemo, useRef, useState } from "react";

import { useLang } from "@/i18n";
import { fixed, formula, int, isNum, nsPerDay, simLength } from "@/lib/format";
import { usePlayback } from "@/lib/playback";
import type { ArmKey, FepBlock } from "@/lib/types";
import type { MolContact, MolStructure, MolViewHandle } from "@/mol/api";
import { alchemicalColors, interactionLegend } from "@/mol/engine";
import { MolView } from "@/mol/MolView";
import { parsePdb, polymerResidues, residuesNearHetero, writePdb } from "@/mol/pdb";
import type { ParsedPdb } from "@/mol/pdb";
import { useSecondaryStructure } from "@/mol/useSecondaryStructure";

import { MiniChart } from "./charts";
import type { MiniChartHandle, MiniSeries } from "./charts";
import { ARM_KEYS, OVERLAP_RULE, kcal, legArms, windowLength } from "./model";
import type { EdgeItem, LegItem } from "./model";
import { ResidueStrip } from "./ResidueStrip";
import { ArmLegend, StageFrame, Transport, baseViewState } from "./stage";
import type { StageCommon } from "./stage";
import { Segmented } from "./ui";

/** "Val981" from "VAL" and 981: a residue as a chemist writes it. */
function residueLabel(resname: string, resid: number): string {
  return `${resname.charAt(0).toUpperCase()}${resname.slice(1).toLowerCase()}${resid}`;
}

/** seconds of viewing for one sweep of lambda from 0 to 1 */
const SWEEP_SECONDS = 8;
const armColor = (key: ArmKey) => (key === "off" ? "var(--off)" : "var(--on)");

/** The hetero atoms of a structure on their own (the ligand without its protein), bonds re-indexed. */
function heteroOnly(parsed: ParsedPdb): ParsedPdb {
  const map = new Map<number, number>();
  const atoms = parsed.atoms.filter((atom, i) => {
    if (!atom.hetero) return false;
    map.set(i, map.size);
    return true;
  });
  const conect = parsed.conect.flatMap(([a, b]): [number, number][] => (map.has(a) && map.has(b) ? [[map.get(a) as number, map.get(b) as number]] : []));
  return { title: parsed.title, atoms, residues: [], residueOf: new Int32Array(atoms.length), conect };
}

/** The hybrid ligand from the coordinates a leg's result file records (nm), as HETATM residues LIG / LGA / LGB of chain L. */
function ligandFromLeg(fep: FepBlock): ParsedPdb | null {
  const atoms = fep.ligand?.atoms ?? [];
  if (!atoms.length) return null;
  const counts: Record<string, number> = {};
  const out: ParsedPdb = { title: "", atoms: [], residues: [], residueOf: new Int32Array(atoms.length), conect: [] };
  for (const atom of atoms) {
    const [x, y, z] = atom.xyz_nm ?? [];
    if (!isNum(x) || !isNum(y) || !isNum(z)) return null;
    const element = String(atom.element ?? "C").toUpperCase();
    counts[element] = (counts[element] ?? 0) + 1;
    const group = atom.role === "unique_old" ? ["LGA", 2] : atom.role === "unique_new" ? ["LGB", 3] : ["LIG", 1];
    out.atoms.push({ serial: out.atoms.length + 1, name: `${element}${counts[element]}`.slice(0, 4), resname: group[0] as string, chain: "L", resid: group[1] as number, x: x * 10, y: y * 10, z: z * 10, element, hetero: true });
  }
  for (const bond of fep.ligand?.bonds ?? []) {
    const [a, b] = bond ?? [];
    if (isNum(a) && isNum(b) && a >= 0 && b >= 0 && a < atoms.length && b < atoms.length && a !== b) out.conect.push(a < b ? [a, b] : [b, a]);
  }
  return out;
}

interface Groups {
  core: number;
  onlyA: number;
  onlyB: number;
  /** what changes, as formulas: "H" -> "CH₃"; null for an end state that only loses or only gains atoms */
  formulaA: string | null;
  formulaB: string | null;
  /** residue key of the group the label of the change is pinned to (the atoms that appear, else those that vanish) */
  changeKey: string | null;
  /** residue keys of both groups, those that vanish and those that appear: the label is anchored on all their atoms together */
  changeKeys: string[];
}

function countGroups(parsed: ParsedPdb): Groups {
  let core = 0;
  const [onlyA, onlyB]: [string[], string[]] = [[], []];
  let [keyA, keyB]: [string | null, string | null] = [null, null];
  for (const atom of parsed.atoms) {
    if (!atom.hetero) continue;
    if (atom.resname === "LGA") {
      onlyA.push(atom.element);
      keyA ??= `${atom.chain}:${atom.resid}`;
    } else if (atom.resname === "LGB") {
      onlyB.push(atom.element);
      keyB ??= `${atom.chain}:${atom.resid}`;
    } else core++;
  }
  // "Cl" not "CL": PDB element columns are upper case
  const symbol = (element: string) => (element.length > 1 ? element[0] + element.slice(1).toLowerCase() : element);
  return { core, onlyA: onlyA.length, onlyB: onlyB.length, formulaA: onlyA.length ? formula(onlyA.map(symbol)) : null, formulaB: onlyB.length ? formula(onlyB.map(symbol)) : null, changeKey: keyB ?? keyA, changeKeys: [keyA, keyB].filter((key): key is string => key !== null) };
}

export function EdgeStage({ edge, leg, theme, display, onApi, onCapabilities, onUses, onContacts, onSpinEnd, onInspector, autoplay, bare = false, playerName = "wb-lambda" }: StageCommon & { edge: EdgeItem; leg: LegItem; autoplay: boolean }) {
  const { t, lang } = useLang();
  const fep = leg.fep;
  const isComplex = leg.id === "complex" || (leg.id !== "solvent" && edge.legs.length === 1);
  // One player for both legs of the workbench: it keeps its lambda when the leg is switched (the two legs
  // can be compared at one lambda) and while another selection is on show, and it starts by itself once.
  const player = usePlayback(SWEEP_SECONDS, { name: playerName, autoplay, remember: !bare, deferred: true });
  const [contacts, setContacts] = useState<MolContact[]>([]);
  const [third, setThird] = useState<"throughput" | "convergence">("throughput");
  const handleRef = useRef<MolViewHandle | null>(null);
  const shown = useRef(false);
  const [hover, setHover] = useState<string | null>(null);
  const lambdaRef = useRef<HTMLSpanElement>(null);
  const stateRef = useRef<HTMLDivElement>(null);
  const windowRef = useRef<HTMLDivElement>(null);
  const charts = useRef<(MiniChartHandle | null)[]>([null, null, null]);

  // ---- the structure on show ----
  const site = useMemo(() => (edge.site?.pdb ? parsePdb(edge.site.pdb) : null), [edge.site]);
  const shownStructure = useMemo((): { structure: MolStructure; parsed: ParsedPdb; source: "site" | "ligand-of-site" | "ligand-of-leg" } | null => {
    if (site && isComplex) return { structure: { id: "edge:complex", title: edge.title, pdb: edge.site?.pdb as string }, parsed: site, source: "site" };
    const ligand = site ? heteroOnly(site) : ligandFromLeg(fep);
    if (!ligand || !ligand.atoms.length) return null;
    const parsed = parsePdb(writePdb(ligand, null, `${edge.ligandA} -> ${edge.ligandB}, hybrid ligand (LIG core, LGA only in A, LGB only in B)`));
    return { structure: { id: `edge:ligand:${leg.id}:${site ? "site" : "leg"}`, title: edge.title, pdb: writePdb(parsed) }, parsed, source: site ? "ligand-of-site" : "ligand-of-leg" };
  }, [site, isComplex, fep, edge, leg.id]);

  const hasProtein = shownStructure?.source === "site";
  const residues = useMemo(() => (hasProtein && shownStructure ? polymerResidues(shownStructure.parsed) : []), [hasProtein, shownStructure]);
  const ss = useSecondaryStructure(hasProtein ? shownStructure?.structure.pdb : null, residues);
  // the pocket: the residues the data names (with the cutoff it used), else those within 4.5 angstrom of the ligand in the structure on show
  const { pocket, pocketCutoff } = useMemo((): { pocket: string[]; pocketCutoff: number | null } => {
    if (!hasProtein || !shownStructure) return { pocket: [], pocketCutoff: null };
    const keys = new Set(residues.map((r) => r.key));
    const given = (edge.site?.pocket_residues ?? []).map(String).filter((key) => keys.has(key));
    if (given.length) return { pocket: given, pocketCutoff: isNum(edge.site?.pocket_cutoff_A) ? edge.site.pocket_cutoff_A : null };
    return { pocket: residuesNearHetero(shownStructure.parsed, 4.5), pocketCutoff: 4.5 };
  }, [hasProtein, shownStructure, residues, edge.site]);

  const groups = useMemo(() => (shownStructure ? countGroups(shownStructure.parsed) : null), [shownStructure]);
  const shownContacts = useMemo(() => (hasProtein && display.interactions ? contacts : []), [hasProtein, display.interactions, contacts]);
  // the residues an interaction line ends on are named by default, as a chemist writes them; the checkbox adds the rest of the pocket
  const contactResidues = useMemo(() => {
    const seen = new Map<string, string>();
    for (const contact of shownContacts) if (!seen.has(contact.residueKey)) seen.set(contact.residueKey, residueLabel(contact.resname, contact.resid));
    return seen;
  }, [shownContacts]);
  useEffect(() => {
    onContacts?.(hasProtein && display.interactions ? contacts : null);
  }, [onContacts, contacts, hasProtein, display.interactions]);
  useEffect(() => () => onContacts?.(null), [onContacts]);

  const state = useMemo(() => {
    const base = baseViewState(theme, display, "secondary");
    return {
      ...base,
      // the ribbon steps back so that the ligand and its pocket read first
      protein: { ...base.protein, opacity: 0.36 },
      sticksFor: display.pocketSticks ? pocket : [],
      showInteractions: display.interactions && hasProtein,
      showPocketSurface: display.surface && hasProtein,
      // The change itself is always named, beside the atoms it names and never on them (a leader
      // label). It is anchored on both groups together, the atoms that vanish and those that appear,
      // so its line ends on an atom that is on show at every lambda. The residues a contact ends on
      // are named by default; the rest of the pocket on request.
      labels: [
        ...(groups?.changeKey ? [{ key: groups.changeKey, text: `${groups.formulaA ?? "∅"} → ${groups.formulaB ?? "∅"}`, leader: true, anchorKeys: groups.changeKeys }] : []),
        ...[...contactResidues.entries()].map(([key, text]) => ({ key, text })),
        ...(display.labels
          ? pocket
              .filter((key) => !contactResidues.has(key))
              .map((key) => {
                const r = residues.find((x) => x.key === key);
                return { key, text: r ? residueLabel(r.resname, r.resid) : key };
              })
          : []),
      ],
      highlight: hover,
    };
  }, [theme, display, pocket, hasProtein, residues, hover, groups, contactResidues]);

  useEffect(() => {
    // the solvent leg shows the ligand alone: no protein to style, but a view that turns, resets and saves like any other
    onUses({ structure: hasProtein, view: Boolean(shownStructure), pocket: hasProtein, property: false, chains: false, labels: hasProtein });
  }, [onUses, hasProtein, shownStructure]);

  // without a structure nothing reports "shown": the sweep then starts by itself after a moment
  useEffect(() => {
    if (shownStructure) return;
    const timer = window.setTimeout(() => player.autostart(), 300);
    return () => window.clearTimeout(timer);
  }, [shownStructure, player]);

  const lambdas = useMemo(() => (fep.lambdas ?? []).filter(isNum), [fep.lambdas]);
  const arms = legArms(fep);

  // ---- the frame loop: one lambda drives the ligand, the read-outs and the three charts ----
  useEffect(
    () =>
      player.onFrame((time) => {
        const lambda = Math.max(0, Math.min(1, time / SWEEP_SECONDS));
        if (shown.current) handleRef.current?.setState({ groupOpacity: { LIG: 1, LGA: 1 - lambda, LGB: lambda } });
        if (lambdaRef.current) lambdaRef.current.textContent = fixed(lambda, 2);
        if (stateRef.current) stateRef.current.textContent = lambda <= 0.001 ? edge.ligandA : lambda >= 0.999 ? edge.ligandB : `${edge.ligandA} → ${edge.ligandB}`;
        if (windowRef.current && lambdas.length) {
          let nearest = 0;
          for (let i = 1; i < lambdas.length; i++) if (Math.abs(lambdas[i] - lambda) < Math.abs(lambdas[nearest] - lambda)) nearest = i;
          windowRef.current.textContent = lang === "zh" ? `最近的窗口：第 ${nearest + 1} / ${lambdas.length} 个（λ ${fixed(lambdas[nearest], 2)}）` : `nearest window: ${nearest + 1} of ${lambdas.length} (λ ${fixed(lambdas[nearest], 2)})`;
        }
        charts.current.forEach((chart, index) => {
          // the convergence view of the third chart is over the samples of every window: it does not follow lambda
          if (index === 2 && third === "convergence") return;
          chart?.reveal({ off: lambda, on: lambda });
          chart?.cursor(lambda);
        });
      }),
    [player, edge.ligandA, edge.ligandB, lambdas, lang, third],
  );

  const key = useMemo(
    () => (event: KeyboardEvent | React.KeyboardEvent): boolean => {
      if (event.altKey || event.ctrlKey || event.metaKey) return false;
      const lambda = player.now() / SWEEP_SECONDS;
      const go = (value: number) => {
        player.pause();
        player.seek(value * SWEEP_SECONDS);
      };
      switch (event.key) {
        case " ":
          player.toggle();
          return true;
        case "Home":
          go(0);
          return true;
        case "End":
          go(1);
          return true;
        case "ArrowRight": {
          // to the next lambda window; without windows, a twentieth of the way
          const next = lambdas.find((value) => value > lambda + 1e-6);
          go(next ?? Math.min(1, lambdas.length ? 1 : lambda + 0.05));
          return true;
        }
        case "ArrowLeft": {
          const previous = [...lambdas].reverse().find((value) => value < lambda - 1e-6);
          go(previous ?? Math.max(0, lambdas.length ? 0 : lambda - 0.05));
          return true;
        }
        default:
          return false;
      }
    },
    [player, lambdas],
  );

  useEffect(() => {
    onApi({
      png: async () => (handleRef.current && shown.current ? [{ name: `${edge.ligandA}_${edge.ligandB}_${leg.id}_view.png`, dataUrl: await handleRef.current.toPng(2, `${edge.title} · ${leg.label.en} · λ ${fixed(Math.max(0, Math.min(1, player.now() / SWEEP_SECONDS)), 2)}`) }] : []),
      pdb: () => (shownStructure ? [{ name: `${edge.target || "site"}_${edge.ligandA}_${edge.ligandB}_${hasProtein ? "site" : "ligand"}.pdb`.toLowerCase(), text: shownStructure.structure.pdb }] : []),
      resetView: () => handleRef.current?.focus(hasProtein ? { ligand: true } : { all: true }, 300),
      key,
      toggle: player.toggle,
      restart: player.restart,
    });
    return () => onApi(null);
  }, [onApi, shownStructure, hasProtein, edge, leg.id, leg.label.en, key, player]);

  // ---- the three charts of the leg on show ----
  const profile: MiniSeries[] = ARM_KEYS.flatMap((armKey) => {
    const points = (arms[armKey]?.free_energy_profile ?? []).filter((p) => isNum(p.lambda) && isNum(p.dg_kcal_mol));
    return points.length > 1 ? [{ key: armKey, label: armKey.toUpperCase(), color: armColor(armKey), x: points.map((p) => p.lambda as number), y: points.map((p) => p.dg_kcal_mol as number), err: points.map((p) => p.ddg_kcal_mol), kind: "line-points" as const }] : [];
  });
  const overlap: MiniSeries[] = ARM_KEYS.flatMap((armKey) => {
    const values = arms[armKey]?.neighbour_overlap ?? [];
    if (values.length < 1 || lambdas.length !== values.length + 1) return [];
    return [{ key: armKey, label: armKey.toUpperCase(), color: armColor(armKey), x: values.map((_, i) => (lambdas[i] + lambdas[i + 1]) / 2), y: values, kind: "line-points" as const }];
  });
  const rate: MiniSeries[] = ARM_KEYS.flatMap((armKey) => {
    const windows = arms[armKey]?.windows ?? [];
    const points = windows.map((w) => [w.lambda, w.ns_per_day_p50 ?? w.ns_per_day] as const).filter(([l, r]) => isNum(l) && isNum(r));
    return points.length ? [{ key: armKey, label: armKey.toUpperCase(), color: armColor(armKey), x: points.map(([l]) => l as number), y: points.map(([, r]) => r as number), kind: "line-points" as const }] : [];
  });
  const idle = (pieces: (string | null)[]) => pieces.filter(Boolean).join(" · ");
  const profileIdle = idle(ARM_KEYS.map((armKey) => (isNum(arms[armKey]?.dg_kcal_mol) ? `${armKey.toUpperCase()} ${fixed(arms[armKey]?.dg_kcal_mol, 2)} ± ${fixed(arms[armKey]?.ddg_kcal_mol, 2)}` : null)));
  const overlapIdle = idle(ARM_KEYS.map((armKey) => (isNum(arms[armKey]?.min_neighbour_overlap) ? `${t("最小", "min")} ${armKey.toUpperCase()} ${fixed(arms[armKey]?.min_neighbour_overlap, 3)}` : null)));
  const rateIdle = idle(ARM_KEYS.map((armKey) => (isNum(arms[armKey]?.ns_per_day_median) ? `${armKey.toUpperCase()} ${nsPerDay(arms[armKey]?.ns_per_day_median)}` : null)));
  // convergence: ΔG from the first fraction of every window's samples (forward) and from the last (reverse), per arm
  const convergence: MiniSeries[] = ARM_KEYS.flatMap((armKey) => {
    const data = arms[armKey]?.convergence;
    const fractions = (data?.fraction ?? []).filter(isNum);
    if (fractions.length < 2) return [];
    return [
      { key: `${armKey}-forward`, label: `${armKey.toUpperCase()} ${t("正向", "fwd")}`, color: armColor(armKey), x: fractions, y: data?.forward_dg ?? [], err: data?.forward_ddg, kind: "line-points" as const },
      { key: `${armKey}-reverse`, label: `${armKey.toUpperCase()} ${t("反向", "rev")}`, color: armColor(armKey), x: fractions, y: data?.reverse_dg ?? [], kind: "line" as const, dash: true },
    ];
  });
  const halfGap = ARM_KEYS.map((armKey) => {
    const data = arms[armKey]?.convergence;
    const fractions = (data?.fraction ?? []).map((value) => (isNum(value) ? value : NaN));
    if (!fractions.length) return null;
    let at = 0;
    for (let i = 1; i < fractions.length; i++) if (Math.abs(fractions[i] - 0.5) < Math.abs(fractions[at] - 0.5)) at = i;
    const [forward, reverse] = [data?.forward_dg?.[at], data?.reverse_dg?.[at]];
    return isNum(forward) && isNum(reverse) ? `${armKey.toUpperCase()} ${kcal(forward - reverse)}` : null;
  }).filter(Boolean);
  const convergenceIdle = halfGap.length ? t(`虚线：反向 · 取一半样本时的差 ${halfGap.join(" · ")}`, `dashed: reverse · gap at 50 %: ${halfGap.join(" · ")}`) : "";
  const finalBands = ARM_KEYS.flatMap((armKey) => {
    const [dg, se] = [arms[armKey]?.dg_kcal_mol, arms[armKey]?.ddg_kcal_mol];
    return isNum(dg) && isNum(se) ? [{ y: dg - se, y2: dg + se, label: "" }] : [];
  });

  // ---- words ----
  const binding = edge.binding;
  const [off, on] = [binding?.engines?.off, binding?.engines?.on];
  const experiment = binding?.experiment?.ddg_bind_kcal_mol;
  const length = windowLength(edge);
  const unfinished = Boolean(fep.stage && fep.stage !== "complete");
  let sentence: string;
  if (isNum(off?.ddg_bind_kcal_mol) || isNum(on?.ddg_bind_kcal_mol)) {
    const parts = [isNum(off?.ddg_bind_kcal_mol) ? `OFF ${kcal(off.ddg_bind_kcal_mol)} ± ${fixed(off.ddg_bind_sigma, 2)}` : null, isNum(on?.ddg_bind_kcal_mol) ? `ON ${kcal(on.ddg_bind_kcal_mol)} ± ${fixed(on.ddg_bind_sigma, 2)}` : null].filter(Boolean).join(lang === "zh" ? "，" : ", ");
    const sigma = binding?.comparison?.on_minus_off_sigma;
    sentence = t(
      `结合 ΔΔG：${parts} kcal/mol${isNum(experiment) ? `（实验值 ${kcal(experiment)} kcal/mol）` : ""}${isNum(binding?.comparison?.on_minus_off_kcal_mol) ? `；ON − OFF = ${kcal(binding.comparison.on_minus_off_kcal_mol)} kcal/mol${isNum(sigma) ? `，即 ${fixed(Math.abs(sigma), 1)} σ` : ""}` : ""}。只有一条边${length ? `、每窗口 ${length}` : ""}：不是收敛的预测。`,
      `ΔΔG of binding: ${parts} kcal/mol${isNum(experiment) ? ` (experiment ${kcal(experiment)} kcal/mol)` : ""}${isNum(binding?.comparison?.on_minus_off_kcal_mol) ? `; ON − OFF = ${kcal(binding.comparison.on_minus_off_kcal_mol)} kcal/mol${isNum(sigma) ? ` = ${fixed(Math.abs(sigma), 1)} σ` : ""}` : ""}. One edge${length ? `, ${length} per window` : ""}: not a converged prediction.`,
    );
  } else if (isNum(arms.off?.dg_kcal_mol) || isNum(arms.on?.dg_kcal_mol)) {
    sentence = t(
      `${lang === "zh" ? leg.label.zh : leg.label.en}的 ΔG：${profileIdle} kcal/mol。数据里没有结合汇总（需要两支都完成），所以没有 ΔΔG。`,
      `ΔG of the ${leg.label.en.toLowerCase()}: ${profileIdle} kcal/mol. The data holds no binding summary (it needs both legs), so there is no ΔΔG.`,
    );
  } else {
    sentence = unfinished
      ? t(`这一支没有跑完（结果文件停在阶段 “${fep.stage}”），所以还没有自由能。`, `This leg did not finish (its result file stops at stage "${fep.stage}"), so there is no free energy yet.`)
      : t("这一支的结果里没有自由能估计。", "The result of this leg holds no free-energy estimate.");
  }

  const legName = lang === "zh" ? leg.label.zh : leg.label.en;
  const overline = [t("FEP 边", "FEP edge"), legName, isNum(leg.atoms) ? t(`${int(leg.atoms)} 个原子`, `${int(leg.atoms)} atoms`) : null, isNum(fep.n_windows) ? t(`${fep.n_windows} 个 λ 窗口 × ${simLength(fep.production_ps_actual ?? fep.production_ps)}`, `${fep.n_windows} λ windows × ${simLength(fep.production_ps_actual ?? fep.production_ps)}`) : null].filter(Boolean).join(" · ");

  // the colours the 3D view gives the atoms that vanish and the atoms that appear: the same swatches stand beside their words
  const accents = alchemicalColors(theme);
  // a hovered atom of the ligand is named by what it is, not by the residue name the hybrid topology gives its group
  const heteroNames: Record<string, string> = {
    LIG: groups && groups.onlyA + groups.onlyB > 0 ? t(`${edge.ligandA} / ${edge.ligandB} · 共有`, `${edge.ligandA} / ${edge.ligandB} · shared`) : edge.ligandA,
    LGA: t(`只属于 ${edge.ligandA}`, `only in ${edge.ligandA}`),
    LGB: t(`只属于 ${edge.ligandB}`, `only in ${edge.ligandB}`),
  };
  // the legend lists the kinds of contact that are drawn, each with how many: a kind that does not occur has no entry
  const legendKinds = interactionLegend(theme)
    .map((item) => ({ ...item, count: shownContacts.filter((contact) => contact.kind === item.kind).length }))
    .filter((item) => item.count > 0);

  return (
    <StageFrame overline={overline} title={edge.title} sentence={sentence} flagged={unfinished} bare={bare} onInspector={onInspector}>
      <div className="wb-view">
        {shownStructure ? (
          <MolView
            key={shownStructure.structure.id}
            structure={shownStructure.structure}
            state={state}
            focus={hasProtein ? "ligand" : "all"}
            onHandle={(handle) => {
              handleRef.current = handle;
              if (!handle) shown.current = false;
              onCapabilities(handle?.capabilities ?? null);
            }}
            onShown={() => {
              shown.current = true;
              player.seek(player.now());
              // the sweep starts once the picture is there and its shaders have had a moment: no stutter in the first second
              window.setTimeout(() => player.autostart(), 700);
            }}
            onContacts={setContacts}
            onSpinEnd={onSpinEnd}
            heteroNames={heteroNames}
            onHover={(hit) => setHover(hit && !hit.hetero ? hit.key : null)}
            label={hasProtein ? t(`${edge.target} 的结合口袋与杂化配体 ${edge.ligandA} → ${edge.ligandB}`, `The binding site of ${edge.target} with the hybrid ligand ${edge.ligandA} → ${edge.ligandB}`) : t(`杂化配体 ${edge.ligandA} → ${edge.ligandB}`, `The hybrid ligand ${edge.ligandA} → ${edge.ligandB}`)}
          />
        ) : (
          <div className="wb-view-empty">
            <span className="label">{t("没有结构", "no structure")}</span>
            <p className="mt-2 max-w-[52ch] text-[13px] leading-snug text-ink-2">{t("数据里既没有结合口袋的结构，也没有这一支记录的配体坐标，所以这里画不出分子。下面的图表不受影响。", "The data holds neither the structure of the binding site nor ligand coordinates for this leg, so no molecule can be drawn here. The charts below are not affected.")}</p>
          </div>
        )}
        <div className="hud hud-tl">
          <div className="hud-name">{hasProtein ? t(`${edge.target} · 结合口袋`, `${edge.target} · binding site`) : t("配体单独显示", "the ligand on its own")}</div>
          <div className="hud-sub">
            {hasProtein
              ? t(
                  `制备好的复合物结构，不是轨迹；${pocket.length} 个口袋残基${pocketCutoff !== null ? `（配体 ${fixed(pocketCutoff, 1)} Å 内）` : ""}`,
                  `the prepared complex, not a trajectory; ${pocket.length} pocket residues${pocketCutoff !== null ? ` (within ${fixed(pocketCutoff, 1)} Å of the ligand)` : ""}`,
                )
              : isComplex
                ? t("数据里没有蛋白结构：只画出这一支记录的配体坐标", "no protein structure in the data: only the ligand coordinates this leg records are drawn")
                : t("溶剂支：配体单独在水中，水没有保存", "solvent leg: the ligand alone in water; the water is not stored")}
          </div>
        </div>
        <div className="hud hud-tr text-right">
          <div className="flex items-baseline justify-end gap-2">
            <span className="hud-unit">λ</span>
            <span ref={lambdaRef} className="hud-big">
              0.00
            </span>
          </div>
          <div ref={stateRef} className="hud-name mt-1" />
          <div ref={windowRef} className="hud-sub" />
        </div>
        {hasProtein && display.interactions && (
          <div className="hud hud-legend" data-contact-legend={shownContacts.length}>
            <span className="hud-legend-head">{t("虚线：配体与蛋白的接触", "dashed: ligand to protein contacts")}</span>
            {legendKinds.map((item) => (
              <span key={item.kind} data-contact-kind={item.kind} data-count={item.count}>
                <i style={{ borderColor: item.color }} aria-hidden />
                {lang === "zh" ? item.label.zh : item.label.en} × {item.count}
              </span>
            ))}
            {legendKinds.length === 0 && <span>{t("这个结构里没有找到", "none found in this structure")}</span>}
          </div>
        )}
        {groups && (
          <div className="hud hud-bl">
            <div className="hud-sub hud-groups">
              <span>
                <i className="hud-swatch" style={{ background: accents.core }} aria-hidden />
                <b>{groups.core}</b> {groups.onlyA + groups.onlyB > 0 ? t("个共有原子", "shared atoms") : t("个原子", "atoms")}
              </span>
              {groups.onlyA + groups.onlyB > 0 ? (
                <>
                  <span data-group="vanishes">
                    <i className="hud-swatch" style={{ background: accents.vanishes }} aria-hidden />
                    <b>{groups.onlyA}</b> {t(`个只属于 ${edge.ligandA}：淡出`, `only in ${edge.ligandA}: ${groups.onlyA === 1 ? "fades" : "fade"} out`)}
                  </span>
                  <span data-group="appears">
                    <i className="hud-swatch" style={{ background: accents.appears }} aria-hidden />
                    <b>{groups.onlyB}</b> {t(`个只属于 ${edge.ligandB}：淡入`, `only in ${edge.ligandB}: ${groups.onlyB === 1 ? "fades" : "fade"} in`)}
                  </span>
                </>
              ) : (
                // no atom mapping in the data: one end state, and the lambda control moves the charts only
                <span>{t(`画的是 ${edge.ligandA} 本身：变换成 ${edge.ligandB} 需要结合汇总里的原子映射`, `${edge.ligandA} as the dataset has it: turning it into ${edge.ligandB} needs the atom mapping of the binding summary`)}</span>
              )}
            </div>
          </div>
        )}
      </div>
      {!bare && residues.length > 0 && <ResidueStrip byChainPosition={display.color === "index"} residues={residues} ss={ss} theme={theme} marked={pocket} markedLabel={t("口袋", "pocket")} active={hover} onHover={setHover} onPick={(residue) => handleRef.current?.focus({ residues: [residue] }, 300)} />}
      <Transport player={player} what={t("λ 扫描", "the lambda sweep")} format={(time) => `λ ${fixed(Math.max(0, Math.min(1, time / SWEEP_SECONDS)), 2)}`} marks={lambdas} speeds={[0.5, 1, 2]} onKey={key} stepWord={t("逐个窗口", "windows")}>
        <div className="wb-lapse">
          <span className="text-ink">{edge.ligandA}</span>
          <span className="text-ink-3"> λ 0 → 1 </span>
          <span className="text-ink">{edge.ligandB}</span>
        </div>
      </Transport>
      {!bare && (
      <>
      <ArmLegend>
        <span className="text-ink-3">{t(`${legName}；阴影带：MBAR 的 ±1 个标准误`, `${legName}; band: ±1 standard error from MBAR`)}</span>
        <span className="ml-auto">
          <Segmented
            label={t("第三张图", "The third chart")}
            value={third}
            choices={[
              { value: "throughput", label: t("吞吐", "throughput"), title: t("每个窗口的动力学吞吐", "dynamics throughput per window") },
              { value: "convergence", label: t("收敛", "convergence"), title: t("正向与反向的 ΔG 随样本比例的变化", "forward and reverse ΔG against the share of the samples") },
            ]}
            onChange={setThird}
          />
        </span>
      </ArmLegend>
      <div className="wb-charts">
        <MiniChart ref={(handle) => void (charts.current[0] = handle)} title={t("自由能曲线 ΔG(λ)，kcal/mol", "free-energy profile ΔG(λ), kcal/mol")} series={profile} xDomain={[0, 1]} xTitle="λ" xDigits={1} xLabel={(x) => `λ ${fixed(x, 2)}`} idle={profileIdle} empty={t("这一支没有自由能曲线", "no free-energy profile for this leg")} />
        <MiniChart
          ref={(handle) => void (charts.current[1] = handle)}
          title={t("相邻窗口的重叠", "overlap of neighbouring windows")}
          series={overlap}
          xDomain={[0, 1]}
          fromZero
          xTitle="λ"
          xDigits={1}
          yDigits={2}
          refs={[{ y: OVERLAP_RULE, label: t(`经验下限 ${OVERLAP_RULE}`, `rule of thumb ${OVERLAP_RULE}`) }]}
          xLabel={(x) => `λ ${fixed(x, 2)}`}
          idle={overlapIdle}
          empty={t("这一支没有重叠矩阵", "no overlap for this leg")}
        />
        {third === "throughput" ? (
          <MiniChart key="throughput" ref={(handle) => void (charts.current[2] = handle)} title={t("每个窗口的动力学，ns/day", "dynamics per window, ns/day")} series={rate} xDomain={[0, 1]} fromZero xTitle="λ" xDigits={1} yDigits={0} xLabel={(x) => `λ ${fixed(x, 2)}`} idle={rateIdle ? `${t("中位数", "median")} ${rateIdle}` : ""} empty={t("这一支没有窗口计时", "no window timings for this leg")} />
        ) : (
          // forward: ΔG from the first share of every window's samples; reverse (dashed): from the last share. Two curves that have not met have not converged.
          <MiniChart
            key="convergence"
            title={t("ΔG 正向 / 反向，kcal/mol", "ΔG forward / reverse, kcal/mol")}
            hint={t("实线：只用每个窗口前一部分样本；虚线：只用后一部分样本；阴影带：各路径的最终值 ±1 个标准误。这张图不随 λ 游标变化。", "Solid: from the first share of every window's samples; dashed: from the last share; bands: each arm's final value ± 1 standard error. This chart does not follow the λ cursor.")}
            series={convergence}
            xDomain={[0, 1]}
            xTitle={t("样本", "samples")}
            xDigits={1}
            yDigits={2}
            refs={finalBands}
            xLabel={(x) => t(`每个窗口 ${fixed(x * 100, 0)} % 的样本`, `${fixed(x * 100, 0)} % of each window's samples`)}
            idle={convergenceIdle}
            empty={t("这一支没有收敛数据", "no convergence data for this leg")}
          />
        )}
      </div>
      </>
      )}
    </StageFrame>
  );
}
