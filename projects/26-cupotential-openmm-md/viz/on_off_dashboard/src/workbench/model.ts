/**
 * What the workbench shows, as plain functions of the data object: the project list (benchmark
 * proteins, reference systems, the trajectory, the FEP edge and its legs), the selection, and the
 * words for the data-quality marks. Nothing here estimates anything; a sentence states only what
 * the numbers it prints say, in both languages.
 */
import type { Bi } from "@/i18n";
import { runFlagItems, runNotes, systemTitle } from "@/lib/derive";
import { fixed, int, isNum, nsPerDay, simLength, times } from "@/lib/format";
import type { ArmKey, BindingBlock, ChainInfo, Dashboard, Ensemble, FepBlock, FepEngine, MdSystem, MdValidationBlock, Run, SiteStructure, StructuresBlock, TargetStructure } from "@/lib/types";

// ---- small helpers ------------------------------------------------------------------------------

export const bi = (zh: string, en: string): Bi => ({ zh, en });

export const ARM_KEYS: ArmKey[] = ["off", "on"];

export const ARM_NAME: Record<ArmKey, { label: string; name: Bi }> = {
  off: { label: "OFF", name: bi("原版 OpenMM", "stock OpenMM") },
  on: { label: "ON", name: bi("cuPotential", "cuPotential") },
};

/** "1.23–4.56" or one number when both ends print the same. */
export function span(low: number | null | undefined, high: number | null | undefined, digits = 2): string | null {
  if (!isNum(low) || !isNum(high)) return null;
  return fixed(low, digits) === fixed(high, digits) ? fixed(low, digits) : `${fixed(low, digits)}–${fixed(high, digits)}`;
}

/** A relative free energy with its sign and two decimals: "+0.31", "−0.24". */
export function kcal(value: number | null | undefined): string {
  return isNum(value) ? `${value > 0 ? "+" : ""}${fixed(value, 2)}` : "n/a";
}

/** The overlap of neighbouring lambda windows below which a free-energy estimate is usually not trusted: a rule of thumb, not a number of this data set. */
export const OVERLAP_RULE = 0.03;

/** The arm summaries of a leg that hold windows: the final ones, or the partial ones of an unfinished run. */
export function legArms(fep: FepBlock): Partial<Record<ArmKey, FepEngine>> {
  const final = fep.engines ?? {};
  return Object.keys(final).length ? final : (fep.engines_partial ?? {});
}

// ---- data-quality marks of one MD run -----------------------------------------------------------

export interface Mark {
  /** the code of the result file */
  code: string;
  /** "OFF", "ON" or "" for the run as a whole */
  scope: string;
  /** "note": a condition of the run or of the method, shown but not counted as a defect */
  kind: "flag" | "note";
  text: Bi;
}

/**
 * The flags and notes one run carries, in the words they are shown with. They are those of
 * src/lib/derive.ts (runFlagItems, runNotes): the workbench, the story and the report read one
 * implementation, so a run cannot carry three flags in one mode and two in another.
 */
export function runMarks(run: Run | undefined, plannedRepeats?: number | null): Mark[] {
  if (!run) return [];
  const flags: Mark[] = runFlagItems(run, plannedRepeats).map((flag) => ({ code: flag.code, scope: flag.arm === "run" ? "" : ARM_NAME[flag.arm].label, kind: "flag", text: flag.text }));
  const notes: Mark[] = runNotes(run).map((note) => ({ code: note.code, scope: "", kind: "note", text: note.text }));
  return [...flags, ...notes];
}

export type Quality = "clean" | "flagged" | "unknown";

/**
 * Whether a run is clean, by the page's one rule: flagged when it carries a flag (runFlagItems,
 * which follows demo2's own record and names a "not clean" without a reason as such); clean when
 * demo2 gave a verdict and no flag is left (a condition shown as a note does not make a run
 * unclean); "unknown" for a file that gives no verdict and records no condition.
 */
export function runQuality(run: Run | undefined, plannedRepeats?: number | null): Quality {
  if (!run) return "unknown";
  if (runFlagItems(run, plannedRepeats).length > 0) return "flagged";
  return typeof run.clean === "boolean" ? "clean" : "unknown";
}

// ---- the project list ---------------------------------------------------------------------------

export interface SystemItem {
  id: string;
  /** "MCL1", "DHFR": how the system is named on the page (English), and the same in both languages */
  title: string;
  name: Bi;
  description: string | null;
  group: "protein" | "reference";
  atoms: number | null;
  ensemble: Ensemble | null;
  run: Run | undefined;
  system: MdSystem;
  speedup: number | null;
  quality: Quality;
  marks: Mark[];
  /** why there is no run: skipped, an error, a refusal */
  missing: string | null;
  structure: TargetStructure | null;
}

export interface LegItem {
  id: string;
  label: Bi;
  what: Bi;
  atoms: number | null;
  fep: FepBlock;
}

export interface EdgeItem {
  target: string;
  ligandA: string;
  ligandB: string;
  title: string;
  legs: LegItem[];
  binding: BindingBlock | null;
  site: SiteStructure | null;
}

export interface TrajectoryItem {
  /** "TYK2" */
  target: string;
  /** the system as demo1 was asked for it ("tyk2"): the key of structures.targets, when the file records it */
  systemId: string | null;
  lengthPs: number | null;
  atoms: number | null;
  ratio: number | null;
  demo1: MdValidationBlock;
}

export interface Project {
  proteins: SystemItem[];
  references: SystemItem[];
  trajectory: TrajectoryItem | null;
  edge: EdgeItem | null;
}

export type Selection = { kind: "system"; id: string } | { kind: "trajectory" } | { kind: "edge"; leg: string };

function shortTarget(description: string | undefined | null, fallback: string): string {
  const head = description?.split(/\s*[(,]/)[0]?.trim();
  return head && head.length <= 16 ? head : fallback.toUpperCase();
}

function systemItem(system: MdSystem, structures: StructuresBlock | null | undefined, plannedRepeats: number | null): SystemItem {
  const id = system.name ?? system.spec ?? "unnamed";
  const ensemble: Ensemble | null = system.runs?.npt ? "npt" : system.runs?.nvt ? "nvt" : null;
  const run = ensemble ? system.runs?.[ensemble] : undefined;
  const structure = structures?.targets?.[id] ?? (system.spec ? structures?.targets?.[system.spec] : null) ?? null;
  const protein = typeof system.group === "string" ? /jacs|fep\+|benchmark/i.test(system.group) : Boolean(structure?.pdb);
  const errors = Object.values(system.errors ?? {}).concat(Object.values(system.refusals ?? {}));
  return {
    id,
    // the one display name of the page (src/lib/derive.ts): the same in the rail, the stage, the story and the report
    title: systemTitle(system).en,
    name: systemTitle(system),
    description: system.description ?? null,
    group: protein ? "protein" : "reference",
    atoms: isNum(system.n_atoms) ? system.n_atoms : null,
    ensemble,
    run,
    system,
    speedup: isNum(run?.speedup) ? run.speedup : null,
    quality: runQuality(run, plannedRepeats),
    marks: runMarks(run, plannedRepeats),
    missing: system.skipped ?? (errors.length ? errors.join("; ") : null),
    structure: structure?.pdb ? structure : null,
  };
}

/** The reference system's name as it is shown: a known kind in words, else the name of the file. */
export function referenceTitle(item: SystemItem): Bi {
  return item.name;
}

const LEG_WORDS: Record<string, [Bi, Bi]> = {
  complex: [bi("复合物支", "Complex leg"), bi("配体结合在蛋白上", "the ligand bound to the protein")],
  solvent: [bi("溶剂支", "Solvent leg"), bi("配体单独在水中", "the ligand alone in water")],
};

function legItems(data: Dashboard): LegItem[] {
  const named = data.fep_legs ?? {};
  const order = [...["complex", "solvent"].filter((id) => named[id]), ...Object.keys(named).filter((id) => id !== "complex" && id !== "solvent" && named[id])];
  const legs: LegItem[] = [];
  for (const id of order) {
    const fep = named[id];
    if (!fep) continue;
    legs.push({ id, label: LEG_WORDS[id]?.[0] ?? bi(`${id} 支`, `${id} leg`), what: LEG_WORDS[id]?.[1] ?? bi("这条边的一支", "one leg of the edge"), atoms: isNum(fep.n_atoms) ? fep.n_atoms : null, fep });
  }
  if (!legs.length && data.fep) {
    const id = typeof data.fep.leg === "string" && data.fep.leg ? data.fep.leg : "single";
    legs.push({ id, label: LEG_WORDS[id]?.[0] ?? bi("FEP 这一支", "FEP leg"), what: LEG_WORDS[id]?.[1] ?? bi("这条边的一支", "one leg of the edge"), atoms: isNum(data.fep.n_atoms) ? data.fep.n_atoms : null, fep: data.fep });
  }
  return legs;
}

/** The two end states from an edge description such as "ejm_31 -> ejm_42 bound to TYK2 (complex leg)". */
function endStates(edge: string | undefined | null): [string, string] | null {
  const match = edge?.match(/^\s*(\S+)\s*(?:->|→)\s*(\S+)/);
  return match ? [match[1], match[2]] : null;
}

export function buildProject(data: Dashboard): Project {
  const planned = isNum(data.md?.settings?.repeats) ? data.md.settings.repeats : null;
  const systems = [...(data.md?.systems ?? [])].map((system) => systemItem(system, data.structures, planned));
  const byAtoms = (a: SystemItem, b: SystemItem) => (a.atoms ?? Infinity) - (b.atoms ?? Infinity);
  const proteins = systems.filter((s) => s.group === "protein").sort(byAtoms);
  const references = systems.filter((s) => s.group === "reference").sort(byAtoms);

  const demo1 = data.md_validation ?? null;
  let trajectory: TrajectoryItem | null = null;
  if (demo1) {
    const spec = typeof demo1.settings?.system_spec === "string" ? demo1.settings.system_spec : null;
    trajectory = {
      target: shortTarget(demo1.system, spec ?? "MD"),
      systemId: spec,
      lengthPs: isNum(demo1.settings?.ps) ? demo1.settings.ps : null,
      atoms: isNum(demo1.n_atoms) ? demo1.n_atoms : null,
      ratio: isNum(demo1.comparison?.speed_ratio) ? demo1.comparison.speed_ratio : null,
      demo1,
    };
  }

  const legs = legItems(data);
  const binding = data.fep_binding ?? null;
  let edge: EdgeItem | null = null;
  if (legs.length || binding) {
    const names = endStates(legs[0]?.fep.edge);
    const site = data.structures?.tyk2_site?.pdb ? (data.structures.tyk2_site as SiteStructure) : null;
    const ligandA = binding?.edge?.ligand_a?.name ?? site?.ligand_a ?? names?.[0] ?? "A";
    const ligandB = binding?.edge?.ligand_b?.name ?? site?.ligand_b ?? names?.[1] ?? "B";
    const target = binding?.edge?.target ?? (/TYK2/i.test(legs[0]?.fep.edge ?? "") || legs[0]?.fep.edge_id === "tyk2" ? "TYK2" : "");
    edge = { target, ligandA, ligandB, title: `${target ? `${target} ` : ""}${ligandA} → ${ligandB}`, legs, binding, site };
  }
  return { proteins, references, trajectory, edge };
}

/** The selection named by a ?sel= value ("tyk2", "trajectory", "edge", "edge:solvent"), or the first thing the project has. */
export function initialSelection(project: Project, wanted: string | null): Selection | null {
  const systems = [...project.proteins, ...project.references];
  if (wanted) {
    const [head, tail] = wanted.split(":");
    if (head === "trajectory" && project.trajectory) return { kind: "trajectory" };
    if (head === "edge" && project.edge?.legs.length) return { kind: "edge", leg: project.edge.legs.find((leg) => leg.id === tail)?.id ?? project.edge.legs[0].id };
    const system = systems.find((s) => s.id.toLowerCase() === head.toLowerCase());
    if (system) return { kind: "system", id: system.id };
  }
  // the hero of the page: the alchemical edge in its pocket, then the race, then a protein
  if (project.edge?.legs.length) return { kind: "edge", leg: project.edge.legs[0].id };
  if (project.trajectory) return { kind: "trajectory" };
  return systems.length ? { kind: "system", id: systems[0].id } : null;
}

export function selectionKey(selection: Selection | null): string {
  if (!selection) return "";
  return selection.kind === "system" ? selection.id : selection.kind === "trajectory" ? "trajectory" : `edge:${selection.leg}`;
}

// ---- sentences ----------------------------------------------------------------------------------

/** The one sentence a benchmark system states: its two rates, the ratio, the envelope, and that it is flagged when it is. */
export function systemSentence(item: SystemItem, title: string): Bi {
  const { run } = item;
  if (!run || !isNum(run.off?.ns_per_day) || !isNum(run.on?.ns_per_day) || !isNum(run.speedup)) {
    return item.missing ? bi(`${title} 没有测量结果：${item.missing}`, `${title} has no measurement: ${item.missing}`) : bi(`${title} 没有两条路径齐全的测量结果。`, `${title} has no measurement with both arms.`);
  }
  const envelope = span(run.speedup_low, run.speedup_high);
  const flags = item.marks.filter((m) => m.kind === "flag").length;
  const atoms = isNum(item.atoms) ? int(item.atoms) : null;
  return bi(
    `${title}${atoms ? `（${atoms} 个原子）` : ""}：ON ${nsPerDay(run.on.ns_per_day)} ns/day，OFF ${nsPerDay(run.off.ns_per_day)} ns/day，即 ${times(run.speedup)}${envelope ? `（包络 ${envelope}×）` : ""}${item.quality === "flagged" ? `；这次测量带 ${flags} 个标记` : item.quality === "clean" ? "；没有数据质量标记" : ""}。`,
    `${title}${atoms ? ` (${atoms} atoms)` : ""}: ON ${nsPerDay(run.on.ns_per_day)} ns/day, OFF ${nsPerDay(run.off.ns_per_day)} ns/day, ${times(run.speedup)}${envelope ? ` (envelope ${envelope}×)` : ""}${item.quality === "flagged" ? `; this run carries ${flags} ${flags === 1 ? "flag" : "flags"}` : item.quality === "clean" ? "; no data-quality flag" : ""}.`,
  );
}

/** How long a window of the FEP legs was sampled, from the files: "20 ps", or "20 to 500 ps" when the legs differ. */
export function windowLength(edge: EdgeItem): string | null {
  const lengths = edge.legs.map((leg) => leg.fep.production_ps_actual ?? leg.fep.production_ps).filter(isNum);
  if (!lengths.length) return null;
  const [low, high] = [Math.min(...lengths), Math.max(...lengths)];
  return low === high ? simLength(low) : `${simLength(low)}–${simLength(high)}`;
}

/** What a ΔΔG of this data set is and is not; shown wherever one is printed. */
export function edgeCaveat(edge: EdgeItem): Bi {
  const length = windowLength(edge);
  const windows = edge.legs.map((leg) => leg.fep.n_windows).filter(isNum);
  const n = windows.length ? Math.max(...windows) : null;
  return bi(
    `只有一条边${n ? `，每一支 ${n} 个 λ 窗口` : ""}${length ? `，每个窗口 ${length}` : ""}：这是两个引擎之间的比较和对实验值的合理性检查，不是收敛的预测。`,
    `One edge${n ? `, ${n} λ windows per leg` : ""}${length ? ` of ${length} each` : ""}: a comparison of the two engines and a plausibility check against experiment, not a converged prediction.`,
  );
}

// ---- chains and residue numbers -----------------------------------------------------------------

/**
 * What the chains of the benchmark systems are. Structural facts of the prepared files of the JACS
 * / FEP+ set (which molecule a chain is), not measurements: the result files carry the chain table
 * (structures.targets[id].chains), not the names. A chain this table does not know is shown by its
 * letter alone.
 */
const CHAIN_NAMES: Record<string, Record<string, Bi>> = {
  cdk2: { A: bi("CDK2", "CDK2"), B: bi("细胞周期蛋白 A", "cyclin A") },
  thrombin: { A: bi("轻链", "light chain"), B: bi("重链", "heavy chain"), C: bi("水蛭素片段", "hirudin fragment") },
  jnk1: { A: bi("JNK1", "JNK1"), B: bi("JIP1 肽", "JIP1 peptide") },
};

export interface ChainLabel {
  id: string;
  residues: number;
  /** what the chain is, when the page knows it */
  name: Bi | null;
}

/** The chains of a structure with their residue counts and, where known, what they are. */
export function chainLabels(id: string, chains: ChainInfo[] | null | undefined): ChainLabel[] {
  return (chains ?? []).flatMap((chain) => (typeof chain.id === "string" && isNum(chain.n_residues) ? [{ id: chain.id, residues: chain.n_residues, name: CHAIN_NAMES[id.toLowerCase()]?.[chain.id] ?? null }] : []));
}

/** "555 residues in 2 chains (A CDK2 297 · B cyclin A 258)", or the plain count for one chain. */
export function chainWords(id: string, structure: TargetStructure | SiteStructure | null | undefined, fallbackResidues: number): Bi {
  const chains = chainLabels(id, structure?.chains);
  const total = isNum(structure?.n_residues) ? structure.n_residues : fallbackResidues;
  if (chains.length < 2) return bi(`${int(total)} 个残基`, `${int(total)} residues`);
  const list = (lang: "zh" | "en") => chains.map((chain) => `${chain.id}${chain.name ? ` ${lang === "zh" ? chain.name.zh : chain.name.en}` : ""} ${int(chain.residues)}`).join(" · ");
  return bi(`${int(total)} 个残基，${chains.length} 条链（${list("zh")}）`, `${int(total)} residues in ${chains.length} chains (${list("en")})`);
}

export interface Numbering {
  /** the chain of the structure on show the offset applies to */
  chain: string;
  /** display number = number in the prepared file + offset */
  offset: number;
  /** whose numbering the display numbers are: "TYK2" */
  target: string;
}

/**
 * The link between the residue numbers of a benchmark system (and of the trajectory of the same
 * target), which count from the start of the prepared file, and the numbering of the binding site,
 * which is that of the crystal structure: structures.tyk2_site.same_chain_as, computed by the
 * collector residue for residue. null for a system without such a link.
 */
export function numberingOf(structures: StructuresBlock | null | undefined, systemId: string | null | undefined): Numbering | null {
  const link = structures?.tyk2_site?.same_chain_as;
  if (!link || !systemId || typeof link.target !== "string" || link.target.toLowerCase() !== systemId.toLowerCase() || !isNum(link.resid_offset) || link.resid_offset === 0) return null;
  return { chain: typeof link.chain === "string" ? link.chain : "", offset: link.resid_offset, target: structures?.tyk2_site?.target ?? systemId.toUpperCase() };
}

/** The pocket residues of the binding site as keys of the linked benchmark system: `${chain}:${file number}`. */
export function pocketInFileNumbers(structures: StructuresBlock | null | undefined, numbering: Numbering | null): string[] {
  if (!numbering) return [];
  return (structures?.tyk2_site?.pocket_residues ?? []).flatMap((key) => {
    const [chain, resid] = String(key).split(":");
    const number = Number(resid);
    return Number.isFinite(number) ? [`${numbering.chain || chain}:${number - numbering.offset}`] : [];
  });
}
