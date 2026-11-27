/**
 * PDB text -> Mol* model plus the per-residue tables the view needs (keys, hetero groups, secondary
 * structure, N-to-C order), and the trajectory blending.
 *
 * Nothing here touches WebGL, so `assignSecondaryStructure` also works where no view exists.
 */
import { SortedArray } from "molstar/lib/mol-data/int";
import { parsePDB } from "molstar/lib/mol-io/reader/pdb/parser";
import { trajectoryFromPDB } from "molstar/lib/mol-model-formats/structure/pdb";
import { SecondaryStructureProvider } from "molstar/lib/mol-model-props/computed/secondary-structure";
import type { ElementIndex, Model } from "molstar/lib/mol-model/structure";
import { Structure, Unit } from "molstar/lib/mol-model/structure";
import { SyncRuntimeContext } from "molstar/lib/mol-task/execution/synchronous";
import { UUID } from "molstar/lib/mol-util";
import { AssetManager } from "molstar/lib/mol-util/assets";

export const SS_COIL = 0;
export const SS_HELIX = 1;
export const SS_STRAND = 2;

/** residueKind */
export const KIND_PROTEIN = 0;
export const KIND_HETERO = 1;
export const KIND_WATER = 2;

const WATER_NAMES = new Set(["HOH", "WAT", "H2O", "DOD", "TIP", "TIP3", "TIP4", "SOL", "SPC"]);
// Bits of Mol*'s SecondaryStructureType.Flag (a const enum, which isolated modules cannot import).
const FLAG_HELIX = 2;
const FLAG_BETA = 4;

const assetManager = new AssetManager();
export const propertyContext = { runtime: SyncRuntimeContext, assetManager };

export interface Topology {
  /** the model with the coordinates of the PDB text */
  model: Model;
  root: Structure;
  atomCount: number;
  /** model atom index -> position of its ATOM / HETATM record in the PDB text (frames use that order) */
  sourceIndex: Int32Array;
  atomResidue: Int32Array;
  atomName: string[];
  /** upper-case element symbol */
  atomElement: string[];
  residueCount: number;
  residueKey: string[];
  residueName: string[];
  residueId: Int32Array;
  residueChain: string[];
  residueKind: Uint8Array;
  residueSS: Uint8Array;
  /** 0..1 from the N terminus to the C terminus of its chain; -1 for hetero residues */
  residueOrder: Float32Array;
  /** model atom index of the atom a label is pinned to (C-alpha, else the first atom) */
  residueAnchor: Int32Array;
  keyToResidues: Map<string, number[]>;
  /** residue names of the hetero residues that are drawn, "LIG" first */
  heteroGroups: string[];
  /** bonds between hetero residues of different names, as model atom indices; the first atom
   *  belongs to the group that owns the bond (see `bondOwner`) */
  crossGroupBonds: { owner: string; atom: number; anchor: number }[];
}

/** A bond between two hetero groups is drawn, and faded, with the group that comes and goes:
 *  everything but the common core "LIG". */
const bondOwner = (a: string, b: string): string => (a === "LIG" ? b : b === "LIG" ? a : a < b ? b : a);

// Two views of one structure (OFF | ON of the race) and the residue strip beside them all ask for
// the same PDB text: parse it and assign its secondary structure once. A topology is read-only
// after it is built, so sharing it is safe. Three entries cover a workbench that switches
// selections back and forth without holding every structure it ever showed.
const topologyCache = new Map<string, Promise<Topology>>();

export function buildTopology(pdb: string, id: string): Promise<Topology> {
  const cached = topologyCache.get(pdb);
  if (cached) {
    // most recently used last
    topologyCache.delete(pdb);
    topologyCache.set(pdb, cached);
    return cached;
  }
  const built = parseTopology(pdb, id);
  topologyCache.set(pdb, built);
  built.catch(() => topologyCache.delete(pdb));
  while (topologyCache.size > 3) topologyCache.delete(topologyCache.keys().next().value as string);
  return built;
}

async function parseTopology(pdb: string, id: string): Promise<Topology> {
  const parsed = await parsePDB(pdb, id).run();
  if (parsed.isError) throw new Error(`PDB parse error: ${parsed.message}`);
  const trajectory = await trajectoryFromPDB(parsed.result).run();
  const model = trajectory.frameCount > 0 ? trajectory.representative : undefined;
  if (!model || model.atomicHierarchy.atoms._rowCount === 0) throw new Error("The PDB text holds no ATOM or HETATM record");
  const root = Structure.ofModel(model);
  const hierarchy = model.atomicHierarchy;
  const atomCount = hierarchy.atoms._rowCount;
  const residueCount = hierarchy.residues._rowCount;

  const sourceIndex = new Int32Array(atomCount);
  const atomResidue = new Int32Array(atomCount);
  const atomName: string[] = new Array(atomCount);
  const atomElement: string[] = new Array(atomCount);
  const residueOfAtom = hierarchy.residueAtomSegments.index;
  for (let i = 0; i < atomCount; i++) {
    sourceIndex[i] = hierarchy.atomSourceIndex.value(i);
    atomResidue[i] = residueOfAtom[i];
    atomName[i] = hierarchy.atoms.label_atom_id.value(i);
    atomElement[i] = String(hierarchy.atoms.type_symbol.value(i)).toUpperCase();
  }

  const residueKey: string[] = new Array(residueCount);
  const residueName: string[] = new Array(residueCount);
  const residueChain: string[] = new Array(residueCount);
  const residueId = new Int32Array(residueCount);
  const residueKind = new Uint8Array(residueCount);
  const residueAnchor = new Int32Array(residueCount);
  const keyToResidues = new Map<string, number[]>();
  const chainOfAtom = hierarchy.chainAtomSegments.index;
  const residueOffsets = hierarchy.residueAtomSegments.offsets;
  const heteroNames = new Set<string>();
  for (let r = 0; r < residueCount; r++) {
    const first = residueOffsets[r];
    const chain = hierarchy.chains.auth_asym_id.value(chainOfAtom[first]);
    const name = hierarchy.atoms.label_comp_id.value(first);
    residueName[r] = name;
    residueChain[r] = chain;
    residueId[r] = hierarchy.residues.auth_seq_id.value(r);
    const key = `${chain}:${residueId[r]}`;
    residueKey[r] = key;
    const list = keyToResidues.get(key);
    if (list) list.push(r);
    else keyToResidues.set(key, [r]);
    if (WATER_NAMES.has(name)) residueKind[r] = KIND_WATER;
    else if (hierarchy.residues.group_PDB.value(r) === "HETATM") {
      residueKind[r] = KIND_HETERO;
      heteroNames.add(name);
    }
    let anchor = first;
    for (let i = first; i < residueOffsets[r + 1]; i++) {
      if (atomName[i] === "CA") {
        anchor = i;
        break;
      }
    }
    residueAnchor[r] = anchor;
  }
  // A structure of nothing but water (the water-box reference system) would be an empty picture:
  // there the water is what is shown.
  if (!residueKind.some((kind) => kind !== KIND_WATER)) {
    for (let r = 0; r < residueCount; r++) {
      residueKind[r] = KIND_HETERO;
      heteroNames.add(residueName[r]);
    }
  }

  // Secondary structure once, from the coordinates of the PDB text: DSSP on the backbone. A
  // trajectory keeps this assignment, so a helix does not flicker into a loop between two frames.
  const residueSS = new Uint8Array(residueCount);
  const residueOrder = new Float32Array(residueCount).fill(-1);
  await SecondaryStructureProvider.attach(propertyContext, root);
  const assigned = SecondaryStructureProvider.get(root).value;
  for (const unit of root.units) {
    if (!Unit.isAtomic(unit)) continue;
    const ss = assigned?.get(unit.invariantId);
    const residues: number[] = [];
    let last = -1;
    for (let i = 0; i < unit.elements.length; i++) {
      const r = residueOfAtom[unit.elements[i]];
      if (r === last) continue;
      last = r;
      if (residueKind[r] !== KIND_PROTEIN) continue;
      residues.push(r);
      if (ss) {
        const flags = ss.type[ss.getIndex(r as never)] as number;
        residueSS[r] = flags & FLAG_HELIX ? SS_HELIX : flags & FLAG_BETA ? SS_STRAND : SS_COIL;
      }
    }
    residues.forEach((r, k) => {
      residueOrder[r] = residues.length > 1 ? k / (residues.length - 1) : 0;
    });
  }

  const heteroGroups = [...heteroNames].sort((a, b) => (a === "LIG" ? -1 : b === "LIG" ? 1 : a < b ? -1 : 1));

  // Bonds that cross from one hetero group into another, from the CONECT records only. Mol* also
  // bonds atoms that are close enough, and in a hybrid ligand the atoms of the two end states sit
  // on top of each other (the vanishing hydrogen is 0.7 A from the appearing carbon): such a bond
  // exists in neither molecule.
  const crossGroupBonds: Topology["crossGroupBonds"] = [];
  const seen = new Set<string>();
  const consider = (a: number, b: number) => {
    const pair = a < b ? `${a}-${b}` : `${b}-${a}`;
    if (a === b || seen.has(pair)) return;
    seen.add(pair);
    const ra = atomResidue[a];
    const rb = atomResidue[b];
    if (residueKind[ra] !== KIND_HETERO || residueKind[rb] !== KIND_HETERO || residueName[ra] === residueName[rb]) return;
    const owner = bondOwner(residueName[ra], residueName[rb]);
    crossGroupBonds.push(residueName[ra] === owner ? { owner, atom: a, anchor: b } : { owner, atom: b, anchor: a });
  };
  if (heteroGroups.length > 1) {
    const bySerial = new Map<number, number>();
    const serial = model.atomicConformation.atomId;
    for (let i = 0; i < atomCount; i++) bySerial.set(serial.value(i), i);
    for (const line of pdb.split("\n")) {
      if (!line.startsWith("CONECT")) continue;
      // serial numbers in columns 7-11, 12-16, ...: the first atom is bonded to the others
      const first = bySerial.get(Number.parseInt(line.slice(6, 11), 10));
      if (first === undefined) continue;
      for (let column = 11; column + 5 <= Math.max(line.length, 16); column += 5) {
        const other = bySerial.get(Number.parseInt(line.slice(column, column + 5), 10));
        if (other !== undefined) consider(first, other);
      }
    }
  }

  return {
    model,
    root,
    atomCount,
    sourceIndex,
    atomResidue,
    atomName,
    atomElement,
    residueCount,
    residueKey,
    residueName,
    residueId,
    residueChain,
    residueKind,
    residueSS,
    residueOrder,
    residueAnchor,
    keyToResidues,
    heteroGroups,
    crossGroupBonds,
  };
}

/** The atoms of `root` for which `keep(modelAtomIndex)` holds, as a child structure. */
export function subStructure(root: Structure, keep: (atom: number) => boolean): Structure {
  const units: Unit[] = [];
  for (const unit of root.units) {
    const picked: number[] = [];
    for (let i = 0; i < unit.elements.length; i++) if (keep(unit.elements[i])) picked.push(unit.elements[i]);
    if (picked.length === unit.elements.length) units.push(unit);
    else if (picked.length > 0) units.push(unit.getChild(SortedArray.ofSortedArray<ElementIndex>(new Int32Array(picked))));
  }
  return Structure.create(units, { parent: root });
}

/** The same atoms on another conformation of the same model (a trajectory frame). */
export function remapStructure(child: Structure, model: Model, newRoot: Structure): Structure {
  return Structure.create(
    child.units.map((unit) => unit.remapModel(model, false)),
    { parent: newRoot, interUnitBonds: child.interUnitBonds },
  );
}

/** The secondary structure of a root must travel with it: the cartoon reads it from the root. */
export function carrySecondaryStructure(from: Structure, to: Structure): void {
  const name = SecondaryStructureProvider.descriptor.name;
  const container = (from.currentPropertyData as Record<string, unknown>)[name];
  if (container) (to.currentPropertyData as Record<string, unknown>)[name] = container;
}

/**
 * Coordinates of a trajectory, blended between two frames, as Mol* models.
 *
 * Mol* decides whether a representation has to rebuild its geometry by comparing the coordinates
 * of the old and the new unit value by value, so the two must not share arrays. Two sets of arrays
 * are used in turn: the model handed out by `at(t)` stays valid until the call after the next,
 * which is long enough for a view that updates all its representations on every call.
 */
export class FrameBlender {
  private readonly buffers: { x: Float32Array; y: Float32Array; z: Float32Array }[];
  private turn = 0;
  private readonly topology: Topology;
  private readonly frames: Float32Array[];
  readonly count: number;

  constructor(topology: Topology, frames: Float32Array[]) {
    this.topology = topology;
    this.frames = frames;
    const n = topology.atomCount;
    this.buffers = [0, 1].map(() => ({ x: new Float32Array(n), y: new Float32Array(n), z: new Float32Array(n) }));
    this.count = frames.length;
    for (const frame of frames) {
      if (frame.length !== 3 * n) throw new Error(`A trajectory frame holds ${frame.length / 3} atoms, the structure ${n}`);
    }
  }

  at(t: number): Model {
    const { topology, frames } = this;
    this.turn = 1 - this.turn;
    const { x, y, z } = this.buffers[this.turn];
    const clamped = Math.min(frames.length - 1, Math.max(0, t));
    const lower = Math.floor(clamped);
    const upper = Math.min(frames.length - 1, lower + 1);
    const f = clamped - lower;
    const a = frames[lower];
    const b = frames[upper];
    const source = topology.sourceIndex;
    const n = topology.atomCount;
    if (f < 1e-4 || lower === upper) {
      for (let i = 0; i < n; i++) {
        const s = 3 * source[i];
        x[i] = a[s];
        y[i] = a[s + 1];
        z[i] = a[s + 2];
      }
    } else {
      const g = 1 - f;
      for (let i = 0; i < n; i++) {
        const s = 3 * source[i];
        x[i] = g * a[s] + f * b[s];
        y[i] = g * a[s + 1] + f * b[s + 1];
        z[i] = g * a[s + 2] + f * b[s + 2];
      }
    }
    const base = topology.model;
    return {
      ...base,
      id: UUID.create22(),
      atomicConformation: { ...base.atomicConformation, id: UUID.create22(), x, y, z },
      _dynamicPropertyData: Object.create(null),
    };
  }
}

export interface ResidueSecondaryStructure {
  key: string;
  resname: string;
  resid: number;
  chain: string;
  ss: "H" | "E" | "C";
}

/** The assignment the view draws its cartoon with, for a residue strip beside it. Hetero residues
 *  and water are left out. */
export async function assignSecondaryStructure(pdb: string): Promise<ResidueSecondaryStructure[]> {
  const topology = await buildTopology(pdb, "secondary-structure");
  const out: ResidueSecondaryStructure[] = [];
  for (let r = 0; r < topology.residueCount; r++) {
    if (topology.residueKind[r] !== KIND_PROTEIN) continue;
    const code = topology.residueSS[r];
    out.push({ key: topology.residueKey[r], resname: topology.residueName[r], resid: topology.residueId[r], chain: topology.residueChain[r], ss: code === SS_HELIX ? "H" : code === SS_STRAND ? "E" : "C" });
  }
  return out;
}
