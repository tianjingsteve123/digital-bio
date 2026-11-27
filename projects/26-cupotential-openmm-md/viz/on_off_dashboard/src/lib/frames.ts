/**
 * The frames of the live demo (demo1_frames.json, contract C): decoding and interpolation.
 *
 * Each arm holds a few dozen stored frames, quantised to int16: coordinate = value / 32767 x box
 * length, positions wrapped into the box, the solute centred. Two selections exist:
 *   schema 1  the solute atoms and the water oxygens of a small system;
 *   schema 2  the non-water, non-ion heavy atoms of a system with a macromolecule, with the atom
 *             name, residue and chain of each, so that a backbone can be traced (the water is not
 *             stored).
 * Between two stored frames the page interpolates linearly along the shortest periodic image, so
 * an atom that leaves through one face comes back in through the opposite one instead of
 * streaking across the box. Nothing else is done to the coordinates.
 */
import { isNum } from "./format";
import type { ArmFrames, ArmKey, FramesBlock } from "./types";

export interface DecodedArm {
  nFrames: number;
  nAtoms: number;
  /** simulated time of every stored frame, ps (ascending) */
  times: Float64Array;
  /** box lengths per frame, nm: nFrames x 3 */
  box: Float32Array;
  /** nFrames x nAtoms x 3 values in 0..32767 */
  xyz: Int16Array;
}

export interface DecodedFrames {
  selection: string;
  /** "solvent": a solute among water oxygens (schema 1); "macromolecule": heavy atoms with a backbone trace (schema 2) */
  kind: "solvent" | "macromolecule";
  /** schema 2: per chain, the indices of the C-alpha atoms in residue order (empty when the atoms carry no names) */
  trace: number[][];
  /** schema 2: the largest distance of a kept atom from the box centre in the first stored frame, nm */
  radius: number;
  elements: string[];
  /** 1 for a solute atom, 0 for a water oxygen */
  solute: Uint8Array;
  nSolute: number;
  /** bonds among the solute atoms, as index pairs into the atom list */
  bonds: [number, number][];
  arms: Partial<Record<ArmKey, DecodedArm>>;
}

function decodeArm(arm: ArmFrames | undefined, nAtomsExpected: number): DecodedArm | null {
  if (!arm || typeof arm.xyz !== "string" || !Array.isArray(arm.time_ps)) return null;
  const nAtoms = isNum(arm.n_atoms) ? arm.n_atoms : nAtomsExpected;
  if (!(nAtoms > 0) || nAtoms !== nAtomsExpected) return null;
  let binary: string;
  try {
    binary = atob(arm.xyz);
  } catch {
    return null;
  }
  const frameBytes = nAtoms * 6;
  const nFrames = Math.floor(binary.length / frameBytes);
  if (nFrames === 0 || binary.length % frameBytes !== 0 || arm.time_ps.length !== nFrames) return null;
  const xyz = new Int16Array(nFrames * nAtoms * 3);
  for (let i = 0; i < xyz.length; i++) {
    const value = binary.charCodeAt(2 * i) | (binary.charCodeAt(2 * i + 1) << 8);
    xyz[i] = value > 32767 ? value - 65536 : value; // little-endian, signed
  }
  const times = new Float64Array(nFrames);
  const box = new Float32Array(nFrames * 3);
  for (let f = 0; f < nFrames; f++) {
    const t = arm.time_ps[f];
    if (!isNum(t) || (f > 0 && t < times[f - 1])) return null;
    times[f] = t;
    const lengths = arm.box_nm?.[f];
    for (let d = 0; d < 3; d++) {
      const length = lengths?.[d];
      if (!isNum(length) || length <= 0) return null;
      box[3 * f + d] = length;
    }
  }
  return { nFrames, nAtoms, times, box, xyz };
}

/** Decode the frames block; null when it is missing or its shape is not the contract's. An arm that does not decode is left out. */
export function decodeFrames(block: FramesBlock | null | undefined): DecodedFrames | null {
  const elements = block?.atoms?.element;
  if (!block || !Array.isArray(elements) || elements.length === 0) return null;
  const flags = block.atoms?.solute ?? [];
  const solute = new Uint8Array(elements.length);
  let nSolute = 0;
  for (let i = 0; i < elements.length; i++) {
    if (flags[i] === true) {
      solute[i] = 1;
      nSolute++;
    }
  }
  const bonds: [number, number][] = [];
  for (const pair of block.bonds_solute ?? []) {
    const [i, j] = pair ?? [];
    if (isNum(i) && isNum(j) && i >= 0 && j >= 0 && i < elements.length && j < elements.length) bonds.push([i, j]);
  }
  const arms: Partial<Record<ArmKey, DecodedArm>> = {};
  for (const key of ["off", "on"] as const) {
    const decoded = decodeArm(block.arms?.[key], elements.length);
    if (decoded) arms[key] = decoded;
  }
  if (!arms.off && !arms.on) return null;
  const names = block.atoms?.name;
  const macromolecule = (isNum(block.schema) && block.schema >= 2) || (Array.isArray(names) && names.length === elements.length && nSolute === elements.length && elements.length > 200);
  // the backbone: C-alpha atoms in file order, a new piece wherever the chain changes or a residue number does not follow
  const trace: number[][] = [];
  if (macromolecule && Array.isArray(names)) {
    const chains = block.atoms?.chain ?? [];
    const resids = block.atoms?.resid ?? [];
    let piece: number[] = [];
    let last = -1;
    for (let i = 0; i < elements.length; i++) {
      if (names[i] !== "CA" || elements[i] !== "C") continue;
      const follows = last >= 0 && chains[i] === chains[last] && (!isNum(resids[i]) || !isNum(resids[last]) || Math.abs((resids[i] as number) - (resids[last] as number)) <= 1);
      if (!follows && piece.length) {
        trace.push(piece);
        piece = [];
      }
      piece.push(i);
      last = i;
    }
    if (piece.length) trace.push(piece);
  }
  let radius = 0;
  const first = arms.off ?? arms.on;
  if (macromolecule && first) {
    for (let i = 0; i < first.nAtoms; i++) {
      let square = 0;
      for (let d = 0; d < 3; d++) square += ((first.xyz[3 * i + d] / 32767 - 0.5) * first.box[d]) ** 2;
      radius = Math.max(radius, Math.sqrt(square));
    }
  }
  return { selection: block.selection ?? "", kind: macromolecule ? "macromolecule" : "solvent", trace, radius, elements: elements.map(String), solute, nSolute, bonds, arms };
}

