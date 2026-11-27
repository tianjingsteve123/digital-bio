/**
 * From the frames block of the data object (demo1_frames.json, schema 2: the heavy atoms of the
 * protein with name / residue / chain, int16-quantised frames per arm) to what a 3D engine takes:
 * PDB text of one frame and Float32Array frames in angstrom, in the atom order of that text.
 *
 * Two things are done to the coordinates, and the page says so where the trajectory is shown:
 *   1. the quantised values are scaled by the box length of their frame (value / 32767 x box);
 *   2. every frame of both arms is superposed on the first stored frame (least-squares fit of the
 *      C-alpha atoms), so that the two views of the race show internal motion in one pose and not
 *      the tumbling of the molecule in its box.
 * RMSD (to the first stored frame of the same arm) and RMSF (about the arm's mean structure) are
 * computed here from the fitted frames when the data object does not carry them.
 */
import type { ArmFrames, ArmKey, FramesBlock } from "@/lib/types";

import { parsePdb, polymerResidues } from "./pdb";
import type { ParsedPdb, PdbAtom } from "./pdb";
import { applyFit, fit, rmsd, rmsf } from "./superpose";

export interface ArmTrajectory {
  /** Float32Array(3 x nAtoms) per stored frame, angstrom, superposed */
  frames: Float32Array[];
  /** simulated time of every stored frame, ps */
  timesPs: number[];
  /** C-alpha RMSD of every frame to the arm's first stored frame, angstrom */
  rmsdCa: number[];
  /** C-alpha RMSF per polymer residue over the stored frames, angstrom */
  rmsfCa: number[];
  /** where rmsdCa / rmsfCa come from: the data object, or this page's own fit */
  analysis: "data" | "page";
}

export interface Trajectory {
  /** what the frames hold, in the file's words ("non-water, non-ion heavy atoms") */
  selection: string;
  nAtoms: number;
  /** the first stored frame of the reference arm as PDB text */
  pdb: string;
  parsed: ParsedPdb;
  /** residue keys of the polymer residues (those with a C-alpha), in order */
  residueKeys: string[];
  /** how the RMSD and RMSF of the data were computed, in the data's own words (when it gives them and says so) */
  analysisMethod: string | null;
  arms: Partial<Record<ArmKey, ArmTrajectory>>;
}

const isNum = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

function decodeArm(arm: ArmFrames | undefined, nAtoms: number): { frames: Float32Array[]; timesPs: number[] } | null {
  if (!arm || typeof arm.xyz !== "string" || !Array.isArray(arm.time_ps)) return null;
  let binary: string;
  try {
    binary = atob(arm.xyz);
  } catch {
    return null;
  }
  const frameBytes = nAtoms * 6;
  const nFrames = Math.floor(binary.length / frameBytes);
  if (nFrames === 0 || binary.length % frameBytes !== 0 || arm.time_ps.length !== nFrames) return null;
  const frames: Float32Array[] = [];
  const timesPs: number[] = [];
  for (let f = 0; f < nFrames; f++) {
    const box = arm.box_nm?.[f];
    const time = arm.time_ps[f];
    if (!isNum(time) || !box || !isNum(box[0]) || !isNum(box[1]) || !isNum(box[2])) return null;
    const out = new Float32Array(nAtoms * 3);
    const base = f * frameBytes;
    for (let i = 0; i < nAtoms * 3; i++) {
      const raw = binary.charCodeAt(base + 2 * i) | (binary.charCodeAt(base + 2 * i + 1) << 8);
      // little-endian int16; 10 x: nm to angstrom
      out[i] = ((raw > 32767 ? raw - 65536 : raw) / 32767) * (box[i % 3] as number) * 10;
    }
    frames.push(out);
    timesPs.push(time);
  }
  return { frames, timesPs };
}

/** The numbers of a list, or null when it is not a list of `length` finite numbers. */
function numbers(values: unknown, length: number): number[] | null {
  return Array.isArray(values) && values.length === length && values.every(isNum) ? (values as number[]) : null;
}

/** The trajectory of both arms, or null when the block is missing, has no named atoms (schema 1) or does not decode. */
export function framesToStructure(block: FramesBlock | null | undefined): Trajectory | null {
  const atoms = block?.atoms;
  const elements = atoms?.element;
  const names = atoms?.name;
  if (!block || !Array.isArray(elements) || !Array.isArray(names) || names.length !== elements.length || elements.length === 0) return null;
  const nAtoms = elements.length;
  const decoded: Partial<Record<ArmKey, { frames: Float32Array[]; timesPs: number[] }>> = {};
  for (const key of ["off", "on"] as const) {
    const arm = decodeArm(block.arms?.[key], nAtoms);
    if (arm) decoded[key] = arm;
  }
  const reference = decoded.off ?? decoded.on;
  if (!reference) return null;

  const first = reference.frames[0];
  const pdbAtoms: PdbAtom[] = [];
  for (let i = 0; i < nAtoms; i++) {
    const resid = atoms?.resid?.[i];
    pdbAtoms.push({
      serial: i + 1,
      name: String(names[i]),
      resname: String(atoms?.resname?.[i] ?? "UNK"),
      chain: String(atoms?.chain?.[i] ?? "A"),
      resid: isNum(resid) ? resid : 0,
      x: first[3 * i],
      y: first[3 * i + 1],
      z: first[3 * i + 2],
      element: String(elements[i]).toUpperCase(),
      hetero: false,
    });
  }
  // through the text once, so that residues and backbone indices are exactly what an engine will parse
  const lines = pdbAtoms.map((atom) => {
    const padded = atom.name.length >= 4 || atom.element.length === 2 ? atom.name : ` ${atom.name}`;
    const f = (value: number) => value.toFixed(3).padStart(8);
    return `ATOM  ${String(atom.serial % 100000).padStart(5)} ${padded.slice(0, 4).padEnd(4)} ${atom.resname.slice(0, 3).padStart(3)} ${(atom.chain || " ").slice(0, 1)}${String(atom.resid % 10000).padStart(4)}    ${f(atom.x)}${f(atom.y)}${f(atom.z)}  1.00  0.00          ${atom.element.slice(0, 2).padStart(2)}`;
  });
  const pdb = `TITLE     first stored frame of the trajectory (${block.selection ?? "stored atoms"})\n${lines.join("\n")}\nEND\n`;
  const parsed = parsePdb(pdb);
  const polymer = polymerResidues(parsed);
  const ca = Int32Array.from(polymer.map((residue) => residue.ca));
  const residueKeys = polymer.map((residue) => residue.key);

  const arms: Partial<Record<ArmKey, ArmTrajectory>> = {};
  const given = block as FramesBlock & { rmsf_ca_A?: { off?: unknown; on?: unknown; residue_keys?: unknown; method?: unknown } };
  for (const key of ["off", "on"] as const) {
    const arm = decoded[key];
    if (!arm) continue;
    if (ca.length >= 3) for (const frame of arm.frames) applyFit(frame, fit(frame, first, ca));
    const armGiven = block.arms?.[key] as (ArmFrames & { rmsd_ca_A?: unknown }) | undefined;
    const rmsdGiven = numbers(armGiven?.rmsd_ca_A, arm.frames.length);
    const keysRaw: unknown = given.rmsf_ca_A?.residue_keys;
    const keysGiven = Array.isArray(keysRaw) ? keysRaw.map(String) : null;
    const rmsfList = numbers(given.rmsf_ca_A?.[key], keysGiven?.length ?? -1);
    // the data's RMSF is taken only when it is keyed by the residues this page drew
    let rmsfGiven: number[] | null = null;
    if (rmsfList && keysGiven) {
      const byKey = new Map(keysGiven.map((k, i) => [k, rmsfList[i]]));
      if (residueKeys.every((k) => byKey.has(k))) rmsfGiven = residueKeys.map((k) => byKey.get(k) as number);
    }
    arms[key] = {
      frames: arm.frames,
      timesPs: arm.timesPs,
      rmsdCa: rmsdGiven ?? arm.frames.map((frame) => rmsd(frame, arm.frames[0], ca)),
      rmsfCa: rmsfGiven ?? rmsf(arm.frames, ca),
      analysis: rmsdGiven && rmsfGiven ? "data" : "page",
    };
  }
  const method = given.rmsf_ca_A?.method;
  return { selection: block.selection ?? "", nAtoms, pdb, parsed, residueKeys, arms, analysisMethod: typeof method === "string" && method ? method : null };
}

const cache = new WeakMap<object, Trajectory | null>();

/** framesToStructure, done once per frames block: decoding and superposing sixty frames per arm costs a moment. */
export function trajectoryOf(block: FramesBlock | null | undefined): Trajectory | null {
  if (!block) return null;
  if (!cache.has(block)) cache.set(block, framesToStructure(block));
  return cache.get(block) ?? null;
}

/** The (fractional) index into `timesPs` of simulated time `ps`; the first frame before the first time, the last after the last. */
export function frameIndexAt(timesPs: number[], ps: number): number {
  const last = timesPs.length - 1;
  if (last <= 0 || ps <= timesPs[0]) return 0;
  if (ps >= timesPs[last]) return last;
  let lo = 0;
  let hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (timesPs[mid] <= ps) lo = mid;
    else hi = mid;
  }
  const span = timesPs[hi] - timesPs[lo];
  return lo + (span > 0 ? (ps - timesPs[lo]) / span : 0);
}

/** The coordinates at fractional frame index `t`, linearly blended between the two stored frames around it. */
export function blendFrame(frames: Float32Array[], t: number, out: Float32Array): Float32Array {
  const lo = Math.max(0, Math.min(frames.length - 1, Math.floor(t)));
  const hi = Math.min(frames.length - 1, lo + 1);
  const w = Math.max(0, Math.min(1, t - lo));
  const [a, b] = [frames[lo], frames[hi]];
  if (w === 0 || lo === hi) out.set(a);
  else for (let i = 0; i < out.length; i++) out[i] = a[i] + (b[i] - a[i]) * w;
  return out;
}
