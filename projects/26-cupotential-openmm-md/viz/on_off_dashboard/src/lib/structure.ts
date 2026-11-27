/**
 * Structural checks of the two free trajectories (demo1), the way a simulation-quality report
 * shows them: C-alpha RMSD against time and C-alpha RMSF per residue, for both arms.
 *
 * Where the data object already carries them (frames.arms[arm].rmsd_ca_A and frames.rmsf_ca_A =
 * {off, on, residue_keys}, written by scripts/collect_results.py) they are read as they are.
 * Otherwise they are computed here from the stored frames (schema 2: the heavy atoms of the
 * macromolecule with atom names and residues):
 *   1. the C-alpha atoms of every stored frame are made whole across the periodic box (each one
 *      is placed at the image nearest to the C-alpha before it in the chain);
 *   2. every frame is superposed on the first stored frame of the same arm (least squares on the
 *      C-alpha atoms, Horn's quaternion method);
 *   3. RMSD(t) is the root mean square distance of the C-alpha atoms after that superposition;
 *      RMSF of a residue is the root mean square distance of its C-alpha atom from its own mean
 *      position over all stored frames.
 * Units: angstrom. With a few dozen stored frames per arm these are coarse curves: a check of
 * whether both engines keep the same fold and the same flexible regions, not a converged
 * fluctuation profile.
 */
import { isNum } from "./format";
import type { DecodedArm, DecodedFrames } from "./frames";
import type { ArmKey, FramesBlock } from "./types";
import { bi } from "./words";
import type { Bi } from "./words";

export interface ArmStructure {
  /** simulated time of every stored frame, ps */
  timePs: number[];
  /** C-alpha RMSD of every stored frame against the reference, angstrom */
  rmsd: number[];
  /** C-alpha RMSF of every residue, angstrom, in the order of `residueKeys` */
  rmsf: number[];
}

export interface StructureSeries {
  /** "file": read from the data object; "computed": computed here from the stored frames */
  source: "file" | "computed";
  /** `${chain}:${resid}` of every residue that has a C-alpha atom (the key the 3D views use) */
  residueKeys: string[];
  /** residue number and name of the same residues, for axes and tooltips */
  resid: number[];
  resname: string[];
  arms: Partial<Record<ArmKey, ArmStructure>>;
  /** what the RMSD is measured against, in words */
  reference: Bi;
}

type Mat3 = [number, number, number, number, number, number, number, number, number];

/** Largest eigenvector of a symmetric 4 x 4 matrix (row-major), by cyclic Jacobi rotations. */
function largestEigenvector(matrix: number[]): [number, number, number, number] {
  const a = matrix.slice();
  const v = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  for (let sweep = 0; sweep < 32; sweep++) {
    let off = 0;
    for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) off += a[4 * p + q] ** 2;
    if (off < 1e-22) break;
    for (let p = 0; p < 4; p++) {
      for (let q = p + 1; q < 4; q++) {
        const apq = a[4 * p + q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (a[4 * q + q] - a[4 * p + p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < 4; k++) {
          const [akp, akq] = [a[4 * k + p], a[4 * k + q]];
          a[4 * k + p] = c * akp - s * akq;
          a[4 * k + q] = s * akp + c * akq;
        }
        for (let k = 0; k < 4; k++) {
          const [apk, aqk] = [a[4 * p + k], a[4 * q + k]];
          a[4 * p + k] = c * apk - s * aqk;
          a[4 * q + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < 4; k++) {
          const [vkp, vkq] = [v[4 * k + p], v[4 * k + q]];
          v[4 * k + p] = c * vkp - s * vkq;
          v[4 * k + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  let best = 0;
  for (let i = 1; i < 4; i++) if (a[5 * i] > a[5 * best]) best = i;
  return [v[best], v[4 + best], v[8 + best], v[12 + best]];
}

/**
 * The rotation that superposes the centred points `mobile` on the centred points `target` in the
 * least-squares sense (Horn 1987: the unit quaternion is the largest eigenvector of a 4 x 4 matrix
 * built from the cross-covariance). Both arrays are n x 3, already centred on their centroids.
 */
function bestRotation(mobile: Float64Array, target: Float64Array, n: number): Mat3 {
  let [sxx, sxy, sxz, syx, syy, syz, szx, szy, szz] = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < n; i++) {
    const [mx, my, mz] = [mobile[3 * i], mobile[3 * i + 1], mobile[3 * i + 2]];
    const [tx, ty, tz] = [target[3 * i], target[3 * i + 1], target[3 * i + 2]];
    sxx += mx * tx;
    sxy += mx * ty;
    sxz += mx * tz;
    syx += my * tx;
    syy += my * ty;
    syz += my * tz;
    szx += mz * tx;
    szy += mz * ty;
    szz += mz * tz;
  }
  const [w, x, y, z] = largestEigenvector([
    sxx + syy + szz, syz - szy, szx - sxz, sxy - syx,
    syz - szy, sxx - syy - szz, sxy + syx, szx + sxz,
    szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy,
    sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz,
  ]);
  return [
    w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z,
  ];
}

/** The C-alpha atoms of one stored frame in angstrom, whole across the periodic box and centred on their centroid. */
function wholeCalpha(arm: DecodedArm, frame: number, pieces: number[][], out: Float64Array): void {
  const { xyz, box, nAtoms } = arm;
  const base = frame * nAtoms * 3;
  const lengths = [box[3 * frame] * 10, box[3 * frame + 1] * 10, box[3 * frame + 2] * 10];
  let k = 0;
  for (const piece of pieces) {
    for (const atom of piece) {
      for (let d = 0; d < 3; d++) {
        let value = (xyz[base + 3 * atom + d] / 32767) * lengths[d];
        // the image nearest to the C-alpha before it (3.8 A along a chain; across a chain break still the nearest image)
        if (k > 0) value -= lengths[d] * Math.round((value - out[3 * (k - 1) + d]) / lengths[d]);
        out[3 * k + d] = value;
      }
      k++;
    }
  }
  const centre = [0, 0, 0];
  for (let i = 0; i < k; i++) for (let d = 0; d < 3; d++) centre[d] += out[3 * i + d] / k;
  for (let i = 0; i < k; i++) for (let d = 0; d < 3; d++) out[3 * i + d] -= centre[d];
}

function computeArm(arm: DecodedArm, pieces: number[][], n: number): ArmStructure {
  const reference = new Float64Array(3 * n);
  const current = new Float64Array(3 * n);
  const mean = new Float64Array(3 * n);
  const meanSquare = new Float64Array(n);
  const rmsd: number[] = [];
  wholeCalpha(arm, 0, pieces, reference);
  for (let frame = 0; frame < arm.nFrames; frame++) {
    wholeCalpha(arm, frame, pieces, current);
    const r = bestRotation(current, reference, n);
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const [x, y, z] = [current[3 * i], current[3 * i + 1], current[3 * i + 2]];
      const fitted = [r[0] * x + r[1] * y + r[2] * z, r[3] * x + r[4] * y + r[5] * z, r[6] * x + r[7] * y + r[8] * z];
      for (let d = 0; d < 3; d++) {
        sum += (fitted[d] - reference[3 * i + d]) ** 2;
        mean[3 * i + d] += fitted[d] / arm.nFrames;
        meanSquare[i] += fitted[d] ** 2 / arm.nFrames;
      }
    }
    rmsd.push(Math.sqrt(sum / n));
  }
  const rmsf: number[] = [];
  // <|r|^2> - |<r>|^2: the variance of each C-alpha position after the superposition
  for (let i = 0; i < n; i++) rmsf.push(Math.sqrt(Math.max(0, meanSquare[i] - mean[3 * i] ** 2 - mean[3 * i + 1] ** 2 - mean[3 * i + 2] ** 2)));
  return { timePs: Array.from(arm.times), rmsd, rmsf };
}

const finiteList = (values: unknown): number[] | null => (Array.isArray(values) && values.length > 0 && values.every((v) => isNum(v)) ? (values as number[]) : null);

/** What both sources measure the RMSD against (the collector documents the same reference for its fields). */
const REFERENCE = bi("各自路径保存下来的第一帧", "the first stored frame of the same arm");

/** What the data object records itself (frames.arms[arm].rmsd_ca_A and frames.rmsf_ca_A, added by scripts/collect_results.py), or null. */
function recorded(block: FramesBlock): StructureSeries | null {
  const keys = block.rmsf_ca_A?.residue_keys;
  if (!Array.isArray(keys) || !keys.length) return null;
  const arms: StructureSeries["arms"] = {};
  for (const key of ["off", "on"] as const) {
    const own = block.arms?.[key];
    const [rmsd, time, rmsf] = [finiteList(own?.rmsd_ca_A), finiteList(own?.time_ps), finiteList(block.rmsf_ca_A?.[key])];
    if (rmsd && time && rmsf && rmsd.length === time.length && rmsf.length === keys.length) arms[key] = { timePs: time, rmsd, rmsf };
  }
  if (!arms.off && !arms.on) return null;
  const names = block.atoms?.name ?? [];
  const byKey = new Map<string, string>();
  for (let i = 0; i < names.length; i++) if (names[i] === "CA") byKey.set(`${block.atoms?.chain?.[i] ?? ""}:${block.atoms?.resid?.[i] ?? ""}`, String(block.atoms?.resname?.[i] ?? ""));
  return {
    source: "file",
    residueKeys: keys.map(String),
    resid: keys.map((key, index) => {
      const value = Number(String(key).split(":").pop());
      return Number.isFinite(value) ? value : index + 1;
    }),
    resname: keys.map((key) => byKey.get(String(key)) ?? ""),
    arms,
    reference: REFERENCE,
  };
}

/** C-alpha RMSD and RMSF of both trajectories: read from the data object when it has them, else computed from the stored frames; null without C-alpha atoms. */
export function structureSeries(block: FramesBlock | null | undefined, decoded: DecodedFrames | null | undefined): StructureSeries | null {
  if (!block) return null;
  const fromFile = recorded(block);
  if (fromFile) return fromFile;
  if (!decoded || decoded.kind !== "macromolecule") return null;
  const pieces = decoded.trace.filter((piece) => piece.length > 0);
  const atoms = pieces.flat();
  if (atoms.length < 3) return null;
  const arms: StructureSeries["arms"] = {};
  for (const key of ["off", "on"] as const) {
    const arm = decoded.arms[key];
    if (arm && arm.nFrames >= 2) arms[key] = computeArm(arm, pieces, atoms.length);
  }
  if (!arms.off && !arms.on) return null;
  return {
    source: "computed",
    residueKeys: atoms.map((i) => `${block.atoms?.chain?.[i] ?? ""}:${block.atoms?.resid?.[i] ?? ""}`),
    resid: atoms.map((i, index) => (isNum(block.atoms?.resid?.[i]) ? (block.atoms?.resid?.[i] as number) : index + 1)),
    resname: atoms.map((i) => String(block.atoms?.resname?.[i] ?? "")),
    arms,
    reference: REFERENCE,
  };
}

/** Mean of the values from index `from` on (the plateau of an RMSD curve), or null. */
export function tailMean(values: number[] | undefined, fraction = 0.5): number | null {
  if (!values?.length) return null;
  const tail = values.slice(Math.floor(values.length * (1 - fraction)));
  return tail.length ? tail.reduce((a, b) => a + b, 0) / tail.length : null;
}

/** Pearson correlation of two equally long lists (the RMSF profiles of the two arms), or null. */
export function correlation(a: number[] | undefined, b: number[] | undefined): number | null {
  if (!a || !b || a.length !== b.length || a.length < 3) return null;
  const mean = (v: number[]) => v.reduce((x, y) => x + y, 0) / v.length;
  const [ma, mb] = [mean(a), mean(b)];
  let [sab, saa, sbb] = [0, 0, 0];
  for (let i = 0; i < a.length; i++) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) ** 2;
    sbb += (b[i] - mb) ** 2;
  }
  return saa > 0 && sbb > 0 ? sab / Math.sqrt(saa * sbb) : null;
}
