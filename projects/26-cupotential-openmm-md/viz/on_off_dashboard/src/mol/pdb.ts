/**
 * PDB text in and out, and what the application itself needs to know about a structure: its
 * atoms and residues (for the residue strip, the linked hover, the pocket and the downloads).
 *
 * The 3D engine parses the same text on its own. Secondary structure is not assigned here: the
 * strip under a view asks the engine for the assignment its cartoon is drawn from
 * (src/mol/engine.ts). Coordinates are angstrom throughout.
 */

export interface PdbAtom {
  serial: number;
  name: string;
  resname: string;
  chain: string;
  resid: number;
  x: number;
  y: number;
  z: number;
  element: string;
  hetero: boolean;
}

export interface PdbResidue {
  /** `${chain}:${resid}`, the key of src/mol/api.ts */
  key: string;
  chain: string;
  resid: number;
  resname: string;
  hetero: boolean;
  /** index of the residue's first atom and the number of its atoms */
  first: number;
  count: number;
  /** atom indices of the backbone, -1 where the residue has none (a cap, a ligand) */
  n: number;
  ca: number;
  c: number;
  o: number;
}

export interface ParsedPdb {
  title: string;
  atoms: PdbAtom[];
  residues: PdbResidue[];
  /** residue index of every atom */
  residueOf: Int32Array;
  /** bonds of the CONECT records, as pairs of atom indices (each bond once) */
  conect: [number, number][];
}

export type SsCode = "H" | "E" | "C";

function guessElement(name: string, hetero: boolean): string {
  const letters = name.replace(/[^A-Za-z]/g, "");
  if (!letters) return "X";
  if (hetero && /^(CL|BR|NA|MG|ZN|FE|CA|MN|CU)/i.test(letters)) return letters.slice(0, 2).toUpperCase();
  return letters[0].toUpperCase();
}

/** Parse ATOM / HETATM / CONECT records in the standard columns. Anything else is ignored. */
export function parsePdb(text: string): ParsedPdb {
  const atoms: PdbAtom[] = [];
  const residues: PdbResidue[] = [];
  const residueOf: number[] = [];
  const bySerial = new Map<number, number>();
  const pairs = new Set<string>();
  const conect: [number, number][] = [];
  let title = "";
  let current: PdbResidue | null = null;
  for (const line of text.split(/\r?\n/)) {
    const record = line.slice(0, 6);
    if (record === "ATOM  " || record === "HETATM") {
      const hetero = record === "HETATM";
      const name = line.slice(12, 16).trim();
      const resname = line.slice(17, 20).trim();
      const chain = line.slice(21, 22).trim();
      const resid = Number.parseInt(line.slice(22, 26), 10);
      const x = Number.parseFloat(line.slice(30, 38));
      const y = Number.parseFloat(line.slice(38, 46));
      const z = Number.parseFloat(line.slice(46, 54));
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      const element = (line.slice(76, 78).trim() || guessElement(name, hetero)).toUpperCase();
      const index = atoms.length;
      const serial = Number.parseInt(line.slice(6, 11), 10);
      atoms.push({ serial, name, resname, chain, resid: Number.isFinite(resid) ? resid : 0, x, y, z, element, hetero });
      if (Number.isFinite(serial)) bySerial.set(serial, index);
      if (!current || current.chain !== chain || current.resid !== resid || current.resname !== resname) {
        current = { key: `${chain}:${resid}`, chain, resid, resname, hetero, first: index, count: 0, n: -1, ca: -1, c: -1, o: -1 };
        residues.push(current);
      }
      current.count++;
      if (!hetero) {
        if (name === "N") current.n = index;
        else if (name === "CA") current.ca = index;
        else if (name === "C") current.c = index;
        else if (name === "O") current.o = index;
      }
      residueOf.push(residues.length - 1);
    } else if (record === "CONECT") {
      const from = bySerial.get(Number.parseInt(line.slice(6, 11), 10));
      if (from === undefined) continue;
      for (let column = 11; column + 5 <= Math.max(31, line.length); column += 5) {
        const to = bySerial.get(Number.parseInt(line.slice(column, column + 5), 10));
        if (to === undefined || to === from) continue;
        const key = from < to ? `${from}-${to}` : `${to}-${from}`;
        if (pairs.has(key)) continue;
        pairs.add(key);
        conect.push(from < to ? [from, to] : [to, from]);
      }
    } else if (record === "TITLE " && !title) title = line.slice(10).trim();
  }
  return { title, atoms, residues, residueOf: Int32Array.from(residueOf), conect };
}

function atomLine(atom: PdbAtom, serial: number, x: number, y: number, z: number): string {
  // a one-letter element starts in column 14, a two-letter one (and a four-character name) in column 13
  const padded = atom.name.length >= 4 || atom.element.length === 2 ? atom.name : ` ${atom.name}`;
  const f = (value: number) => value.toFixed(3).padStart(8);
  return `${atom.hetero ? "HETATM" : "ATOM  "}${String(serial % 100000).padStart(5)} ${padded.slice(0, 4).padEnd(4)} ${atom.resname.slice(0, 3).padStart(3)} ${(atom.chain || " ").slice(0, 1)}${String(atom.resid % 10000).padStart(4)}    ${f(x)}${f(y)}${f(z)}  1.00  0.00          ${atom.element.slice(0, 2).padStart(2)}`;
}

/**
 * PDB text of a parsed structure, optionally with other coordinates (Float32Array(3 x nAtoms),
 * angstrom, in the atom order of `parsed`). Serials are renumbered from 1; TER closes every chain
 * of the polymer; the CONECT records follow the new serials.
 */
export function writePdb(parsed: ParsedPdb, coords?: Float32Array | null, title?: string): string {
  const lines: string[] = [];
  if (title ?? parsed.title) lines.push(`TITLE     ${(title ?? parsed.title).slice(0, 70)}`);
  const { atoms } = parsed;
  for (let i = 0; i < atoms.length; i++) {
    const atom = atoms[i];
    const [x, y, z] = coords ? [coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]] : [atom.x, atom.y, atom.z];
    lines.push(atomLine(atom, i + 1, x, y, z));
    const next = atoms[i + 1];
    if (!atom.hetero && (!next || next.hetero || next.chain !== atom.chain)) lines.push("TER");
  }
  const partners = new Map<number, number[]>();
  for (const [a, b] of parsed.conect) {
    partners.set(a, [...(partners.get(a) ?? []), b]);
    partners.set(b, [...(partners.get(b) ?? []), a]);
  }
  for (const [from, list] of [...partners.entries()].sort((a, b) => a[0] - b[0])) {
    for (let at = 0; at < list.length; at += 4) lines.push(`CONECT${String(from + 1).padStart(5)}${list.slice(at, at + 4).map((to) => String(to + 1).padStart(5)).join("")}`);
  }
  lines.push("END");
  return `${lines.join("\n")}\n`;
}

/** The residues of the polymer (those with a C-alpha), in file order. */
export function polymerResidues(parsed: ParsedPdb): PdbResidue[] {
  return parsed.residues.filter((residue) => !residue.hetero && residue.ca >= 0);
}

/** Residue keys of the polymer with any atom within `cutoff` angstrom of any hetero atom (the binding pocket). */
export function residuesNearHetero(parsed: ParsedPdb, cutoff = 4.5): string[] {
  const hetero = parsed.atoms.filter((atom) => atom.hetero);
  if (!hetero.length) return [];
  const limit = cutoff * cutoff;
  const keys: string[] = [];
  for (const residue of parsed.residues) {
    if (residue.hetero) continue;
    let near = false;
    for (let i = residue.first; i < residue.first + residue.count && !near; i++) {
      const a = parsed.atoms[i];
      for (const h of hetero) {
        const d = (a.x - h.x) ** 2 + (a.y - h.y) ** 2 + (a.z - h.z) ** 2;
        if (d < limit) {
          near = true;
          break;
        }
      }
    }
    if (near) keys.push(residue.key);
  }
  return keys;
}
