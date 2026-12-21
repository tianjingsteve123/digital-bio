/**
 * The contract between the molecular-graphics engine and the application: the engine
 * (src/mol-molstar) implements it, the application consumes it through src/mol/engine.ts and
 * src/mol/MolView.tsx. An engine that cannot do one optional thing says so in `capabilities`; the
 * application then greys out the control.
 *
 * Units and conventions
 *   - Coordinates are in angstrom.
 *   - A structure travels as PDB text (ATOM / HETATM in the standard columns, CONECT records for
 *     the bonds of hetero groups, TER between chains, END). The engine derives the bonds of
 *     standard residues and the secondary structure from it; the files carry no HELIX / SHEET
 *     records, so the engine must assign secondary structure from the backbone.
 *   - A residue is addressed by its key `${chain}:${resid}` (chain may be empty: ":12").
 *   - Hetero groups are addressed by their residue name. The alchemical ligand uses three names:
 *       LIG  atoms both end states share (the common core)
 *       LGA  atoms only end state A has (they vanish as lambda goes 0 -> 1)
 *       LGB  atoms only end state B has (they appear as lambda goes 0 -> 1)
 *     A plain ligand is all LIG. `groupOpacity` is keyed by these names.
 *   - Trajectory frames are Float32Array(3 x nAtoms) in the atom order of the PDB text.
 */

export type ProteinRepr = "cartoon" | "tube" | "trace" | "sticks" | "ball-stick";
export type LigandRepr = "ball-stick" | "sticks" | "spacefill";
/** secondary = helix / strand / coil; index = N terminus to C terminus; property = MolStructure.residueProperty; chain = one colour per chain of the polymer */
export type ColorScheme = "secondary" | "index" | "property" | "element" | "uniform" | "chain";

export interface ResidueProperty {
  /** shown in the legend, for example "C-alpha RMSF" */
  label: string;
  unit: string;
  /** residue key -> value; residues without a value are drawn neutral */
  values: Record<string, number>;
  min: number;
  max: number;
}

export interface MolStructure {
  /** a new id means a new structure (the engine rebuilds); the same id with new frames is not allowed */
  id: string;
  title: string;
  pdb: string;
  /** optional trajectory in the atom order of `pdb`; frame 0 need not equal the PDB coordinates */
  frames?: Float32Array[];
  residueProperty?: ResidueProperty;
}

export interface MolViewState {
  theme: "dark" | "light";
  protein: {
    repr: ProteinRepr;
    color: ColorScheme;
    /** CSS colour for color = "uniform" (the arm colour in the race) */
    uniformColor?: string;
    /** 0..1, default 1 */
    opacity?: number;
  };
  ligand: {
    repr: LigandRepr;
    /** CSS colour of the ligand's carbon atoms; other elements keep their element colours */
    carbonColor?: string;
  };
  /** residue keys drawn as thin sticks on top of the protein representation (the binding pocket) */
  sticksFor: string[];
  /** opacity 0..1 per hetero residue name (LIG / LGA / LGB); missing = 1. Must be cheap to change:
   *  the lambda slider calls setState({ groupOpacity }) on every animation frame. */
  groupOpacity: Record<string, number>;
  /** hydrogen bonds and close contacts between hetero atoms and the protein, as dashed lines */
  showInteractions: boolean;
  /** a translucent molecular surface of the residues in `sticksFor` */
  showPocketSurface: boolean;
  /** residue key highlighted from outside (a hovered point of a linked chart); null = none */
  highlight: string | null;
  /**
   * Residue labels to keep on screen. A plain label stands beside its residue. With `leader` the
   * label names a group of atoms it must not cover (the alchemical change): its box stands clear
   * of them, on the side away from the rest of the ligand, and a thin line leads to them. The
   * group is the atoms of `key` and of every residue in `anchorKeys` (the atoms that vanish and
   * the atoms that appear are two hetero residues): the box is placed by the centre of them all,
   * and the line ends on those of them that are on show (`groupOpacity`), so it never points at
   * a group that is still invisible.
   */
  labels: { key: string; text: string; leader?: boolean; anchorKeys?: string[] }[];
  /**
   * One slow turn about the vertical axis. It ends by itself after that turn, or when the reader
   * presses the pointer in the view; the engine then reports it through onSpinEnd, and whoever
   * set the state sets it back.
   */
  spin: boolean;
}

export interface MolHit {
  /** residue key */
  key: string;
  resname: string;
  resid: number;
  chain: string;
  atomName: string;
  element: string;
  hetero: boolean;
  /** canvas-relative CSS pixels of the hit, for a tooltip */
  x: number;
  y: number;
}

/** One contact between a hetero group and the protein, as the engine found and drew it. */
export interface MolContact {
  /** "hydrogen-bond" | "halogen-bond" | "ionic" | "pi-stacking" | "cation-pi" | "metal" | "other" */
  kind: string;
  /** the atom of the hetero group (its name in the PDB text, its element, the residue name of its group) */
  ligandAtom: string;
  ligandElement: string;
  ligandGroup: string;
  /** the residue of the protein and its atom */
  residueKey: string;
  resname: string;
  resid: number;
  chain: string;
  atomName: string;
  /** distance of the two atoms in the structure on show, angstrom */
  distanceA: number;
}

/** Opaque to the application: produced and consumed by the same engine. Must survive JSON round trips. */
export type MolCamera = Record<string, unknown>;

export interface MolCapabilities {
  engine: string;
  version: string;
  /** can show showPocketSurface */
  surface: boolean;
  /** can compute and show showInteractions */
  interactions: boolean;
  /** setFrame(t) with fractional t blends between frames */
  interpolation: boolean;
  ambientOcclusion: boolean;
  outline: boolean;
}

export interface MolViewHandle {
  readonly capabilities: MolCapabilities;
  /** Replace what is shown. Resolves when the first picture of the new structure is on screen. */
  setStructure(structure: MolStructure): Promise<void>;
  /** Show the trajectory at the (fractional) frame index t, 0 <= t <= frames.length - 1. Called on
   *  every animation frame during playback: it must not allocate per call more than it has to. */
  setFrame(t: number): void;
  /** Merge a partial state. Unknown or unsupported options are ignored, never thrown on. */
  setState(patch: Partial<MolViewState>): void;
  getCamera(): MolCamera;
  /** animateMs = 0 (default) jumps; used to keep two views (OFF | ON) in step. */
  setCamera(camera: MolCamera, animateMs?: number): void;
  /** Fires while the user turns, pans or zooms this view (not for setCamera calls). Returns unsubscribe. */
  onCameraChange(listener: (camera: MolCamera) => void): () => void;
  /** Frame the whole structure, the ligand with its surroundings, or some residues. */
  focus(target: { all?: boolean; ligand?: boolean; residues?: string[] }, animateMs?: number): void;
  onHover(listener: (hit: MolHit | null) => void): () => void;
  onPick(listener: (hit: MolHit | null) => void): () => void;
  /** The contacts drawn by showInteractions (empty while it is off, or before they are computed). */
  contacts(): MolContact[];
  /** Fires when that list changes. Returns unsubscribe. */
  onContacts(listener: (contacts: MolContact[]) => void): () => void;
  /** Fires when a spin has ended by itself (one turn) or by a pointer press in the view. Returns unsubscribe. */
  onSpinEnd(listener: () => void): () => void;
  /** The current view as a PNG data URL at `scale` times the canvas size (default 2); `caption` is written into its lower left corner. */
  toPng(scale?: number, caption?: string): Promise<string>;
  /** Call after the container changed size. */
  resize(): void;
  dispose(): void;
}

export interface MolEngine {
  /** "molstar" */
  name: string;
  /** the version of the library behind it, for the page's provenance line */
  version: string;
  /** Create a view inside `container` (the engine owns everything inside it and fills it 100 %).
   *  Rejects with an Error whose message can be shown to the user when WebGL is not available. */
  create(container: HTMLElement, initial: MolViewState): Promise<MolViewHandle>;
}

export const DEFAULT_VIEW_STATE: MolViewState = {
  theme: "dark",
  protein: { repr: "cartoon", color: "secondary", opacity: 1 },
  ligand: { repr: "ball-stick" },
  sticksFor: [],
  groupOpacity: {},
  showInteractions: false,
  showPocketSurface: false,
  highlight: null,
  labels: [],
  spin: false,
};
