/**
 * One Mol* canvas behind the MolViewHandle contract.
 *
 * Mol* is used below its plugin layer: a Canvas3D, a handful of representation providers and the
 * model classes. That keeps its React UI, its state tree and its format zoo out of the bundle and
 * lets a trajectory frame or a lambda step reach the GPU without a round trip through a state
 * tree.
 *
 * Layers (each one Mol* representation over a sub-structure of the same root):
 *   protein          cartoon | tube | trace | sticks | ball-stick over the ATOM records
 *   hetero:<name>    one per hetero residue name (LIG / LGA / LGB ...); fading a group is one
 *                    uniform (alphaFactor), which is why the groups are separate representations
 *   pocket           thin sticks for `sticksFor` (plus the residues an interaction line ends on)
 *   surface          translucent molecular surface of `sticksFor`
 *   interactions     Mol*'s non-covalent interaction detection between hetero groups and protein
 */
import { Canvas3D, Canvas3DContext } from "molstar/lib/mol-canvas3d/canvas3d";
import { DefaultTrackballBindings } from "molstar/lib/mol-canvas3d/controls/trackball";
import { resizeCanvas } from "molstar/lib/mol-canvas3d/util";
import { OrderedSet } from "molstar/lib/mol-data/int";
import { PrincipalAxes } from "molstar/lib/mol-math/linear-algebra/matrix/principal-axes";
import { Vec3 } from "molstar/lib/mol-math/linear-algebra";
import { InteractionsProvider } from "molstar/lib/mol-model-props/computed/interactions";
import { InteractionFlag } from "molstar/lib/mol-model-props/computed/interactions/common";
import { InteractionsParams } from "molstar/lib/mol-model-props/computed/interactions/interactions";
import { InteractionsRepresentationProvider } from "molstar/lib/mol-model-props/computed/representations/interactions";
import type { Loci } from "molstar/lib/mol-model/loci";
import { EveryLoci } from "molstar/lib/mol-model/loci";
import type { Model, Structure } from "molstar/lib/mol-model/structure";
import { Bond, StructureElement } from "molstar/lib/mol-model/structure";
import type { Representation, RepresentationContext } from "molstar/lib/mol-repr/representation";
import type { StructureRepresentationProvider } from "molstar/lib/mol-repr/structure/representation";
import { BackboneRepresentationProvider } from "molstar/lib/mol-repr/structure/representation/backbone";
import { BallAndStickRepresentationProvider } from "molstar/lib/mol-repr/structure/representation/ball-and-stick";
import { CartoonRepresentationProvider } from "molstar/lib/mol-repr/structure/representation/cartoon";
import { MolecularSurfaceRepresentationProvider } from "molstar/lib/mol-repr/structure/representation/molecular-surface";
import { PuttyRepresentationProvider } from "molstar/lib/mol-repr/structure/representation/putty";
import { SpacefillRepresentationProvider } from "molstar/lib/mol-repr/structure/representation/spacefill";
import { SyncRuntimeContext } from "molstar/lib/mol-task/execution/synchronous";
import { ColorTheme } from "molstar/lib/mol-theme/color";
import { SizeTheme } from "molstar/lib/mol-theme/size";
import { Binding } from "molstar/lib/mol-util/binding";
import { Color } from "molstar/lib/mol-util/color";
import { ButtonsType, ModifiersKeys } from "molstar/lib/mol-util/input/input-observer";
import { MarkerAction } from "molstar/lib/mol-util/marker-action";
import { ParamDefinition as PD } from "molstar/lib/mol-util/param-definition";
import { PLUGIN_VERSION } from "molstar/lib/mol-plugin/version";

import type { MolCamera, MolCapabilities, MolContact, MolHit, MolStructure, MolViewHandle, MolViewState, ProteinRepr } from "../mol/api";
import type { Palette } from "./palette";
import { hex, palette, parseCssColor } from "./palette";
import { KIND_OF_TYPE, elementTheme, interactionTheme, proteinTheme } from "./themes";
import type { Topology } from "./topology";
import { FrameBlender, KIND_HETERO, KIND_PROTEIN, buildTopology, carrySecondaryStructure, propertyContext, remapStructure, subStructure } from "./topology";

const CAPABILITIES: MolCapabilities = {
  engine: "molstar",
  version: PLUGIN_VERSION,
  surface: true,
  interactions: true,
  interpolation: true,
  ambientOcclusion: true,
  outline: true,
};

/** How far from a hetero atom a protein residue may be and still be searched for interactions (A). */
const SITE_CUTOFF = 7;
/** Residue-level work that is too slow for every animation frame is redone this long after the
 *  last setFrame call (ms). */
const SETTLE_MS = 160;
/** The render passes beyond the colour pass that the first pointer move needs: picking, the highlight outline, depth for translucency. */
const WARM_VARIANTS = ["pick", "marking", "depth"];

/** After this long without a change the view counts as resting and is refined (ms). */
const REST_MS = 220;
/** A moving view that needs longer than this per frame gives up its ambient occlusion until it
 *  rests again (ms; 60 Hz is 16.7, 30 Hz is 33.3). */
const SLOW_FRAME_MS = 27;
/** The canvas is at most this many device pixels per CSS pixel: on a 4K laptop panel the picture
 *  gains nothing beyond it and an integrated GPU pays four times the fill. */
const MAX_PIXEL_RATIO = 1.5;
/** Idle spin, radians per second about the screen's vertical axis. */
const SPIN_RATE = (2 * Math.PI) / 40;
/** A spin is one turn, then it ends by itself: nothing on the page animates for ever. */
const SPIN_TURN = 2 * Math.PI;
/** The spin redraws at most this often (seconds between steps): half the display rate is smooth enough for a slow turn. */
const SPIN_STEP = 1 / 30;
/** A view with nothing to do for this long stops its animation loop until something wakes it (ms). */
const IDLE_MS = 400;
/** The shader warm-up may hold a view awake this long at most (ms). */
const WARM_LIMIT_MS = 6000;
/** How far beyond its anchor the box of a leader label stands, along the direction away from the ligand (CSS px). */
const LEADER_PX = 34;
/** The least clearance between a leader label's box and the centre of an atom it names (CSS px). */
const LEADER_CLEAR = 14;
/** The largest radius a ball of the ligand is drawn with (angstrom), and the gap the box of a leader label keeps to such a ball (CSS px). */
const BALL_RADIUS = 0.45;
const LEADER_GAP = 8;
/**
 * How an atom in front hides the one behind it, by its distance from the line of sight of the atom
 * behind (angstrom): within COVER_NEAR the atom behind counts as hidden, beyond COVER_FAR as free,
 * linearly in between. The balls of a ligand have radii of 0.26 (H) to 0.42 (Cl) angstrom, so two
 * of them overlap on screen below about 0.8 and one swallows the other below about 0.5.
 */
const COVER_NEAR = 0.5;
const COVER_FAR = 1.2;
/** An atom counts as covered from this share of hiding on (the middle of the ramp above: 0.85 angstrom from the line of sight). */
const COVERED = 0.5;
/** The ligand alone is also tried from these tilts about its long axis, in degrees, when its flat side hides the atoms that come and go. */
const LIGAND_TILTS = [0, 20, -20, 40, -40];
/** Where no view of the ligand shows the change clear of the core: two views whose hidden shares differ by less than this count as equally good. */
const COVER_TIE = 0.05;
/** A hydrogen of a group that also has heavy atoms counts this much when the hidden atoms of a view are added up. */
const HYDROGEN_WEIGHT = 0.34;
/** A hetero group is on show from this opacity on (groupOpacity). */
const ON_SHOW = 0.5;
/** A hetero N or O and a protein N or O this close count as a polar contact when the camera is placed (angstrom). */
const POLAR_CUTOFF = 3.5;
/**
 * A viewing direction may be this much more occluded than the least occluded one and still be
 * chosen for showing the polar contacts in the plane of the screen. The plane of a ligand's polar
 * contacts runs along the cleft it sits in, so the direction that faces that plane looks through
 * the walls of the cleft: on the kinase of this project no direction within 45 degrees of the
 * plane's normal is less than about half again as occluded as the pocket mouth, with the ribbon
 * already counted at its opacity. Hence a slack this wide; the ribbon in front is translucent.
 */
const OCCLUSION_SLACK = 1.55;
/** The pocket surface is drawn over the atoms of the pocket this close to a hetero atom: the face that lines the site (angstrom). */
const LINING_CUTOFF = 5;
/** An atom of the pocket this far in front of the ligand's centre, seen from the framed site, still counts as the wall behind it (angstrom). */
const LINING_FRONT = 1;

type AnyProvider = StructureRepresentationProvider<any, any>;
type AnyRepr = Representation<Structure, any, any>;
type Theme = { color: ColorTheme<any, any>; size: SizeTheme<any> };

interface Layer {
  name: string;
  provider: AnyProvider;
  repr: AnyRepr;
  structure: Structure;
  /** names the atoms of `structure` (residue set and structure version) */
  atoms: string;
  /** names everything else the representation was built from (style, colours, theme) */
  style: string;
  /** not updated on every trajectory frame, but after the playhead rests */
  deferred: boolean;
  stale: boolean;
}

// ---- one clock for every view, so that two spinning views stay in step ---------------------------

const tickers = new Set<(dtSeconds: number) => void>();
let lastTick = 0;
let clockHandle = 0;

function clock(now: number) {
  const dt = lastTick ? Math.min(0.1, (now - lastTick) / 1000) : 0;
  lastTick = now;
  for (const tick of tickers) tick(dt);
  clockHandle = tickers.size ? requestAnimationFrame(clock) : 0;
}

function addTicker(tick: (dtSeconds: number) => void): () => void {
  tickers.add(tick);
  if (!clockHandle) {
    lastTick = 0;
    clockHandle = requestAnimationFrame(clock);
  }
  return () => {
    tickers.delete(tick);
  };
}


export function webglMessage(reason: string): Error {
  const error = new Error(`此浏览器无法使用 WebGL，三维视图无法显示（${reason}）。 / WebGL is not available in this browser, so the 3D view cannot be drawn (${reason}).`);
  error.name = "WebGLUnavailable";
  return error;
}

export class MolstarView implements MolViewHandle {
  readonly capabilities = CAPABILITIES;

  private readonly wrapper: HTMLDivElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly labelLayer: HTMLDivElement;
  private readonly context: Canvas3DContext;
  private readonly canvas3d: Canvas3D;
  private readonly reprContext: RepresentationContext;
  private readonly subscriptions: { unsubscribe(): void }[] = [];
  private readonly cleanups: (() => void)[] = [];

  private state: MolViewState;
  private topology: Topology | null = null;
  private structure: MolStructure | null = null;
  private structureVersion = 0;
  private blender: FrameBlender | null = null;
  private root: Structure | null = null;
  private model: Model | null = null;
  private layers = new Map<string, Layer>();
  /** residues an interaction line ends on; drawn as sticks even when `sticksFor` does not name them */
  private interactionResidues: number[] = [];
  private homeCamera: MolCamera | null = null;

  private queue: Promise<void> = Promise.resolve();
  private syncPending = false;
  private framePending = false;
  private wantedFrame = 0;
  private shownFrame = -1;
  private settleTimer = 0;
  private disposed = false;

  private hoverKey: string | null = null;
  private highlightPending = false;
  private pointer = { x: 0, y: 0, down: false, inside: false };
  private lastUserInput = -1e9;
  private suppressCameraUntil = 0;
  private readonly cameraNow = new Float64Array(10);
  /** position, target, up and radius at the last draw, and at the last change that counted */
  private readonly cameraDrawn = new Float64Array(10);
  private readonly cameraSeen = new Float64Array(10);
  private lastCameraMove = -1e9;
  private lastCameraReport = -1e9;
  /** a gesture was reported and has not been closed with the camera it came to rest at */
  private cameraReportOwed = false;
  private readonly hoverListeners = new Set<(hit: MolHit | null) => void>();
  private readonly pickListeners = new Set<(hit: MolHit | null) => void>();
  private readonly cameraListeners = new Set<(camera: MolCamera) => void>();
  private labelNodes: LabelNode[] = [];
  private leaderLayer: SVGSVGElement | null = null;
  /** the viewing direction (camera towards target) the last framing "from outside" chose, and the one the ligand was framed with */
  private lastFrameDir: [number, number, number] | null = null;
  private ligandViewDir: [number, number, number] | null = null;
  private contactList: MolContact[] = [];
  private readonly contactListeners = new Set<(contacts: MolContact[]) => void>();
  private readonly spinListeners = new Set<() => void>();

  // Rendering on demand: the animation loop of a view runs only while something changes. A view
  // at rest holds no requestAnimationFrame callback and makes no GL call; every entry point that
  // changes the picture wakes it (wake()), and a view that is hidden stays asleep.
  private awake = false;
  private stopTicker: (() => void) | null = null;
  private lastActivity = 0;
  private documentHidden = false;
  private offScreen = false;
  private warmingSince = 0;
  private spinTurned = 0;
  private spinCarry = 0;

  // Rendering quality follows motion: a moving picture (camera, trajectory, lambda) is drawn once
  // per frame, a resting one is refined by temporal multi-sampling.
  private moving = false;
  private movingUntil = 0;
  private occlusionWhileMoving = true;
  private slowFrames = 0;
  /** shader programs of the passes a first hover, pick or highlight needs are still being compiled */
  private warming = false;

  constructor(container: HTMLElement, initial: MolViewState) {
    this.state = { ...initial, protein: { ...initial.protein }, ligand: { ...initial.ligand } };

    const wrapper = document.createElement("div");
    wrapper.tabIndex = 0;
    wrapper.setAttribute("role", "application");
    wrapper.setAttribute("aria-label", "3D molecular view");
    Object.assign(wrapper.style, { position: "relative", width: "100%", height: "100%", overflow: "hidden", outline: "none", touchAction: "none" });
    const canvas = document.createElement("canvas");
    Object.assign(canvas.style, { position: "absolute", left: "0", top: "0", width: "100%", height: "100%", display: "block" });
    const labelLayer = document.createElement("div");
    Object.assign(labelLayer.style, { position: "absolute", left: "0", top: "0", width: "100%", height: "100%", pointerEvents: "none", overflow: "hidden" });
    wrapper.append(canvas, labelLayer);
    container.append(wrapper);
    this.wrapper = wrapper;
    this.canvas = canvas;
    this.labelLayer = labelLayer;

    try {
      this.context = Canvas3DContext.fromCanvas(canvas, propertyContext.assetManager, { antialias: true, preserveDrawingBuffer: true, powerPreference: "high-performance", failIfMajorPerformanceCaveat: false }, { transparency: "wboit", pickScale: 0.5, pixelScale: Math.min(1, MAX_PIXEL_RATIO / (window.devicePixelRatio || 1)) });
    } catch (cause) {
      wrapper.remove();
      throw webglMessage(cause instanceof Error ? cause.message : String(cause));
    }
    try {
      this.canvas3d = Canvas3D.create(this.context, {}, { trackball: { bindings: BINDINGS } });
    } catch (cause) {
      this.context.dispose();
      wrapper.remove();
      throw webglMessage(cause instanceof Error ? cause.message : String(cause));
    }
    this.reprContext = { webgl: this.canvas3d.webgl, colorThemeRegistry: ColorTheme.createRegistry(), sizeThemeRegistry: SizeTheme.createRegistry() };

    this.applyCanvasProps();
    this.resize();
    this.bindInput();
    this.watchVisibility();
    this.wake();
  }

  // ---- rendering on demand -----------------------------------------------------------------------

  /** Something changed, or is about to: run the animation loop (again) and stay awake for `holdMs` more. */
  private wake(holdMs = 0) {
    if (this.disposed) return;
    this.lastActivity = Math.max(this.lastActivity, performance.now() + holdMs);
    if (this.awake || this.documentHidden || this.offScreen) return;
    this.awake = true;
    this.canvas3d.animate();
    this.stopTicker = addTicker((dt) => this.tick(dt));
  }

  /** Stop the animation loop: no animation-frame callback and no GL call until the next wake(). */
  private sleep() {
    if (!this.awake) return;
    this.awake = false;
    this.canvas3d.pause();
    this.stopTicker?.();
    this.stopTicker = null;
  }

  /** A draw request that also makes sure a loop is running to honour it. */
  private requestDraw() {
    this.wake();
    this.canvas3d.requestDraw();
  }

  /** A view nobody can see draws nothing: a hidden document, or a view scrolled or covered out of sight. */
  private watchVisibility() {
    const apply = () => {
      if (this.documentHidden || this.offScreen) this.sleep();
      else this.requestDraw();
    };
    const onVisibility = () => {
      this.documentHidden = document.visibilityState === "hidden";
      apply();
    };
    this.documentHidden = document.visibilityState === "hidden";
    document.addEventListener("visibilitychange", onVisibility);
    this.cleanups.push(() => document.removeEventListener("visibilitychange", onVisibility));
    if (typeof IntersectionObserver !== "undefined") {
      const observer = new IntersectionObserver((entries) => {
        const last = entries[entries.length - 1];
        if (!last) return;
        this.offScreen = !last.isIntersecting;
        apply();
      });
      observer.observe(this.wrapper);
      this.cleanups.push(() => observer.disconnect());
    }
  }

  // ---- canvas look -------------------------------------------------------------------------------

  private get colors(): Palette {
    return palette(this.state.theme);
  }

  private applyCanvasProps() {
    const p = this.colors;
    const dark = this.state.theme !== "light";
    const post = this.canvas3d.props.postprocessing;
    this.canvas3d.setProps({
      camera: { mode: "perspective", fov: 38, manualReset: true, helper: { axes: { name: "off", params: {} } } } as never,
      cameraFog: { name: "on", params: { intensity: dark ? 42 : 30 } },
      cameraClipping: { radius: 100, far: true, minNear: 2 },
      transparentBackground: false,
      multiSample: { ...this.canvas3d.props.multiSample, mode: this.moving ? "off" : "temporal", sampleLevel: 3 },
      renderer: {
        ...this.canvas3d.props.renderer,
        backgroundColor: Color(p.background),
        // key light from the upper left, a weak fill from the lower right, and enough ambient that
        // the shadowed side of a helix keeps its colour
        light: [
          { inclination: 150, azimuth: 320, color: Color(0xffffff), intensity: dark ? 0.62 : 0.58 },
          { inclination: 100, azimuth: 150, color: Color(dark ? 0xdfe8ff : 0xfff4e0), intensity: 0.16 },
        ],
        ambientColor: Color(0xffffff),
        ambientIntensity: dark ? 0.42 : 0.5,
        highlightColor: Color(p.highlight),
        selectColor: Color(p.highlight),
        highlightStrength: 0.45,
        selectStrength: 0.45,
        markerPriority: 1,
      },
      marking: { ...this.canvas3d.props.marking, enabled: true, highlightEdgeColor: Color(p.highlight), selectEdgeColor: Color(p.highlight), edgeScale: 1.5, highlightEdgeStrength: 1, ghostEdgeStrength: 0.25, innerEdgeFactor: 1.5 },
      postprocessing: {
        ...post,
        enabled: true,
        occlusion: this.moving && !this.occlusionWhileMoving ? { name: "off", params: {} } : this.occlusion(0.5),
        outline: { name: "on", params: { scale: 1, threshold: 0.33, color: Color(p.outline), includeTransparent: true } },
        shadow: { name: "off", params: {} },
        antialiasing: { name: "smaa", params: { edgeThreshold: 0.1, maxSearchSteps: 16 } },
      } as never,
      trackball: {
        ...this.canvas3d.props.trackball,
        // inertia: the view keeps turning for a moment after the pointer lets go
        staticMoving: reducedMotion(),
        dynamicDampingFactor: 0.2,
        rotateSpeed: 4,
        zoomSpeed: 1.6,
        animate: { name: "off", params: {} },
        autoAdjustMinMaxDistance: { name: "off", params: {} },
        minDistance: MIN_DISTANCE,
        maxDistance: 2000,
      } as never,
    });
  }

  /** Ambient occlusion. Half resolution is indistinguishable from full here (the result is
   *  blurred anyway) and gives an integrated GPU fewer pixels to shade; a PNG export uses full. */
  private occlusion(resolutionScale: number) {
    const dark = this.state.theme !== "light";
    return { name: "on", params: { samples: 32, multiScale: { name: "off", params: {} }, radius: 5, bias: 0.8, blurKernelSize: 15, blurDepthBias: 0.5, resolutionScale, color: Color(dark ? 0x000000 : 0x1a2226), transparentThreshold: 0.4 } };
  }

  /** Something on screen is changing: draw single-sampled until it has rested for REST_MS. */
  private touch() {
    this.wake();
    this.movingUntil = performance.now() + REST_MS;
    if (this.moving) return;
    this.moving = true;
    this.slowFrames = 0;
    this.applyQuality();
  }

  private applyQuality() {
    const props = this.canvas3d.props;
    const occlusion = this.moving && !this.occlusionWhileMoving ? { name: "off", params: {} } : this.occlusion(0.5);
    this.canvas3d.setProps({ multiSample: { ...props.multiSample, mode: this.moving ? "off" : "temporal" }, postprocessing: { ...props.postprocessing, occlusion } as never });
  }

  // ---- structure ---------------------------------------------------------------------------------

  setStructure(structure: MolStructure): Promise<void> {
    const job = this.queue.then(() => this.load(structure));
    this.queue = job.catch(() => undefined);
    return job;
  }

  private async load(structure: MolStructure): Promise<void> {
    if (this.disposed) return;
    // Everything that can fail comes before the old picture is taken down.
    const topology = await buildTopology(structure.pdb, structure.id);
    const blender = structure.frames && structure.frames.length > 0 ? new FrameBlender(topology, structure.frames) : null;
    if (this.disposed) return;
    this.clearLayers();
    // a new structure: the direction its site is looked at from is not that of the old one
    this.lastFrameDir = null;
    this.ligandViewDir = null;
    this.topology = topology;
    this.structure = structure;
    this.structureVersion++;
    this.model = topology.model;
    this.root = topology.root;
    this.blender = blender;
    this.shownFrame = -1;
    this.interactionResidues = [];
    this.hoverKey = null;
    if (this.blender) {
      // The first picture is frame 0, not the coordinates of the PDB text.
      this.wantedFrame = 0;
      this.moveTo(0);
    }
    await this.sync();
    if (this.disposed) return;
    this.canvas3d.commit(true);
    const home = this.frameAll();
    this.homeCamera = home;
    this.jump(home, 0);
    this.rebuildLabels();
    this.applyHighlight();
    await this.painted();
  }

  /** Resolves when Mol* has drawn a frame from now on. A hidden tab draws nothing: the timer keeps
   *  setStructure from hanging there. */
  private painted(): Promise<void> {
    return new Promise<void>((resolve) => {
      let armed = false;
      const done = () => {
        clearTimeout(timer);
        subscription.unsubscribe();
        resolve();
      };
      const timer = setTimeout(done, 1500);
      // didDraw replays its last value to a new subscriber: only a later one counts.
      const subscription = this.canvas3d.didDraw.subscribe(() => {
        if (armed) done();
      });
      armed = true;
      this.requestDraw();
    });
  }

  private clearLayers() {
    for (const layer of this.layers.values()) {
      this.canvas3d.remove(layer.repr);
      layer.repr.destroy();
    }
    this.layers.clear();
  }

  // ---- state -------------------------------------------------------------------------------------

  setState(patch: Partial<MolViewState>): void {
    if (this.disposed) return;
    const before = this.state;
    const next: MolViewState = { ...before, ...patch };
    if (patch.protein) next.protein = { ...before.protein, ...patch.protein };
    if (patch.ligand) next.ligand = { ...before.ligand, ...patch.ligand };
    this.state = next;

    if (next.theme !== before.theme) {
      this.applyCanvasProps();
      this.styleLabels();
    }
    // The cheap paths: no geometry is touched.
    if (patch.groupOpacity) this.applyOpacity();
    if ("highlight" in patch && next.highlight !== before.highlight) this.applyHighlight();
    if (patch.labels) this.rebuildLabels();
    if (patch.protein && (next.protein.opacity ?? 1) !== (before.protein.opacity ?? 1)) this.applyOpacity();
    if (patch.spin !== undefined) {
      if (next.spin && !before.spin) {
        this.spinTurned = 0;
        this.spinCarry = 0;
      }
      this.requestDraw();
    }
    this.wake();

    const rebuild = next.theme !== before.theme || patch.protein !== undefined || patch.ligand !== undefined || patch.sticksFor !== undefined || patch.showInteractions !== undefined || patch.showPocketSurface !== undefined;
    if (rebuild) this.scheduleSync();
  }

  private scheduleSync() {
    if (this.syncPending || !this.topology) return;
    this.syncPending = true;
    this.queue = this.queue
      .then(() => {
        this.syncPending = false;
        return this.sync();
      })
      .catch((error) => console.error("[mol-molstar] update failed", error));
  }

  /** Bring every layer in line with the state. Layers whose inputs did not change are left alone. */
  private async sync(): Promise<void> {
    const { topology, root } = this;
    if (!topology || !root || this.disposed) return;
    const { state } = this;
    const p = this.colors;
    const version = this.structureVersion;
    const themeTag = state.theme;

    // protein
    const proteinStructure = () => subStructure(root, (atom) => topology.residueKind[topology.atomResidue[atom]] === KIND_PROTEIN);
    const uniform = parseCssColor(state.protein.uniformColor, p.neutral);
    const style = PROTEIN_STYLE[state.protein.repr] ?? PROTEIN_STYLE.cartoon;
    await this.layer("protein", {
      provider: style.provider,
      atoms: `v${version}`,
      style: [state.protein.repr, state.protein.color, uniform, themeTag].join("|"),
      structure: proteinStructure,
      // A trajectory rebuilds this mesh on every animation frame; a still structure can afford
      // twice the segments, which shows in a close-up of the binding site.
      // An index or property ramp runs smoothly along the chain instead of stepping per residue.
      props: { ...style.props, ...(this.blender ? PLAYBACK_TESSELLATION : {}), ...(style.ramp ? { colorMode: state.protein.color === "index" || state.protein.color === "property" ? "interpolate" : "default" } : {}) },
      theme: (structure) => ({
        color: proteinTheme(topology, p, { scheme: state.protein.color, uniform, property: this.structure?.residueProperty, version }),
        size: this.sizeTheme(style.size, structure),
      }),
    });

    // hetero groups
    const carbon = parseCssColor(state.ligand.carbonColor, p.ligandCarbon);
    const ligandStyle = LIGAND_STYLE[state.ligand.repr] ?? LIGAND_STYLE["ball-stick"];
    for (const group of topology.heteroGroups) {
      const anchors = new Set(topology.crossGroupBonds.filter((bond) => bond.owner === group).map((bond) => bond.anchor));
      // the alchemical change is what the scene is about: the group that vanishes and the group that appears are tinted
      const accent = group === GROUP_APPEARS ? p.appears : group === GROUP_VANISHES ? p.vanishes : null;
      const groupCarbon = accent && state.ligand.carbonColor === undefined ? accent.carbon : carbon;
      await this.layer(`hetero:${group}`, {
        provider: ligandStyle.provider,
        atoms: `v${version}`,
        style: [state.ligand.repr, groupCarbon, accent?.hydrogen ?? "", themeTag].join("|"),
        structure: () =>
          subStructure(root, (atom) => {
            const residue = topology.atomResidue[atom];
            return (topology.residueKind[residue] === KIND_HETERO && topology.residueName[residue] === group) || anchors.has(atom);
          }),
        props: ligandStyle.props,
        theme: (structure) => ({ color: elementTheme(topology, p, groupCarbon, `ligand:${group}`, accent ? { H: accent.hydrogen } : undefined), size: this.sizeTheme(ligandStyle.size, structure) }),
      });
    }

    // interactions first: the residues its lines end on join the pocket sticks
    // Interactions are between hetero groups and the protein: without one of the two there is
    // nothing to search (and a water box would be searched molecule by molecule).
    const hasPartners = topology.heteroGroups.length > 0 && topology.residueKind.includes(KIND_PROTEIN);
    if (state.showInteractions && hasPartners) {
      await this.layer("interactions", {
        provider: InteractionsRepresentationProvider,
        atoms: `v${version}`,
        style: themeTag,
        deferred: true,
        structure: () => this.siteStructure(),
        prepare: async (structure) => {
          await InteractionsProvider.attach(propertyContext, structure, INTERACTION_PROPS);
          this.interactionResidues = this.residuesInContact(structure);
          this.setContacts(this.contactsOf(structure));
        },
        props: { visuals: ["inter-unit"], sizeFactor: 0.14, dashCount: 6, dashScale: 0.75, dashCap: true, linkCap: true, includeParent: false, material: { metalness: 0, roughness: 0.6, bumpiness: 0 } },
        theme: (structure) => ({ color: interactionTheme(structure, p), size: this.sizeTheme("uniform", structure) }),
      });
    } else {
      this.dropLayer("interactions");
      this.interactionResidues = [];
      this.setContacts([]);
    }

    // pocket sticks
    const atomistic = state.protein.repr === "sticks" || state.protein.repr === "ball-stick";
    const pocket = this.pocketResidues(true);
    if (pocket.size > 0 && !atomistic) {
      await this.layer("pocket", {
        provider: BallAndStickRepresentationProvider,
        atoms: `v${version}:${[...pocket].sort((a, b) => a - b).join(",")}`,
        style: themeTag,
        structure: () => subStructure(root, (atom) => pocket.has(topology.atomResidue[atom])),
        props: { ...STICK_PROPS, sizeFactor: 0.11, sizeAspectRatio: 1, material: { metalness: 0, roughness: 0.7, bumpiness: 0 } },
        theme: (structure) => ({ color: elementTheme(topology, p, p.neutral, "pocket"), size: this.sizeTheme("uniform", structure) }),
      });
    } else this.dropLayer("pocket");

    // pocket surface
    const surfaceResidues = this.pocketResidues(false);
    if (state.showPocketSurface && surfaceResidues.size > 0) {
      // Not a shell around the whole pocket (the ligand would sit in fog): only the atoms of the
      // pocket that line the site, so the surface is the wall the ligand lies against, and it is
      // coloured by element (grey carbon, blue nitrogen, red oxygen, yellow sulfur).
      const lining = this.liningAtoms(surfaceResidues);
      await this.layer("surface", {
        provider: MolecularSurfaceRepresentationProvider,
        atoms: `v${version}:${[...surfaceResidues].sort((a, b) => a - b).join(",")}:${lining.size}`,
        style: themeTag,
        deferred: true,
        structure: () => subStructure(root, (atom) => lining.has(atom)),
        props: { alpha: 0.5, xrayShaded: false, quality: "custom", resolution: 0.45, probeRadius: 1.4, probePositions: 36, doubleSided: true, ignoreHydrogens: true, solidInterior: false, material: { metalness: 0, roughness: 0.9, bumpiness: 0 } },
        theme: (structure) => ({ color: elementTheme(topology, p, p.pocketSurface, "surface"), size: this.sizeTheme("physical", structure) }),
      });
    } else this.dropLayer("surface");

    this.applyOpacity();
    this.applyHighlight();
    this.requestDraw();
    this.warming = true;
    this.warmingSince = performance.now();
  }

  /**
   * Mol* compiles the shader programs of a pass when the pass is first drawn, and waits for them:
   * the first hover over a binding site (the pick pass of a dozen representations) would otherwise
   * wait for that compilation. Linking them here, right after the layers exist, lets the driver
   * compile in the background; each tick then takes over the programs that are ready, at most
   * 16 ms' worth.
   */
  private warmPrograms() {
    try {
      if (this.canvas3d.webgl.resources.finalizePrograms(WARM_VARIANTS as never, false) || performance.now() - this.warmingSince > WARM_LIMIT_MS) this.warming = false;
    } catch {
      // a lost context: the pass compiles on first use, as it did before
      this.warming = false;
    }
  }

  private sizeTheme(kind: "uniform" | "physical", structure: Structure): SizeTheme<any> {
    return this.reprContext.sizeThemeRegistry.create(kind, { structure }, kind === "uniform" ? { value: 1 } : { scale: 1 });
  }

  private async layer(
    name: string,
    spec: {
      provider: AnyProvider;
      atoms: string;
      style: string;
      deferred?: boolean;
      structure: () => Structure;
      prepare?: (structure: Structure) => Promise<void>;
      props: Record<string, unknown>;
      theme: (structure: Structure) => Theme;
    },
  ): Promise<void> {
    let layer = this.layers.get(name);
    if (layer && layer.provider !== spec.provider) {
      this.dropLayer(name);
      layer = undefined;
    }
    if (layer && layer.stale) {
      // A layer that sat out a stretch of playback is rebuilt from nothing: its representation
      // still holds the coordinates it was built from, in arrays that were written over since.
      this.dropLayer(name);
      layer = undefined;
    }
    if (layer && layer.atoms === spec.atoms && layer.style === spec.style) return;
    // A layer with the same atoms keeps its structure: showFrame has already moved it to the
    // coordinates on screen.
    const structure = layer && layer.atoms === spec.atoms ? layer.structure : spec.structure();
    if (structure.elementCount === 0) {
      this.dropLayer(name);
      return;
    }
    await spec.prepare?.(structure);
    const repr = layer?.repr ?? spec.provider.factory(this.reprContext, spec.provider.getParams);
    repr.setTheme(spec.theme(structure));
    const props = layer ? spec.props : { ...spec.provider.defaultValues, ...spec.props };
    await repr.createOrUpdate(props, structure).run();
    if (this.disposed) {
      repr.destroy();
      return;
    }
    if (!layer) {
      this.canvas3d.add(repr);
      this.layers.set(name, { name, provider: spec.provider, repr, structure, atoms: spec.atoms, style: spec.style, deferred: !!spec.deferred, stale: false });
    } else {
      layer.structure = structure;
      layer.atoms = spec.atoms;
      layer.style = spec.style;
      layer.stale = false;
      this.canvas3d.update(repr, true);
    }
  }

  private dropLayer(name: string) {
    const layer = this.layers.get(name);
    if (!layer) return;
    this.canvas3d.remove(layer.repr);
    layer.repr.destroy();
    this.layers.delete(name);
  }

  /** Residue indices of `sticksFor`, optionally with the residues interaction lines end on. */
  private pocketResidues(withInteracting: boolean): Set<number> {
    const { topology } = this;
    const out = new Set<number>();
    if (!topology) return out;
    for (const key of this.state.sticksFor) {
      for (const residue of topology.keyToResidues.get(key) ?? []) if (topology.residueKind[residue] === KIND_PROTEIN) out.add(residue);
    }
    if (withInteracting) for (const residue of this.interactionResidues) out.add(residue);
    return out;
  }

  /** The hetero groups and every protein residue near them: what interactions are searched in. */
  private siteStructure(): Structure {
    const topology = this.topology!;
    const root = this.root!;
    const { x, y, z } = this.model!.atomicConformation;
    const hetero: number[] = [];
    for (let i = 0; i < topology.atomCount; i++) if (topology.residueKind[topology.atomResidue[i]] === KIND_HETERO) hetero.push(i);
    const near = new Uint8Array(topology.residueCount);
    const cutoff2 = SITE_CUTOFF * SITE_CUTOFF;
    for (let i = 0; i < topology.atomCount; i++) {
      const residue = topology.atomResidue[i];
      if (near[residue] || topology.residueKind[residue] !== KIND_PROTEIN) continue;
      for (const h of hetero) {
        const dx = x[i] - x[h];
        const dy = y[i] - y[h];
        const dz = z[i] - z[h];
        if (dx * dx + dy * dy + dz * dz < cutoff2) {
          near[residue] = 1;
          break;
        }
      }
    }
    return subStructure(root, (atom) => {
      const residue = topology.atomResidue[atom];
      return topology.residueKind[residue] === KIND_HETERO || near[residue] === 1;
    });
  }

  /** Protein residues that take part in a contact with another unit of the site. */
  private residuesInContact(site: Structure): number[] {
    const topology = this.topology!;
    const interactions = InteractionsProvider.get(site).value;
    const out = new Set<number>();
    if (!interactions) return [];
    const collect = (unitId: number, feature: number) => {
      const unit = site.unitMap.get(unitId);
      const features = interactions.unitsFeatures.get(unitId);
      if (!unit || !features) return;
      for (let m = features.offsets[feature]; m < features.offsets[feature + 1]; m++) {
        const residue = topology.atomResidue[unit.elements[features.members[m]]];
        if (topology.residueKind[residue] === KIND_PROTEIN) out.add(residue);
      }
    };
    for (const edge of interactions.contacts.edges) {
      if (edge.props.flag === InteractionFlag.Filtered) continue;
      collect(edge.unitA, edge.indexA);
      collect(edge.unitB, edge.indexB);
    }
    return [...out];
  }

  /**
   * The contacts the interaction lines draw, as a list: what kind, between which atom of the
   * ligand and which atom of which residue, how far apart. From the same edges residuesInContact
   * walks, so the list and the dashes cannot disagree; each contact once.
   */
  private contactsOf(site: Structure): MolContact[] {
    const topology = this.topology!;
    const interactions = InteractionsProvider.get(site).value;
    if (!interactions || !this.model) return [];
    const { x, y, z } = this.model.atomicConformation;
    const atomsOf = (unitId: number, feature: number): number[] => {
      const unit = site.unitMap.get(unitId);
      const features = interactions.unitsFeatures.get(unitId);
      if (!unit || !features) return [];
      const out: number[] = [];
      for (let m = features.offsets[feature]; m < features.offsets[feature + 1]; m++) out.push(unit.elements[features.members[m]]);
      return out;
    };
    const seen = new Set<string>();
    const out: MolContact[] = [];
    for (const edge of interactions.contacts.edges) {
      if (edge.props.flag === InteractionFlag.Filtered) continue;
      const [a, b] = [atomsOf(edge.unitA, edge.indexA), atomsOf(edge.unitB, edge.indexB)];
      if (!a.length || !b.length) continue;
      const hetero = (atoms: number[]) => topology.residueKind[topology.atomResidue[atoms[0]]] === KIND_HETERO;
      // one side is the ligand, the other the protein; anything else is not a contact of the site
      const [ligand, protein] = hetero(a) && !hetero(b) ? [a, b] : hetero(b) && !hetero(a) ? [b, a] : [null, null];
      if (!ligand || !protein || topology.residueKind[topology.atomResidue[protein[0]]] !== KIND_PROTEIN) continue;
      // the closest pair of atoms of the two features: for a hydrogen bond, donor and acceptor
      let best: [number, number, number] = [ligand[0], protein[0], Infinity];
      for (const i of ligand) {
        for (const j of protein) {
          const d = Math.hypot(x[i] - x[j], y[i] - y[j], z[i] - z[j]);
          if (d < best[2]) best = [i, j, d];
        }
      }
      const kind = KIND_OF_TYPE[edge.props.type] ?? "other";
      const residue = topology.atomResidue[best[1]];
      const key = `${kind}|${[...ligand].sort((p, q) => p - q).join(",")}|${[...protein].sort((p, q) => p - q).join(",")}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.push({
        kind,
        ligandAtom: topology.atomName[best[0]],
        ligandElement: topology.atomElement[best[0]],
        ligandGroup: topology.residueName[topology.atomResidue[best[0]]],
        residueKey: topology.residueKey[residue],
        resname: topology.residueName[residue],
        resid: topology.residueId[residue],
        chain: topology.residueChain[residue],
        atomName: topology.atomName[best[1]],
        distanceA: best[2],
      });
    }
    return out.sort((p, q) => p.kind.localeCompare(q.kind) || p.distanceA - q.distanceA);
  }

  private setContacts(contacts: MolContact[]) {
    const same = contacts.length === this.contactList.length && contacts.every((c, i) => c.kind === this.contactList[i].kind && c.residueKey === this.contactList[i].residueKey && c.ligandAtom === this.contactList[i].ligandAtom && c.atomName === this.contactList[i].atomName && Math.abs(c.distanceA - this.contactList[i].distanceA) < 1e-3);
    this.contactList = contacts;
    if (!same) for (const listener of this.contactListeners) listener(contacts);
  }

  contacts(): MolContact[] {
    return this.contactList;
  }

  onContacts(listener: (contacts: MolContact[]) => void): () => void {
    this.contactListeners.add(listener);
    return () => {
      this.contactListeners.delete(listener);
    };
  }

  /**
   * Atoms of the given residues within LINING_CUTOFF of a hetero atom, on the far side of the
   * ligand as it is looked at when the site is framed: the wall the ligand lies against. The
   * near wall is left out, so the surface stands behind the ligand and never as fog in front of it.
   */
  private liningAtoms(residues: Set<number>): Set<number> {
    const topology = this.topology!;
    const { x, y, z } = this.model!.atomicConformation;
    const hetero: number[] = [];
    for (let i = 0; i < topology.atomCount; i++) if (topology.residueKind[topology.atomResidue[i]] === KIND_HETERO) hetero.push(i);
    const out = new Set<number>();
    const cutoff2 = LINING_CUTOFF * LINING_CUTOFF;
    // the viewing direction of the framed site (computed now when the site has not been framed yet)
    if (!this.ligandViewDir && hetero.length > 0) this.focusCamera({ ligand: true });
    const dir = this.ligandViewDir;
    const centre = [0, 0, 0];
    for (const h of hetero) {
      centre[0] += x[h] / hetero.length;
      centre[1] += y[h] / hetero.length;
      centre[2] += z[h] / hetero.length;
    }
    for (let i = 0; i < topology.atomCount; i++) {
      if (!residues.has(topology.atomResidue[i])) continue;
      // in front of the ligand (towards the camera of the framed site) by more than LINING_FRONT: not part of the wall behind it
      if (dir && (x[i] - centre[0]) * dir[0] + (y[i] - centre[1]) * dir[1] + (z[i] - centre[2]) * dir[2] < -LINING_FRONT) continue;
      for (const h of hetero) {
        if ((x[i] - x[h]) ** 2 + (y[i] - y[h]) ** 2 + (z[i] - z[h]) ** 2 < cutoff2) {
          out.add(i);
          break;
        }
      }
    }
    return out;
  }

  /** groupOpacity and protein.opacity: one uniform per representation, no geometry. */
  private applyOpacity() {
    let visibilityChanged = false;
    for (const layer of this.layers.values()) {
      let alpha = 1;
      if (layer.name.startsWith("hetero:")) alpha = clamp01(this.state.groupOpacity[layer.name.slice(7)] ?? 1);
      else if (layer.name === "protein") alpha = clamp01(this.state.protein.opacity ?? 1);
      else continue;
      const visible = alpha > 0.004;
      if (layer.repr.state.visible !== visible) visibilityChanged = true;
      if (layer.repr.state.alphaFactor === alpha && layer.repr.state.visible === visible) continue;
      layer.repr.setState({ alphaFactor: alpha, visible, pickable: alpha > 0.25 });
      this.canvas3d.update(layer.repr, true);
      this.touch();
    }
    if (visibilityChanged) this.canvas3d.syncVisibility();
    this.requestDraw();
  }

  // ---- trajectory --------------------------------------------------------------------------------

  setFrame(t: number): void {
    if (this.disposed || !this.blender || !Number.isFinite(t)) return;
    this.wake();
    this.wantedFrame = t;
    if (this.framePending) return;
    this.framePending = true;
    // Through the queue, so a frame never lands in the middle of a rebuild; when nothing else is
    // running this is a microtask, i.e. still inside the caller's animation frame.
    this.queue = this.queue
      .then(() => {
        this.framePending = false;
        return this.showFrame(this.wantedFrame);
      })
      .catch((error) => console.error("[mol-molstar] frame update failed", error));
  }

  /** New coordinates for the root; the layers are not touched. */
  private moveTo(t: number) {
    const { blender, topology } = this;
    if (!blender || !topology) return;
    const model = blender.at(t);
    const root = (this.root ?? topology.root).remapModel(model);
    carrySecondaryStructure(topology.root, root);
    this.model = model;
    this.root = root;
    this.shownFrame = t;
  }

  private async showFrame(t: number): Promise<void> {
    if (this.disposed || !this.blender || t === this.shownFrame) return;
    this.touch();
    this.moveTo(t);
    const model = this.model!;
    const root = this.root!;
    const updates: Promise<void>[] = [];
    let deferred = false;
    for (const layer of this.layers.values()) {
      layer.structure = remapStructure(layer.structure, model, root);
      if (layer.deferred) {
        // Contacts and surfaces are recomputed when the playhead rests; until then they are hidden
        // rather than left behind at the old coordinates.
        deferred = true;
        layer.stale = true;
        if (layer.repr.state.visible) layer.repr.setState({ visible: false });
        continue;
      }
      updates.push(layer.repr.createOrUpdate({}, layer.structure).run());
    }
    await Promise.all(updates);
    if (this.highlightPending) this.applyHighlight();
    if (deferred) {
      this.canvas3d.syncVisibility();
      clearTimeout(this.settleTimer);
      this.settleTimer = window.setTimeout(() => this.settle(), SETTLE_MS);
    }
  }

  /** Rebuild the layers that were skipped during playback. */
  private settle() {
    if (this.disposed) return;
    this.queue = this.queue
      .then(async () => {
        await this.sync();
        for (const layer of this.layers.values()) if (layer.deferred && !layer.repr.state.visible) layer.repr.setState({ visible: true });
        this.canvas3d.syncVisibility();
      })
      .catch((error) => console.error("[mol-molstar] update failed", error));
  }

  // ---- camera ------------------------------------------------------------------------------------

  getCamera(): MolCamera {
    const s = this.canvas3d.camera.getSnapshot();
    // Fog and clipping flags belong to the theme of a view, not to a camera two views share.
    return { position: [...s.position], up: [...s.up], target: [...s.target], radius: s.radius, radiusMax: s.radiusMax };
  }

  setCamera(camera: MolCamera, animateMs = 0): void {
    if (this.disposed) return;
    this.jump(camera, animateMs);
  }

  private jump(camera: MolCamera, animateMs: number) {
    const vec = (value: unknown): Vec3 | undefined => (Array.isArray(value) && value.length === 3 && value.every((v) => Number.isFinite(v)) ? Vec3.create(value[0], value[1], value[2]) : undefined);
    const position = vec(camera.position);
    const target = vec(camera.target);
    const up = vec(camera.up);
    if (!position || !target || !up) return;
    const snapshot: Record<string, unknown> = { position, target, up };
    for (const key of ["radius", "radiusMax"] as const) if (typeof camera[key] === "number" && Number.isFinite(camera[key]) && (camera[key] as number) > 0) snapshot[key] = camera[key];
    if (reducedMotion()) animateMs = 0;
    // Changes made here are not the user's: keep them from echoing back through onCameraChange.
    this.suppressCameraUntil = performance.now() + animateMs + 80;
    this.wake(animateMs);
    this.canvas3d.camera.setState(snapshot, animateMs);
    this.requestDraw();
  }

  onCameraChange(listener: (camera: MolCamera) => void): () => void {
    this.cameraListeners.add(listener);
    return () => {
      this.cameraListeners.delete(listener);
    };
  }

  focus(target: { all?: boolean; ligand?: boolean; residues?: string[] }, animateMs = 0): void {
    const camera = this.focusCamera(target);
    if (camera) this.jump(camera, animateMs);
  }

  private focusCamera(target: { all?: boolean; ligand?: boolean; residues?: string[] }): MolCamera | null {
    const { topology, model } = this;
    if (!topology || !model) return null;
    if (target.ligand && topology.heteroGroups.length > 0) {
      const camera = this.frameAtoms((atom) => topology.residueKind[topology.atomResidue[atom]] === KIND_HETERO, 8, true);
      // the direction the ligand is looked at from: the pocket surface is drawn on its far side only
      this.ligandViewDir = this.lastFrameDir;
      return camera;
    }
    if (target.residues && target.residues.length > 0) {
      const wanted = new Set<number>();
      for (const key of target.residues) for (const residue of topology.keyToResidues.get(key) ?? []) wanted.add(residue);
      if (wanted.size > 0) return this.frameAtoms((atom) => wanted.has(topology.atomResidue[atom]), 9, true);
    }
    return this.frameAll();
  }

  /**
   * The whole structure, seen along its thinnest dimension with its longest one horizontal.
   *
   * A ligand on its own that carries the two alchemical groups is the one structure whose thinnest
   * dimension has a wrong side: looked at from it, an atom of the common core can stand exactly in
   * front of the atom that vanishes or of the group that appears, and the change the view is about
   * cannot be seen at any lambda. So for that structure both sides are tried, each also tilted about
   * the long axis (LIGAND_TILTS). A view is clear when the core covers none of the atoms that stand
   * for the change (hiddenShare); of the clear views the least tilted one is taken, the pinned side
   * before the other, so a ligand whose flat side shows the change keeps its flat side. Where no
   * view is clear, the one that hides least.
   */
  private frameAll(): MolCamera {
    const { topology, model } = this;
    const camera = this.canvas3d.camera;
    if (!topology || !model) return this.getCamera();
    const { x, y, z } = model.atomicConformation;
    const positions: number[] = [];
    for (let r = 0; r < topology.residueCount; r++) {
      if (topology.residueKind[r] !== KIND_PROTEIN) continue;
      const a = topology.residueAnchor[r];
      positions.push(x[a], y[a], z[a]);
    }
    if (positions.length < 9) for (let i = 0; i < topology.atomCount; i++) positions.push(x[i], y[i], z[i]);
    const center = Vec3.create(0, 0, 0);
    for (let i = 0; i < positions.length; i += 3) Vec3.add(center, center, Vec3.create(positions[i], positions[i + 1], positions[i + 2]));
    Vec3.scale(center, center, 3 / positions.length);
    let radius = 0;
    for (let i = 0; i < topology.atomCount; i++) radius = Math.max(radius, Math.hypot(x[i] - center[0], y[i] - center[1], z[i] - center[2]));
    radius = Math.max(4, radius + 2);
    let dir = Vec3.create(0, 0, -1);
    let up = Vec3.create(0, 1, 0);
    const aspect = this.wrapper.clientWidth / Math.max(1, this.wrapper.clientHeight);
    const tan = Math.tan(camera.state.fov / 2);
    /** Where the camera stands to look along `d` with `u` up: the distance at which every atom is inside the picture, with a margin for the ribbons. */
    const stand = (d: Vec3, u: Vec3): Vec3 => {
      const right = Vec3.normalize(Vec3(), Vec3.cross(Vec3(), d, u));
      let distance = 0;
      for (let i = 0; i < topology.atomCount; i++) {
        const dx = x[i] - center[0];
        const dy = y[i] - center[1];
        const dz = z[i] - center[2];
        const towards = -(dx * d[0] + dy * d[1] + dz * d[2]);
        const across = Math.abs(dx * right[0] + dy * right[1] + dz * right[2]) + 2.5;
        const along = Math.abs(dx * u[0] + dy * u[1] + dz * u[2]) + 2.5;
        distance = Math.max(distance, towards + across / (tan * Math.max(aspect, 1e-3)), towards + along / tan);
      }
      return Vec3.scaleAndAdd(Vec3(), center, d, -Math.max(distance * 1.04, 8));
    };
    if (positions.length >= 9) {
      const axes = PrincipalAxes.ofPositions(positions).boxAxes;
      // dirA is the longest box axis, dirC the shortest: look along the shortest and lay the
      // longest along the longer side of the view. The signs of principal axes are arbitrary:
      // pin them so that the same structure always gets the same view.
      const long = Vec3.normalize(Vec3(), axes.dirA);
      const upFor = (d: Vec3): Vec3 => {
        const u = aspect >= 1 ? Vec3.normalize(Vec3(), Vec3.cross(Vec3(), long, d)) : Vec3.normalize(Vec3(), Vec3.scaleAndAdd(Vec3(), long, d, -Vec3.dot(long, d)));
        if (u[1] < 0) Vec3.negate(u, u);
        return u;
      };
      dir = Vec3.normalize(Vec3(), axes.dirC);
      if (dir[2] > 0 || (dir[2] === 0 && dir[1] > 0)) Vec3.negate(dir, dir);
      up = upFor(dir);
      const alchemical = topology.residueKind.includes(KIND_PROTEIN) ? null : this.alchemicalAtoms();
      if (alchemical) {
        const views: { d: Vec3; u: Vec3; hidden: number; clear: boolean; tilt: number; flipped: boolean }[] = [];
        for (const flipped of [false, true]) {
          for (const tilt of LIGAND_TILTS) {
            const d = Vec3.clone(dir);
            if (flipped) Vec3.negate(d, d);
            if (tilt) rotateAbout(d, long, (tilt * Math.PI) / 180);
            const u = upFor(d);
            views.push({ d, u, ...this.hiddenShare(stand(d, u), alchemical), tilt: Math.abs(tilt), flipped });
          }
        }
        const clear = views.filter((view) => view.clear);
        const least = Math.min(...views.map((view) => view.hidden));
        // LIGAND_TILTS lists a tilt before its mirror image, and the pinned side comes first: a stable sort keeps that order among equals
        const chosen = (clear.length ? clear : views.filter((view) => view.hidden <= least + COVER_TIE)).sort((a, b) => a.tilt - b.tilt || Number(a.flipped) - Number(b.flipped))[0];
        dir = chosen.d;
        up = chosen.u;
      }
    }
    const position = stand(dir, up);
    // The clip sphere reaches well behind the structure, so the fog dims the far side instead of
    // swallowing it.
    return { position: [...position], up: [...up], target: [...center], radius: radius * 1.6, radiusMax: radius * 1.6 };
  }

  /** The atoms of the two alchemical groups (those that vanish, those that appear) and of the rest of the hetero atoms; null when the structure has neither group. */
  private alchemicalAtoms(): { groups: number[][]; core: number[] } | null {
    const { topology } = this;
    if (!topology) return null;
    const [vanishes, appears, core]: number[][] = [[], [], []];
    for (let i = 0; i < topology.atomCount; i++) {
      const residue = topology.atomResidue[i];
      if (topology.residueKind[residue] !== KIND_HETERO) continue;
      const name = topology.residueName[residue];
      (name === GROUP_VANISHES ? vanishes : name === GROUP_APPEARS ? appears : core).push(i);
    }
    const groups = [vanishes, appears].filter((atoms) => atoms.length > 0);
    return groups.length ? { groups, core } : null;
  }

  /**
   * How much of an atom the atoms in front of it hide, seen from `eye`: 0 when none of `others`
   * comes within COVER_FAR of its line of sight on the near side, 1 when one comes within COVER_NEAR.
   */
  private coverOf(atom: number, eye: ArrayLike<number>, others: number[]): number {
    const { model } = this;
    if (!model) return 0;
    const { x, y, z } = model.atomicConformation;
    const [dx, dy, dz] = [x[atom] - eye[0], y[atom] - eye[1], z[atom] - eye[2]];
    const depth2 = dx * dx + dy * dy + dz * dz;
    if (!(depth2 > 0)) return 0;
    let worst = 0;
    for (const other of others) {
      if (other === atom) continue;
      const [vx, vy, vz] = [x[other] - eye[0], y[other] - eye[1], z[other] - eye[2]];
      const along = (vx * dx + vy * dy + vz * dz) / depth2;
      // behind the camera, or not nearer to it than the atom itself
      if (along <= 0 || along >= 1) continue;
      const across = Math.sqrt(Math.max(0, vx * vx + vy * vy + vz * vz - along * along * depth2));
      worst = Math.max(worst, clamp01((COVER_FAR - across) / (COVER_FAR - COVER_NEAR)));
    }
    return worst;
  }

  /**
   * What a view from `eye` hides of the alchemical change. Each group is judged as it stands at
   * its own end state, against the common core: the other group is invisible then, and an atom
   * behind one of its own group is still the group on show (a methyl carbon behind one of its
   * hydrogens). `hidden` adds the cover up over the atoms of both groups, a hydrogen of a group
   * with heavy atoms counting less; `clear` says that none of the atoms that stand for the change
   * (the heavy atoms of a group, every atom of a group of hydrogens) is covered.
   */
  private hiddenShare(eye: ArrayLike<number>, alchemical: { groups: number[][]; core: number[] }): { hidden: number; clear: boolean } {
    const { topology } = this;
    if (!topology) return { hidden: 0, clear: true };
    let hidden = 0;
    let clear = true;
    for (const atoms of alchemical.groups) {
      const heavy = atoms.some((atom) => topology.atomElement[atom] !== "H");
      for (const atom of atoms) {
        const stands = !(heavy && topology.atomElement[atom] === "H");
        const cover = this.coverOf(atom, eye, alchemical.core);
        hidden += (stands ? 1 : HYDROGEN_WEIGHT) * cover;
        if (stands && cover >= COVERED) clear = false;
      }
    }
    return { hidden, clear };
  }

  /** Frame some atoms; with `fromOutside` the camera looks at them from the side that faces away
   *  from the bulk of the structure, so a ligand in its pocket is seen through the pocket mouth. */
  private frameAtoms(keep: (atom: number) => boolean, padding: number, fromOutside: boolean): MolCamera | null {
    const { topology, model } = this;
    if (!topology || !model) return null;
    const { x, y, z } = model.atomicConformation;
    const center = Vec3.create(0, 0, 0);
    const bulk = Vec3.create(0, 0, 0);
    let n = 0;
    for (let i = 0; i < topology.atomCount; i++) {
      bulk[0] += x[i];
      bulk[1] += y[i];
      bulk[2] += z[i];
      if (!keep(i)) continue;
      center[0] += x[i];
      center[1] += y[i];
      center[2] += z[i];
      n++;
    }
    if (n === 0) return null;
    Vec3.scale(center, center, 1 / n);
    Vec3.scale(bulk, bulk, 1 / topology.atomCount);
    let extent = 0;
    for (let i = 0; i < topology.atomCount; i++) if (keep(i)) extent = Math.max(extent, Math.hypot(x[i] - center[0], y[i] - center[1], z[i] - center[2]));
    // `radius` is what stays visible around the target (the clip sphere); the camera stands where
    // a smaller sphere, the target and a little air, fills the view. A single residue is shown
    // with its neighbourhood, not as a close-up of one ribbon turn.
    const radius = Math.max(extent + padding, 14);
    const frame = Math.max(extent + 2.5, 9);
    const camera = this.canvas3d.camera;
    if (!fromOutside) {
      const snapshot = camera.getFocus(center, frame);
      return { position: [...snapshot.position!], up: [...snapshot.up!], target: [...snapshot.target!], radius, radiusMax: Math.max(radius, camera.state.radiusMax) };
    }

    // The least occluded side: of 320 directions spread evenly over the sphere, take the one with
    // the fewest other atoms between the target and the near clipping plane. Atoms close to the
    // line of sight count more than atoms at the rim of the picture.
    const column = extent + 1.5;
    const others: number[] = [];
    const weights: number[] = [];
    // An atom that is drawn only as part of a translucent ribbon hides less than one drawn as a
    // stick: it counts with the opacity of the ribbon.
    const atomistic = this.state.protein.repr === "sticks" || this.state.protein.repr === "ball-stick";
    const ribbon = atomistic ? 1 : clamp01(this.state.protein.opacity ?? 1);
    const sticks = this.pocketResidues(true);
    for (let i = 0; i < topology.atomCount; i++) {
      if (keep(i)) continue;
      const dx = x[i] - center[0];
      const dy = y[i] - center[1];
      const dz = z[i] - center[2];
      if (dx * dx + dy * dy + dz * dz < (radius + column) ** 2) {
        others.push(dx, dy, dz);
        const residue = topology.atomResidue[i];
        weights.push(topology.residueKind[residue] === KIND_PROTEIN && !sticks.has(residue) ? ribbon : 1);
      }
    }
    // The polar contacts of the target, as unit vectors: from each of its N or O atoms to every
    // protein N or O within POLAR_CUTOFF. A proxy for the hydrogen bonds that is there when the
    // camera is placed; a contact seen end-on is a stub, one in the plane of the screen is read at
    // full length.
    const polar: number[] = [];
    // both ends of every polar contact: the plane through them is the plane a chemist wants in the screen (the hinge pair of a kinase and the ring that makes it)
    const ends: number[] = [];
    const isPolar = (atom: number) => topology.atomElement[atom] === "N" || topology.atomElement[atom] === "O";
    for (let i = 0; i < topology.atomCount; i++) {
      if (!keep(i) || !isPolar(i) || topology.residueKind[topology.atomResidue[i]] !== KIND_HETERO) continue;
      for (let j = 0; j < topology.atomCount; j++) {
        if (keep(j) || !isPolar(j) || topology.residueKind[topology.atomResidue[j]] !== KIND_PROTEIN) continue;
        const [ux, uy, uz] = [x[j] - x[i], y[j] - y[i], z[j] - z[i]];
        const length = Math.hypot(ux, uy, uz);
        if (length > 1e-3 && length < POLAR_CUTOFF) {
          polar.push(ux / length, uy / length, uz / length);
          ends.push(x[i], y[i], z[i], x[j], y[j], z[j]);
        }
      }
    }
    const normal = planeNormal(ends);
    const toBulk = Vec3.sub(Vec3(), bulk, center);
    const bulkDistance = Vec3.magnitude(toBulk);
    let best = Vec3.create(0, 0, 1);
    let bestScore = Infinity;
    const golden = Math.PI * (3 - Math.sqrt(5));
    const candidates: { cx: number; cy: number; cz: number; score: number; foreshortening: number; facing: number }[] = [];
    for (let k = 0; k < 320; k++) {
      const cz = 1 - (2 * (k + 0.5)) / 320;
      const ring = Math.sqrt(1 - cz * cz);
      const cx = ring * Math.cos(golden * k);
      const cy = ring * Math.sin(golden * k);
      let score = 0;
      for (let j = 0; j < others.length; j += 3) {
        const along = others[j] * cx + others[j + 1] * cy + others[j + 2] * cz;
        if (along <= 0 || along > radius) continue;
        const across = Math.sqrt(Math.max(0, others[j] ** 2 + others[j + 1] ** 2 + others[j + 2] ** 2 - along * along));
        if (across < column) score += weights[j / 3] * (1 - across / column);
      }
      // Between equally open directions, prefer the one that faces away from the bulk.
      if (bulkDistance > 1e-3) score += 0.02 * others.length * 0.01 * (1 + (toBulk[0] * cx + toBulk[1] * cy + toBulk[2] * cz) / bulkDistance);
      // how much of the polar contacts this direction hides by looking along them: 0 = all in the plane of the screen
      let foreshortening = 0;
      for (let j = 0; j < polar.length; j += 3) foreshortening += Math.abs(polar[j] * cx + polar[j + 1] * cy + polar[j + 2] * cz);
      // how squarely this direction faces the plane of the polar contacts: 1 = along its normal
      const facing = normal ? Math.abs(normal[0] * cx + normal[1] * cy + normal[2] * cz) : 0;
      candidates.push({ cx, cy, cz, score, foreshortening, facing });
      if (score < bestScore) {
        bestScore = score;
        best = Vec3.create(cx, cy, cz);
      }
    }
    if (polar.length > 0) {
      // Among the directions that are open enough (OCCLUSION_SLACK), take the one that faces the
      // plane of the polar contacts most squarely: the contacts are then read at full length and the
      // ring that makes them is seen from its face, not from its edge. Where the contacts span no
      // plane (a single one, or all in one line), the one that foreshortens them least; between
      // equals, the more open one.
      const open = candidates.filter((c) => c.score <= bestScore * OCCLUSION_SLACK + 0.5);
      const better = normal
        ? (a: (typeof open)[number], b: (typeof open)[number]) => b.facing > a.facing + 1e-6 || (Math.abs(b.facing - a.facing) <= 1e-6 && b.score < a.score)
        : (a: (typeof open)[number], b: (typeof open)[number]) => b.foreshortening < a.foreshortening - 1e-6 || (Math.abs(b.foreshortening - a.foreshortening) <= 1e-6 && b.score < a.score);
      const chosen = open.reduce((a, b) => (better(a, b) ? b : a));
      best = Vec3.create(chosen.cx, chosen.cy, chosen.cz);
    }
    // The longest dimension of the target lies across the screen.
    const dir = Vec3.negate(Vec3(), best);
    this.lastFrameDir = [dir[0], dir[1], dir[2]];
    let up: Vec3 | undefined;
    const kept: number[] = [];
    for (let i = 0; i < topology.atomCount; i++) if (keep(i)) kept.push(x[i], y[i], z[i]);
    if (kept.length >= 9) {
      const long = Vec3.normalize(Vec3(), PrincipalAxes.ofPositions(kept).boxAxes.dirA);
      const across = Vec3.scaleAndAdd(Vec3(), long, dir, -Vec3.dot(long, dir));
      if (Vec3.magnitude(across) > 0.2) {
        up = Vec3.normalize(Vec3(), Vec3.cross(Vec3(), Vec3.normalize(across, across), dir));
        if (Vec3.dot(up, camera.state.up) < 0) Vec3.negate(up, up);
      }
    }
    const snapshot = up ? camera.getInvariantFocus(center, frame, up, dir) : camera.getFocus(center, frame, undefined, dir);
    return { position: [...snapshot.position!], up: [...snapshot.up!], target: [...snapshot.target!], radius, radiusMax: Math.max(radius, camera.state.radiusMax) };
  }

  // ---- input -------------------------------------------------------------------------------------

  private bindInput() {
    const { wrapper, canvas3d } = this;
    const on = <K extends keyof HTMLElementEventMap>(type: K, handler: (event: HTMLElementEventMap[K]) => void, options?: AddEventListenerOptions) => {
      wrapper.addEventListener(type, handler, options);
      this.cleanups.push(() => wrapper.removeEventListener(type, handler, options));
    };
    const user = () => {
      this.lastUserInput = performance.now();
      this.wake();
    };
    const place = (event: PointerEvent | MouseEvent) => {
      const box = wrapper.getBoundingClientRect();
      this.pointer.x = event.clientX - box.left;
      this.pointer.y = event.clientY - box.top;
    };
    on("pointerdown", (event) => {
      this.pointer.down = true;
      place(event);
      user();
      // the reader takes the view: the spin is over
      if (this.state.spin) this.endSpin();
      // Mol* listens on the canvas and prevents the default, which would also keep the view from
      // taking the keyboard focus.
      if (document.activeElement !== wrapper) wrapper.focus({ preventScroll: true });
    });
    on("pointermove", (event) => {
      this.pointer.inside = true;
      place(event);
      // the hover is picked by Mol*'s loop: a moving pointer keeps the view awake
      this.wake();
      if (this.pointer.down) user();
    });
    const release = () => {
      if (this.pointer.down) user();
      this.pointer.down = false;
    };
    window.addEventListener("pointerup", release);
    window.addEventListener("pointercancel", release);
    this.cleanups.push(() => {
      window.removeEventListener("pointerup", release);
      window.removeEventListener("pointercancel", release);
    });
    on("pointerleave", () => {
      this.pointer.inside = false;
      this.setHover(null);
    });
    on("wheel", user, { passive: true });
    on("contextmenu", (event) => event.preventDefault());
    on("dblclick", (event) => {
      place(event);
      user();
      const hit = this.hitAt(this.pointer.x, this.pointer.y);
      const camera = hit ? this.focusCamera({ residues: [hit.key] }) : this.homeCamera;
      if (camera) {
        this.jump(camera, 260);
        // The user's doing, unlike focus(): linked views should follow.
        this.suppressCameraUntil = 0;
        this.lastUserInput = performance.now() + 260;
      }
    });
    on("keydown", (event) => {
      if (event.target !== wrapper || event.ctrlKey || event.metaKey || event.altKey) return;
      // a host that owns the arrow keys (the scenes of the story) says so on an ancestor of the view
      if (event.key.startsWith("Arrow") && wrapper.closest("[data-mol-arrows='host']")) return;
      this.wake();
      const step = event.shiftKey ? Math.PI / 4 : Math.PI / 18;
      let handled = true;
      if (event.key === "ArrowLeft") this.orbit(-step, 0);
      else if (event.key === "ArrowRight") this.orbit(step, 0);
      else if (event.key === "ArrowUp") this.orbit(0, -step);
      else if (event.key === "ArrowDown") this.orbit(0, step);
      else if (event.key === "+" || event.key === "=") this.dolly(1 / 1.15);
      else if (event.key === "-" || event.key === "_") this.dolly(1.15);
      else if (event.key === "r" || event.key === "R") {
        if (this.homeCamera) {
          this.jump(this.homeCamera, 220);
          this.suppressCameraUntil = 0;
        }
      } else handled = false;
      if (handled) {
        this.lastUserInput = performance.now() + 220;
        event.preventDefault();
        event.stopPropagation();
      }
    });
    // A visible focus ring, drawn inside the view so it is never clipped by a neighbour.
    on("focus", () => {
      if (wrapper.matches(":focus-visible")) wrapper.style.boxShadow = `inset 0 0 0 2px ${hex(this.colors.highlight)}`;
    });
    on("blur", () => {
      wrapper.style.boxShadow = "";
    });

    this.subscriptions.push(
      canvas3d.interaction.hover.subscribe((event) => {
        if (this.pointer.down || !this.pointer.inside) return;
        this.setHover(this.hitFromLoci(event.current.loci));
      }),
      canvas3d.interaction.click.subscribe((event) => {
        if (event.button !== ButtonsType.Flag.Primary) return;
        const hit = this.hitFromLoci(event.current.loci);
        for (const listener of this.pickListeners) listener(hit);
      }),
      canvas3d.didDraw.subscribe(() => {
        this.lastActivity = Math.max(this.lastActivity, performance.now());
        this.highlightPending = false;
        this.placeLabels();
        this.reportCamera();
      }),
    );

    if (typeof ResizeObserver !== "undefined") {
      const observer = new ResizeObserver(() => {
        this.resize();
        this.rebuildLabels();
      });
      observer.observe(wrapper);
      this.cleanups.push(() => observer.disconnect());
    }
  }

  /** Turn the camera about its target: `yaw` about the screen's vertical, `pitch` about its horizontal. */
  private orbit(yaw: number, pitch: number, animateMs = 160) {
    const camera = this.canvas3d.camera;
    const { position, target, up } = camera.state;
    const eye = Vec3.sub(Vec3(), position, target);
    const right = Vec3.normalize(Vec3(), Vec3.cross(Vec3(), up, eye));
    const newEye = Vec3.clone(eye);
    const newUp = Vec3.clone(up);
    if (yaw) {
      rotateAbout(newEye, up, -yaw);
    }
    if (pitch) {
      rotateAbout(newEye, right, pitch);
      rotateAbout(newUp, right, pitch);
    }
    camera.setState({ position: Vec3.add(Vec3(), target, newEye), up: Vec3.normalize(newUp, newUp) }, reducedMotion() ? 0 : animateMs);
    this.requestDraw();
  }

  private dolly(factor: number) {
    const camera = this.canvas3d.camera;
    const { position, target } = camera.state;
    const eye = Vec3.sub(Vec3(), position, target);
    const distance = Math.min(2000, Math.max(MIN_DISTANCE, Vec3.magnitude(eye) * factor));
    Vec3.setMagnitude(eye, eye, distance);
    camera.setState({ position: Vec3.add(Vec3(), target, eye) }, reducedMotion() ? 0 : 160);
    this.requestDraw();
  }

  private tick(dt: number) {
    if (this.disposed) return;
    if (this.warming) this.warmPrograms();
    if (this.moving) {
      if (performance.now() > this.movingUntil) {
        this.moving = false;
        this.applyQuality();
      } else if (this.occlusionWhileMoving && dt > 0) {
        // A slow GPU (or a large HiDPI canvas): motion comes before shading.
        this.slowFrames = dt * 1000 > SLOW_FRAME_MS ? this.slowFrames + 1 : Math.max(0, this.slowFrames - 2);
        if (this.slowFrames > 12) {
          this.occlusionWhileMoving = false;
          this.applyQuality();
        }
      }
    }
    if (this.cameraReportOwed && !this.pointer.down && performance.now() - this.lastCameraMove > 120) {
      // The gesture is over. Its last crawl stayed below the reporting threshold, so linked views
      // now get the exact camera it came to rest at.
      this.cameraReportOwed = false;
      if (performance.now() >= this.suppressCameraUntil) {
        const camera = this.getCamera();
        for (const listener of this.cameraListeners) listener(camera);
      }
    }
    const spinning = this.state.spin && !this.pointer.down && this.topology !== null && !reducedMotion();
    if (spinning && dt > 0) {
      // Not the user's doing: two linked views each spin by the same clock instead of chasing
      // each other through onCameraChange. One step per SPIN_STEP, one turn, then it is over.
      this.spinCarry += dt;
      if (this.spinCarry >= SPIN_STEP) {
        const before = this.suppressCameraUntil;
        this.suppressCameraUntil = Math.max(before, performance.now() + 80);
        const angle = Math.min(SPIN_RATE * this.spinCarry, SPIN_TURN - this.spinTurned);
        this.orbit(angle, 0, 0);
        this.spinTurned += angle;
        this.spinCarry = 0;
        if (this.spinTurned >= SPIN_TURN - 1e-6) this.endSpin();
      }
    } else if (this.state.spin && reducedMotion()) this.endSpin();
    // Nothing left to do: stop the loop. Whatever changes the picture next wakes the view again.
    const now = performance.now();
    const busy = this.moving || this.warming || this.cameraReportOwed || this.pointer.down || this.framePending || this.syncPending || this.canvas3d.camera.transition.inTransition || (this.state.spin && spinning);
    if (!busy && now - this.lastActivity > IDLE_MS) this.sleep();
  }

  /** The spin is over (one turn, or the reader took the view): the state says so, and whoever ticked the box is told. */
  private endSpin() {
    if (!this.state.spin) return;
    this.state = { ...this.state, spin: false };
    this.spinTurned = 0;
    this.spinCarry = 0;
    for (const listener of this.spinListeners) listener();
  }

  onSpinEnd(listener: () => void): () => void {
    this.spinListeners.add(listener);
    return () => {
      this.spinListeners.delete(listener);
    };
  }

  /** Called after every draw: has the camera moved, and was it the user who moved it? */
  private reportCamera() {
    const now = performance.now();
    const s = this.canvas3d.camera.state;
    const { cameraNow: current, cameraDrawn: drawn, cameraSeen: seen } = this;
    current.set(s.position, 0);
    current.set(s.target, 3);
    current.set(s.up, 6);
    current[9] = s.radius;
    let moved = false;
    let far = false;
    for (let i = 0; i < 10; i++) {
      if (current[i] !== drawn[i]) moved = true;
      // a hundredth of an angstrom, or 1e-4 for the components of the unit vector `up`: the last
      // crawl of the inertia is not worth an event per frame
      if (Math.abs(current[i] - seen[i]) > (i >= 6 && i < 9 ? 1e-4 : 5e-3)) far = true;
    }
    drawn.set(current);
    if (moved) this.lastCameraMove = now;
    if (!far) return;
    seen.set(current);
    this.touch();
    if (now < this.suppressCameraUntil) return;
    // Inertia keeps the camera moving after the last event of the user: a change that follows a
    // reported one without a pause belongs to the same gesture.
    if (!this.pointer.down && now - this.lastUserInput > 900 && now - this.lastCameraReport > 250) return;
    this.lastCameraReport = now;
    this.cameraReportOwed = true;
    const camera = this.getCamera();
    for (const listener of this.cameraListeners) listener(camera);
  }

  // ---- picking and highlight ---------------------------------------------------------------------

  onHover(listener: (hit: MolHit | null) => void): () => void {
    this.hoverListeners.add(listener);
    return () => {
      this.hoverListeners.delete(listener);
    };
  }

  onPick(listener: (hit: MolHit | null) => void): () => void {
    this.pickListeners.add(listener);
    return () => {
      this.pickListeners.delete(listener);
    };
  }

  private hitAt(x: number, y: number): MolHit | null {
    const scale = this.canvas.width / Math.max(1, this.wrapper.clientWidth);
    const pick = this.canvas3d.identify([x * scale, y * scale] as never);
    if (!pick) return null;
    return this.hitFromLoci(this.canvas3d.getLoci(pick.id).loci);
  }

  private hitFromLoci(loci: Loci): MolHit | null {
    const { topology } = this;
    if (!topology) return null;
    let atom = -1;
    if (StructureElement.Loci.is(loci)) {
      const first = loci.elements[0];
      if (first && OrderedSet.size(first.indices) > 0) atom = first.unit.elements[OrderedSet.getAt(first.indices, 0)];
    } else if (Bond.isLoci(loci)) {
      const bond = loci.bonds[0];
      if (bond) atom = bond.aUnit.elements[bond.aIndex];
    }
    if (atom < 0 || atom >= topology.atomCount) return null;
    const residue = topology.atomResidue[atom];
    return {
      key: topology.residueKey[residue],
      resname: topology.residueName[residue],
      resid: topology.residueId[residue],
      chain: topology.residueChain[residue],
      atomName: topology.atomName[atom],
      element: topology.atomElement[atom],
      hetero: topology.residueKind[residue] !== KIND_PROTEIN,
      x: this.pointer.x,
      y: this.pointer.y,
    };
  }

  private setHover(hit: MolHit | null) {
    const key = hit?.key ?? null;
    if (key !== this.hoverKey) {
      this.hoverKey = key;
      this.applyHighlight();
    }
    if (key === null && this.hoverListeners.size === 0) return;
    for (const listener of this.hoverListeners) listener(hit);
  }

  private residueLoci(key: string): Loci | null {
    const { topology, root } = this;
    if (!topology || !root) return null;
    const residues = new Set(topology.keyToResidues.get(key) ?? []);
    if (residues.size === 0) return null;
    const elements: { unit: Structure["units"][number]; indices: OrderedSet<StructureElement.UnitIndex> }[] = [];
    for (const unit of root.units) {
      const picked: number[] = [];
      for (let i = 0; i < unit.elements.length; i++) if (residues.has(topology.atomResidue[unit.elements[i]])) picked.push(i);
      if (picked.length > 0) elements.push({ unit, indices: OrderedSet.ofSortedArray(picked as unknown as ArrayLike<StructureElement.UnitIndex>) });
    }
    return elements.length > 0 ? StructureElement.Loci(root, elements) : null;
  }

  /** The highlighted residues are the one named from outside and the one under the pointer. */
  private applyHighlight() {
    if (!this.root) return;
    this.canvas3d.mark({ loci: EveryLoci }, MarkerAction.RemoveHighlight);
    const keys = new Set<string>();
    for (const key of [this.state.highlight, this.hoverKey]) {
      if (!key) continue;
      const residue = this.topology?.keyToResidues.get(key)?.[0];
      // a hetero group that is hovered lights up the whole ligand: its core and what comes and goes
      if (residue !== undefined && this.topology && this.topology.residueKind[residue] === KIND_HETERO) {
        for (let r = 0; r < this.topology.residueCount; r++) if (this.topology.residueKind[r] === KIND_HETERO) keys.add(this.topology.residueKey[r]);
      } else keys.add(key);
    }
    for (const key of keys) {
      const loci = this.residueLoci(key);
      if (loci) this.canvas3d.mark({ loci }, MarkerAction.Highlight);
    }
    this.wake();
    // Mol* applies marks when it next draws, and only to representations whose coordinates are
    // those of the loci: a trajectory frame shown before that draw has to ask again.
    this.highlightPending = true;
  }

  // ---- labels ------------------------------------------------------------------------------------

  private rebuildLabels() {
    const { topology } = this;
    this.labelLayer.replaceChildren();
    this.labelNodes = [];
    this.leaderLayer = null;
    if (!topology) return;
    for (const label of this.state.labels) {
      const residues = topology.keyToResidues.get(label.key);
      const residue = residues?.[0];
      if (residue === undefined) continue;
      const node = document.createElement("div");
      node.textContent = label.text;
      node.dataset.labelKey = label.key;
      if (label.leader) node.dataset.leader = "true";
      Object.assign(node.style, { position: "absolute", left: "0", top: "0", whiteSpace: "nowrap", font: '500 11px/1.2 "Chivo Mono Variable", "Chivo Mono", ui-monospace, monospace', padding: "1px 4px", borderRadius: "2px", willChange: "transform" });
      this.labelLayer.append(node);
      // a leader label names a group of atoms (its own residue and those of anchorKeys): it is anchored on their centre, not on one of them
      const atoms: number[] = [];
      if (label.leader) {
        const named = new Set<number>(residues);
        for (const key of label.anchorKeys ?? []) for (const other of topology.keyToResidues.get(key) ?? []) named.add(other);
        for (let i = 0; i < topology.atomCount; i++) if (named.has(topology.atomResidue[i])) atoms.push(i);
      }
      let line: SVGLineElement | null = null;
      if (label.leader) {
        if (!this.leaderLayer) {
          this.leaderLayer = document.createElementNS("http://www.w3.org/2000/svg", "svg");
          Object.assign(this.leaderLayer.style, { position: "absolute", left: "0", top: "0", width: "100%", height: "100%", overflow: "visible" });
          this.labelLayer.prepend(this.leaderLayer);
        }
        line = document.createElementNS("http://www.w3.org/2000/svg", "line");
        line.setAttribute("stroke-width", "1");
        this.leaderLayer.append(line);
      }
      this.labelNodes.push({ key: label.key, node, atom: topology.residueAnchor[residue], atoms, leader: !!label.leader, line, width: Math.max(12, node.offsetWidth || label.text.length * 6.8 + 8), height: Math.max(12, node.offsetHeight || 15) });
    }
    this.styleLabels();
    this.placeLabels();
  }

  private styleLabels() {
    const p = this.colors;
    for (const { node, line, leader } of this.labelNodes) {
      node.style.color = hex(p.ink);
      node.style.background = this.state.theme === "light" ? (leader ? "rgba(251,250,246,0.94)" : "rgba(251,250,246,0.82)") : leader ? "rgba(11,13,12,0.9)" : "rgba(11,13,12,0.72)";
      node.style.boxShadow = `0 0 0 1px ${leader ? hex(p.ink) : this.state.theme === "light" ? "rgba(20,24,26,0.25)" : "rgba(238,240,234,0.22)"}`;
      line?.setAttribute("stroke", hex(p.ink));
    }
  }

  private readonly projected = [0, 0, 0, 0] as unknown as Parameters<Canvas3D["camera"]["project"]>[0];

  /** A point of the model in CSS pixels of the view; null when it is behind the camera or (with `clip`) outside the view. */
  private toScreen(px: number, py: number, pz: number, clip = true): { x: number; y: number } | null {
    const camera = this.canvas3d.camera;
    camera.project(this.projected, Vec3.create(px, py, pz));
    const [sx, sy, sz] = this.projected as unknown as number[];
    if (!(sz > 0 && sz < 1)) return null;
    const scale = this.wrapper.clientWidth / Math.max(1, camera.viewport.width);
    const cssX = sx * scale;
    const cssY = (camera.viewport.height - sy) * scale;
    if (clip && (cssX < -40 || cssY < -20 || cssX > this.wrapper.clientWidth + 40 || cssY > this.wrapper.clientHeight + 20)) return null;
    return { x: cssX, y: cssY };
  }

  /** The centre of some atoms on screen. */
  private centreOnScreen(atoms: number[], clip = true): { x: number; y: number } | null {
    const { model } = this;
    if (!model || !atoms.length) return null;
    const { x, y, z } = model.atomicConformation;
    let [cx, cy, cz] = [0, 0, 0];
    for (const atom of atoms) {
      cx += x[atom];
      cy += y[atom];
      cz += z[atom];
    }
    return this.toScreen(cx / atoms.length, cy / atoms.length, cz / atoms.length, clip);
  }

  /** How many CSS pixels one angstrom takes on screen where some atoms are (across the line of sight); 0 when it cannot be told. */
  private pixelsPerAngstrom(atoms: number[]): number {
    const { model } = this;
    if (!model || !atoms.length) return 0;
    const { x, y, z } = model.atomicConformation;
    let [cx, cy, cz] = [0, 0, 0];
    for (const atom of atoms) {
      cx += x[atom] / atoms.length;
      cy += y[atom] / atoms.length;
      cz += z[atom] / atoms.length;
    }
    const up = Vec3.normalize(Vec3(), this.canvas3d.camera.state.up);
    const [here, above] = [this.toScreen(cx, cy, cz, false), this.toScreen(cx + up[0], cy + up[1], cz + up[2], false)];
    return here && above ? Math.hypot(above.x - here.x, above.y - here.y) : 0;
  }

  /** How visible the hetero group of an atom is right now (groupOpacity; 1 for anything that is not faded). */
  private opacityOf(atom: number): number {
    const { topology } = this;
    if (!topology) return 1;
    return clamp01(this.state.groupOpacity[topology.residueName[topology.atomResidue[atom]]] ?? 1);
  }

  /**
   * Where the leader of a label ends, in model coordinates: on the atoms it names that are on show
   * right now. Each atom counts with the opacity of its group, and a group that has heavy atoms is
   * stood for by those (a methyl group by its carbon). At lambda 0 of "H -> CH3" that is the
   * hydrogen that is about to vanish, at lambda 1 the new carbon, and in between the point slides
   * from one to the other; the line never ends on a group that is invisible. When nothing of the
   * group is on show (an end state that only loses atoms), the plain centre of the atoms.
   */
  private leaderTip(atoms: number[]): [number, number, number] | null {
    const { topology, model } = this;
    if (!topology || !model || !atoms.length) return null;
    const { x, y, z } = model.atomicConformation;
    const groupOf = (atom: number) => topology.residueName[topology.atomResidue[atom]];
    const withHeavy = new Set<string>();
    for (const atom of atoms) if (topology.atomElement[atom] !== "H") withHeavy.add(groupOf(atom));
    const [shown, all] = [[0, 0, 0, 0], [0, 0, 0, 0]];
    for (const atom of atoms) {
      if (topology.atomElement[atom] === "H" && withHeavy.has(groupOf(atom))) continue;
      const weight = this.opacityOf(atom);
      for (const [sum, w] of [[shown, weight], [all, 1]] as const) {
        sum[0] += w * x[atom];
        sum[1] += w * y[atom];
        sum[2] += w * z[atom];
        sum[3] += w;
      }
    }
    const sum = shown[3] > 1e-3 ? shown : all;
    return sum[3] > 0 ? [sum[0] / sum[3], sum[1] / sum[3], sum[2] / sum[3]] : null;
  }

  /**
   * How far the end of a leader is from an atom it names that can be seen, in CSS pixels: the
   * nearest atom of the group that is on show (ON_SHOW) and that no hetero atom on show outside
   * its own group covers (COVERED), as the camera stands. An atom behind one of its own group
   * counts as seen: it is that group the reader looks at. Null when every atom of the group is
   * covered or invisible. The page check reads it from the label (data-anchor-free): a leader
   * must end on something the reader sees.
   */
  private freeAtomDistance(atoms: number[], tip: { x: number; y: number }): number | null {
    const { topology, model } = this;
    if (!topology || !model) return null;
    const { x, y, z } = model.atomicConformation;
    const eye = this.canvas3d.camera.state.position;
    const groupOf = (atom: number) => topology.residueName[topology.atomResidue[atom]];
    const onShow: number[] = [];
    for (let i = 0; i < topology.atomCount; i++) if (topology.residueKind[topology.atomResidue[i]] === KIND_HETERO && this.opacityOf(i) >= ON_SHOW) onShow.push(i);
    let nearest: number | null = null;
    for (const atom of atoms) {
      if (this.opacityOf(atom) < ON_SHOW) continue;
      const own = groupOf(atom);
      const inFront = onShow.filter((other) => groupOf(other) !== own);
      if (this.coverOf(atom, eye, inFront) >= COVERED) continue;
      const at = this.toScreen(x[atom], y[atom], z[atom], false);
      if (!at) continue;
      const distance = Math.hypot(at.x - tip.x, at.y - tip.y);
      if (nearest === null || distance < nearest) nearest = distance;
    }
    return nearest;
  }

  /**
   * Where every label goes, in CSS pixels. A plain label stands up and to the right of its anchor
   * atom and steps down when it would cover one placed before it. A leader label never sits on
   * what it names: its box stands LEADER_PX beyond the centre of the atoms it names, along the
   * screen direction from the centre of the whole ligand through that centre (so it points away
   * from the molecule), and a thin line leads back to those of the atoms that are on show
   * (leaderTip). The box does not move while the groups fade; only the end of the line does.
   */
  private labelLayout(): LabelPlace[] {
    const { topology } = this;
    const out: LabelPlace[] = [];
    if (!topology) return out;
    const [viewW, viewH] = [this.wrapper.clientWidth, this.wrapper.clientHeight];
    const hetero: number[] = [];
    if (this.labelNodes.some((label) => label.leader)) for (let i = 0; i < topology.atomCount; i++) if (topology.residueKind[topology.atomResidue[i]] === KIND_HETERO) hetero.push(i);
    const ligand = hetero.length ? this.centreOnScreen(hetero, false) : null;
    const placed: { x: number; y: number; w: number; h: number }[] = [];
    const overlaps = (x: number, y: number, w: number, h: number) => placed.some((r) => x < r.x + r.w + 2 && x + w + 2 > r.x && y < r.y + r.h + 1 && y + h + 1 > r.y);
    // leader labels first: the others give way to them
    for (const label of [...this.labelNodes].sort((a, b) => Number(b.leader) - Number(a.leader))) {
      const at = label.leader ? this.centreOnScreen(label.atoms) : this.centreOnScreen([label.atom]);
      if (!at) {
        out.push({ label, visible: false, x: 0, y: 0, anchor: null, line: null, free: null });
        continue;
      }
      const [w, h] = [label.width, label.height];
      if (!label.leader) {
        let [x, y] = [at.x + 8, at.y - 18];
        for (let step = 0; step < 8 && overlaps(x, y, w, h); step++) y += h + 3;
        placed.push({ x, y, w, h });
        out.push({ label, visible: true, x, y, anchor: at, line: null, free: null });
        continue;
      }
      // the end of the line: the atoms of the group that are on show now (the centre of them all while none is)
      const tipModel = this.leaderTip(label.atoms);
      const tip = (tipModel && this.toScreen(tipModel[0], tipModel[1], tipModel[2], false)) ?? at;
      // away from the ligand; up and to the right when the anchor is the centre of the ligand itself
      let [dx, dy] = [0.74, -0.67];
      if (ligand) {
        const [vx, vy] = [at.x - ligand.x, at.y - ligand.y];
        const length = Math.hypot(vx, vy);
        if (length > 6) [dx, dy] = [vx / length, vy / length];
      }
      // The box stands clear of every atom it names and of their centre: of all of them, on show
      // or not, so that it does not move while the groups fade. The end of its line lies among them.
      const named: { x: number; y: number }[] = [at];
      if (this.model) {
        const { x: ax, y: ay, z: az } = this.model.atomicConformation;
        for (const atom of label.atoms) {
          const point = this.toScreen(ax[atom], ay[atom], az[atom], false);
          if (point) named.push(point);
        }
      }
      const clearance = (x: number, y: number) => Math.min(...named.map((p) => Math.hypot(Math.max(x - p.x, 0, p.x - (x + w)), Math.max(y - p.y, 0, p.y - (y + h)))));
      // how far from an atom's centre the box must stay: beyond the ball it is drawn as, at the zoom of the moment
      const clear = Math.max(LEADER_CLEAR, BALL_RADIUS * this.pixelsPerAngstrom(label.atoms) + LEADER_GAP);
      let chosen: { x: number; y: number } | null = null;
      // The direction away from the ligand first, the box as near as its atoms allow (a group that
      // reaches further than LEADER_PX from its centre pushes it out, step by step); if the edge of
      // the view pushes the box back onto the atoms, the next best direction.
      search: for (const [ux, uy] of [[dx, dy], [-dy, dx], [dy, -dx], [-dx, -dy]] as const) {
        for (let further = 0; further <= 72; further += 8) {
          const reach = LEADER_PX + further + (Math.abs(ux) * w + Math.abs(uy) * h) / 2;
          const x = Math.min(Math.max(at.x + ux * reach - w / 2, 3), Math.max(3, viewW - w - 3));
          const y = Math.min(Math.max(at.y + uy * reach - h / 2, 3), Math.max(3, viewH - h - 3));
          if (chosen === null) chosen = { x, y };
          if (clearance(x, y) >= clear && !overlaps(x, y, w, h)) {
            chosen = { x, y };
            break search;
          }
        }
      }
      const { x, y } = chosen as { x: number; y: number };
      placed.push({ x, y, w, h });
      // from the rim of the atom the line ends on to the nearest point of the box
      const [bx, by] = [Math.min(Math.max(tip.x, x), x + w), Math.min(Math.max(tip.y, y), y + h)];
      const length = Math.hypot(bx - tip.x, by - tip.y) || 1;
      const from = Math.min(6, length / 2);
      out.push({ label, visible: true, x, y, anchor: tip, line: { x1: tip.x + ((bx - tip.x) / length) * from, y1: tip.y + ((by - tip.y) / length) * from, x2: bx, y2: by }, free: this.freeAtomDistance(label.atoms, tip) });
    }
    return out;
  }

  private placeLabels() {
    if (!this.labelNodes.length) return;
    for (const place of this.labelLayout()) {
      const { node, line } = place.label;
      if (!place.visible) {
        node.style.display = "none";
        line?.setAttribute("visibility", "hidden");
        continue;
      }
      node.style.display = "";
      node.style.transform = `translate(${Math.round(place.x)}px, ${Math.round(place.y)}px)`;
      // where the label points, for anything that checks that it does not cover it
      if (place.anchor) {
        node.dataset.anchorX = place.anchor.x.toFixed(1);
        node.dataset.anchorY = place.anchor.y.toFixed(1);
      }
      // a leader: how far its end is from an atom of its group that is on show and uncovered ("none": there is no such atom)
      if (place.label.leader) node.dataset.anchorFree = place.free === null ? "none" : place.free.toFixed(1);
      if (line && place.line) {
        line.setAttribute("visibility", "visible");
        line.setAttribute("x1", place.line.x1.toFixed(1));
        line.setAttribute("y1", place.line.y1.toFixed(1));
        line.setAttribute("x2", place.line.x2.toFixed(1));
        line.setAttribute("y2", place.line.y2.toFixed(1));
      }
    }
  }

  // ---- image, size, end --------------------------------------------------------------------------

  async toPng(scale = 2, caption?: string): Promise<string> {
    this.wake(600);
    const width = Math.max(2, Math.round(this.wrapper.clientWidth * scale));
    const height = Math.max(2, Math.round(this.wrapper.clientHeight * scale));
    await this.queue;
    // What was added since the last animation frame is not in the scene yet, and the matrices the
    // labels are projected with are those of the last frame drawn.
    this.canvas3d.commit(true);
    this.canvas3d.camera.update();
    this.requestDraw();
    const props = this.canvas3d.props;
    const outline = props.postprocessing.outline;
    const pass = this.canvas3d.getImagePass({
      transparentBackground: false,
      cameraHelper: { axes: { name: "off", params: {} } } as never,
      multiSample: { ...props.multiSample, mode: "on", sampleLevel: 4, reuseOcclusion: false },
      // The silhouette line is given in pixels: scale it with the picture, so the PNG looks like the view.
      postprocessing: { ...props.postprocessing, occlusion: this.occlusion(1), outline: outline.name === "on" ? { name: "on", params: { ...outline.params, scale: Math.max(1, Math.round(outline.params.scale * (width / Math.max(1, this.canvas.width)))) } } : outline } as never,
      marking: { ...props.marking },
    });
    const image = await pass.getImageData(SyncRuntimeContext, width, height);
    const out = document.createElement("canvas");
    out.width = width;
    out.height = height;
    const context = out.getContext("2d");
    if (!context) throw new Error("No 2D canvas for the PNG");
    context.putImageData(image, 0, 0);
    // The labels are HTML over the canvas: paint them into the picture as well.
    const p = this.colors;
    context.font = `500 ${11 * scale}px "Chivo Mono Variable", "Chivo Mono", ui-monospace, monospace`;
    context.textBaseline = "middle";
    for (const place of this.labelLayout()) {
      if (!place.visible) continue;
      const text = place.label.node.textContent ?? "";
      const [x, y] = [place.x * scale, place.y * scale];
      const w = Math.max(place.label.width * scale, context.measureText(text).width + 8 * scale);
      const h = place.label.height * scale;
      if (place.line) {
        context.strokeStyle = hex(p.ink);
        context.lineWidth = scale;
        context.beginPath();
        context.moveTo(place.line.x1 * scale, place.line.y1 * scale);
        context.lineTo(place.line.x2 * scale, place.line.y2 * scale);
        context.stroke();
      }
      context.fillStyle = this.state.theme === "light" ? "rgba(251,250,246,0.9)" : "rgba(11,13,12,0.82)";
      context.fillRect(x, y, w, h);
      if (place.label.leader) {
        context.strokeStyle = hex(p.ink);
        context.lineWidth = scale;
        context.strokeRect(x, y, w, h);
      }
      context.fillStyle = hex(p.ink);
      context.fillText(text, x + 4 * scale, y + h / 2);
    }
    // what the picture shows, written into it: a saved PNG keeps its meaning without the page around it
    if (caption) {
      const pad = 6 * scale;
      context.font = `500 ${11 * scale}px "Chivo Mono Variable", "Chivo Mono", ui-monospace, monospace`;
      const lineH = 18 * scale;
      context.fillStyle = this.state.theme === "light" ? "rgba(251,250,246,0.9)" : "rgba(11,13,12,0.82)";
      context.fillRect(0, height - lineH - pad, Math.min(width, context.measureText(caption).width + 2 * pad), lineH + pad);
      context.fillStyle = hex(p.ink);
      context.fillText(caption, pad, height - (lineH + pad) / 2);
    }
    return out.toDataURL("image/png");
  }

  resize(): void {
    if (this.disposed) return;
    if (this.wrapper.offsetWidth === 0 || this.wrapper.offsetHeight === 0) return;
    this.wake();
    resizeCanvas(this.canvas, this.wrapper, this.context.pixelScale);
    this.canvas3d.handleResize();
  }

  dispose(): void {
    if (this.disposed) return;
    this.sleep();
    this.disposed = true;
    clearTimeout(this.settleTimer);
    for (const cleanup of this.cleanups) cleanup();
    for (const subscription of this.subscriptions) subscription.unsubscribe();
    this.hoverListeners.clear();
    this.pickListeners.clear();
    this.cameraListeners.clear();
    this.contactListeners.clear();
    this.spinListeners.clear();
    this.clearLayers();
    this.canvas3d.dispose();
    // Releases the WebGL context now instead of whenever the garbage collector gets to the canvas:
    // a browser hands out only about sixteen of them.
    this.context.dispose();
    this.wrapper.remove();
  }
}

interface LabelNode {
  key: string;
  node: HTMLDivElement;
  /** the anchor atom of a plain label */
  atom: number;
  /** the atoms a leader label names: it is anchored on their centre */
  atoms: number[];
  leader: boolean;
  line: SVGLineElement | null;
  width: number;
  height: number;
}

interface LabelPlace {
  label: LabelNode;
  visible: boolean;
  x: number;
  y: number;
  /** where the label points: the anchor atom of a plain label, the end of the line of a leader label */
  anchor: { x: number; y: number } | null;
  line: { x1: number; y1: number; x2: number; y2: number } | null;
  /** a leader label: the distance from the end of its line to the nearest atom of its group that can be seen (freeAtomDistance) */
  free: number | null;
}

/** The residue names of the two groups of an alchemical ligand that come and go (src/mol/api.ts). */
/**
 * The unit normal of the plane through some points (x, y, z triples), or null when they span none
 * (fewer than three, or all nearly in one line). For points near one plane every cross product of
 * two of them, taken from their centre, is parallel to the normal: the cross products are summed
 * with one sign. No eigen-solver is needed for the handful of atoms this is used on.
 */
function planeNormal(points: number[]): [number, number, number] | null {
  const n = Math.floor(points.length / 3);
  if (n < 3) return null;
  let [cx, cy, cz] = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    cx += points[3 * i] / n;
    cy += points[3 * i + 1] / n;
    cz += points[3 * i + 2] / n;
  }
  let [nx, ny, nz] = [0, 0, 0];
  let spread = 0;
  for (let i = 0; i < n; i++) {
    const [ax, ay, az] = [points[3 * i] - cx, points[3 * i + 1] - cy, points[3 * i + 2] - cz];
    spread = Math.max(spread, Math.hypot(ax, ay, az));
    for (let j = i + 1; j < n; j++) {
      const [bx, by, bz] = [points[3 * j] - cx, points[3 * j + 1] - cy, points[3 * j + 2] - cz];
      let [px, py, pz] = [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];
      if (px * nx + py * ny + pz * nz < 0) [px, py, pz] = [-px, -py, -pz];
      nx += px;
      ny += py;
      nz += pz;
    }
  }
  const length = Math.hypot(nx, ny, nz);
  // the summed area must be a fair share of what points this far apart can span: else they lie in a line
  if (!(length > 0.15 * spread * spread)) return null;
  return [nx / length, ny / length, nz / length];
}

const GROUP_VANISHES = "LGA";
const GROUP_APPEARS = "LGB";

/** The camera keeps at least this distance from its target: a wheel cannot carry it into the atoms it looks at (angstrom). */
const MIN_DISTANCE = 8;

// ---- styles of the representations ---------------------------------------------------------------

const MATTE = { metalness: 0, roughness: 0.75, bumpiness: 0 };
const GLOSS = { metalness: 0, roughness: 0.35, bumpiness: 0 };

const STICK_PROPS = { visuals: ["element-sphere", "intra-bond", "inter-bond"], quality: "custom", detail: 2, radialSegments: 24, multipleBonds: "off", aromaticBonds: false, excludeTypes: ["hydrogen-bond", "metal-coordination"] };

/** Segments per residue along the chain and around it, for structures with a trajectory. Measured
 *  on the 290-residue TYK2 (Intel UHD graphics, two views side by side): 12 x 20 costs 8 ms of
 *  JavaScript per view and frame and holds 30 frames a second, 6 x 12 costs 4.5 ms and holds 60. */
const PLAYBACK_TESSELLATION = { linearSegments: 6, radialSegments: 12 };

const PROTEIN_STYLE: Record<ProteinRepr, { provider: AnyProvider; props: Record<string, unknown>; size: "uniform" | "physical"; ramp?: boolean }> = {
  cartoon: {
    provider: CartoonRepresentationProvider,
    props: { visuals: ["polymer-trace"], quality: "custom", linearSegments: 12, radialSegments: 20, detail: 1, sizeFactor: 0.22, aspectRatio: 5.5, arrowFactor: 1.6, helixProfile: "elliptical", tubularHelices: false, material: MATTE },
    size: "uniform",
    ramp: true,
  },
  tube: { provider: PuttyRepresentationProvider, props: { visuals: ["polymer-tube"], quality: "custom", linearSegments: 12, radialSegments: 20, detail: 1, sizeFactor: 0.42, material: MATTE }, size: "uniform" },
  trace: { provider: BackboneRepresentationProvider, props: { visuals: ["polymer-backbone-cylinder", "polymer-backbone-sphere"], quality: "custom", radialSegments: 20, detail: 2, sizeFactor: 0.3, sizeAspectRatio: 1, material: MATTE }, size: "uniform", ramp: true },
  sticks: { provider: BallAndStickRepresentationProvider, props: { ...STICK_PROPS, sizeFactor: 0.16, sizeAspectRatio: 1, material: MATTE }, size: "uniform" },
  "ball-stick": { provider: BallAndStickRepresentationProvider, props: { ...STICK_PROPS, sizeFactor: 0.2, sizeAspectRatio: 0.55, material: MATTE }, size: "physical" },
};

const LIGAND_STYLE: Record<MolViewState["ligand"]["repr"], { provider: AnyProvider; props: Record<string, unknown>; size: "uniform" | "physical" }> = {
  "ball-stick": { provider: BallAndStickRepresentationProvider, props: { ...STICK_PROPS, sizeFactor: 0.24, sizeAspectRatio: 0.6, adjustCylinderLength: false, material: GLOSS }, size: "physical" },
  sticks: { provider: BallAndStickRepresentationProvider, props: { ...STICK_PROPS, sizeFactor: 0.2, sizeAspectRatio: 1, material: GLOSS }, size: "uniform" },
  spacefill: { provider: SpacefillRepresentationProvider, props: { quality: "custom", detail: 2, material: GLOSS }, size: "physical" },
};

/** Which contacts are searched: the directional ones a medicinal chemist reads off a pose. Weak
 *  C-H...O contacts and hydrophobic contacts are left out; they would bury the picture in lines. */
const INTERACTION_PROPS = (() => {
  const defaults = PD.getDefaultValues(InteractionsParams);
  const on = (name: keyof typeof InteractionsParams.providers.params) => {
    const group = (InteractionsParams.providers.params[name] as PD.Mapped<any>).map("on") as PD.Group<any>;
    return { name: "on", params: PD.getDefaultValues(group.params as PD.Params) };
  };
  const off = { name: "off", params: {} };
  return {
    ...defaults,
    providers: { ...defaults.providers, "hydrogen-bonds": on("hydrogen-bonds"), "halogen-bonds": on("halogen-bonds"), ionic: on("ionic"), "pi-stacking": on("pi-stacking"), "cation-pi": on("cation-pi"), "metal-coordination": on("metal-coordination"), hydrophobic: off, "weak-hydrogen-bonds": off },
  } as never;
})();

/** Rotate, zoom and pan with the mouse; every key binding of Mol* is off, because the page owns
 *  the keyboard (space and the arrow keys drive the transport bar). */
const BINDINGS = (() => {
  const B = ButtonsType.Flag;
  const none = ModifiersKeys.create();
  const out: Record<string, Binding> = {};
  for (const key of Object.keys(DefaultTrackballBindings)) out[key] = Binding.Empty;
  out.dragRotate = Binding([Binding.Trigger(B.Primary, none)], "Rotate", "Drag");
  out.dragPan = Binding([Binding.Trigger(B.Secondary, none), Binding.Trigger(B.Primary, ModifiersKeys.create({ shift: true })), Binding.Trigger(B.Primary, ModifiersKeys.create({ control: true }))], "Pan", "Right-drag or shift-drag");
  out.dragRotateZ = Binding([Binding.Trigger(B.Primary, ModifiersKeys.create({ shift: true, control: true }))], "Roll", "Shift-ctrl-drag");
  out.scrollZoom = Binding([Binding.Trigger(B.Auxilary, none)], "Zoom", "Wheel");
  return out as typeof DefaultTrackballBindings;
})();

/** prefers-reduced-motion: no camera flights, no idle spin, no inertia. Flights and spin ask each
 *  time; the inertia is fixed when the view is created or changes its theme. */
const motionQuery = typeof matchMedia === "function" ? matchMedia("(prefers-reduced-motion: reduce)") : null;
const reducedMotion = () => motionQuery?.matches === true;

const clamp01 = (value: number) => (Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 1);

/** Rodrigues' rotation of `v` about the unit axis `axis` by `angle` radians, in place. */
function rotateAbout(v: Vec3, axis: Vec3, angle: number) {
  const k = Vec3.normalize(Vec3(), axis);
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const cross = Vec3.cross(Vec3(), k, v);
  const dot = Vec3.dot(k, v);
  v[0] = v[0] * cos + cross[0] * sin + k[0] * dot * (1 - cos);
  v[1] = v[1] * cos + cross[1] * sin + k[1] * dot * (1 - cos);
  v[2] = v[2] * cos + cross[2] * sin + k[2] * dot * (1 - cos);
}

