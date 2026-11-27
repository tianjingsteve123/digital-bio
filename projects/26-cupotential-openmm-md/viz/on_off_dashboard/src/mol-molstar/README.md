# mol-molstar

The Mol\* implementation of the molecular-view contract in `src/mol/api.ts`
(`MolEngine` / `MolViewHandle`). The application reaches it through `src/mol/engine.ts` only:

```ts
import { engine } from "./mol-molstar";
const view = await engine.create(container, DEFAULT_VIEW_STATE); // rejects without WebGL
await view.setStructure({ id, title, pdb, frames, residueProperty });
```

Mol\* 5.13.1 (MIT) is used below its plugin layer: a `Canvas3D`, its representation providers
and its model classes. No `PluginContext`, no React UI, no state tree, no stylesheet, no worker,
no network request. A trajectory frame or a lambda step goes straight to the representations.

| File          | What it holds                                                                                                                                           |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `index.ts`    | `engine`, plus the exports the application needs beside the contract (below)                                                                            |
| `view.ts`     | `MolstarView`: canvas, lighting, layers (protein, one per hetero group, pocket sticks, surface, interactions), camera, input, picking, labels, PNG, the render-on-demand loop |
| `topology.ts` | PDB text to Mol\* model and per-residue tables; DSSP secondary structure assigned once; CONECT bonds between hetero groups; trajectory blending         |
| `themes.ts`   | colour themes for the six schemes of the contract (secondary structure, chain position, by chain, property, element, one colour) and for the interaction lines |
| `palette.ts`  | every colour the view paints with, for both themes, the OKLab ramps and the legends; imports nothing from Mol\*                                         |

## Beyond the contract

`MolViewHandle` has no channel for these, and the application needs them to explain the picture:

- `legendFor(scheme, theme, { uniformColor, residueProperty })` and `interactionLegend(theme)`:
  the legend of what is on screen, in the colours really used, with bilingual labels. The page
  builds the interaction legend from `contacts()`, so it lists the kinds that are drawn, with
  their counts, and no others.
- `alchemicalColors(theme)`: the tints of the group that vanishes and of the group that appears,
  for the swatches beside the view.
- `assignSecondaryStructure(pdb)`: `{ key, resname, resid, chain, ss: "H" | "E" | "C" }[]`, the
  assignment the cartoon is drawn from, for a residue strip. It needs no WebGL and shares the
  parsed structure with the views (a three-entry cache keyed by the PDB text).
- `palette(theme)`, `hex(color)`, `sampleRamp(ramp, x)`: the raw colours and ramps, for a residue
  strip that must match the view (`src/mol/palette.ts`).

## Decisions an integrator should know

- **Secondary structure** is Mol\*'s DSSP on the coordinates of the PDB text, computed once per
  structure. A trajectory keeps that assignment, so a helix never flickers into a loop.
- **Hetero groups are separate representations**, one per residue name. `groupOpacity` is then one
  uniform per group, not a geometry update, so the lambda slider can set it on every frame. The
  two alchemical groups (LGA, LGB) carry their own tint on the carbons and hydrogens, so the
  reader sees which atoms leave and which arrive. A bond between two groups is drawn
  with the group that comes and goes (LGA / LGB, not LIG), so it fades with it. Those bonds are
  taken from the CONECT records only: Mol\* would also bond the vanishing hydrogen to the appearing
  carbon 0.7 A away.
- **Interactions** are Mol\*'s own detection (hydrogen bond, halogen bond, salt bridge, pi-pi,
  cation-pi, metal) between hetero groups and the protein residues within 7 A. Weak C-H...O and
  hydrophobic contacts are left out. A residue an interaction line ends on is drawn as sticks even
  if `sticksFor` does not name it. `contacts()` returns what was found (kind, ligand atom, residue,
  atom, distance) and `onContacts` reports each new set: the legend and the inspector's table are
  built from it. When the view is framed on a site, the camera is turned, among the directions
  that are open enough (`OCCLUSION_SLACK` times the occlusion of the most open one, a ribbon
  counted at its opacity), to the one that faces the plane of the ligand's polar contacts most
  squarely: the contacts are read at full length and the ring that makes them is seen from its
  face. Where the contacts span no plane (a single one), the direction that foreshortens them
  least. The slack is wide on purpose: that plane runs along the cleft, so facing it means looking
  through a wall of the pocket, which is drawn translucent.
- **Pocket surface**: the molecular surface of the pocket atoms within `LINING_CUTOFF` of the
  ligand that lie behind it as the site is framed (`LINING_FRONT`), coloured by element. The near
  wall is left out, so the surface is the bed the ligand lies on and never fog in front of it.
- **Chain colours** (`palette.chain`) are neither the blue of OFF nor the green of ON, and every
  pair of them is told apart with any colour vision.
- **Frames**: `setFrame(t)` blends linearly between the two neighbouring frames and rebuilds the
  geometry. A structure with frames uses 6 x 12 segments per residue for cartoon and tube, a still
  one 12 x 20. The pocket surface and the interaction lines are hidden while frames advance and
  recomputed 160 ms after the last `setFrame`.
- **No stall on the first pointer move.** Mol\* compiles the shader programs of a pass when the
  pass is first drawn, and waits for them: the first hover over a binding site (the pick pass of a
  dozen representations) would otherwise wait for that compilation. The view links the pick,
  marking and depth programs right after the layers exist and takes them over as the driver
  finishes them, at most 16 ms per tick (`warmPrograms`).
- **Render on demand.** The view runs its animation loop only while something changes: input, a
  frame, an opacity, a camera flight, the shader warm-up, a spin. `IDLE_MS` (400 ms) after the
  last activity the loop stops: no animation frame is requested and nothing is drawn until
  `setState`, `setFrame`, `setCamera`, a pointer or a resize wakes it. A view in a hidden document
  sleeps and draws once when the document is shown again.
- **Quality follows motion.** While the camera, the frame or an opacity changes the view draws one
  sample per frame (SMAA); 220 ms after the last change it refines by temporal multi-sampling.
  Ambient occlusion runs at half resolution. A view that needs more than 27 ms per moving frame
  drops ambient occlusion while it moves. The canvas is capped at 1.5 device pixels per CSS pixel.
- **Camera**: `getCamera()` is `{ position, target, up, radius, radiusMax }`. `setCamera`, `focus`
  and the spin never fire `onCameraChange`; drag, wheel, keys, double click and the inertia
  that follows them do, and a gesture ends with the exact camera it came to rest at. Spin runs on
  one clock shared by all views, at 30 steps a second at most. It is one turn: it ends by itself
  after that turn or when the pointer is pressed in the view, and `onSpinEnd` tells the
  application, which sets `spin` back.
- **Keys**, only while the view has the focus: arrows turn (shift: 45 degrees), `+` / `-` zoom,
  `R` resets. Handled keys do not bubble; everything else (space) does.
- **`prefers-reduced-motion`**: no inertia, no camera flights, no spin.
- **The ligand on its own** (no protein in the structure) is framed along its thinnest dimension
  like everything else, but that dimension has a wrong side when the ligand carries the two
  alchemical groups (`LGA`, `LGB`): from it an atom of the common core can stand exactly in front
  of the atom that vanishes or of the group that appears. `frameAll` therefore tries both sides,
  each also tilted by 20 and 40 degrees about the long axis (`LIGAND_TILTS`), and judges each
  view by what the core covers of the two groups (`hiddenShare`: an atom in front counts from
  `COVER_FAR` of the line of sight on and fully within `COVER_NEAR`; a group is judged against the
  core only, because an atom behind one of its own group is still that group on show). Of the
  views in which no atom that stands for the change is covered, the least tilted one is taken,
  the pinned side first: a ligand whose flat side shows the change keeps it. Where no view is
  clear, the one that hides least.
- **Labels** are HTML over the canvas (the page's mono font) and are painted into `toPng`, which
  also takes a caption line for the foot of the picture. A label with `leader: true` names a group
  of atoms it must not cover: the atoms of its `key` and of every residue in `anchorKeys`. Its
  box stands at least `LEADER_PX` beyond their centre and `LEADER_CLEAR` clear of each of them,
  on the side away from the rest of the ligand, and does not move while the groups fade. The thin
  line that leads back ends on those of the atoms that are on show (`leaderTip`: each atom counts
  with the opacity of its group, a group with heavy atoms is stood for by those), so at lambda 0
  of "H -> CH3" it ends on the hydrogen that is about to vanish and at lambda 1 on the new
  carbon, never on a group that is still invisible. The label node carries where the line ends
  (`data-anchor-x`, `data-anchor-y`) and how far that is from the nearest atom of the group that
  is on show and that no atom outside its group covers (`data-anchor-free`, CSS px; "none" when
  there is no such atom).
- **Water** (HOH, WAT, TIP3, SOL ...) is not drawn, unless the structure is nothing but water.

## Limits

- The `element` scheme on cartoon, tube and trace is grey throughout: those shapes are coloured
  by the C-alpha atom, which is a carbon.
- One chain break or missing backbone atom ends the ribbon there, as in any DSSP-based cartoon.
- No periodic unwrapping: frames are drawn as given.
- 2.56 MB of minified JavaScript (713 kB gzip). Mol\* declares no `sideEffects: false`, so the
  bundler keeps every module the imports reach.
- Mol\* names the Node globals `Buffer` and `process` in fallbacks it never takes in a browser.
  Parcel resolves them to the `buffer` and `process` packages, which must be installed.

## How it is exercised

Through the page itself: `node scripts/check_page.mjs --gl gpu` (from `viz/on_off_dashboard`)
draws every selection, scene and section, turns the views with real drags, checks that a drag in
one view of the race turns the other, that a view at rest requests no frame and draws nothing,
that the spin stops and ends, that the leader label stands clear of its atoms, that on the ligand
alone its line ends on an atom of the change that is on show and uncovered at lambda 0 and 1, and
that the contacts reported are the ones listed; it saves a PNG and fails on any console message. `--gl
software` proves the engine under SwiftShader, `--gl none` that it refuses in words.
