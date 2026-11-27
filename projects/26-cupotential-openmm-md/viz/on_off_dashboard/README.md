# cuPotential Workbench

One self-contained HTML file, `bundle.html`, that compares stock OpenMM 8.4 (**OFF**) with the
NVIDIA cuPotential plugin (**ON**) on one laptop GPU. It is one application with one top bar (name,
maturity badge, run stamp, modes, one language switch, one theme switch), one footer (the licence
note and the provenance of what is on screen) and three modes:

| Mode | What it is | Source |
|---|---|---|
| **Workbench** | a three-pane molecular workspace: the project on the left, the 3D stage in the centre, the inspector on the right. The page itself never scrolls; the rails scroll inside. Below 1180 px the inspector is a drawer, below 900 px the project list is one too (see "Window sizes") | `src/workbench/`, `src/mol/`, `src/mol-molstar/` |
| **Story** | the presenter: seven full-screen scenes with one computed sentence each; scenes 1 and 5 are the workbench's own 3D stages | `src/demo/` |
| **Report** | the scrolling benchmark report in nine sections, with table views and print styles | `src/sections/` |

It opens by double-click in a browser or in Cursor's Simple Browser: no server, no network; fonts,
data, structures and trajectory frames are embedded.

cuPotential 工作台：把 demo1 / demo2 / demo3 的实测结果做成一个自包含的 `bundle.html`（双击即可打开，不需要
服务器和网络）。它是一个应用：一条顶栏（名称、成熟度徽标、运行信息、三个模式、一个语言开关、一个主题开关）、
一条页脚（许可证说明和数据出处）和三个模式：**工作台**（左边是项目列表，中间是三维舞台，右边是检查器；
页面本身从不滚动，窗口窄于 1180 px 时检查器变成抽屉，窄于 900 px 时项目列表也变成抽屉）、**演示**（七幕讲解，
第 1 幕和第 5 幕就是工作台的三维舞台）和**报告**（九节、可滚动、可打印的基准报告）。页面上的每一句话、每一个
判定都由结果文件里的数字算出来；界面是中英双语的（选中文时图表、表头、图注也都是中文，结果文件里的原话按
原文引用），默认深色主题。

```bash
bash build.sh                 # collect ../../results and rebuild bundle.html
bash build.sh --results DIR   # the same from another results directory
bash build.sh --sample        # build from the synthetic sample (layout work, demonstrations)
bash build.sh --help          # what the script does, in both languages
node scripts/check_page.mjs   # the automated look at the built page in a headless browser
```

Both commands work from any folder (`bash viz/on_off_dashboard/build.sh` in the project root is
the same build); a relative `DIR` is taken from the folder the command is run in. The build needs
Node.js 18 or newer and any Python 3.8 or newer; the check needs Node.js 22 or newer and Chrome
or Edge. After demo3 has been measured again, `bash build.sh --results DIR` is all it takes: no
sentence, verdict or caveat about demo3 is written by hand anywhere in the source.

A page built from results holds those results. cuPotential is pre-release software, and under
section 2.12 of its licence its performance, benchmark, accuracy or functionality data must not
be distributed or disclosed to third parties without NVIDIA's prior written permission; that
binds whoever runs it, each from their own side. The page says so in its footer, and `src/data/results.json`, `bundle.html` and
`shots/` (where `node scripts/check_page.mjs --shots shots` saves its pictures) stay out of git
(`.gitignore`). A picture of a page built from results shows those results: save pictures
nowhere else inside the project. What git tracks here carries no measured value: the committed
data set is the synthetic sample, which is invented.

**[中]** 用结果构建出来的页面里就带着这些结果。cuPotential 是预发布软件，它的许可证第 2.12 条规定：
未经 NVIDIA 事先书面许可，不得向第三方分发或披露它的性能、基准、精度或功能数据；谁运行它，谁就受这一条约束。
页脚写着这句话；`src/data/results.json`、`bundle.html` 和 `shots/`（检查脚本加 `--shots shots` 时存截图
的目录）都不进 git。用结果构建的页面，它的截图上也是这些结果：截图不要存到项目里别的地方。提交进 git
的数据只有合成样例，里面的数字全是编的。

## The workbench

### Left rail: Project and Display

The project list is built from the data: the eight proteins of the JACS / FEP+ benchmark set and
the reference systems (demo2: name, atoms, ON ÷ OFF, a clean / flagged mark), the trajectory
(demo1), and the FEP edge with its legs (demo3). Under every ON ÷ OFF stands a thin bar on one
scale for the whole list (from zero; the envelope as a darker line, a tick at 1×), so the list
ranks at a glance; the number above it stays the value. Below it are the display controls of the 3D view:
protein representation (cartoon, tube, trace, sticks), colouring (automatic, secondary structure,
by chain, chain position, per-residue RMSF, one colour), pocket sticks, interactions, pocket
surface, labels, spin, reset view, save PNG. A control the selection cannot honour is greyed out
and says why; what needs nothing but a view (spin, reset view, save PNG) works wherever a view is
on show, also for the ligand alone on the solvent leg. The colours of "by chain" are neither the
blue of OFF nor the green of ON, which mean an arm on this page. Spin is one slow turn: it ends by itself, or when the pointer is pressed in the
view, and its box unticks.

### Centre: the stage of the selection

| Selection | 3D view | Under the view | Three charts |
|---|---|---|---|
| **A benchmark protein** (demo2) | the protein as a cartoon, with ON ÷ OFF, its envelope and its data-quality mark; the chains are named and counted, the termini labelled | residue strip (secondary structure, chain boundaries, linked hover) in the numbering the data gives (the prepared file's, or the protein's own when the structures block links the two); the two rates on one axis with their bounds | every timed block as % from its arm's median (the wobble of each arm); the speedup of every repeat against NVIDIA's published range; each engine's force error against the converged reference |
| **A reference system** (no protein to draw) | every timed block of each arm in run order, in ns/day, with the pooled median | the rate bar | as above |
| **The trajectory** (demo1): THE RACE | two linked views, OFF and ON, one camera, playing the frames each engine really produced; each arm advances at its measured rate; clocks and "finished" marks | two lanes with the finish line; residue strip with the pocket residues and the C-alpha RMSF of each arm; transport bar with the GPU wall clock, the playback factor and the key hints | C-alpha RMSD (drawn up to each arm's clock); C-alpha RMSF per residue (hover: the residue lights up in both views); temperature (with the thermostat's set point as a line when one can be had, see "The set point of demo1"), density or potential energy |
| **The FEP edge** (demo3), complex leg | the binding site: the hybrid ligand as balls and sticks, pocket residues as thin sticks, polar contacts dashed, the ribbon stepped back. The camera faces the plane of the ligand's polar contacts as squarely as the pocket allows (the hinge pair of a kinase and the ring that makes it lie in the screen), not the mouth of the cleft; the pocket surface, when switched on, is the wall behind the ligand only. The legend lists the kinds of contact the engine found, with their counts, and nothing else. The lambda control turns ligand A into ligand B in place (the atoms only A has fade out, the atoms only B has fade in, each group in its own tint with a swatch); the change is labelled where it happens ("H → CH₃", computed from the two groups) by a label that stands clear of every atom it names; its leader line ends on those of them that are on show at the current lambda (the hydrogen at λ 0, the new carbon at λ 1), never on a group that is still invisible | residue strip with the pocket residues marked; lambda transport with a tick per window | free-energy profile of both engines, drawn up to the current lambda; overlap of neighbouring windows; throughput of every window, or (a switch above the charts) forward and reverse convergence |
| **The FEP edge**, solvent leg | the ligand alone (its water is not stored), seen flat from the side on which the common core covers neither the atom that vanishes nor the group that appears (both sides and four tilts are tried; `src/mol-molstar/README.md`) | lambda transport | the same three, for that leg |

What the page does to coordinates, and says where it does it: trajectory frames are scaled from
their quantised form, superposed on the first stored frame (least-squares fit of the C-alpha
atoms, so that the two views show internal motion in one pose) and blended linearly between
stored frames. RMSD and RMSF come from the data when it carries them (`frames.arms[arm].rmsd_ca_A`,
`frames.rmsf_ca_A`), otherwise from that fit; the legend says which.

The small charts take their margins from their labels (`src/workbench/charts.tsx`): the left one
from the widest tick label of the y axis (a potential energy has six digits and a sign), the right
one from the last tick label of the x axis, and the first tick label starts after the title of the
x axis. No text of a chart is drawn outside its drawing, where it would be cut. A read-out that
does not fit its two lines at the width of the window gives up its standard errors before it cuts
a line (they stand in the inspector as well); the full text stays in its tooltip.

### Right rail: Inspector

- **Result card.** For the FEP edge a card in the manner of FEP+: both ligands in 2D with the
  atoms that differ highlighted, the predicted ΔΔG of binding of OFF and ON with errors against
  the experiment on one axis, ON − OFF in sigma, the thermodynamic cycle (click an arrow to show
  that leg; the leg changes, lambda and the pause stay), the free energies per leg, the contacts
  the 3D view draws as a table (kind, ligand atom, residue, distance), and the wall time of the
  edge "as benchmarked" with the one-off time the result file records for the ON arm per leg
  (`time_to_solution.one_off_s_on` and its parts; the plugin defers its device set-up to the
  first use, upstream/plugins/openmm/tests/test_compact_policy.py). Beside "x σ" stands the
  size of σ in kcal/mol and the
  smallest difference this run could have seen. For a system: the ratio, its envelope, the
  per-repeat range, both arms side by side (clock, board power and utilisation as the median over
  the repeats of each repeat's median), a like-for-like sentence against NVIDIA's published range
  (the largest speedup among the systems of at least the published size, sizes taken to the
  thousand as they are published),
  and every flag and note in words. For the trajectory: rates, GPU time, and the second-half means
  of temperature, density and potential energy with their block standard errors; with a set point
  (see "The set point of demo1"), the set point, where it comes from and how far each arm's mean
  is from it.
- **Validation.** One row per check with value, limit and verdict (table below).
- **Not checked.** What this run does not show, computed for the selection, with the numbers that
  say why (`src/workbench/notChecked.ts`, `src/lib/caveats.ts`): other GPUs, locked GPU clocks
  (with the range of both arms' clocks and board power), another host CPU, a converged ΔΔG or
  more than one edge, replica exchange, native Linux, released software; for the trajectory also
  the offset of both means from the thermostat's set point (stated, not examined), or, without a
  set point, the absolute temperature.
- **This run.** GPU, driver, CPU, OS, versions, precision, code fingerprints; for an FEP leg its
  protocol as the result file records it (`src/lib/fepProtocol.ts`: force field, charges, hydrogen
  mass, time step, temperature, pressure, cutoff, equilibration, sampling, the lambda schedule;
  a key the file does not carry reads "not recorded"). How the system was prepared is the
  sentence of the file where it has one (the complex leg quotes its fixture); a leg without one
  (the solvent leg, which demo3 builds itself) lists what its file does record, the solvent
  padding, the salt and whether it was neutralised, and names what it is silent about.
- **Downloads**, as a foot of the rail that stays in view: PDB of what is shown (the race: the
  current frame of each arm), PNG of the view (with a caption line), CSV and JSON of the selection,
  and "copy command" for the command that reproduces it. All from the page's own data (Blob and
  `a[download]`). The CSV of a benchmark system carries the data-quality marks of its run on every
  row (`arm_flags`, `run_flags`, `run_notes`, `run_clean`: the codes of the result file, sorted
  into flags and notes by the page's one rule), because a file that leaves the page is where the
  numbers travel without the page around them.

### Validation rows and where their limits come from

| Selection | Rows | Limit from |
|---|---|---|
| system | quiet GPU, stable blocks, repeats agree, block spread, CPU canary, finite energies | demo2's `settings.flag_thresholds` and `settings.quiet_check`; the verdict follows demo2's own flags |
| system | ON vs OFF energy and forces at identical coordinates | none in demo2's file: reported as a NOTE |
| system | force error against the converged reference | this page's criterion, worded as such: ON no larger than OFF |
| system | GPU clock, ON ÷ OFF | `clock_mismatch_tolerance`; outside it is a NOTE, not a FLAG: the row states both clocks and both board powers as recorded, and no cause |
| system | GPU utilisation of both arms | none: reported as a NOTE (the row states the utilisation of both arms as recorded, and no cause) |
| trajectory | quiet GPU; temperature, density, potential energy ON − OFF | this page's criterion: within 2 sigma of the combined block standard error. The offset of both means from the thermostat's set point is stated and never judged |
| FEP edge | Hamiltonian check at all lambda states | demo3's `hamiltonian_check_limits` and `hamiltonian_check_ok` |
| FEP edge | neighbour overlap | a rule of thumb (0.03), worded as such |
| FEP edge | quiet GPU, finite reduced potentials, windows used by the timing comparison | demo3's own records |
| FEP edge | decorrelated samples per window; forward − reverse at half the samples | none: reported as NOTEs |
| FEP edge | ON − OFF of the leg and of the binding ΔΔG | within 2 sigma |
| FEP edge | predicted − experiment | never judged: one edge with short windows is a plausibility check |

**PASS needs a measured value and a limit.** A value without a limit is a NOTE; a check whose
numbers are not in the data is N/M (not measured) with the reason. `scripts/check_page.mjs`
verifies that no PASS row lacks a value.

### Controls

| Input | Effect |
|---|---|
| drag / wheel / Shift-drag in a 3D view | turn / zoom / pan (the two views of the race share one camera) |
| double click in a 3D view | focus that residue; on empty space, the whole structure again |
| hover a residue in the strip, in a 3D view or in the RMSF chart | the residue is highlighted in the others |
| click a residue in the strip | the view focuses on it |
| `Space` | play / pause the race or the lambda sweep |
| `←` `→` | the race: step the playback (ten steps with Shift); the edge: previous / next lambda window |
| `Home` `End` | to the start / to the end |
| `↑` `↓` in the project list | previous / next selection |
| Story: `←` `→` `PageUp` `PageDown` `1`…`7` | scenes (also after a click in a 3D view); `Space` plays, `R` restarts, `L` language, `T` theme, `F` full screen, `Esc` leaves |

The transport bar names its keys at every width. Address parameters: `?mode=workbench|story|report`,
`?theme=dark|light`, `?lang=zh|en`, `?sel=<system>|trajectory|edge|edge:solvent`, `?autoplay=0`
(nothing starts by itself, in the workbench and in the story), `?scene=<n>` (opens the story at
scene n). The page keeps the address
in step with what is on show (`src/lib/address.ts`: mode, selection, scene, and in the report the
section as the hash), so a reload or a copied link opens the same place; the story remembers its
scene when the reader goes to the evidence in the report and comes back. Every player is also
reachable as `window.__cupo[name]` (`wb-race`, `wb-lambda`, `story.race`, `story.morph`,
`story.lanes`: `seek`, `play`, `pause`, `duration`, `t`), which is how the page is driven when it
is checked.

**Nothing animates for ever.** A 3D view that has nothing to do stops its animation loop: at rest
the page requests no animation frame and makes no WebGL draw call (the check counts both). A
hidden document pauses a player (the race, the lambda sweep), and it stays paused when the
document is shown again; a spin stops while the document is hidden and goes on afterwards. Spin
is one turn. The check measures all of it: callbacks and draw calls at rest, while playing,
hidden, and shown again.

### Window sizes

| Width | What changes |
|---|---|
| 1900 x 1000 px and more | the rails and the furniture of the stage are drawn larger |
| below 1340 px | the run stamp leaves the top bar (the GPU is named in the inspector, the dates in the footer) |
| below 1180 px | the inspector is a drawer, opened from the stage head; the maturity badge is shortened |
| below 900 px | the project rail is a drawer too; a bar above the stage picks the selection and opens both |
| below 520 px | one line says that the window is too narrow for the workbench and names Story and Report, which adapt |

In a short window (780 px high or less) the furniture of the stage is tightened so that the 3D
view keeps at least 200 px. Until the script of the page has run, a one-line placeholder stands in
the theme the reader chose last time.

**Printing.** The report prints (Ctrl+P): the sheet is laid out at a fixed width, wide figure
pairs stack, nothing is clipped, and nothing leaves its panel (the headline number is sized in
container units, so it fits the sheet without a script measuring it again). The workbench and the story do not print themselves; they print
one line that names the report as the printable form.

One mode is mounted at a time, so the 3D views of the workbench are released while the story or
the report is on screen; the workbench comes back with the same selection and display options.
The language and the theme are switched in the top bar only. A full-screen scene of the story
covers the bar, so there the keys `L` and `T` do it, and the scene carries the sample banner and
the notices itself.

## What the page promises about its numbers

- A number never appears without what it is, its unit and its data-quality mark. A run that demo2
  did not mark clean shows its flags where the number is (list row, stage, card, sentence). A range
  over several runs is split by data quality before it is printed: the chips of the headline
  panel of report 01 give the clean and the flagged reference systems each their own range, the
  flagged one behind the warning sign, as the proteins beside them. A statement about one arm is
  made for both: the systems whose samples carry a throttle flag are counted for OFF and for ON
  with one rule (section 03).
- "Simulated" is the page's word for a run that is not a measurement (the banner of a
  `--simulate` run). Where MD computed something, the page says "simulated time" or "computed
  here", never the bare word.
- Notes are not flags. `clock_mismatch` is always a note, also when an older result file lists it
  among the flags, and a run counts as flagged by the page's one rule (`runFlagItems` in
  `src/lib/derive.ts`), in the top bar, the list, the stage and the report alike. The note is
  computed (`runNotes`): the clock ratio, both clocks and both board powers as recorded. It names
  no cause, because the result file records none.
- Two numbers and their ratio printed side by side agree to the printed precision, and one
  quantity has one value on the page: clock, power, temperature and utilisation of an arm are the
  median over the repeats of each repeat's median everywhere (`armGpu`).
- Sentences are computed from the data in both languages and state only what the data shows. A
  synthetic sample carries a banner, a simulated run another, an interrupted demo2 or an
  unfinished FEP leg a notice under the top bar, in every mode (`src/lib/quality.ts`).
- With 中文 selected, legends, axis titles, table heads and captions are Chinese and carry the
  same computed numbers as the English ones. Two things stay as they were written and are marked
  in the page: strings quoted from a result file (`Verbatim` / `Quoted` in `src/sections/kit.tsx`:
  a description, a recorded reason, a command) and the method prose of section 09
  (`data-english-prose`).
- A data set can be a mix of runs. The footer prints the span of the starts of the recorded runs
  ("runs started ... to ..."; a result file records when its run began), section 09
  lists the code fingerprints per run when they differ, and the collector adds a notice when the
  runs fingerprint a shared file differently or start more than an hour apart.
- The synthetic sample (`scripts/make_sample.py`, committed as `src/data/sample.json`) is
  invented throughout, in its numbers and in every relation between them (which system gains
  more, which splitting has the smaller error, which arm pays more before its first sample,
  which leg gains more: all arbitrary): its rates, speedups, power, utilisation,
  temperatures, clocks, set-up costs, free energies with their standard errors, overlaps and
  force errors are all invented; the sign and the size of its free energies are arbitrary.
  Two directions are fixed on purpose. ON runs more ns/day than OFF throughout the sample:
  that is NVIDIA's own public statement, the speedup chart at the top of upstream/README.md,
  which shows plain MD of six systems of 24k to 409k atoms; the sample applies the same
  direction to its smaller systems and to the two FEP legs as its own choice. And a larger
  system runs fewer ns/day, which is true of any MD code. Beyond these two, none of the
  following has a fixed direction of ON against OFF: which arm has the higher core clock, the
  higher board power, the higher GPU utilisation, the larger GPU memory and the larger force
  error against the converged reference is decided per system (per leg in the FEP part) by an
  arbitrary rule that has nothing to do with the engine or with the size of the system, the
  remainder of the atom count by an odd number, with its own divisor for each quantity
  (`DIRECTION_MODULI` and `on_gets_larger` in `make_sample.py`). Over the eleven systems of
  demo2 each direction occurs about as often as its opposite, and no two of these five
  quantities move together (`scripts/test_collect_results.py` holds the sample to it); the
  span before the timed section of demo1 follows the same kind of rule for its one system and
  is not part of that test.
  Some things still go with the engine in the sample; they too are properties of invented data
  and say nothing about how the two arms differ in a real run. The sample plants one dropped
  power reading per GPU summary (so that the page has a gap to draw), and only in the summaries
  of the OFF arm. The one
  flagged MD run sits on OFF and the one disturbed FEP window on ON (`FLAGGED_V3`, `LEGS_V3`).
  Whole-step-graph counters exist for ON only, above zero in the MD runs and zero in the FEP
  windows: that is written after the public source, not after a run
  (`upstream/plugins/openmm/cpp/platforms/cuda/src/integrator/CudaLangevinMiddleKernel.cu`
  keeps the "ordinary execution path" for a force with an attached cutoff expression, which is
  what the sample records for the ON force of the FEP part). The single-point energy of ON in
  the accuracy block is that of OFF times one plus an invented positive fraction, so it lies
  on the same side of OFF's in every system. And what follows from the speed follows the first
  direction: the faster arm needs less time for the same steps, so it tends to have a shorter
  timed section, fewer GPU samples and a lower invented temperature, and its ns/day per watt
  is higher.
  What the sample does not invent is what is fixed before any run starts: the atom
  counts of the data files, the window count and the lambda schedule, default settings and the
  limits of the verdicts, the experimental values of the dataset, and the thermodynamic state
  the settings fix. Its GPU core clocks follow one rule: each is a multiple of 15 plus
  7, and no pair of arms has a clock ratio of exactly one (`scripts/test_collect_results.py`
  holds the sample to both). Whoever changes a number of the sample invents the new one too
  and takes none from a run (the header of `make_sample.py` says how); any file that sets
  the sample beside collected results holds measured values and stays out of git.
- The ΔΔG of demo3 is one edge with short windows: a comparison of two engines and a plausibility
  check against experiment, not a converged prediction. The page says so wherever the ΔΔG is shown,
  with the window length read from the result files.
- cuPotential is pre-release software; under section 2.12 of its licence its performance,
  benchmark, accuracy or functionality data must not be distributed or disclosed to third
  parties without NVIDIA's prior written permission. The footer says so in these words (and the inspector's download bar when the data is
  measured); `src/data/results.json` and `bundle.html` stay out of git (`.gitignore`).
- The page survives what it has not seen: a missing leg, a missing binding summary, flagged runs, an
  interrupted demo2, no frames, no structures, no WebGL. Each of these states is drawn and worded,
  not hidden; a part whose data has an unexpected shape says so in place (one error boundary per
  mode, per stage and per report section) and the rest of the page keeps working.

## The 3D view

`src/mol/api.ts` is the contract between the application and the 3D engine (`MolEngine`,
`MolViewHandle`, `MolViewState`, `MolStructure`): PDB text in, residue keys `chain:resid`, the
alchemical ligand as hetero residues `LIG` (common core), `LGA` (only in ligand A), `LGB` (only
in ligand B), frames as `Float32Array` in angstrom.

| File | Role |
|---|---|
| `src/mol/engine.ts` | the application's one door to the engine: `engine`, the secondary structure exactly as the cartoon is drawn, the legend of the interaction dashes (built from the contacts the engine found) |
| `src/mol/MolView.tsx` | the React wrapper: creates a view in a box, shows the structure, forwards the declarative state, disposes of the view (a browser allows about sixteen WebGL contexts). When the engine rejects (no WebGL) the box says so in words, with the engine's reason |
| `src/mol/useSecondaryStructure.ts`, `palette.ts` | what the residue strip shares with the view: the engine's own DSSP assignment and the engine's own colours, so strip, legend and ribbon cannot disagree |
| `src/mol/frames.ts`, `pdb.ts`, `superpose.ts` | from the frames block of the data to PDB text and `Float32Array` frames; PDB in and out; the Kabsch fit, RMSD, RMSF |
| `src/mol-molstar/` | the engine: Mol\* 5.13.1 below its plugin layer (its own README has the details) |

Everything that changes on every animation frame (the trajectory frame, the opacity of the
alchemical groups, a linked camera) goes straight to the handle; React renders only when the
selection or a display option changes. The engine draws on demand and reports what it found:
`contacts()` / `onContacts` (what the legend and the inspector's table are built from),
`onSpinEnd`, labels with a leader line, `toPng(scale, caption)`.

### Why Mol\*

Two engines were written against the same contract, Mol\* 5.13.1 and 3Dmol.js 3.0.0, the whole
page was built once with each, and the same views were photographed and timed (Chrome 158
headless, 1440 x 900, a kinase and a protein-ligand complex of the benchmark set).
Mol\* was kept; the 3Dmol.js implementation, its dependency and the Canvas-2D stand-in were
removed.

| | Mol\* 5.13.1 | 3Dmol.js 3.0.0 |
|---|---|---|
| **Pictures** (decided first) | binding site: the ligand reads at once (bright carbons, silhouette lines, ambient occlusion), pocket sticks coloured by element, the two hinge hydrogen bonds visible; cartoon crisp, laid out along its long axes | binding site: ligand and thin grey sticks sink into the ribbons; cartoon good, but framed end-on by default |
| Race playback, two linked views | every frame within the display's refresh interval with hardware WebGL | the same, with a single long frame |
| Lambda morph | every frame within the display's refresh interval with hardware WebGL | the same |
| Software GL (SwiftShader, on the CPU) | usable for a look, not smooth: the race and the lambda morph advance in visible steps | the race the same; the lambda morph clearly smoother |
| First pointer move over a view | a visible stall, longest on the binding site, while the pick pass compiled; now linked in the background after load (`warmPrograms` in `src/mol-molstar/view.ts`): no visible stall | no stall |
| `bundle.html` with the same data (4.74 MB of it) | 8.37 MB (JavaScript 3.21 MB gzipped) | 6.79 MB (2.74 MB gzipped) |
| From `file://` | opens by double-click, no console message | the same |
| How it sits on its library | public classes below the plugin layer (Canvas3D, representations, DSSP, interaction detection, molecular surface); one WebGL context per view, released on dispose | needed its own ribbon mesh and DSSP, a rewrite of 3Dmol's shaders by text match for two-light shading, five private fields of 3Dmol, and a work-around for a vertex-array bug of 3Dmol 3.0.0 when views share a context |

Mol\* costs 1.58 MB more and is slower without a GPU. It was chosen because the binding-site and
cartoon pictures are what the page is judged by, both engines keep the display's refresh rate
with hardware WebGL, and it rests on the library's public classes
instead of patches that a library update would break.

## How it is built

```
results/*.json, *.csv ──scripts/collect_results.py──▶ src/data/results.json ──Parcel──▶ dist/ ──html-inline──▶ bundle.html
data/jacs_set, data/tyk2_openfe_benchmarks ──────────────────┘ (the "structures" block: what the 3D views draw)
```

`build.sh` runs that chain (CPU only, from Git Bash on Windows or bash inside WSL). When no result
file exists it falls back to `src/data/sample.json` and the page carries the sample banner.
`src/lib/types.ts` describes the data object; everything in it is optional, and the absence of a
block is drawn and worded.

What `build.sh` does around the chain:

- The first build installs the dependencies from the npm registry (`pnpm`, else `corepack pnpm`,
  else `npx pnpm@10`). With the project under `/mnt/c` inside WSL that is slow: minutes, not
  seconds. An install that did not complete (the usual cause is a connection that was cut) is
  tried once more by the script itself; if that fails too, the script ends with exit code 1 and
  two lines that name the usual causes and the remedy: run the same command again, and if it
  ends the same way, remove `node_modules` and run it again.
- `node_modules` is installed per platform (it holds binaries): an install made on Windows does
  not run inside WSL and vice versa, so the script records the platform and reinstalls once when
  it changes.
- Parcel runs with `--no-autoinstall`. Without it a Parcel that cannot find one of its plugins
  (an incomplete `node_modules`, a project path too long for Windows) calls the package manager
  itself and rewrites `package.json` and `pnpm-lock.yaml`: a build must not change tracked files.
- `--help` prints the header of the script; it reads itself through its resolved path, so it
  works however and from wherever the script is called. A relative `--results DIR` is looked for
  in the folder the command is run in and, when it is not there, in the script's folder.
- Exit codes: 0 `bundle.html` written, 1 an error. A results directory without one result file
  is not an error: the script says so in a box and builds the sample page.
- At the end it prints the check command with its full path, so that the line can be copied in
  the project root as well as here, and says what the check needs.

### The set point of demo1

A demo1 result file records no temperature of its thermostat, so on its own the page can only set
ON against OFF and never say how far both arms are from the set point. Both demos take that
temperature from one constant of `cupo_common.py`. The collector therefore copies demo2's
`settings.temperature_k` into demo1's settings, with `temperature_k_source` = "demo2 settings;
same cupo_common.py", when three things hold: demo1 records none, demo2 records a finite number,
and both files fingerprint the same `cupo_common.py` (`environment.code`). With a different or a
missing fingerprint nothing is copied (`adopt_set_point` in `scripts/collect_results.py`, covered
by `scripts/test_collect_results.py`; the sample goes through the same function). It is a
setting, not a measurement: no measured number is added or changed.

On the page (`setPointOf` in `src/lib/derive.ts`) the set point is a dashed line in the
temperature chart of the race, a row and a sentence in the inspector, a line in the temperature
panel of story scene 2, and a row, a line and a sentence in report 05; the sentence names the
source ("as demo2 records it; demo1 ran from the same cupo_common.py") and gives both offsets
with their signs. What lies behind an offset is not examined, and the Not checked list says
so. Without a set point the page draws none and lists the absolute temperature as not
checked.

### Files

| Path | Purpose |
|---|---|
| `build.sh` | collect, bundle, inline |
| `scripts/collect_results.py`, `make_sample.py`, `test_collect_results.py` | the collector (results and structures to one JSON, home directories masked), the synthetic sample, and their self-test (`python scripts/test_collect_results.py`) |
| `scripts/check_page.mjs` | the automated look at a built page |
| `index.html`, `src/main.tsx`, `src/App.tsx` | the entry (with the placeholder line and the theme that are there before the script has run); `App.tsx` mounts the story and the report into the shell |
| `src/workbench/Shell.tsx` | top bar, banner and notices, the three modes, the footer |
| `src/workbench/Workbench.tsx`, `ProjectRail.tsx`, `Inspector.tsx` | the three panes and the selection |
| `src/workbench/SystemStage.tsx`, `RaceStage.tsx`, `EdgeStage.tsx`, `stage.tsx` | the stages and what they share (transport, legend, display state) |
| `src/workbench/StorySlots.tsx` | the race and the binding site in their bare form, for scenes 1 and 5 of the story |
| `src/workbench/model.ts`, `race.ts`, `validation.ts`, `notChecked.ts`, `notices.ts`, `downloads.ts` | what is computed from the data: the project (with chain names and residue numbering), the race, the validation rows, what was not checked, the kind of data, the files |
| `src/workbench/charts.tsx`, `ResidueStrip.tsx`, `ui.tsx` | the small charts, the strip, the controls |
| `src/demo/` | the story: scenes, the lanes of the benchmark set, the time-to-solution explorer |
| `src/sections/` | the report: one file per section, `kit.tsx` and `report.css` for what they share |
| `src/components/chart/`, `src/components/ui/`, `src/components/kit.tsx` | chart primitives with table views, form controls, the page's error boundary |
| `src/lib/` | everything computed from the data that more than one mode uses: types, derived numbers, verdicts and sentences, data-quality flags and notices, caveats, formats, the time model and the protocol of an FEP edge, the provenance line, the address of the page |
| `src/mol/`, `src/mol-molstar/` | the 3D contract, its React wrapper, and the engine |
| `src/i18n/` | two languages without a key table: every call site carries both strings |
| `src/index.css`, `src/fonts.css`, `tailwind.config.cjs` | design tokens (both themes), the styles of the shell and the workbench, the embedded fonts |

`pnpm dev` starts a Vite development server on the same sources (`vite.config.ts`); the
deliverable is always built by `build.sh` with Parcel.

## Checking the page

`node scripts/check_page.mjs [PAGE.html] [--gl gpu|software|none] [--shots DIR] [--quick]` opens
the page in a headless Chrome or Edge, uses it with real input events, and exits with 1 when
something does not hold (2: it could not start, for instance with a Node.js older than 22 or
without a browser). It works from any folder (`node viz/on_off_dashboard/scripts/check_page.mjs`
in the project root checks the same `bundle.html`) and on a page built from any complete run:
the final results, the results of `run_all.sh --quick` (two reference systems, no benchmark
protein, a few frames), or the sample. What it checks:

- the shell: one opaque top bar with the name, the badge and the three modes; one language switch
  and one theme switch in every mode; one footer with the provenance (the span of the recorded
  runs) and the licence note, which sums up section 2.12 of the licence (performance, benchmark,
  accuracy or functionality data must not be distributed or disclosed to third parties
  without NVIDIA's prior written permission), and no string anywhere in the file, in
  either language, that draws the boundary around NVIDIA instead; the sample banner consistent
  with the data;
- every row of the project list fits 1440 x 900 and 1920 x 1080 without page scroll, in both
  themes and languages, with its sentence and without `NaN` on the page;
- every 3D view is drawn (with `--gl none`: every view says in words why it is not). The verdict
  follows what the browser offers and how many views failed: a browser that offers WebGL and a
  view that does not start is a failure, also when no view at all starts, and the drag, the
  shared camera of the race and the PNG then fail with it instead of being skipped;
- ON ÷ OFF on every system card is the quotient of the two rates printed on it; no PASS row lacks
  a measured value;
- a drag turns a view, and in the race a drag in either view turns both; the scrubber and the
  lambda slider are dragged; an arrow of the thermodynamic cycle switches the leg; the keys;
- the four downloads arrive on disk and look right; the CSV of one flagged and of one clean
  benchmark run carries, on every row, exactly the flags, the notes and the verdict the card of
  that run shows;
- the seven scenes of the story each state a sentence, scenes 1 and 5 hold the workbench's 3D
  views, and no panel of a scene cuts what it holds; the nine sections of the report are there
  and drawn;
- at rest: no animation frame is requested and no WebGL draw call is made; the race and the
  lambda sweep, started and then hidden, stop at once and stay paused when the document is shown
  again (the view redraws once when it comes back, so one-second windows are counted until one
  is at rest, ten at most; the player must not have moved and its button must offer Play); a spin turns, stops while the document is hidden, and ends on a press in the view (in a
  run without a benchmark protein, the view of the FEP edge is the one that is turned and spun);
- the label of the alchemical change stands clear of the atoms it names; on the ligand alone (the
  solvent leg) its leader ends, at λ 0 and at λ 1, within 14 px of an atom of the change that is
  on show and uncovered; the contact legend counts what the inspector's table lists; a leg switch
  keeps lambda and the pause, and the address follows the selection;
- numbers agree with each other: the differences in σ of the trajectory between the workbench and
  report section 05; every row that prints two wall times or clocks and their ratio; the part rows
  of the time explorer against their sums;
- data-quality marks: no chip of the headline panel of report 01 prints a range that holds the
  speedup of a flagged run of its group without the warning sign, held against the table of every
  measured speedup (with benchmark proteins in the data each group has its own chips; a run of
  reference systems alone has one headline about all systems, and its chip answers for them);
  the trajectory states the thermostat's set point with its source in the
  workbench and in report 05 alike, or lists the absolute temperature as not checked;
- the small charts at 1440 x 900 and 1920 x 1080, in both languages and with every choice of the
  switch above them on show in turn (T, ρ and U of the race; throughput and convergence of a
  leg): every text lies inside its drawing within 1 px, and no tick label runs into the title of
  the x axis;
- the report: a clicked section link is the one marked current; no raw id of a result file stands
  where a name belongs; the story comes back from the evidence at the scene it left, and its arrow
  keys still work after a click in a 3D view;
- smaller windows (1280 x 720, 1024 x 700, 800 x 700): the top bar inside the window, every 3D view
  at least 200 px high, the stage sentence at least 240 px wide, no heading or read-out of a small
  chart and no heading of the project list cut, every tick label of a small chart printing its
  tick exactly, reset view and save PNG live wherever a view is on show; wheeling the rail,
  clicking its checkboxes and tabbing through the controls never scrolls the document;
- Chinese: no visible text of three or more English words outside quotations of the result files,
  code, names and units (the leftovers are written to `english_left.txt` beside the pictures);
- print: the report is laid out for the sheet with nothing clipped and nothing outside its panel;
  the other modes print the line that names the report;
- nothing says "not drawn", and the console has no error, warning or exception.

`--shots DIR` saves every screen that is looked at (each kind of selection, each scene, each
section; dark and light, Chinese and English, both sizes, the smaller windows, every choice of
the chart switch with its curves drawn in full, the ligand alone at λ 0 and λ 1, the first sheet
of the print layout: about 210 pictures). Software rendering
(SwiftShader, on the CPU) is the default, so the check never touches the GPU; `--gl gpu` hands
the drawing to hardware WebGL instead.

The browser of a check has no network: it is started without a proxy and with a resolver that
finds no host, and with its own background traffic (component and model downloads) switched off.
The page needs none, a page that asked for something would fail and say so in the console, and
nothing but the files the page hands out arrives in the download folder of a run. That folder
and the browser's profile are created in the system's temporary directory and removed when the
check ends, also when it fails or is interrupted: the downloads are exports of the page's
results.

## Design

Archivo for text and Chivo Mono for numbers (embedded), hairline rules, squared corners, tabular
figures; dark by default, with the molecular workspace as the darkest surface. Colour is reserved
for data: OFF blue, ON green, status colours always with an icon and a word. No text is smaller
than 11 px. No purple gradients, no centred card as the layout, no Inter. Real focus states,
everything reachable by keyboard,
motion only where it explains something, and `prefers-reduced-motion` honoured (players then
start at their end state and never start by themselves).
