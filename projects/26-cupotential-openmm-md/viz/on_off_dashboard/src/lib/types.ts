/**
 * Shape of src/data/results.json: parts B, C and D of the project's data contract v2 with the
 * additions of v3 (real drug-discovery systems, one FEP file per leg, the binding summary), what
 * scripts/collect_results.py adds itself (the two demo1 series, the C-alpha RMSD / RMSF of the
 * trajectory, the "structures" block for the 3D views, the notices), plus the keys that only an
 * older file (v1) carries, marked "v1". Every field is optional: a result file can be partial (a
 * skipped system, an arm that failed, an interrupted run, an older format), and the page must
 * draw what is there and say what is not.
 *
 * Units are in the key names: _nm, _A (angstrom), _ps, _s, _kcal_mol, _kj_mol, _mib, _mhz, _w, _c.
 */

export type Num = number | null | undefined;
export type ArmKey = "off" | "on";
export type Ensemble = "nvt" | "npt";

export interface GpuTrace {
  t_s?: Num[];
  utilization_pct?: Num[];
  power_w?: Num[];
  temperature_c?: Num[];
  /** not in the contract; drawn when a file records it */
  clock_mhz?: Num[];
}

/** GpuSampler.summary(window) of cupo_common.py (contract A2). */
export interface GpuSummary {
  samples?: Num;
  /**
   * [start, end] of the timed section on the trace's time axis (seconds). Present when the
   * "under load" statistics were taken from the samples inside the timed section; absent in a
   * file without a window, where "under load" meant a utilisation of 50 % or more.
   */
  timed_window_s?: Num[];
  samples_under_load?: Num;
  memory_used_mib_max?: Num;
  temperature_c_max?: Num;
  temperature_c_p50?: Num;
  power_w_p50?: Num;
  power_w_p95?: Num;
  power_samples_dropped?: Num;
  utilization_pct_p50?: Num;
  clock_mhz_p50?: Num;
  clock_mhz_p05?: Num;
  clock_mhz_max?: Num;
  throttle_flags_under_load_hex?: string;
  throttle_flags_idle_hex?: string;
  /** share of the samples inside the timed section that carry a throttle flag */
  throttle_fraction_under_load?: Num;
  throttled?: boolean | null;
  trace?: GpuTrace;
}

/** The plugin's "convolution selection" line of an ON Context, parsed (contract A4). */
export interface PluginConvolution {
  potential?: string;
  energy?: string;
  both?: string;
  setup_ms?: Num;
  mesh?: Num[];
  support?: Num[];
  mode?: string;
  /** microseconds of the candidates the plugin timed before it chose, one value per output mode in the order potential-only, energy-only, both (upstream/include/cupo/kspace.h, cupo_kspace_convolution_info) */
  compact_us?: Num[];
  cufft_us?: Num[];
}

/** wait_for_quiet_gpu() of cupo_common.py (contract A1). */
export interface QuietCheck {
  quiet?: boolean | null;
  waited_s?: Num;
  foreign?: { utilization_pct?: Num; memory_used_mib?: Num; readings?: Num[][] } | null;
  budget_left_s?: Num;
}

/** host_snapshot() of cupo_common.py (contract A1). */
export interface HostSnapshot {
  loadavg_1m?: Num;
  cpu_canary_ms?: Num;
  cpu_canary_ratio?: Num;
}

/** Notes of cupo_common.make_sim (contract A5): which classes the arm really ran with. */
export interface SimNotes {
  engine?: string;
  ensemble?: string;
  timestep_fs?: Num;
  force?: string;
  integrator?: string;
  barostat?: string | null;
  precision?: string;
  deterministic_forces?: boolean;
  com_removal_every_steps?: Num;
  integrator_fallback_reason?: string;
  simulated?: boolean;
  /** demo3, ON arm: the fused alchemical force carries a cutoff expression */
  has_cutoff_expression?: boolean;
  /** seconds to build the Context; setup_seconds is the same value under its older name */
  context_seconds?: Num;
  setup_seconds?: Num;
}

/** environment_report() of cupo_common.py (contract A6). */
export interface Environment {
  date?: string;
  utc_offset?: string;
  python?: string;
  os?: string;
  openmm?: string;
  openmm_git_revision?: string;
  plugin?: string;
  simulated?: boolean;
  platform?: string;
  precision?: string;
  gpu?: { name?: string; driver?: string; memory_total_mib?: Num; memory_used_mib?: Num; temperature_c?: Num } | null;
  gpu_clocks_locked?: boolean;
  gpu_limits?: { power_limit_w?: Num; clock_max_graphics_mhz?: Num; clock_max_memory_mhz?: Num } | null;
  cpu?: string;
  wsl?: boolean;
  loadavg_1m?: Num;
  cuda_runtime?: Record<string, string>;
  packages?: Record<string, string>;
  env_vars?: Record<string, string>;
  command?: string;
  /** {file name: first 16 hex digits of its sha256} of the measuring code */
  code?: Record<string, string>;
  quiet_check?: { utilization_limit_pct?: Num; samples?: Num; pause_s?: Num; settle_s?: Num; wait_budget_s?: Num };
  cuda_cache_disabled?: boolean;
}

export interface StartInfo {
  ensemble?: string;
  equil_steps?: Num;
  prepare_seconds?: Num;
  box_nm?: Num[];
  potential_energy_kj_mol?: Num;
}

/** One repeat of an arm (REPEAT in contract B). */
export interface Repeat {
  order_position?: Num;
  /** how often the repeat was measured: 1 plus the number of voided, disturbed attempts */
  attempts?: Num;
  ns_per_day_per_gpu_board_watt?: Num;
  blocks_ns_per_day?: Num[];
  block_steps?: Num;
  n_blocks?: Num;
  ns_per_day?: Num;
  spread_pct?: Num;
  stable?: boolean;
  finite?: boolean;
  /** true: another job used the GPU; null: the quiet-GPU check could not tell */
  disturbed?: boolean | null;
  gpu_quiet_check?: { before?: QuietCheck; after?: QuietCheck };
  host?: HostSnapshot;
  context_seconds?: Num;
  first_use_seconds?: Num;
  warmup_seconds?: Num;
  probe_ms_per_step?: Num;
  calibration_block_seconds?: Num;
  timed_window_unix?: Num[];
  gpu?: GpuSummary;
  plugin_convolution?: PluginConvolution | null;
}

/** One arm of a demo2 measurement (ARM in contract B). */
export interface Arm {
  /** median of the pooled timed blocks of all repeats */
  ns_per_day?: Num;
  ns_per_day_low?: Num;
  ns_per_day_high?: Num;
  /** what low and high are: "min-max" below 40 pooled blocks, else "p05-p95" */
  bounds_kind?: string;
  /** smallest and largest pooled block, whatever bounds_kind says */
  ns_per_day_min?: Num;
  ns_per_day_max?: Num;
  /** 100 x (max - min) / median of ns_per_day_per_repeat; above 10 raises the flag repeats_disagree */
  repeats_disagreement_pct?: Num;
  /** medians over the repeats of the per-repeat GPU summaries */
  clock_mhz_p50_median?: Num;
  power_w_p50_median?: Num;
  temperature_c_p50_median?: Num;
  /** v1 */
  ns_per_day_p05?: Num;
  /** v1 */
  ns_per_day_p95?: Num;
  ms_per_step?: Num;
  /** v1 */
  ms_per_step_p95?: Num;
  n_blocks?: Num;
  n_repeats?: Num;
  blocks_ns_per_day?: Num[];
  ns_per_day_per_repeat?: Num[];
  repeats?: Repeat[];
  /** repeats measured while another job used the GPU; only 0 is a clean result */
  disturbed_repeats?: Num;
  /** v1: steps per timed block (v2 records it per repeat) */
  block_steps?: Num;
  /** seconds to build the Context, median over the repeats */
  context_seconds?: Num;
  /** seconds of the first step and energy read-out, where the plugin does its deferred device set-up */
  first_use_seconds?: Num;
  /** v1: Context creation under its older name */
  setup_seconds?: Num;
  steps_timed?: Num;
  stable?: boolean;
  finite?: boolean;
  throttled_any?: boolean;
  /** summary of the typical repeat, with its trace */
  gpu?: GpuSummary;
  ns_per_day_per_gpu_board_watt?: Num;
  /** v1 */
  ns_per_day_per_watt?: Num;
  notes?: SimNotes;
  plugin_convolution?: PluginConvolution | null;
  wholeStepGraphCaptureCount?: Num;
  wholeStepGraphReplayCount?: Num;
}

export interface Run {
  off?: Arm;
  on?: Arm;
  speedup?: Num;
  /** an envelope from opposite bounds of the two arms, not a confidence interval */
  speedup_low?: Num;
  speedup_high?: Num;
  speedup_per_repeat?: Num[];
  speedup_per_repeat_min?: Num;
  speedup_per_repeat_max?: Num;
  clock_ratio_on_over_off?: Num;
  /** flag codes per arm and for the run as a whole; absent in a v1 file */
  flags?: Partial<Record<"off" | "on" | "run", string[]>>;
  /**
   * Codes of what is true of the run without being a defect of the measurement. "clock_mismatch":
   * the two arms ran at GPU clocks more than 5 % apart (the page prints the ratio with the board
   * power of both arms and names no cause). Shown as notes; they do not make a run unclean.
   */
  notes?: string[];
  /** no flag anywhere; absent in a v1 file */
  clean?: boolean;
}

export interface Accuracy {
  rel_energy_diff?: Num;
  rel_force_rmse?: Num;
  energy_on_kj_mol?: Num;
  energy_off_kj_mol?: Num;
}

/** The three engines against one converged reference (contract B, accuracy.reference). */
export interface ReferenceAccuracy {
  description?: string;
  energy_reference_kj_mol?: Num;
  off_rel_force_rmse?: Num;
  on_prolate_rel_force_rmse?: Num;
  on_pme_rel_force_rmse?: Num;
  off_rel_energy_diff?: Num;
  on_prolate_rel_energy_diff?: Num;
  on_pme_rel_energy_diff?: Num;
}

export interface MdSystem {
  spec?: string;
  name?: string;
  description?: string;
  /** "JACS / FEP+ benchmark set" or "reference" (contract v3) */
  group?: string;
  n_atoms?: Num;
  start?: StartInfo;
  accuracy?: { prolate?: Accuracy; pme?: Accuracy; reference?: ReferenceAccuracy | null; reference_error?: string | null };
  runs?: Partial<Record<Ensemble, Run>>;
  skipped?: string;
  errors?: Record<string, string>;
  refusals?: Record<string, string>;
}

/** demo2_md_on_off.json (contract B). */
export interface MdBlock {
  kind?: string;
  environment?: Environment;
  /** n_blocks, min_block_seconds, repeats, order, wait budget, thresholds, reproduce, ... */
  settings?: Record<string, unknown>;
  systems?: MdSystem[];
  summary?: { n_requested?: Num; n_runs?: Num; n_clean?: Num; n_flagged?: Num };
  /** the wait for a quiet GPU used up its budget: voided measurements were no longer repeated */
  quiet_wait_budget_exhausted?: boolean;
  /**
   * Written while demo2 runs and removed when it ends normally. A file that still carries it
   * comes from a run that was interrupted or whose process aborted after `last_step`.
   */
  incomplete?: { last_step?: string; note?: string } | null;
}

export interface MeanSem {
  mean?: Num;
  sem_naive?: Num;
  /** standard error from `n_blocks` block means over the second half of the run */
  sem_block?: Num;
  n_blocks?: Num;
  /** samples per block */
  block_samples?: Num;
}

export interface Demo1Result {
  steps?: Num;
  wall_seconds?: Num;
  ns_per_day_including_reporting?: Num;
  /** median, p05 and p95 over the report intervals (each includes one energy read-out) */
  ns_per_day_p50?: Num;
  ns_per_day_p05?: Num;
  ns_per_day_p95?: Num;
  interval_ms_per_step?: Num[];
  n_intervals?: Num;
  timed_window_unix?: Num[];
  context_seconds?: Num;
  first_use_seconds?: Num;
  warmup_seconds?: Num;
  host?: HostSnapshot;
  gpu_quiet_check?: { before?: QuietCheck; after?: QuietCheck };
  quiet_check_unavailable?: boolean;
  temperature_k?: MeanSem;
  density_g_ml?: MeanSem;
  potential_kj_mol?: MeanSem;
  samples?: Num;
  gpu?: GpuSummary;
  csv?: string;
  /** another job shared the GPU before or after this arm ran; null: the check could not tell */
  disturbed?: boolean | null;
}

/** One demo1 CSV as column arrays (added by scripts/collect_results.py). */
export interface Demo1Series {
  time_ps?: Num[];
  temperature_k?: Num[];
  potential_kj_mol?: Num[];
  volume_nm3?: Num[];
  density_g_ml?: Num[];
  rows_in_file?: Num;
  stride?: Num;
  file?: string;
}

export interface Demo1Comparison {
  temperature_diff_k?: Num;
  /** the difference over the combined block standard error (signed) */
  temperature_diff_sigma?: Num;
  density_diff_g_ml?: Num;
  density_diff_sigma?: Num;
  potential_diff_kj_mol?: Num;
  potential_diff_sigma?: Num;
  speed_ratio?: Num;
  /** which two numbers the ratio is made of, in words */
  speed_ratio_basis?: string;
  speed_ratio_note?: string;
}

/** demo1_simple_md.json plus its two CSV series (contract C). */
export interface MdValidationBlock {
  environment?: Environment;
  system?: string;
  n_atoms?: Num;
  ensemble?: string;
  start?: StartInfo;
  settings?: {
    ps?: Num;
    report_ps?: Num;
    equil_ps?: Num;
    timestep_fs?: Num;
    com_removal_every_steps?: Num;
    /** the system as demo1 was asked for it ("tyk2"): also the key of structures.targets */
    system_spec?: string;
    seed?: Num;
    /** the most frames demo1 writes per arm */
    frame_limit?: Num;
    /**
     * The thermodynamic settings of the two arms. A demo1 that does not record them writes none of
     * these keys; the page then compares ON with OFF only and says nothing about a set point.
     */
    temperature_k?: Num;
    /**
     * Set by collect_results.py when demo1's own file records no temperature and the collector
     * took it from demo2's settings: both files fingerprint the same cupo_common.py, the module
     * both demos take their temperature from ("demo2 settings; same cupo_common.py").
     */
    temperature_k_source?: string;
    pressure_bar?: Num;
    friction_per_ps?: Num;
    hydrogen_mass_amu?: Num;
    reproduce?: string;
  } & Record<string, unknown>;
  results?: Partial<Record<ArmKey, Demo1Result>>;
  comparison?: Demo1Comparison;
  errors?: Record<string, string>;
  series?: Partial<Record<ArmKey, Demo1Series>>;
  quiet_wait_budget_exhausted?: boolean;
}

/** The frames of one arm in demo1_frames.json (FR in contract C). */
export interface ArmFrames {
  n_frames?: Num;
  /** frames demo1 wrote, before collect_results.py thinned them */
  n_frames_in_file?: Num;
  n_atoms?: Num;
  time_ps?: Num[];
  box_nm?: Num[][];
  encoding?: string;
  /** base64 of frames x atoms x 3 int16 little-endian; coordinate = value / 32767 x box length */
  xyz?: string;
  /**
   * Added by collect_results.py (schema 2 only): the C-alpha RMSD in angstrom of every kept frame
   * to the arm's first kept frame, after a least-squares superposition on it. One value per frame
   * of `time_ps`; the first is 0.
   */
  rmsd_ca_A?: Num[];
}

/** Added by collect_results.py to a frames block of schema 2: the C-alpha fluctuation per residue. */
export interface FramesRmsf {
  /**
   * Per residue of `residue_keys`: the root-mean-square deviation in angstrom of its C-alpha atom
   * from its mean position over the arm's kept frames, each superposed on the arm's first frame.
   */
  off?: Num[];
  on?: Num[];
  /** `${chain}:${resid}` of the residues that have a C-alpha atom, in the order of the chain */
  residue_keys?: string[];
  /** what was computed, in words */
  method?: string;
}

/** demo1_frames.json (contract C): solute atoms and water oxygens of both trajectories. */
export interface FramesBlock {
  schema?: Num;
  selection?: string;
  /** schema 2 (a system with a macromolecule) adds name, resname, resid and chain per kept atom */
  atoms?: { element?: string[]; solute?: boolean[]; name?: string[]; resname?: string[]; resid?: Num[]; chain?: string[] };
  bonds_solute?: Num[][];
  arms?: Partial<Record<ArmKey, ArmFrames>>;
  /** absent for schema 1 (no residues) and when the frames could not be analysed */
  rmsf_ca_A?: FramesRmsf | null;
}

export interface HamiltonianEntry {
  rel_energy_diff?: Num;
  rel_force_rmse?: Num;
  rel_force_diff_alchemical?: Num;
  energy_on_kj_mol?: Num;
  energy_off_kj_mol?: Num;
  within_limits?: boolean;
}

export interface HamiltonianRow {
  lambda?: Num;
  pme?: HamiltonianEntry;
  prolate?: HamiltonianEntry;
}

export interface FepWindow {
  lambda?: Num;
  /** "shared" | "per-window": how this window got its Context */
  contexts?: string;
  gpu_quiet_check?: { before?: QuietCheck; after?: QuietCheck };
  /** the parts of the set-up, in the order they happen; setup_s is their sum */
  context_s?: Num;
  first_use_s?: Num;
  /** moving a shared Context to this window (contract v3; 0 with one Context per window) */
  state_switch_s?: Num;
  warmup_s?: Num;
  thermal_warmup_s?: Num;
  first_sweep_s?: Num;
  setup_s?: Num;
  dynamics_s?: Num;
  energy_s?: Num;
  n_samples?: Num;
  ns_per_day?: Num;
  /** over the timed chunks (one chunk = the dynamics between two energy sweeps) */
  ns_per_day_p50?: Num;
  dynamics_ms_per_step_p05?: Num;
  dynamics_ms_per_step_p50?: Num;
  dynamics_ms_per_step_p95?: Num;
  n_chunks?: Num;
  energy_ms_per_sweep?: Num;
  timed_window_unix?: Num[];
  /** all reduced potentials finite */
  finite?: boolean;
  /** another job used the GPU while this window was sampled (still so after the retries); null: could not tell */
  disturbed?: boolean | null;
  /** how often the window was sampled: 1 plus the number of voided, disturbed attempts */
  attempts?: Num;
  plugin_convolution?: PluginConvolution | null;
  host?: HostSnapshot;
  notes?: SimNotes;
  gpu?: GpuSummary;
  wholeStepGraphCaptureCount?: Num;
  wholeStepGraphReplayCount?: Num;
}

export interface FepConvergence {
  fraction?: Num[];
  forward_dg?: Num[];
  forward_ddg?: Num[];
  reverse_dg?: Num[];
  reverse_ddg?: Num[];
}

/** One arm of demo3 (E in contract D). */
export interface FepEngine {
  dg_kcal_mol?: Num;
  ddg_kcal_mol?: Num;
  dg_all_samples_kcal_mol?: Num;
  ddg_all_samples_kcal_mol?: Num;
  windows?: FepWindow[];
  wall_dynamics_s?: Num;
  wall_energy_s?: Num;
  wall_total_s?: Num;
  wall_setup_s?: Num;
  wall_total_with_setup_s?: Num;
  /** what an arm pays once per leg when one Context serves every window (contract v3) */
  one_off_s?: {
    context_s?: Num;
    first_use_s?: Num;
    first_sweep_s?: Num;
    total_s?: Num;
    window?: Num;
    kind?: string;
    disturbed?: boolean | null;
  } | null;
  /** Contexts the arm built in this leg (1 when shared and never rebuilt) */
  n_contexts?: Num;
  /** the one-off costs of Contexts that had to be rebuilt */
  one_off_repeats?: unknown[];
  wall_one_off_s?: Num;
  wall_thermal_warmup_s?: Num;
  /** everything the arm waited for in this leg, as it was run */
  wall_time_to_solution_s?: Num;
  quiet_check_unavailable_windows?: Num;
  disturbed_windows?: Num;
  ns_per_day_median?: Num;
  clock_mhz_p50_median?: Num;
  temperature_c_p50_median?: Num;
  neighbour_overlap?: Num[];
  min_neighbour_overlap?: Num;
  statistical_inefficiency?: Num[];
  n_decorrelated_per_window?: Num[];
  n_samples_per_window?: Num[];
  overlap_matrix?: Num[][];
  free_energy_profile?: { state?: Num; lambda?: Num; dg_kcal_mol?: Num; ddg_kcal_mol?: Num }[];
  convergence?: FepConvergence;
  integrators?: string[];
  gpu_memory_mib_max?: Num;
  gpu_temperature_c_max?: Num;
  gpu_throttled?: boolean;
  note?: string;
}

/**
 * comparison.time_to_solution (contract v3). The wall time of an arm for a window length L (ps)
 * is modelled as one_off x (1 if one Context is shared, else n_windows) + n_windows x
 * (overhead + L x sampling_s_per_ps); the break-even is where the two arms' model times are equal.
 */
export interface TimeToSolution {
  /** everything the arm waited for in this leg, as it was run */
  measured?: { off_s?: Num; on_s?: Num; speedup?: Num } | null;
  one_off_s_off?: Num;
  one_off_s_on?: Num;
  per_window_overhead_s_off?: Num;
  per_window_overhead_s_on?: Num;
  sampling_s_per_ps_off?: Num;
  sampling_s_per_ps_on?: Num;
  n_windows?: Num;
  break_even_ps_per_window?: { shared?: Num; per_window?: Num } | null;
  break_even_reason?: { shared?: string | null; per_window?: string | null } | null;
  /** the model above as a formula, and what the numbers are (measured or extrapolated), in words */
  model?: string;
  note?: string;
  one_off_parts_off?: { context_s?: Num; first_use_s?: Num; first_sweep_s?: Num };
  one_off_parts_on?: { context_s?: Num; first_use_s?: Num; first_sweep_s?: Num };
  contexts?: string;
  production_ps_actual?: Num;
  includes?: string;
  excludes?: string;
  [key: string]: unknown;
}

/**
 * The comparison block of demo3 (contract D). It is built only from the windows that are clean
 * and finite in both arms, paired by index. Keys this interface does not name (the breakdown of
 * the set-up, for example) are read through the index signature.
 */
export interface FepComparison {
  /** the wall time of the leg and its linear model in both ways of using Contexts (contract v3) */
  time_to_solution?: TimeToSolution | null;
  n_windows_used?: Num;
  windows_used?: Num[];
  windows_excluded?: { index?: Num; reason?: string }[];
  /** what the older per-window keys of a shared-Context run are computed from */
  per_window_reading?: { source?: string; note?: string } | null;
  /** set when no window is left: the ratios are then null */
  void_reason?: string;
  dynamics_speedup?: Num;
  dynamics_speedup_per_window?: Num[];
  dynamics_speedup_per_window_median?: Num;
  dynamics_speedup_per_window_min?: Num;
  dynamics_speedup_per_window_max?: Num;
  energy_sweep_ratio_off_over_on?: Num;
  total_speedup?: Num;
  /** OFF / ON of sampling plus set-up, at the window length that was run */
  sampling_plus_setup_speedup?: Num;
  /** the same value under its older name */
  total_speedup_including_setup?: Num;
  /** what the ratio above leaves out, in words */
  excludes?: string;
  whole_step_graph_replays_on?: Num;
  dg_difference_kcal_mol?: Num;
  dg_combined_sigma_kcal_mol?: Num;
  plain_md_npt_speedup_reference?: { system?: string; n_atoms?: Num; speedup?: Num } | null;
  plain_md_reference_rejected?: string;
  /** median set-up per window */
  setup_s_per_window_off?: Num;
  setup_s_per_window_on?: Num;
  /** wall seconds of sampling (dynamics + energy re-evaluation) per ps of production_ps_actual */
  sampling_s_per_ps_off?: Num;
  sampling_s_per_ps_on?: Num;
  /** window length at which the two arms' times including set-up are equal, a linear extrapolation; break_even_reason says which case applies */
  break_even_ps_per_window?: Num;
  /** "crossover" | "on_always_ahead" | "on_never_ahead" */
  break_even_reason?: string;
  /** the same quotient read as total sampling when one Context serves all windows */
  break_even_ps_total_one_context?: Num;
  setup_conditions?: { cuda_cache_disabled?: boolean; contexts_per_arm?: Num };
  clock_ratio_on_over_off?: Num;
  [key: string]: unknown;
}

/** One atom of the hybrid ligand (contract D, "ligand"). */
export interface LigandAtom {
  element?: string;
  /** "core": in both end states; "unique_old": only at lambda 0; "unique_new": only at lambda 1 */
  role?: string;
  xyz_nm?: Num[];
}

/** demo3_fep_on_off.json (contract D). */
export interface FepBlock {
  kind?: string;
  environment?: Environment;
  edge?: string;
  /** contract v3: which edge, which leg ("complex" | "solvent"), how Contexts were used ("shared" | "per-window"), where the system came from */
  edge_id?: string;
  leg?: string;
  contexts?: string;
  system_source?: string;
  /** {file under data/: first 16 hex digits of its sha256} of the inputs the leg was built from */
  system_source_files?: Record<string, string>;
  /** one id for the legs written by one demo3 process */
  run_id?: string;
  /** what demo3 noted while it ran and went on (empty for a run without incident) */
  recorded_problems?: unknown[];
  /** how OpenFE built the hybrid system: versions, atom classes, charge check, conventions */
  openfe?: {
    openfe?: string;
    charges?: string;
    small_molecule_forcefield?: string;
    mapped_atoms?: Num;
    atom_classes?: { unique_old_atoms?: Num; unique_new_atoms?: Num; core_atoms?: Num; environment_atoms?: Num };
    ligand_charges?: { max_abs_diff_a_e?: Num; max_abs_diff_b_e?: Num; tolerance_e?: Num; ok?: boolean };
    prepared_with?: string;
    /** the hydrogen mass of the alchemical system, amu (hydrogen mass repartitioning) */
    hydrogen_mass_amu?: Num;
    /** how a leg that demo3 builds itself (the solvent leg) was set up: the solvent padding around the ligand, nm; null for a leg that came prepared */
    padding_nm?: Num;
    /** the salt added to that leg, mol/L, and whether its net charge was neutralised */
    ion_concentration_molar?: Num;
    neutralized?: boolean;
    /** how the nonbonded interactions are cut: cutoff, switching distance, dispersion correction */
    conventions?: { cutoff_nm?: Num; lj_switch_distance_nm?: Num; native_dispersion_correction?: boolean; use_dispersion_correction?: boolean } & Record<string, unknown>;
  } & Record<string, unknown>;
  n_atoms?: Num;
  n_windows?: Num;
  /** the nominal window length; production_ps_actual is what was simulated */
  production_ps?: Num;
  production_ps_actual?: Num;
  sample_ps?: Num;
  equilibration_ps?: Num;
  lambdas?: Num[];
  temperature_k?: Num;
  pressure_bar?: Num;
  timestep_fs?: Num;
  settings?: Record<string, unknown>;
  on_method?: string;
  fused_mask?: string | null;
  box_nm?: Num[];
  ligand?: { atoms?: LigandAtom[]; bonds?: Num[][] } | null;
  hamiltonian_check?: HamiltonianRow[];
  hamiltonian_check_method?: string;
  hamiltonian_check_ok?: boolean;
  /** the limits demo3 applied: per splitting either [energy, forces, ligand forces] or an object keyed like a row entry */
  hamiltonian_check_limits?: Partial<Record<"pme" | "prolate", Num[] | Partial<Record<keyof HamiltonianEntry, Num>>>>;
  /** whose coordinates the check used: every lambda state is evaluated on this one configuration */
  hamiltonian_check_coordinates?: { window?: Num; lambda?: Num };
  /** {splitting: error text}: present only when the comparison for the splitting that was not sampled did not complete */
  hamiltonian_check_errors?: Record<string, string>;
  /** how far demo3 had come when the file was written: setup ... sampling ... complete */
  stage?: string;
  /** the run picked up the finished windows of an interrupted one */
  resumed?: unknown;
  quiet_wait_budget_exhausted?: boolean;
  /** the windows finished so far, while sampling is still running; removed once `engines` is final */
  engines_partial?: Partial<Record<ArmKey, FepEngine>>;
  /** the ON windows that had finished when the ON arm failed or was refused part-way */
  on_partial?: FepEngine;
  engines?: Partial<Record<ArmKey, FepEngine>>;
  comparison?: FepComparison;
  /** the comparison could not be built after the measurement was complete */
  comparison_error?: string;
  on_refused?: string;
  on_failed?: { stage?: string; error?: string };
}

/** One ligand of the binding summary (LIG in contract v3). */
export interface BindingLigand {
  name?: string;
  exp_dg_kcal_mol?: Num;
  smiles?: string | null;
  /** a 2D depiction as an SVG document; shown as an image, never inserted as markup */
  svg?: string;
  atoms?: { element?: string; xyz_nm?: Num[]; role?: string }[];
  bonds?: Num[][];
}

/** One engine of the binding summary (B in contract v3). */
export interface BindingEngine {
  dg_complex_kcal_mol?: Num;
  dg_complex_sigma?: Num;
  dg_solvent_kcal_mol?: Num;
  dg_solvent_sigma?: Num;
  /** complex minus solvent */
  ddg_bind_kcal_mol?: Num;
  ddg_bind_sigma?: Num;
}

/** demo3_fep_binding.json (contract v3): the relative binding free energy from the two legs, and the experiment. */
export interface BindingBlock {
  kind?: string;
  environment?: Environment;
  edge?: {
    target?: string;
    ligand_a?: BindingLigand;
    ligand_b?: BindingLigand;
    /** {atom index of ligand_a: atom index of ligand_b} of the atoms both ligands share */
    mapping?: Record<string, Num>;
    n_mapped?: Num;
    source?: string;
    /** the protein whose frame the ligand coordinates are in, relative to the project */
    protein_pdb?: string;
  };
  legs?: Record<string, string>;
  engines?: Partial<Record<ArmKey, BindingEngine>>;
  experiment?: { ddg_bind_kcal_mol?: Num; source?: string } | null;
  comparison?: {
    on_minus_off_kcal_mol?: Num;
    /** the two engines' ddG errors in quadrature */
    on_minus_off_combined_sigma_kcal_mol?: Num;
    /** the difference over that combined error */
    on_minus_off_sigma?: Num;
    off_minus_experiment_kcal_mol?: Num;
    on_minus_experiment_kcal_mol?: Num;
    /** the distance from experiment over the engine's own statistical error (experiment taken as exact) */
    off_minus_experiment_sigma?: Num;
    on_minus_experiment_sigma?: Num;
    wall_s_off?: Num;
    wall_s_on?: Num;
    time_to_solution_speedup?: Num;
    time_to_solution_windows?: Record<string, { used?: Num; excluded?: Num }>;
  } | null;
  /** settings in which the two legs differ although they should not (empty when they agree) */
  legs_differ_in?: string[];
  reproduce?: Record<string, string>;
  /** per leg: how many windows of what length, and how Contexts were used */
  windows?: Record<string, { n_windows?: Num; production_ps_actual?: Num; contexts?: string }>;
  /** what this number is and is not, in demo3's words */
  note?: string;
}

/** One chain of a structure: residue numbers as they are in the PDB text. */
export interface ChainInfo {
  id?: string;
  n_residues?: Num;
  first_resid?: Num;
  last_resid?: Num;
}

/**
 * One protein of the JACS / FEP+ benchmark set for the 3D view (structures.targets[name]; the
 * name is that of the demo2 system). `pdb` follows src/mol/api.ts: ATOM records of the heavy
 * atoms in the standard columns, a TER record after every chain, END; angstrom; no HELIX / SHEET
 * records. Atom i of the text has serial number i + 1.
 */
export interface TargetStructure {
  /** "MCL1", "Thrombin", ... */
  title?: string;
  /** the file the atoms were taken from, relative to the project */
  source?: string;
  /** what was kept and what was done to the coordinates, in words */
  selection?: string;
  /** atoms of the whole solvated system in the file (protein, water, ions) */
  n_atoms_system?: Num;
  /** heavy atoms of the protein, the atoms of `pdb` */
  n_atoms?: Num;
  n_residues?: Num;
  n_chains?: Num;
  chains?: ChainInfo[];
  /** edges of the periodic box of the solvated system, angstrom; null when the file has none */
  box_A?: Num[] | null;
  pdb?: string;
  /**
   * {chain: [nx, ny, nz]}: chains that were moved by whole box edges to the periodic image beside
   * the largest chain, so that one complex is drawn as one body. Absent when nothing was moved.
   */
  periodic_images_moved?: Record<string, Num[]>;
  /** chains numbered 1, 2, ... because the file's residue numbers were not unique. Absent otherwise. */
  renumbered_chains?: string[];
}

/** One atom of the hybrid ligand of structures.tyk2_site, in the order of the HETATM records. */
export interface SiteLigandAtom {
  /** the atom name in the PDB text: element + running number, unique in the ligand */
  name?: string;
  /** "LIG": in both end states; "LGA": only in ligand A; "LGB": only in ligand B */
  group?: string;
  element?: string;
  /** the atom's index in fep_binding.edge.ligand_a.atoms / ligand_b.atoms; null where it has none */
  index_a?: Num;
  index_b?: Num;
}

/**
 * The binding site for the 3D view (structures.tyk2_site): the protein's heavy atoms in the frame
 * of the ligand coordinates, then the alchemical ligand as HETATM records of chain L (residue
 * LIG 1 = common core, LGA 2 = only ligand A, LGB 3 = only ligand B; every atom, hydrogens
 * included) with CONECT records for its bonds.
 */
export interface SiteStructure {
  title?: string;
  /** "TYK2" */
  target?: string;
  source?: string;
  /** where the ligand came from: the binding summary, or the dataset's SDF file (ligand A alone) */
  ligand_source?: string;
  selection?: string;
  pdb?: string;
  ligand_a?: string;
  /** null when no binding summary gave the atom mapping: the ligand is then plain (all LIG) */
  ligand_b?: string | null;
  /** `${chain}:${resid}` of the residues with a heavy atom within pocket_cutoff_A of a heavy atom of the ligand */
  pocket_residues?: string[];
  pocket_cutoff_A?: Num;
  /** atoms in LIG, LGA and LGB (hydrogens included) */
  n_core?: Num;
  n_only_a?: Num;
  n_only_b?: Num;
  n_atoms_protein?: Num;
  n_residues?: Num;
  n_chains?: Num;
  chains?: ChainInfo[];
  ligand_atoms?: SiteLigandAtom[];
  /**
   * Which chain of which entry of structures.targets is this protein, residue for residue (the
   * same residue names in the same order): residue number here = number there + resid_offset.
   * The site is numbered as the crystal structure, the benchmark system (and the trajectory
   * frames of the same target) from 1; this is the link between pocket residues and the
   * per-residue analysis of the trajectory. null when no target chain matches.
   */
  same_chain_as?: { target?: string; chain?: string; resid_offset?: Num } | null;
}

/** What the 3D views draw, written by collect_results.py from the structure files under data/. */
export interface StructuresBlock {
  /** keyed by the name of a demo2 system; the reference systems (benzene, DHFR, water) have none */
  targets?: Record<string, TargetStructure | null> | null;
  tyk2_site?: SiteStructure | null;
}

/** What scripts/collect_results.py has to say about the files it read (a stale file it ignored, for example). */
export interface CollectorNotice {
  id?: string;
  /**
   * "info": something is not there; "warn": something is there but is not what it seems, or was
   * left out; "crit": numbers on the page are partial or are not measurements.
   */
  kind?: string;
  head?: string;
  text?: string;
  /** the same in Chinese; a file without them is from an older collector */
  head_zh?: string;
  text_zh?: string;
  /**
   * The field of this data object the notice puts into words ("md.incomplete",
   * "fep_legs.complex.stage", "simulated"). A page that announces that field itself shows one of
   * the two, not both. Absent on notices about files, which only the collector can know.
   */
  restates?: string;
}

/** The whole data object: written by scripts/collect_results.py, or the synthetic sample. */
export interface Dashboard {
  generated?: string;
  source?: "measured" | "sample";
  note?: string;
  results_dir?: string | null;
  simulated?: boolean;
  environment?: Environment | null;
  md_validation?: MdValidationBlock | null;
  frames?: FramesBlock | null;
  md?: MdBlock | null;
  /** the one-leg result of an older demo3 (demo3_fep_on_off.json); null when per-leg files exist */
  fep?: FepBlock | null;
  /** contract v3: one FEP block per leg, keyed by the leg's name ("complex", "solvent") */
  fep_legs?: Record<string, FepBlock | null> | null;
  fep_binding?: BindingBlock | null;
  /** null when the collector ran without the project's data directory (--no-structures) */
  structures?: StructuresBlock | null;
  notices?: CollectorNotice[] | null;
}
