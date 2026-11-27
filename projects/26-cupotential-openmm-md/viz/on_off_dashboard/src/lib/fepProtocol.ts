/**
 * The protocol of one FEP leg, read only from what its result file records: force field and
 * charges, hydrogen mass and time step, temperature and pressure, cutoffs, equilibration,
 * sampling, the lambda schedule and where the system came from. A key the file does not carry is
 * printed as "not recorded": no value is filled in from what the demo usually does. One fact is
 * the measuring script's and not a key of the file, and is worded as such: demo3 equilibrates
 * every window on stock OpenMM, so that both arms start from one state.
 *
 * The values that are sentences of the result file (how the system was prepared, its source) are
 * marked `verbatim`: they are data, quoted word for word.
 */
import { fixed, isNum, simLength } from "./format";
import type { FepBlock } from "./types";
import { bi } from "./words";
import type { Bi } from "./words";

export interface ProtocolRow {
  key: string;
  label: Bi;
  value: Bi;
  /** the value is a string of the result file, quoted as it is */
  verbatim?: boolean;
}

const MISSING = bi("没有记录", "not recorded");

const same = (text: string): Bi => bi(text, text);

export function fepProtocol(fep: FepBlock | null | undefined): ProtocolRow[] {
  if (!fep) return [];
  const openfe = fep.openfe;
  const conventions = openfe?.conventions;
  const text = (value: unknown): Bi => (typeof value === "string" && value.trim() ? same(value.trim()) : MISSING);
  const lambdas = (fep.lambdas ?? []).filter(isNum);
  // one number of decimals for the whole schedule: the fewest that print every value as the schedule means it (0.30000000000000004 is 0.3)
  const lambdaDigits = Math.max(
    1,
    ...lambdas.map((value) => {
      const rounded = Number(value.toFixed(6));
      for (let digits = 0; digits < 6; digits++) if (Math.abs(rounded - Number(rounded.toFixed(digits))) < 1e-9) return digits;
      return 6;
    }),
  );
  const charges = typeof openfe?.charges === "string" && openfe.charges ? openfe.charges : null;
  // How the system was prepared: the sentence of the result file where it has one (the complex leg
  // quotes its fixture). A leg that has none (the solvent leg is built by demo3 itself) still records
  // the box padding, the salt and whether it was neutralised: those are listed, each only when its
  // key is there, and what the file is silent about is named as not recorded.
  const preparedWith = typeof openfe?.prepared_with === "string" && openfe.prepared_with.trim() ? openfe.prepared_with.trim() : null;
  const parts: Bi[] = [
    isNum(openfe?.padding_nm) ? bi(`溶剂层厚度 ${fixed(openfe.padding_nm, 1)} nm`, `solvent padding ${fixed(openfe.padding_nm, 1)} nm`) : null,
    isNum(openfe?.ion_concentration_molar) ? bi(`盐浓度 ${fixed(openfe.ion_concentration_molar, 2)} M`, `${fixed(openfe.ion_concentration_molar, 2)} M salt`) : null,
    typeof openfe?.neutralized === "boolean" ? (openfe.neutralized ? bi("已中和", "neutralised") : bi("没有中和", "not neutralised")) : null,
  ].filter((part): part is Bi => part !== null);
  const prepared: Bi = preparedWith
    ? same(preparedWith)
    : parts.length
      ? bi(`${parts.map((part) => part.zh).join(" · ")}（取自这一支的记录；溶剂的水模型和力场没有记录）`, `${parts.map((part) => part.en).join(" · ")} (as recorded by the leg; water model and force field of the solvent: not recorded)`)
      : MISSING;
  return [
    { key: "prepared", label: bi("体系的制备", "System preparation"), value: prepared, verbatim: preparedWith !== null },
    { key: "forcefield", label: bi("小分子力场", "Small-molecule force field"), value: text(openfe?.small_molecule_forcefield) },
    { key: "charges", label: bi("配体电荷", "Ligand charges"), value: charges ? bi(charges === "dataset" ? "数据集自带的电荷（dataset）" : charges, charges === "dataset" ? "those of the dataset (dataset)" : charges) : MISSING },
    { key: "hmass", label: bi("氢原子质量", "Hydrogen mass"), value: isNum(openfe?.hydrogen_mass_amu) ? same(`${fixed(openfe.hydrogen_mass_amu, openfe.hydrogen_mass_amu % 1 ? 1 : 0)} amu`) : MISSING },
    { key: "timestep", label: bi("时间步长", "Time step"), value: isNum(fep.timestep_fs) ? same(`${fixed(fep.timestep_fs, fep.timestep_fs % 1 ? 1 : 0)} fs`) : MISSING },
    { key: "temperature", label: bi("温度", "Temperature"), value: isNum(fep.temperature_k) ? same(`${fixed(fep.temperature_k, 2)} K`) : MISSING },
    { key: "pressure", label: bi("压强", "Pressure"), value: isNum(fep.pressure_bar) ? same(`${fixed(fep.pressure_bar, fep.pressure_bar % 1 ? 3 : 0)} bar`) : MISSING },
    {
      key: "cutoff",
      label: bi("非键截断 · LJ 切换", "Nonbonded cutoff · LJ switch"),
      value: isNum(conventions?.cutoff_nm) || isNum(conventions?.lj_switch_distance_nm) ? same(`${isNum(conventions?.cutoff_nm) ? `${fixed(conventions.cutoff_nm, 2)} nm` : "n/a"} · ${isNum(conventions?.lj_switch_distance_nm) ? `${fixed(conventions.lj_switch_distance_nm, 2)} nm` : "n/a"}`) : MISSING,
    },
    { key: "equilibration", label: bi("每个窗口的平衡", "Equilibration per window"), value: isNum(fep.equilibration_ps) ? bi(`${simLength(fep.equilibration_ps)}（按 demo3 的做法在原版 OpenMM 上平衡，两条路径共用这个起点）`, `${simLength(fep.equilibration_ps)} (demo3 equilibrates on stock OpenMM: one start for both arms)`) : MISSING },
    {
      key: "sampling",
      label: bi("每个窗口的采样", "Sampling per window"),
      value: isNum(fep.production_ps_actual ?? fep.production_ps) ? bi(`${simLength(fep.production_ps_actual ?? fep.production_ps)}${isNum(fep.sample_ps) ? `，每 ${simLength(fep.sample_ps)} 一个样本` : ""}`, `${simLength(fep.production_ps_actual ?? fep.production_ps)}${isNum(fep.sample_ps) ? `, one sample every ${simLength(fep.sample_ps)}` : ""}`) : MISSING,
    },
    { key: "lambdas", label: bi("λ 窗口", "λ windows"), value: lambdas.length ? same(`${lambdas.length}: ${lambdas.map((value) => fixed(value, lambdaDigits)).join(" · ")}`) : MISSING },
    { key: "source", label: bi("体系来源", "System source"), value: text(fep.system_source), verbatim: typeof fep.system_source === "string" },
  ];
}
