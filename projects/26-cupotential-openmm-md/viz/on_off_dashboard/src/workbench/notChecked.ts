/**
 * NOT CHECKED: what the run behind the selection does not show, and why. The list follows the
 * selection: a benchmark system is asked about other GPUs, the clocks, the GPU utilisation and
 * board power of the two arms and the host; the trajectory about what a short run per arm cannot
 * sample; the FEP edge about convergence and replica exchange. Every entry is computed from the
 * data object (the entries more than one mode states live in src/lib/caveats.ts); nothing names a
 * cause the files do not record.
 */
import type { Bi } from "@/i18n";
import { clockCaveat, hostCaveat, offArmCaveat, softwareCaveat } from "@/lib/caveats";
import { PUBLISHED, setPointOf } from "@/lib/derive";
import { isNum, simLength } from "@/lib/format";
import type { Dashboard } from "@/lib/types";

import { bi } from "./model";
import type { Project, Selection } from "./model";

export interface NotCheckedEntry {
  id: string;
  what: Bi;
  why: Bi;
  /** strings of the result file that `why` quotes word for word */
  quotes?: string[];
}

export function notChecked(data: Dashboard, project: Project, selection: Selection | null): NotCheckedEntry[] {
  const kind = selection?.kind ?? "system";
  const leg = selection?.kind === "edge" ? project.edge?.legs.find((entry) => entry.id === selection.leg) : undefined;
  // the environment of the run the selection belongs to
  const env = (kind === "trajectory" ? data.md_validation?.environment : kind === "edge" ? (leg?.fep.environment ?? project.edge?.binding?.environment) : data.md?.environment) ?? data.environment ?? data.md?.environment ?? data.md_validation?.environment;
  const gpu = env?.gpu?.name;
  const out: NotCheckedEntry[] = [];
  out.push({
    id: "gpus",
    quotes: gpu ? [gpu] : undefined,
    what: bi("别的 GPU", "Other GPUs"),
    why: bi(
      `只测了${gpu ? `一块 ${gpu}` : "这一块 GPU"}。NVIDIA 公布的图表是另外七种 GPU（24k–409k 原子，每种 GPU 的最大加速比 ${PUBLISHED.low}–${PUBLISHED.high}×），这块不在其中。`,
      `${gpu ? `One ${gpu}` : "One GPU"} was measured. NVIDIA's published chart covers seven other GPUs (24k to 409k atoms, largest speedup per GPU ${PUBLISHED.low}–${PUBLISHED.high}×); this one is not among them.`,
    ),
  });
  if (kind === "system") {
    const clocks = clockCaveat(data);
    out.push({ id: clocks.id, what: clocks.head, why: clocks.text, quotes: clocks.quotes });
    const offArm = offArmCaveat(data);
    if (offArm) out.push({ id: offArm.id, what: offArm.head, why: offArm.text, quotes: offArm.quotes });
  }
  if (kind === "trajectory" && project.trajectory) {
    const demo1 = project.trajectory.demo1;
    const length = isNum(demo1.settings?.ps) ? simLength(demo1.settings.ps) : null;
    const seed = demo1.settings?.seed;
    out.push({
      id: "long-times",
      what: bi(length ? `${length} 之外` : "更长的时间尺度", length ? `Beyond ${length}` : "Longer time scales"),
      why: bi(
        `每条路径${length ? ` ${length}` : "的这一段"}采不到慢运动，也看不出更长时间尺度上的漂移；“同样的物理”这项比较只覆盖这一段。`,
        `Slow motions and drift on longer time scales are not sampled in ${length ?? "this length"} per arm; the "same physics" comparison covers that stretch only.`,
      ),
    });
    // the absolute temperature: with a set point, how far the means are from it is stated and not examined; without one, said so
    const setPoint = setPointOf(demo1);
    out.push(
      setPoint
        ? { id: "set-point", what: bi("平均温度相对设定值的偏差", "The offset from the set point"), why: setPoint.full }
        : { id: "set-point", what: bi("绝对温度", "Absolute temperature"), why: bi("demo1 的结果文件没有记录恒温器的设定值；这里只比较 ON 与 OFF。", "demo1's file records no set point of the thermostat; only ON against OFF is compared.") },
    );
    out.push({
      id: "nve",
      what: bi("能量守恒", "Energy conservation"),
      why: bi(`两条路径都在恒温${demo1.ensemble?.toLowerCase() === "npt" ? "恒压" : ""}下运行，没有做 NVE 运行，所以没有测能量漂移。`, `Both arms ran with a thermostat${demo1.ensemble?.toLowerCase() === "npt" ? " and a barostat" : ""}; no NVE run was made, so no energy drift was measured.`),
    });
    out.push({
      id: "one-run",
      what: bi("每条路径一次运行、一个种子", "One run, one seed per arm"),
      why: bi(
        `每条路径只跑了一次${isNum(seed) ? `（种子 ${seed}）` : ""}：块标准误说的是这一次运行内部的涨落，不是多次独立运行之间的差别。`,
        `Each arm ran once${isNum(seed) ? ` (seed ${seed})` : ""}: the block standard errors describe the fluctuation inside that one run, not the spread between independent runs.`,
      ),
    });
    const frames = [data.frames?.arms?.off?.n_frames, data.frames?.arms?.on?.n_frames].filter(isNum);
    if (frames.length) {
      out.push({
        id: "frames",
        what: bi("收敛的 RMSD / RMSF", "Converged RMSD / RMSF"),
        why: bi(`每条路径只保存了 ${Math.min(...frames)} 帧：RMSF 峰的位置可以比较，峰的高度没有收敛。`, `${Math.min(...frames)} frames are stored per arm: where the RMSF peaks are can be compared, how high they are is not converged.`),
      });
    }
  }
  if (kind === "edge" && project.edge) {
    const lengths = project.edge.legs.map((entry) => entry.fep.production_ps_actual ?? entry.fep.production_ps).filter(isNum);
    const length = lengths.length ? simLength(Math.min(...lengths)) : null;
    out.push({
      id: "converged",
      what: bi("收敛的 ΔΔG，更多的边", "A converged ΔΔG, more than one edge"),
      why: bi(
        `只有一条边（${project.edge.ligandA} → ${project.edge.ligandB}）${length ? `，每个窗口 ${length}` : ""}，每条路径一次运行。它比较的是两个引擎，不是 FEP 在这个靶点上的精度。`,
        `One edge (${project.edge.ligandA} → ${project.edge.ligandB})${length ? `, ${length} per window` : ""}, one run per arm. It compares the two engines; it says nothing about the accuracy of FEP on this target.`,
      ),
    });
    const protocol = leg?.fep.settings?.openfe_protocol;
    out.push({
      id: "repex",
      what: bi("副本交换", "Replica exchange"),
      why: bi(
        `各 λ 窗口独立采样${protocol === "none" ? "（openfe_protocol = none）" : ""}，没有哈密顿量副本交换（生产级的 FEP 计算通常会用）。`,
        `The λ windows are sampled independently${protocol === "none" ? " (openfe_protocol = none)" : ""}, without Hamiltonian replica exchange (which production FEP runs normally use).`,
      ),
    });
  }
  const host = hostCaveat(env);
  out.push({ id: host.id, what: host.head, why: host.text, quotes: host.quotes });
  const software = softwareCaveat(env);
  out.push({ id: software.id, what: software.head, why: software.text, quotes: software.quotes });
  return out;
}
