/**
 * Histogram: distributions drawn sideways, so the value axis lines up with the y axis of the
 * time series next to it (a marginal distribution). Outlines carry the identity, the fill is a
 * 14 % wash, and a tick at the right edge marks each mean.
 */
import { useLang } from "@/i18n";
import { fixed, isNum } from "@/lib/format";
import type { Scale } from "@/lib/scale";
import type { Num } from "@/lib/types";
import { TipRow, TipTitle, useTip } from "./Figure";

export interface HistSeries {
  key: string;
  label: string;
  color: string;
  values: Num[];
  mean?: Num;
}

interface Props {
  width: number;
  height: number;
  /** the y scale of the neighbouring time series (same pixel frame, same top margin) */
  scale: Scale;
  top: number;
  series: HistSeries[];
  bins?: number;
  unit: string;
  digits: number;
}

export function Histogram({ width, height, scale, top, series, bins = 22, unit, digits }: Props) {
  const tip = useTip();
  const { t } = useLang();
  const [lo, hi] = scale.domain;
  const step = (hi - lo) / bins;
  const shares = series.map((s) => {
    const counts = new Array<number>(bins).fill(0);
    for (const v of s.values) if (isNum(v) && v >= lo && v <= hi) counts[Math.min(bins - 1, Math.floor((v - lo) / step))] += 1;
    const total = counts.reduce((a, b) => a + b, 0) || 1;
    return counts.map((k) => k / total);
  });
  const peak = Math.max(1e-9, ...shares.flat());
  const plotW = width - 14;
  const sw = (share: number) => (share / peak) * plotW;
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="chart block select-none overflow-visible" role="img" aria-label={t(`旁边那条时间序列的取值分布，单位 ${unit}`, `Distribution of the values of the time series beside it, in ${unit}`)}>
      <g transform={`translate(4,${top})`}>
        <text className="axis-title" x={0} y={-12}>
          {t("样本占比", "share of samples")}
        </text>
        <line x1={0} x2={0} y1={scale(hi)} y2={scale(lo)} stroke="var(--axis)" />
        {series.map((s, k) => {
          // a step outline: one run per bin, closed back along the baseline for the fill
          let d = `M0,${scale(lo)}`;
          for (let b = 0; b < bins; b++) d += `L${sw(shares[k][b])},${scale(lo + b * step)}L${sw(shares[k][b])},${scale(lo + (b + 1) * step)}`;
          d += `L0,${scale(hi)}`;
          return (
            <g key={s.key}>
              <path d={`${d}Z`} fill={s.color} opacity={0.14} />
              <path d={d} fill="none" stroke={s.color} strokeWidth={1.5} strokeLinejoin="round" />
              {isNum(s.mean) && <line x1={plotW - 2} x2={plotW + 10} y1={scale(s.mean)} y2={scale(s.mean)} stroke={s.color} strokeWidth={2.5} />}
            </g>
          );
        })}
        {Array.from({ length: bins }, (_, b) => (
          <rect
            key={b}
            x={0}
            width={plotW}
            y={scale(lo + (b + 1) * step)}
            height={Math.abs(scale(lo + b * step) - scale(lo + (b + 1) * step))}
            fill="transparent"
            onPointerMove={(event) =>
              tip.show(
                event.clientX,
                event.clientY,
                <>
                  <TipTitle>
                    {fixed(lo + b * step, digits)} {t("到", "to")} {fixed(lo + (b + 1) * step, digits)} {unit}
                  </TipTitle>
                  {series.map((s, k) => (
                    <TipRow key={s.key} color={s.color} value={`${fixed(shares[k][b] * 100, 1)} %`} label={t(`占 ${s.label} 样本`, `of the ${s.label} samples`)} />
                  ))}
                </>,
              )
            }
            onPointerLeave={tip.hide}
          />
        ))}
      </g>
    </svg>
  );
}
