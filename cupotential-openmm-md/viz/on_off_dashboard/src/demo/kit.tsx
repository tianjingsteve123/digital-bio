/** Furniture shared by the animated pieces of the story and the report: element size, key handling, the transport controls. */
import { Pause, Play, RotateCcw, SkipForward } from "lucide-react";
import { useLayoutEffect, useState } from "react";
import type { KeyboardEvent } from "react";

import { useLang } from "@/i18n";
import type { Playback } from "@/lib/playback";
import { cn } from "@/lib/utils";

/**
 * Width and height of an element's box in layout pixels (a magnified stage does not change them),
 * kept current; [0, 0] until it is measured. The first value is a callback ref, so an element
 * that is rendered later than its component (inside a condition) is measured as well.
 */
export function useSize<T extends HTMLElement>(): [(element: T | null) => void, { width: number; height: number }] {
  const [element, setElement] = useState<T | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  useLayoutEffect(() => {
    if (!element) return;
    const measure = () => {
      const [width, height] = [Math.round(element.clientWidth), Math.round(element.clientHeight)];
      setSize((current) => (current.width === width && current.height === height ? current : { width, height }));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [element]);
  return [setElement, size];
}

/**
 * Key handler of a player outside the story: the space bar (or K) plays and pauses, R restarts.
 * A key that a focused control inside the player uses itself (a button, a slider, a chart) is
 * left to it. Inside the story the scene handles these keys instead.
 */
export function playerKeys(player: Playback) {
  return (event: KeyboardEvent<HTMLElement>) => {
    if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
    const target = event.target as HTMLElement;
    if (target.closest(".rp-story")) return;
    const interactive = target.closest("button, input, select, textarea, a[href], [role='radio'], svg[tabindex]");
    if ((event.key === " " || event.key === "k") && !interactive) {
      event.preventDefault();
      player.toggle();
    } else if (event.key === "r" && !target.closest("input, select, textarea")) {
      event.preventDefault();
      player.restart();
    }
  };
}

/** Play / pause, restart, jump to the end, and the speed of the playback. */
export function Transport({ player, speeds = [0.5, 1, 2, 4], what, className }: { player: Playback; speeds?: number[]; what: string; className?: string }) {
  const { t } = useLang();
  const verb = player.playing ? t("暂停", "Pause") : player.ended ? t("重播", "Replay") : t("播放", "Play");
  return (
    <div className={cn("flex flex-wrap items-center gap-2", className)}>
      <button type="button" className="btn btn-primary min-w-[92px]" onClick={player.toggle} aria-label={`${verb} ${what} (${t("空格键", "space bar")})`}>
        {player.playing ? <Pause size={13} aria-hidden /> : <Play size={13} aria-hidden />}
        {verb}
      </button>
      <div className="btn-group flex">
        <button type="button" className="btn" onClick={player.restart} aria-label={t(`从头播放${what}`, `Restart ${what}`)} title={t("从头播放 (R)", "Restart (R)")}>
          <RotateCcw size={13} aria-hidden />
        </button>
        <button type="button" className="btn" onClick={() => player.seek(player.duration)} disabled={player.ended} aria-label={t(`跳到${what}的结尾`, `Jump to the end of ${what}`)} title={t("跳到结尾", "Jump to the end")}>
          <SkipForward size={13} aria-hidden />
        </button>
      </div>
      {speeds.length > 1 && (
        <div className="btn-group flex" role="group" aria-label={t(`${what}的播放速度`, `Playback speed of ${what}`)}>
          {speeds.map((value) => (
            <button key={value} type="button" aria-pressed={player.speed === value} className="btn px-2" onClick={() => player.setSpeed(value)} aria-label={t(`播放速度 ${value} 倍`, `Playback speed ${value} times`)}>
              {value === 0.5 ? "½" : value}×
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
