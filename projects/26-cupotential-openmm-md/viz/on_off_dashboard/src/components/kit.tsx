/** Page furniture every mode shares: the error boundary modes, stages and report sections are mounted in. */
import { Component } from "react";
import type { ErrorInfo, ReactNode } from "react";

interface BoundaryState {
  message: string | null;
}

/**
 * Error boundary around one part of the page (a mode, a stage of the workbench, a section of the
 * report). A result file whose shape is not the expected one must cost that part only: the rest
 * of the page still renders, and the part says what went wrong in both languages (a class
 * component cannot read the language context, and an error message must not depend on it anyway).
 * `data-not-drawn` is what scripts/check_page.mjs looks for.
 */
export class Boundary extends Component<{ name: string; children: ReactNode }, BoundaryState> {
  state: BoundaryState = { message: null };

  static getDerivedStateFromError(error: unknown): BoundaryState {
    return { message: error instanceof Error ? error.message : String(error) };
  }

  componentDidCatch(error: unknown, info: ErrorInfo): void {
    console.error(`"${this.props.name}" could not be drawn`, error, info.componentStack);
  }

  render(): ReactNode {
    if (this.state.message === null) return this.props.children;
    return (
      <div role="alert" data-not-drawn={this.props.name} className="m-6 border border-dashed border-rule bg-surface px-5 py-6">
        <div className="label">not drawn · 未能绘制</div>
        <p className="mt-2 text-[15px] font-semibold text-ink">{this.props.name}</p>
        <p className="mt-1 max-w-[70ch] text-[13px] leading-relaxed text-ink-2">
          The data has a shape this part of the page does not expect (<code className="code">{this.state.message}</code>). The other parts are unaffected, and the numbers are still in the result
          files themselves.
        </p>
        <p lang="zh-CN" className="mt-1 max-w-[70ch] text-[13px] leading-relaxed text-ink-2">
          数据的结构和页面这一部分预期的不一样。页面的其他部分不受影响，数字仍然在结果文件里。
        </p>
      </div>
    );
  }
}
