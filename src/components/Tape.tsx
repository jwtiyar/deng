import { Progress, ProgressIndicator, ProgressTrack } from "@ui-sdk/react/progress";
import { NumberTicker } from "./motion/number-ticker";
import { formatClock } from "../lib/format";
import type { DengStatus } from "../types";

const BARS = Array.from({ length: 64 }, (_, index) => 14 + ((index * 37) % 82));

const STATE_LABEL: Record<DengStatus["state"], string> = {
  loading: "LOADING MODEL",
  idle: "IDLE / READY",
  recording: "RECORDING / LIVE",
  transcribing: "TRANSCRIBING / CPU",
  review: "REVIEW / RAW + CORRECTION",
  error: "ERROR / CHECK NOTICE",
};

export function Tape({ status }: { status: DengStatus }) {
  const recording = status.state === "recording";
  const busy = status.state === "transcribing" || status.state === "loading";
  const time = recording ? status.elapsed_s : (status.duration_s ?? status.elapsed_s);

  return (
    <section className="tape" aria-label="Recorded audio tape">
      <div className="wave" data-agent-hidden aria-hidden="true">
        {BARS.map((base, index) => {
          const height = recording
            ? Math.max(8, Math.min(100, base * (0.45 + status.level)))
            : busy
              ? 18 + ((index * 13) % 42)
              : base;
          return <span key={index} style={{ height: `${height}%` }} />;
        })}
      </div>
      <div className="playhead" data-agent-hidden aria-hidden="true" />
      <div className="tape-meta">
        <span className="counter" dir="ltr" aria-label={`Elapsed ${formatClock(time)}`}>
          <NumberTicker
            value={time}
            decimals={1}
            duration={0.18}
            stagger={0.01}
            startOnView={false}
            animateOnMount={false}
            format={formatClock}
          />
        </span>
        <span>16 kHz · mono · LTR time</span>
        <span className={status.state === "review" ? "review-lamp" : ""}>
          ● {STATE_LABEL[status.state]}
        </span>
      </div>
      {busy ? (
        <Progress
          value={null}
          aria-label={status.state === "loading" ? "Loading model" : "Transcribing audio"}
          className="busy-progress"
        >
          <ProgressTrack className="progress-track">
            <ProgressIndicator className="progress-indicator" />
          </ProgressTrack>
        </Progress>
      ) : null}
    </section>
  );
}
