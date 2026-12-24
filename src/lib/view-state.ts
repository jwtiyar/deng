import type { DengStatus } from "../types";

export function getViewState(
  status: DengStatus | null,
  pending: string | null,
  corrected: string,
) {
  const state = status?.state ?? "loading";
  const busy = pending !== null || state === "transcribing" || state === "loading";
  const recording = state === "recording";
  const raw = status?.raw_prediction ?? "";
  const saved = status?.saved === true;

  return {
    state,
    busy,
    recording,
    recordLabel: recording ? "Stop" : "Record",
    recordDisabled:
      busy || (state === "error" && status?.error.startsWith("Model could not") === true),
    canReplay: state === "review" && !busy && !saved,
    canCopy: corrected.trim().length > 0 && !busy,
    canSave:
      state === "review" &&
      !busy &&
      !saved &&
      corrected.trim().length > 0 &&
      raw.trim().length > 0,
    canClear:
      (state === "review" || state === "error" || corrected.length > 0) && !busy,
    raw,
    edited: state === "review" && corrected !== raw,
  };
}
