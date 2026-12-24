import { describe, expect, it } from "vitest";
import { getViewState } from "./view-state";
import type { DengStatus } from "../types";

const idle: DengStatus = {
  state: "idle",
  model: "ct2-ckb-test",
  elapsed_s: 0,
  level: 0,
  hotwords: false,
  raw_prediction: "",
  take_id: 0,
  duration_s: null,
  cpu_seconds: null,
  copied: false,
  notice: "Ready",
  error: "",
};

describe("getViewState", () => {
  it("handles loading, idle, and recording transports", () => {
    expect(getViewState(null, null, "")).toMatchObject({
      state: "loading",
      busy: true,
      recordDisabled: true,
    });
    expect(getViewState(idle, null, "")).toMatchObject({
      state: "idle",
      busy: false,
      recordDisabled: false,
      recordLabel: "Record",
      canReplay: false,
      canClear: false,
    });
    expect(getViewState({ ...idle, state: "recording" }, null, "")).toMatchObject({
      recording: true,
      recordLabel: "Stop",
      recordDisabled: false,
    });
  });

  it("derives review actions from the corrected text", () => {
    const review = { ...idle, state: "review" as const, raw_prediction: "raw" };
    expect(getViewState(review, null, "edit")).toMatchObject({
      canReplay: true,
      canCopy: true,
      canSave: true,
      canClear: true,
      edited: true,
      raw: "raw",
    });
    expect(getViewState(review, null, "raw").edited).toBe(false);
    expect(getViewState(review, "copy", "edit")).toMatchObject({
      busy: true,
      canCopy: false,
      canSave: false,
      canReplay: false,
    });
    expect(
      getViewState({ ...review, saved: true } as DengStatus, null, "edit"),
    ).toMatchObject({ canSave: false, canReplay: false, canCopy: true });
  });

  it("allows microphone retry but not a missing-model retry", () => {
    expect(getViewState({ ...idle, state: "error", error: "Microphone error" }, null, "").recordDisabled).toBe(false);
    expect(getViewState({ ...idle, state: "error", error: "Model could not be loaded" }, null, "").recordDisabled).toBe(true);
  });
});
