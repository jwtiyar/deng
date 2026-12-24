import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { getViewState } from "../lib/view-state";
import type { DengStatus } from "../types";
import { useDeng } from "./useDeng";

const review: DengStatus = {
  state: "review",
  model: "fake",
  elapsed_s: 0,
  level: 0,
  hotwords: false,
  take_id: 1,
  duration_s: 1,
  cpu_seconds: 0,
  copied: false,
  notice: "",
  error: "",
};

function publicStatus(value: DengStatus) {
  const copy = { ...value };
  delete copy.raw_prediction;
  return copy;
}

function json(value: unknown) {
  return new Response(JSON.stringify(value), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}

afterEach(() => vi.unstubAllGlobals());

describe("useDeng response ordering", () => {
  it("ignores an older poll that resolves after a successful save", async () => {
    let stateCalls = 0;
    let resolveStale!: (response: Response) => void;
    const stale = new Promise<Response>((resolve) => {
      resolveStale = resolve;
    });
    const saved = {
      ...review,
      saved: true,
      saved_path: "clips/0001.wav",
      sample_count: 1,
      notice: "Saved",
    };
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      if (String(input) === "/api/state") {
        stateCalls += 1;
        if (stateCalls === 1) {
          return Promise.resolve(json({ ...review, raw_prediction: "raw" }));
        }
        if (stateCalls === 2) return stale;
        return new Promise<Response>(() => {});
      }
      if (String(input) === "/api/save-sample") {
        return Promise.resolve(json(publicStatus(saved)));
      }
      return Promise.resolve(json({ error: "unexpected" }));
    });
    vi.stubGlobal("fetch", fetchMock);
    const { result, unmount } = renderHook(() => useDeng());
    await waitFor(() => expect(result.current.status?.raw_prediction).toBe("raw"));
    await waitFor(() => expect(result.current.corrected).toBe("raw"));

    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 300));
    });
    expect(stateCalls).toBe(2);
    await act(async () => {
      await result.current.runCommand("/api/save-sample", {
        take_id: 1,
        sentence: "raw",
        raw_prediction: "raw",
      });
    });
    expect(result.current.status?.saved).toBe(true);

    await act(async () => {
      resolveStale(json(publicStatus({ ...review, saved: false })));
      await stale;
      await new Promise((resolve) => setTimeout(resolve, 20));
    });

    expect(result.current.status?.saved).toBe(true);
    expect(
      getViewState(result.current.status, result.current.pending, result.current.corrected),
    ).toMatchObject({ canSave: false, canReplay: false });
    unmount();
  });
});
