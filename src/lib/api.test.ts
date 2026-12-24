import { afterEach, describe, expect, it, vi } from "vitest";
import { SessionExpiredError, getStatus, postCommand } from "./api";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Deng API client", () => {
  it("uses same-origin credentials for state reads", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ state: "idle" }), { status: 200 }),
    );
    vi.stubGlobal("fetch", fetchMock);

    await getStatus();

    expect(fetchMock).toHaveBeenCalledWith("/api/state", {
      credentials: "same-origin",
      headers: { Accept: "application/json" },
      signal: undefined,
    });
  });

  it("sends the CSRF header and bounded JSON shape on mutations", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ state: "recording" }), { status: 200 }),
    );
    vi.stubGlobal("fetch", fetchMock);

    await postCommand("/api/hotwords", { enabled: true });

    expect(fetchMock).toHaveBeenCalledWith("/api/hotwords", {
      method: "POST",
      credentials: "same-origin",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
        "X-Deng-Client": "deng-web",
      },
      body: JSON.stringify({ enabled: true }),
      signal: undefined,
    });
  });

  it("surfaces public API errors without internal details", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ error: "Microphone error. Try again." }), { status: 400 }),
    ));
    const promise = postCommand("/api/record", {});
    await expect(promise).rejects.toMatchObject({
      status: 400,
      message: "Microphone error. Try again.",
    });
  });

  it("uses a distinct error for an expired session", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ error: "Session required" }), { status: 401 }),
    ));
    await expect(getStatus()).rejects.toBeInstanceOf(SessionExpiredError);
  });
});
