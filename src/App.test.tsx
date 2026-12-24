import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { agent } from "./agent";
import type { DengStatus } from "./types";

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

const review: DengStatus = {
  ...idle,
  state: "review",
  raw_prediction: "دەم ئەسر بڕۆ",
  take_id: 1,
  duration_s: 4.8,
  cpu_seconds: 1.2,
  copied: true,
  notice: "Copied to clipboard",
};

let current: DengStatus;
let commands: { path: string; body: unknown }[];
let saveApproval: string | null;
let fetchMock: ReturnType<typeof vi.fn>;

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

beforeEach(() => {
  current = { ...idle };
  commands = [];
  saveApproval = null;
  let stateReads = 0;
  const withoutTranscript = () => {
    const publicStatus = { ...current };
    delete publicStatus.raw_prediction;
    return publicStatus;
  };
  fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = String(input);
    if (path === "/api/state") {
      stateReads += 1;
      if (stateReads === 1 && current.state === "review" && current.raw_prediction) {
        return json(current);
      }
      return json(withoutTranscript());
    }
    if (init?.method === "POST") {
      const body = init.body ? JSON.parse(String(init.body)) : null;
      commands.push({ path, body });
      if (path === "/api/record") {
        if (current.state === "recording") {
          const delivered = { ...review };
          current = { ...review, raw_prediction: "" };
          return json(delivered);
        }
        current = { ...idle, state: "recording", notice: "Listening…" };
      } else if (path === "/api/hotwords") {
        current = { ...current, hotwords: Boolean((body as { enabled: boolean }).enabled) };
      } else if (path === "/api/save-sample/approve") {
        return json({ approval: "test-approval" });
      } else if (path === "/api/save-sample") {
        const headers = init?.headers as Record<string, string>;
        saveApproval = headers["X-Deng-Save-Approval"] ?? null;
        current = {
          ...current,
          saved: true,
          saved_path: "clips/0001.wav",
          sample_count: 1,
          notice: "Saved 0001.wav · 1 total",
        } as DengStatus;
      } else if (path === "/api/clear") {
        current = { ...idle };
      }
      return json(withoutTranscript());
    }
    return json({ error: "Not found" }, 404);
  });
  vi.stubGlobal("fetch", fetchMock);
  Object.defineProperty(navigator, "clipboard", {
    configurable: true,
    value: { writeText: vi.fn().mockResolvedValue(undefined) },
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Deng App", () => {
  it("shows loading before the first status arrives", async () => {
    fetchMock.mockImplementation(() => new Promise(() => {}));
    render(<App />);
    expect(screen.getByText(/loading model/i)).toBeInTheDocument();
    expect(screen.getByRole("progressbar")).toBeInTheDocument();
  });

  it("shows the selected model and starts/stops a recording", async () => {
    const user = userEvent.setup();
    render(<App />);
    const record = await screen.findByRole("button", { name: "Record" });
    expect(screen.getByText("ct2-ckb-test")).toBeInTheDocument();

    await user.click(record);
    const stop = await screen.findByRole("button", { name: "Stop" });
    expect(commands[0]).toEqual({ path: "/api/record", body: {} });

    await user.click(stop);
    expect(await screen.findByText("دەم ئەسر بڕۆ", { selector: "p" })).toBeInTheDocument();
    expect(commands.map((command) => command.path)).toEqual([
      "/api/record",
      "/api/record",
    ]);
  });

  it("edits the corrected transcript, reports a diff, and copies it", async () => {
    current = { ...review };
    const user = userEvent.setup();
    render(<App />);
    const transcript = await screen.findByRole("textbox", {
      name: "Corrected transcript",
    });
    expect(transcript).toHaveValue("دەم ئەسر بڕۆ");

    await user.clear(transcript);
    await user.type(transcript, "دەباشە بڕۆ");
    expect(await screen.findByText("2 changes", { selector: "span" })).toBeInTheDocument();

    await user.click(screen.getByRole("switch", { name: "English dev hotwords" }));
    await user.click(screen.getByRole("button", { name: "Replay" }));
    await user.click(screen.getByRole("button", { name: "Copy" }));
    await waitFor(async () => {
      expect(await navigator.clipboard.readText()).toBe("دەباشە بڕۆ");
    });
  });

  it("preserves the approved review when polls and commands omit transcript text", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Record" }));
    await user.click(await screen.findByRole("button", { name: "Stop" }));
    const transcript = await screen.findByRole("textbox", {
      name: "Corrected transcript",
    });
    await user.clear(transcript);
    await user.type(transcript, "دەباشە بڕۆ");

    await waitFor(() => {
      const polls = fetchMock.mock.calls.filter(([input]) => input === "/api/state");
      expect(polls.length).toBeGreaterThanOrEqual(3);
    });
    expect(transcript).toHaveValue("دەباشە بڕۆ");
    expect(screen.getByText("دەم ئەسر بڕۆ", { selector: "p" })).toBeInTheDocument();

    await user.click(screen.getByRole("switch", { name: "English dev hotwords" }));
    await user.click(screen.getByRole("button", { name: "Replay" }));
    await waitFor(() => {
      expect(commands.map((command) => command.path)).toContain("/api/replay");
    });
    expect(transcript).toHaveValue("دەباشە بڕۆ");
    expect(screen.getByText("دەم ئەسر بڕۆ", { selector: "p" })).toBeInTheDocument();
  });

  it("saves corrected and predicted text for fine-tuning without duplicate saves", async () => {
    current = { ...review };
    const user = userEvent.setup();
    render(<App />);
    const transcript = await screen.findByRole("textbox", {
      name: "Corrected transcript",
    });
    await user.clear(transcript);
    await user.type(transcript, "دەباشە بڕۆ");

    const save = await screen.findByRole("button", { name: "Save Sample" });
    await user.click(save);

    await waitFor(() => {
      expect(commands).toContainEqual({
        path: "/api/save-sample/approve",
        body: { take_id: 1 },
      });
      expect(commands).toContainEqual({
        path: "/api/save-sample",
        body: {
          take_id: 1,
          sentence: "دەباشە بڕۆ",
          raw_prediction: "دەم ئەسر بڕۆ",
        },
      });
      expect(saveApproval).toBe("test-approval");
    });
    await waitFor(() => expect(save).toBeDisabled());
    expect(screen.getByRole("button", { name: "Copy" })).toBeEnabled();
    expect(transcript).toHaveValue("دەباشە بڕۆ");
    expect(screen.getByText("دەم ئەسر بڕۆ", { selector: "p" })).toBeInTheDocument();
    expect(screen.getAllByText(/Saved 0001\.wav/).length).toBeGreaterThan(0);

    await user.keyboard("{Control>}s{/Control}");
    expect(
      commands.filter((command) => command.path === "/api/save-sample"),
    ).toHaveLength(1);
    expect(
      commands.filter((command) => command.path === "/api/save-sample/approve"),
    ).toHaveLength(1);
  });

  it("requires confirmation before clearing", async () => {
    current = { ...review };
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("textbox", { name: "Corrected transcript" });

    await user.click(screen.getByRole("button", { name: "Clear" }));
    const dialog = await screen.findByRole("alertdialog");
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(commands).toHaveLength(0);

    await user.click(screen.getByRole("button", { name: "Clear" }));
    const confirmDialog = await screen.findByRole("alertdialog");
    await user.click(
      within(confirmDialog).getByRole("button", { name: "Clear transcript" }),
    );
    await waitFor(() => {
      expect(commands.map((command) => command.path)).toContain("/api/clear");
    });
  });

  it("toggles hotwords and opens the command palette", async () => {
    current = { ...review };
    const user = userEvent.setup();
    render(<App />);
    const hotwords = await screen.findByRole("switch", {
      name: "English dev hotwords",
    });
    await user.click(hotwords);
    await waitFor(() => {
      expect(commands).toContainEqual({
        path: "/api/hotwords",
        body: { enabled: true },
      });
    });

    await user.click(screen.getByRole("button", { name: "Commands" }));
    const palette = await screen.findByRole("dialog", { name: "Command palette" });
    expect(within(palette).getByRole("combobox", { name: "Search commands" })).toBeInTheDocument();
  });

  it("redacts transcript values from agent snapshots", async () => {
    const secret = "دەنگی نهێنی بۆ تاقیکردنەوە";
    current = { ...review, raw_prediction: secret };
    render(<App />);
    await screen.findByRole("textbox", { name: "Corrected transcript" });

    const snapshot = JSON.stringify(agent.snapshot());
    expect(snapshot).not.toContain(secret);
    expect(snapshot).toContain("[redacted]");
  });

  it("requires person confirmation for agent microphone actions", async () => {
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("button", { name: "Record" });
    const record = agent.snapshot().find(
      (component) => component.label === "Record" && !component.offPage,
    );
    expect(record).toBeDefined();

    const confirm = vi.fn(() => false);
    vi.stubGlobal("confirm", confirm);
    const denied = await agent.act({
      steps: [{ ref: record!.ref, action: "press" }],
    });
    expect(denied.ok).toBe(false);
    expect(commands).toHaveLength(0);

    confirm.mockReturnValue(true);
    const allowed = await agent.act({
      steps: [{ ref: record!.ref, action: "press" }],
    });
    expect(allowed.ok).toBe(true);
    await waitFor(() => expect(commands).toHaveLength(1));
    await user.click(screen.getByRole("button", { name: "Stop" }));
  });
});
