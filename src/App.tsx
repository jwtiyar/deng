import { useMemo } from "react";
import { createAlertDialogController } from "@ui-sdk/react/alert-dialog";
import { useShortcut, useShortcutHint } from "@ui-sdk/react/shortcuts";
import { HugeiconsIcon } from "@hugeicons/react";
import { AlertCircleIcon } from "@hugeicons/core-free-icons";
import { postCommand } from "./lib/api";
import { diffWords } from "./lib/diff";
import { formatTake } from "./lib/format";
import { getViewState } from "./lib/view-state";
import { useDeng } from "./hooks/useDeng";
import { Tape } from "./components/Tape";
import { Transport } from "./components/Transport";
import { Review } from "./components/Review";
import { CommandPalette } from "./components/CommandPalette";
import { LoadingScreen, SessionExpiredScreen } from "./components/Screens";

export default function App() {
  const {
    status,
    corrected,
    setCorrected,
    pending,
    setPending,
    localError,
    setLocalError,
    feedback,
    setFeedback,
    sessionExpired,
    runCommand,
  } = useDeng();
  const clearDialog = useMemo(() => createAlertDialogController(), []);

  const {
    state,
    busy,
    recording,
    recordLabel,
    recordDisabled,
    canReplay,
    canCopy,
    canSave,
    canClear,
    raw,
    edited,
  } = getViewState(status, pending, corrected);
  const diff = useMemo(() => diffWords(raw, corrected), [raw, corrected]);

  const toggleRecord = () => {
    if (recordDisabled) return;
    if (!recording) {
      setCorrected("");
      setFeedback("");
    }
    void runCommand("/api/record", {});
  };
  const replay = () => {
    if (canReplay) void runCommand("/api/replay", {});
  };
  const copy = async () => {
    if (!canCopy) return;
    setPending("copy");
    setLocalError("");
    try {
      await navigator.clipboard.writeText(corrected);
      setFeedback("Corrected text copied");
    } catch {
      setLocalError("Clipboard unavailable. Select the text and copy it manually.");
    } finally {
      setPending(null);
    }
  };
  const saveSample = () => {
    if (!canSave || !status || status.take_id === null) return;
    const takeId = status.take_id;
    const sentence = corrected;
    const rawPrediction = raw;
    void runCommand("/api/save-sample", async () => {
      const approved = await postCommand<{ approval: string }>("/api/save-sample/approve", {
        take_id: takeId,
      });
      return {
        body: {
          take_id: takeId,
          sentence,
          raw_prediction: rawPrediction,
        },
        headers: { "X-Deng-Save-Approval": approved.approval },
      };
    });
  };
  const requestClear = () => {
    if (canClear) clearDialog.setOpen(true);
  };
  const setHotwords = (enabled: boolean) => runCommand("/api/hotwords", { enabled });
  const toggleHotwords = () => {
    if (!busy && !recording && status) void setHotwords(!status.hotwords);
  };
  const paletteAction = (action: string) => {
    const actions: Record<string, () => unknown> = {
      record: toggleRecord,
      replay,
      copy,
      save: saveSample,
      hotwords: toggleHotwords,
      clear: requestClear,
    };
    void actions[action]?.();
  };

  const recordHint = useShortcutHint("ctrl+shift+space");
  const replayHint = useShortcutHint("ctrl+shift+p");
  const copyHint = useShortcutHint("ctrl+shift+c");
  const saveHint = useShortcutHint("ctrl+s");
  const clearHint = useShortcutHint("ctrl+shift+l");
  const hints = { record: recordHint, replay: replayHint, copy: copyHint, save: saveHint, clear: clearHint };
  useShortcut("ctrl+shift+space", toggleRecord, {
    when: () => !recordDisabled,
    description: "Record or stop dictation",
  });
  useShortcut("ctrl+shift+p", replay, {
    when: () => canReplay,
    description: "Replay the last clip",
  });
  useShortcut("ctrl+shift+c", () => void copy(), {
    when: () => canCopy,
    description: "Copy corrected transcript",
  });
  useShortcut("ctrl+s", saveSample, {
    when: () => canSave,
    description: "Save sample for fine-tuning",
  });
  useShortcut("ctrl+shift+l", requestClear, {
    when: () => canClear,
    description: "Ask to clear the transcript",
  });
  useShortcut("ctrl+shift+h", toggleHotwords, {
    when: () => !busy && !recording && status !== null,
    description: "Toggle English dev hotwords",
  });

  if (sessionExpired) {
    return <SessionExpiredScreen onReload={() => window.location.reload()} />;
  }
  if (!status || state === "loading") return <LoadingScreen model={status?.model} />;

  return (
    <main className="wrap">
      <section className="instrument" aria-label="Deng Sorani dictation">
        <header className="toprail">
          <div className="brand">
            <span className={`lamp state-${state}`} aria-hidden="true" />
            <span className="brand-latin">DENG</span>
            <span className="brand-ckb" dir="rtl" lang="ckb">دەنگ</span>
            <span className="edition">TAKE SHEET / LOCAL</span>
          </div>
          <div className="top-actions">
            <span className="local">● LOCAL ONLY</span>
            <CommandPalette
              recordLabel={recordLabel}
              busy={busy}
              canReplay={canReplay}
              canCopy={canCopy}
              canSave={canSave}
              canClear={canClear}
              onAction={paletteAction}
            />
          </div>
        </header>

        <div className="slug" role="status">
          <span>TAKE {formatTake(status.take_id ?? 0)} · {state.toUpperCase()}</span>
          <span className="model-name">{status.model}</span>
          <span>int8 · CPU{status.cpu_seconds !== null ? ` ${status.cpu_seconds.toFixed(1)}s` : ""}</span>
          <span>{feedback || status.notice}</span>
        </div>

        <Tape status={status} />

        {(localError || status.error) && (
          <div className="error-banner" role="alert">
            <HugeiconsIcon icon={AlertCircleIcon} size={18} aria-hidden="true" />
            <span>{localError || status.error}</span>
          </div>
        )}

        <div className="content">
          <Transport
            status={status}
            busy={busy}
            recordDisabled={recordDisabled}
            canReplay={canReplay}
            canCopy={canCopy}
            canSave={canSave}
            canClear={canClear}
            hints={hints}
            clearDialog={clearDialog}
            onRecord={toggleRecord}
            onReplay={replay}
            onCopy={copy}
            onSave={saveSample}
            onClear={() => runCommand("/api/clear", {})}
            onHotwords={setHotwords}
          />
          <Review
            status={status}
            corrected={corrected}
            edited={edited}
            diff={diff}
            busy={busy}
            onChange={(value) => {
              setCorrected(value);
              setFeedback("");
            }}
          />
        </div>

        <footer className="colophon">
          <span>Ctrl+K · one named command bus</span>
          <span>latest ct2-ckb checkpoint · read only</span>
          <span>no network · no telemetry</span>
        </footer>
      </section>

      <div className="idle-strip" aria-label="Local status">
        <span className={`lamp state-${state}`} aria-hidden="true" />
        <span>{feedback || status.notice}</span>
        <span className="mini" aria-hidden="true">▁▃▅▂▇</span>
        <kbd>{recordHint.text}</kbd>
      </div>
    </main>
  );
}
