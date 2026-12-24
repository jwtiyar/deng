import { Button } from "@ui-sdk/react/button";
import { Field, FieldLabel } from "@ui-sdk/react/field";
import { Switch, SwitchThumb } from "@ui-sdk/react/switch";
import type { AlertDialogController } from "@ui-sdk/react/alert-dialog";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  Copy01Icon,
  Mic01Icon,
  PlayIcon,
  SaveIcon,
  Shield01Icon,
  StopIcon,
} from "@hugeicons/core-free-icons";
import type { DengStatus, ShortcutHint } from "../types";
import { ClearDialog } from "./ClearDialog";

interface TransportHints {
  record: ShortcutHint;
  replay: ShortcutHint;
  copy: ShortcutHint;
  save: ShortcutHint;
  clear: ShortcutHint;
}

interface TransportProps {
  status: DengStatus;
  busy: boolean;
  recordDisabled: boolean;
  canReplay: boolean;
  canCopy: boolean;
  canSave: boolean;
  canClear: boolean;
  hints: TransportHints;
  clearDialog: AlertDialogController;
  onRecord: () => void;
  onReplay: () => void;
  onCopy: () => unknown;
  onSave: () => unknown;
  onClear: () => unknown;
  onHotwords: (enabled: boolean) => unknown;
}

export function Transport({
  status,
  busy,
  recordDisabled,
  canReplay,
  canCopy,
  canSave,
  canClear,
  hints,
  clearDialog,
  onRecord,
  onReplay,
  onCopy,
  onSave,
  onClear,
  onHotwords,
}: TransportProps) {
  const recording = status.state === "recording";
  const recordLabel = recording ? "Stop" : "Record";

  return (
    <aside className="transport" aria-label="Dictation transport">
      <Button
        className={`record-button ${recording ? "is-recording" : ""}`}
        aria-label={recordLabel}
        disabled={recordDisabled}
        onClick={onRecord}
        data-agent-confirm={recording ? "stop microphone recording" : "start microphone recording"}
      >
        <span className="record-icon" aria-hidden="true">
          <HugeiconsIcon icon={recording ? StopIcon : Mic01Icon} size={20} />
        </span>
        <span>
          <strong>{recordLabel}</strong>
          <small aria-hidden="true">{hints.record.text}</small>
        </span>
      </Button>

      <div className="transport-grid">
        <Button
          className="transport-button"
          aria-label="Replay"
          aria-keyshortcuts={hints.replay.ariaKeyshortcuts}
          disabled={!canReplay}
          onClick={onReplay}
          data-agent-confirm="replay the last microphone clip"
        >
          <HugeiconsIcon icon={PlayIcon} size={17} aria-hidden="true" />
          <span>Replay</span><kbd aria-hidden="true">{hints.replay.text}</kbd>
        </Button>
        <Button
          className="transport-button"
          aria-label="Copy"
          aria-keyshortcuts={hints.copy.ariaKeyshortcuts}
          disabled={!canCopy}
          onClick={() => void onCopy()}
          data-agent-confirm="copy the corrected transcript to the clipboard"
        >
          <HugeiconsIcon icon={Copy01Icon} size={17} aria-hidden="true" />
          <span>Copy</span><kbd aria-hidden="true">{hints.copy.text}</kbd>
        </Button>
        <Button
          className="transport-button"
          aria-label="Save Sample"
          aria-keyshortcuts={hints.save.ariaKeyshortcuts}
          disabled={!canSave}
          onClick={() => void onSave()}
          data-agent-confirm="save the current WAV and both transcripts for fine-tuning"
        >
          <HugeiconsIcon icon={SaveIcon} size={17} aria-hidden="true" />
          <span>Save Sample</span><kbd aria-hidden="true">{hints.save.text}</kbd>
        </Button>
        <ClearDialog
          controller={clearDialog}
          canClear={canClear}
          hint={hints.clear}
          onClear={onClear}
        />
      </div>

      <Field className="hotwords-field">
        <div className="hotwords">
          <span>
            <FieldLabel>English dev hotwords</FieldLabel>
            <small>API, commit, prompt · off for pure Sorani</small>
          </span>
          <Switch
            className="switch"
            aria-label="English dev hotwords"
            checked={status.hotwords}
            disabled={busy || recording}
            onCheckedChange={(next) => {
              if (next !== status.hotwords) void onHotwords(next);
            }}
            data-agent-confirm="change English dev hotwords"
          >
            <SwitchThumb className="switch-thumb" />
          </Switch>
        </div>
      </Field>
      <p className="privacy">
        <HugeiconsIcon icon={Shield01Icon} size={15} aria-hidden="true" />
        Audio stays local. Nothing uploads. Save Sample is optional and writes WAV + both texts for fine-tuning.
      </p>
    </aside>
  );
}
