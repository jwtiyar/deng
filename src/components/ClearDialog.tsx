import {
  AlertDialog,
  AlertDialogBackdrop,
  AlertDialogClose,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogTitle,
  AlertDialogTrigger,
  type AlertDialogController,
} from "@ui-sdk/react/alert-dialog";
import { HugeiconsIcon } from "@hugeicons/react";
import { Delete02Icon } from "@hugeicons/core-free-icons";
import type { ShortcutHint } from "../types";

interface ClearDialogProps {
  controller: AlertDialogController;
  canClear: boolean;
  hint: ShortcutHint;
  onClear: () => unknown;
}

export function ClearDialog({ controller, canClear, hint, onClear }: ClearDialogProps) {
  return (
    <AlertDialog controller={controller}>
      <AlertDialogTrigger
        className="transport-button clear-button"
        aria-label="Clear"
        aria-keyshortcuts={hint.ariaKeyshortcuts}
        disabled={!canClear}
        data-agent-confirm="ask to clear the current transcript"
      >
        <HugeiconsIcon icon={Delete02Icon} size={17} aria-hidden="true" />
        <span>Clear</span><kbd aria-hidden="true">{hint.text}</kbd>
      </AlertDialogTrigger>
      <AlertDialogBackdrop className="dialog-backdrop" />
      <AlertDialogContent className="alert-content">
        <AlertDialogTitle>Clear this transcript?</AlertDialogTitle>
        <AlertDialogDescription>
          This clears the raw prediction and your edits from the current take. It does not delete any file.
        </AlertDialogDescription>
        <div className="dialog-actions">
          <AlertDialogClose className="dialog-button">Cancel</AlertDialogClose>
          <AlertDialogClose
            className="dialog-button danger"
            value="confirm"
            action={onClear}
          >
            Clear transcript
          </AlertDialogClose>
        </div>
      </AlertDialogContent>
    </AlertDialog>
  );
}
