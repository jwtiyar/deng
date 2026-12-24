import { useMemo } from "react";
import {
  Dialog,
  DialogBackdrop,
  DialogContent,
  DialogDescription,
  DialogShortcut,
  DialogTitle,
  DialogTrigger,
  createDialogController,
} from "@ui-sdk/react/dialog";
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandGroupLabel,
  CommandInput,
  CommandItem,
  CommandList,
  CommandShortcut,
} from "@ui-sdk/react/command";
import { HugeiconsIcon } from "@hugeicons/react";
import { CommandIcon } from "@hugeicons/core-free-icons";

interface CommandPaletteProps {
  recordLabel: string;
  busy: boolean;
  canReplay: boolean;
  canCopy: boolean;
  canSave: boolean;
  canClear: boolean;
  onAction: (action: string) => void;
}

export function CommandPalette({
  recordLabel,
  busy,
  canReplay,
  canCopy,
  canSave,
  canClear,
  onAction,
}: CommandPaletteProps) {
  const controller = useMemo(() => createDialogController(), []);

  return (
    <Dialog controller={controller}>
      <DialogTrigger className="palette" aria-label="Commands" shortcut="mod+k">
        <HugeiconsIcon icon={CommandIcon} size={15} aria-hidden="true" />
        <span>Commands</span>
        <DialogShortcut />
      </DialogTrigger>
      <DialogBackdrop className="dialog-backdrop" />
      <DialogContent className="command-content">
        <DialogTitle>Command palette</DialogTitle>
        <DialogDescription className="sr-only">
          Search and run local dictation commands.
        </DialogDescription>
        <Command
          onAction={(value) => {
            controller.setOpen(false);
            onAction(value);
          }}
        >
          <CommandInput
            className="command-input"
            aria-label="Search commands"
            placeholder="Type a command…"
          />
          <CommandEmpty className="command-empty">No matching command.</CommandEmpty>
          <CommandList className="command-list">
            <CommandGroup>
              <CommandGroupLabel>Transport</CommandGroupLabel>
              <CommandItem
                value="record"
                label={recordLabel}
                shortcut="ctrl+shift+space"
                disabled={busy}
              >
                {recordLabel}<CommandShortcut />
              </CommandItem>
              <CommandItem
                value="replay"
                label="Replay"
                shortcut="ctrl+shift+p"
                disabled={!canReplay || busy}
              >
                Replay<CommandShortcut />
              </CommandItem>
              <CommandItem
                value="copy"
                label="Copy corrected text"
                shortcut="ctrl+shift+c"
                disabled={!canCopy || busy}
              >
                Copy corrected text<CommandShortcut />
              </CommandItem>
            </CommandGroup>
            <CommandGroup>
              <CommandGroupLabel>Review</CommandGroupLabel>
              <CommandItem value="save" label="Save Sample for fine-tuning" shortcut="ctrl+s" disabled={!canSave || busy}>
                Save Sample for fine-tuning<CommandShortcut />
              </CommandItem>
              <CommandItem value="hotwords" label="Toggle English dev hotwords" shortcut="ctrl+shift+h" disabled={busy}>
                Toggle English dev hotwords<CommandShortcut />
              </CommandItem>
              <CommandItem value="clear" label="Clear transcript" shortcut="ctrl+shift+l" disabled={!canClear || busy}>
                Clear transcript<CommandShortcut />
              </CommandItem>
            </CommandGroup>
          </CommandList>
        </Command>
      </DialogContent>
    </Dialog>
  );
}
