import { Field, FieldLabel } from "@ui-sdk/react/field";
import { Textarea } from "@ui-sdk/react/textarea";
import { HugeiconsIcon } from "@hugeicons/react";
import { AudioWave01Icon } from "@hugeicons/core-free-icons";
import type { WordDiff } from "../lib/diff";
import type { DengStatus } from "../types";

interface ReviewProps {
  status: DengStatus;
  corrected: string;
  edited: boolean;
  diff: WordDiff;
  busy: boolean;
  onChange: (value: string) => void;
}

function EmptyReview({ recording }: { recording: boolean }) {
  return (
    <section className="empty-proof">
      <HugeiconsIcon icon={AudioWave01Icon} size={38} aria-hidden="true" />
      <h2>{recording ? "Listening. Speak naturally." : "Your voice, on the record."}</h2>
      <p>
        {recording
          ? "Use 1–2 natural sentences, then Stop. You can replay before reviewing the text."
          : "Record a short Sorani phrase. Copy the correction for daily use, or Save Sample with the WAV and both texts for fine-tuning."}
      </p>
      <span>RAW PREDICTION → YOUR CORRECTION → COPY / SAVE</span>
    </section>
  );
}

function CorrectedPane({
  corrected,
  edited,
  diff,
  busy,
  reviewing,
  onChange,
}: Pick<ReviewProps, "corrected" | "edited" | "diff" | "busy" | "onChange"> & {
  reviewing: boolean;
}) {
  return (
    <article className={`pane corrected ${edited ? "is-edited" : ""}`}>
      <header><span>YOUR TEXT</span><span>{edited ? "edited" : "matches raw"}</span></header>
      <Field className="transcript-field" data-agent-secret>
        <FieldLabel className="sr-only">Corrected transcript</FieldLabel>
        <Textarea
          className="transcript-input"
          aria-label="Corrected transcript"
          value={corrected}
          onValueChange={onChange}
          dir="rtl"
          lang="ckb"
          maxLength={8000}
          disabled={!reviewing || busy}
          data-agent-secret
          data-agent-confirm="edit the corrected transcript"
        />
      </Field>
      <footer>
        <span className={edited ? "edited-dot" : "saved-dot"} aria-hidden="true" />
        {edited ? `${diff.changes} changes · formal Sorani ھ preserved` : "no corrections yet"}
      </footer>
    </article>
  );
}

function DiffLine({ status, edited, diff }: Pick<ReviewProps, "status" | "edited" | "diff">) {
  return (
    <div className="diff-line" data-agent-secret>
      <span>DIFF</span>
      {edited ? (
        <>
          <span>{diff.changes} changes</span>
          <span dir="auto">{diff.removed.join(" · ")}</span>
          <span dir="auto">{diff.added.join(" · ")}</span>
        </>
      ) : (
        <span>Raw and corrected text match.</span>
      )}
      <span>{status.saved ? `saved · ${status.saved_path ?? "sample"}` : "not saved · Save Sample optional"}</span>
    </div>
  );
}

export function Review({ status, corrected, edited, diff, busy, onChange }: ReviewProps) {
  const raw = status.raw_prediction ?? "";

  if (status.state !== "review" && !raw && !corrected) {
    return <EmptyReview recording={status.state === "recording"} />;
  }

  return (
    <section className="proof" aria-label="Raw prediction and corrected transcript">
      <article className="pane raw" data-agent-secret>
        <header><span>MACHINE HEARD</span><span>raw · read only</span></header>
        <p dir="rtl" lang="ckb">{raw || "—"}</p>
        <footer>original model output · preserved while reviewing</footer>
      </article>
      <CorrectedPane
        corrected={corrected}
        edited={edited}
        diff={diff}
        busy={busy}
        reviewing={status.state === "review"}
        onChange={onChange}
      />
      <DiffLine status={status} edited={edited} diff={diff} />
    </section>
  );
}
