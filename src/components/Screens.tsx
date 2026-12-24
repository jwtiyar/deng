import { Button } from "@ui-sdk/react/button";
import { Progress, ProgressIndicator, ProgressTrack } from "@ui-sdk/react/progress";
import { HugeiconsIcon } from "@hugeicons/react";
import { AudioWave01Icon, Shield01Icon } from "@hugeicons/core-free-icons";

export function LoadingScreen({ model }: { model?: string }) {
  return (
    <main className="wrap">
      <section className="instrument loading-screen" aria-label="Deng loading">
        <div className="brand">
          <span className="lamp" aria-hidden="true" />
          <span className="brand-latin">DENG</span>
          <span className="brand-ckb" dir="rtl" lang="ckb">دەنگ</span>
        </div>
        <HugeiconsIcon icon={AudioWave01Icon} size={42} aria-hidden="true" />
        <h1>Loading model{model ? ` · ${model}` : "…"}</h1>
        <p>Opening the newest local Sorani checkpoint. Audio never leaves this machine.</p>
        <Progress value={null} aria-label="Loading model" className="loading-progress">
          <ProgressTrack className="progress-track">
            <ProgressIndicator className="progress-indicator" />
          </ProgressTrack>
        </Progress>
      </section>
    </main>
  );
}

export function SessionExpiredScreen({ onReload }: { onReload: () => void }) {
  return (
    <main className="wrap">
      <section className="instrument message-screen" role="alert">
        <HugeiconsIcon icon={Shield01Icon} size={40} aria-hidden="true" />
        <h1>Local session expired</h1>
        <p>Reload Deng to issue a fresh loopback session. The previous transcript and audio were erased.</p>
        <Button className="record-button" onClick={onReload}>Reload Deng</Button>
      </section>
    </main>
  );
}
