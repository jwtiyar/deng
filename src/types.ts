export type DengState =
  | "loading"
  | "idle"
  | "recording"
  | "transcribing"
  | "review"
  | "error";

export interface DengStatus {
  state: DengState;
  model: string;
  elapsed_s: number;
  level: number;
  hotwords: boolean;
  raw_prediction?: string;
  saved?: boolean;
  saved_path?: string | null;
  sample_count?: number | null;
  take_id: number | null;
  duration_s: number | null;
  cpu_seconds: number | null;
  copied: boolean;
  notice: string;
  error: string;
}

export type CommandPath =
  | "/api/record"
  | "/api/replay"
  | "/api/hotwords"
  | "/api/clear"
  | "/api/save-sample"
  | "/api/save-sample/approve";

export interface ShortcutHint {
  text: string;
  ariaKeyshortcuts: string;
}
