import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, SessionExpiredError, getStatus, postCommand } from "../lib/api";
import type { CommandPath, DengStatus } from "../types";

interface CommandRequest {
  body: Record<string, unknown>;
  headers?: Record<string, string>;
}

type CommandBody = Record<string, unknown> | (() => Promise<CommandRequest>);

function preserveApprovedTranscript(
  current: DengStatus | null,
  next: DengStatus,
): DengStatus {
  if (
    next.state === "review" &&
    next.raw_prediction === undefined &&
    current?.state === "review" &&
    current.take_id === next.take_id
  ) {
    return { ...next, raw_prediction: current.raw_prediction };
  }
  return next;
}

function canPoll(running: boolean, active: boolean, mutations: number) {
  return !running && active && mutations === 0;
}

function canApplyPoll(
  active: boolean,
  version: number,
  currentVersion: number,
  mutations: number,
) {
  return active && version === currentVersion && mutations === 0;
}

async function resolveRequest(body: CommandBody): Promise<CommandRequest> {
  return typeof body === "function" ? body() : { body };
}

export function useDeng() {
  const [status, setStatus] = useState<DengStatus | null>(null);
  const [corrected, setCorrected] = useState("");
  const [pending, setPending] = useState<string | null>(null);
  const [localError, setLocalError] = useState("");
  const [feedback, setFeedback] = useState("");
  const [sessionExpired, setSessionExpired] = useState(false);
  const mutationVersion = useRef(0);
  const activeMutations = useRef(0);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    let running = false;

    const poll = async () => {
      if (!canPoll(running, active, activeMutations.current)) return;
      const version = mutationVersion.current;
      running = true;
      try {
        const next = await getStatus(controller.signal);
        if (canApplyPoll(active, version, mutationVersion.current, activeMutations.current)) {
          setStatus((current) => preserveApprovedTranscript(current, next));
          setLocalError("");
        }
      } catch (error) {
        if (!active || controller.signal.aborted) return;
        if (error instanceof SessionExpiredError) {
          setSessionExpired(true);
        } else {
          setLocalError("Cannot reach the local Deng server. Is it still running?");
        }
      } finally {
        running = false;
      }
    };

    void poll();
    const interval = window.setInterval(poll, 250);
    return () => {
      active = false;
      window.clearInterval(interval);
      controller.abort();
    };
  }, []);

  useEffect(() => {
    if (status?.state === "review" && status.raw_prediction !== undefined) {
      setCorrected(status.raw_prediction);
      setFeedback("");
    }
  }, [status?.state, status?.take_id, status?.raw_prediction]);

  const runCommand = useCallback(async (path: CommandPath, body: CommandBody) => {
    const version = ++mutationVersion.current;
    activeMutations.current += 1;
    setPending(path);
    setLocalError("");
    setFeedback("");
    try {
      const request = await resolveRequest(body);
      const next = await postCommand<DengStatus>(path, request.body, undefined, request.headers);
      if (version === mutationVersion.current) {
        setStatus((current) => preserveApprovedTranscript(current, next));
        if (path === "/api/clear") setCorrected("");
      }
      return next;
    } catch (error) {
      if (error instanceof SessionExpiredError) {
        setSessionExpired(true);
      } else if (error instanceof ApiError) {
        setLocalError(error.message);
      } else {
        setLocalError("Deng could not complete that action. Try again.");
      }
      return null;
    } finally {
      activeMutations.current -= 1;
      if (version === mutationVersion.current) setPending(null);
    }
  }, []);

  return {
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
  };
}
