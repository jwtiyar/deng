import type { CommandPath, DengStatus } from "../types";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export class SessionExpiredError extends ApiError {
  constructor() {
    super(401, "Your local session expired. Reload Deng to continue.");
    this.name = "SessionExpiredError";
  }
}

async function parseResponse(response: Response): Promise<unknown> {
  if (response.status === 204) return null;
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    if (response.status === 401) throw new SessionExpiredError();
    const message =
      typeof body === "object" &&
      body !== null &&
      "error" in body &&
      typeof body.error === "string"
        ? body.error
        : `Deng request failed (${response.status}).`;
    throw new ApiError(response.status, message);
  }
  return body;
}

export async function getStatus(signal?: AbortSignal): Promise<DengStatus> {
  const response = await fetch("/api/state", {
    credentials: "same-origin",
    headers: { Accept: "application/json" },
    signal,
  });
  return (await parseResponse(response)) as DengStatus;
}

export async function postCommand<T = DengStatus>(
  path: CommandPath,
  body: unknown,
  signal?: AbortSignal,
  headers: Record<string, string> = {},
): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    credentials: "same-origin",
    headers: {
      ...headers,
      Accept: "application/json",
      "Content-Type": "application/json",
      "X-Deng-Client": "deng-web",
    },
    body: JSON.stringify(body),
    signal,
  });
  return (await parseResponse(response)) as T;
}

export async function deleteSession(signal?: AbortSignal): Promise<void> {
  const response = await fetch("/api/session", {
    method: "DELETE",
    credentials: "same-origin",
    headers: {
      Accept: "application/json",
      "X-Deng-Client": "deng-web",
    },
    signal,
  });
  await parseResponse(response);
}
