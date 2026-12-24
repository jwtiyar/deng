import { createAgent } from "@ui-sdk/react/agent";

/** Deny unmarked actions; marked actions still need the person's approval. */
export const agent = createAgent({
  allow: (step) => {
    if (!step.confirm) return false;
    return globalThis.confirm(`Allow Deng agent to ${step.confirm}?`);
  },
});

declare global {
  interface Window {
    dengAgent: typeof agent;
  }
}

if (typeof window !== "undefined") {
  window.dengAgent = agent;
}
