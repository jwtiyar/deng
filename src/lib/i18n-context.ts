import { createContext } from "react";

export type Messages = Record<string, string>;
export type LocaleMessages = Record<string, Partial<Messages>>;

export type LocaleContextValue = {
  locale?: string;
  messages: LocaleMessages;
};

export const NO_MESSAGES: LocaleMessages = {};

export const LocaleContext = createContext<LocaleContextValue>({
  messages: NO_MESSAGES,
});
