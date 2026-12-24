"use client";

import { type ReactNode, useMemo } from "react";
import {
  LocaleContext,
  NO_MESSAGES,
  type LocaleMessages,
} from "./i18n-context";

export type { Messages, LocaleMessages } from "./i18n-context";

export interface LocaleProviderProps {
  locale: string;
  messages?: LocaleMessages;
  children: ReactNode;
}

export function LocaleProvider({
  locale,
  messages = NO_MESSAGES,
  children,
}: LocaleProviderProps) {
  const value = useMemo(() => ({ locale, messages }), [locale, messages]);
  return <LocaleContext.Provider value={value}>{children}</LocaleContext.Provider>;
}
