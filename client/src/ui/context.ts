import { createContext, useContext } from 'react';
import type { WorldRenderer } from '../render/WorldRenderer';
import type { Session } from '../session';

export interface AppContextValue {
  session: Session;
  renderer: { current: WorldRenderer | null };
  /** Close the session and return to the connection screen. */
  disconnect?: () => void;
}

export const AppContext = createContext<AppContextValue | null>(null);

export function useApp(): AppContextValue {
  const v = useContext(AppContext);
  if (!v) throw new Error('AppContext missing');
  return v;
}
