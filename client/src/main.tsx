import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/500.css';
import '@fontsource/ibm-plex-sans-condensed/400.css';
import '@fontsource/ibm-plex-sans-condensed/500.css';
import '@fontsource/ibm-plex-sans-condensed/600.css';
import './styles.css';
import { App, type InitialSession } from './App';
import { createApi } from './api/api';
import { toWorldSession } from './api/worldSession';
import { parseConfig, startSession, wantsImmediateSession } from './session';
import { useUi } from './state/store';

const root = document.getElementById('root');
if (!root) throw new Error('#root missing');

const search = window.location.search;
const config = parseConfig(search);
if (config.lod !== 'auto') useUi.getState().set({ lodMode: config.lod });

let initial: InitialSession | null = null;
if (wantsImmediateSession(search)) {
  const session = startSession(config);
  const kind = config.source === 'ws' ? 'server' : 'synthetic';
  initial = { session, world: null, kind };
  useUi.getState().set({ sessionKind: kind });
  if (kind === 'server' && config.worldId !== null) {
    const worldId = config.worldId;
    void createApi()
      .getWorld(worldId)
      .then((w) => useUi.getState().set({ world: toWorldSession(w) }))
      .catch(() => {
        /* provenance strip falls back to the stream status; the world list reports errors */
      });
  }
}

createRoot(root).render(
  <StrictMode>
    <App initial={initial} />
  </StrictMode>,
);
