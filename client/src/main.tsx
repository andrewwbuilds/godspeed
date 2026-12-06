import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/500.css';
import '@fontsource/ibm-plex-sans-condensed/400.css';
import '@fontsource/ibm-plex-sans-condensed/500.css';
import '@fontsource/ibm-plex-sans-condensed/600.css';
import './styles.css';
import { App } from './App';
import { parseConfig, startSession } from './session';
import { useUi } from './state/store';

const root = document.getElementById('root');
if (!root) throw new Error('#root missing');
const config = parseConfig(window.location.search);
if (config.lod !== 'auto') useUi.getState().set({ lodMode: config.lod });
const session = startSession(config);
window.addEventListener('pagehide', () => session.stop());
createRoot(root).render(
  <StrictMode>
    <App session={session} />
  </StrictMode>,
);
