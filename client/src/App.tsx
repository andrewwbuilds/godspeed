import { lazy, Suspense, useEffect, useMemo, useRef } from 'react';
import type { WorldRenderer } from './render/WorldRenderer';
import type { Session } from './session';
import { useUi, type Screen } from './state/store';
import { AppContext } from './ui/context';
import { DataLabelBanner } from './ui/DataLabelBanner';
import { EmptyScreen } from './ui/EmptyScreen';
import { EventFeed } from './ui/EventFeed';
import { Hud } from './ui/Hud';
import { Inspector } from './ui/Inspector';
import { NavRail, SCREENS } from './ui/NavRail';
import { OverlayPanel } from './ui/OverlayPanel';
import { Timeline } from './ui/Timeline';
import { WorldView } from './ui/WorldView';
import { installDebugHandle } from './debug';

const ReliefView = lazy(() => import('./ui/ReliefView'));

function screenFromHash(): Screen {
  const h = window.location.hash.replace('#', '');
  return (SCREENS.find((s) => s.id === h)?.id ?? 'world') as Screen;
}

function useKeyboard(session: Session, renderer: { current: WorldRenderer | null }): void {
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA')) return;
      const ui = useUi.getState();
      const r = renderer.current;
      const cam = r?.camera;
      switch (e.key) {
        case ' ':
          e.preventDefault();
          session.send({ type: ui.status?.paused ? 'resume' : 'pause' });
          break;
        case '.':
          session.send({ type: 'step' });
          break;
        case 'f':
        case 'F':
          if (ui.selection?.kind === 'agent') ui.set({ follow: !ui.follow });
          break;
        case 'l':
        case 'L':
          ui.setOverlay('lineageFocus', !ui.overlays.lineageFocus);
          break;
        case 'i':
        case 'I':
          ui.set({ projection: ui.relief || ui.projection !== 'iso' ? 'iso' : 'topdown', relief: false });
          break;
        case 'Escape':
          ui.select(null);
          break;
        case '0':
          r?.fit();
          break;
        case '+':
        case '=':
          if (cam) r.zoom(cam.viewportW / 2, cam.viewportH / 2, 1.25);
          break;
        case '-':
        case '_':
          if (cam) r.zoom(cam.viewportW / 2, cam.viewportH / 2, 0.8);
          break;
        case 'ArrowLeft':
        case 'a':
          r?.pan(60, 0);
          break;
        case 'ArrowRight':
        case 'd':
          r?.pan(-60, 0);
          break;
        case 'ArrowUp':
        case 'w':
          r?.pan(0, 60);
          break;
        case 'ArrowDown':
        case 's':
          r?.pan(0, -60);
          break;
        default:
          return;
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [session, renderer]);
}

export function App({ session }: { session: Session }) {
  const renderer = useRef<WorldRenderer | null>(null);
  const screen = useUi((s) => s.screen);
  const relief = useUi((s) => s.relief);
  const ctx = useMemo(() => ({ session, renderer }), [session]);
  useKeyboard(session, renderer);
  useEffect(() => {
    useUi.getState().set({ screen: screenFromHash() });
    const onHash = (): void => useUi.getState().set({ screen: screenFromHash() });
    window.addEventListener('hashchange', onHash);
    installDebugHandle(session, renderer);
    return () => window.removeEventListener('hashchange', onHash);
  }, [session]);
  return (
    <AppContext.Provider value={ctx}>
      <div className="app">
        <NavRail />
        {screen === 'world' ? (
          <main className="world-screen" data-testid="screen-world">
            {relief ? <Suspense fallback={<div className="relief-loading" role="status">Loading terrain relief…</div>}><ReliefView /></Suspense> : <WorldView />}
            <Hud />
            <DataLabelBanner />
            <OverlayPanel />
            <EventFeed />
            <Inspector />
            <Timeline />
          </main>
        ) : (
          <EmptyScreen screen={screen} />
        )}
      </div>
    </AppContext.Provider>
  );
}
