import { useEffect, useMemo, useRef, useState } from 'react';
import type { WorldRenderer } from './render/WorldRenderer';
import type { Session } from './session';
import { startSession } from './session';
import type { WorldSession } from './state/store';
import { useUi, type Screen } from './state/store';
import { AppContext } from './ui/context';
import { ConnectScreen } from './ui/ConnectScreen';
import { DataLabelBanner } from './ui/DataLabelBanner';
import { EventFeed } from './ui/EventFeed';
import { Hud } from './ui/Hud';
import { Inspector } from './ui/Inspector';
import { NavRail, SCREENS } from './ui/NavRail';
import { OverlayPanel } from './ui/OverlayPanel';
import { InterventionMarks } from './ui/InterventionMarks';
import { InterventionPanel } from './ui/InterventionPanel';
import { Timeline } from './ui/Timeline';
import { WorldView } from './ui/WorldView';
import { DashboardScreen } from './ui/screens/DashboardScreen';
import { GenealogyScreen } from './ui/screens/GenealogyScreen';
import { CommunicationScreen } from './ui/screens/CommunicationScreen';
import { TechnologyScreen } from './ui/screens/TechnologyScreen';
import { TimelineScreen } from './ui/screens/TimelineScreen';
import { LabScreen } from './ui/screens/LabScreen';
import { BranchesScreen } from './ui/screens/BranchesScreen';
import { ReplayScreen } from './ui/screens/ReplayScreen';
import { installDebugHandle } from './debug';

export interface InitialSession {
  session: Session;
  world: WorldSession | null;
  kind: 'synthetic' | 'server';
}

function screenFromHash(): Screen {
  const h = window.location.hash.replace('#', '');
  return (SCREENS.find((s) => s.id === h)?.id ?? 'world') as Screen;
}

function useKeyboard(session: Session | null, renderer: { current: WorldRenderer | null }): void {
  useEffect(() => {
    if (!session) return;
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
          ui.set({ projection: ui.projection === 'iso' ? 'topdown' : 'iso' });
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

function ControlError() {
  const error = useUi((s) => s.controlError);
  if (!error) return null;
  return (
    <div className="control-error" role="alert" data-testid="control-error">
      <span>{error}</span>
      <button type="button" className="btn btn-small" onClick={() => useUi.getState().set({ controlError: null })}>
        Dismiss
      </button>
    </div>
  );
}

export function App({ initial }: { initial: InitialSession | null }) {
  const renderer = useRef<WorldRenderer | null>(null);
  const screen = useUi((s) => s.screen);
  const [active, setActive] = useState<InitialSession | null>(initial);
  const session = active?.session ?? null;
  const ctx = useMemo(() => ({ session: session as Session, renderer, disconnect: () => disconnectRef.current?.() }), [session]);
  const disconnectRef = useRef<(() => void) | null>(null);
  useKeyboard(session, renderer);

  const goTo = (s: Screen): void => {
    useUi.getState().set({ screen: s });
    window.location.hash = s === 'world' ? '' : s;
  };

  useEffect(() => {
    useUi.getState().set({ screen: screenFromHash() });
    const onHash = (): void => useUi.getState().set({ screen: screenFromHash() });
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  useEffect(() => {
    if (initial) {
      initial.session && installDebugHandle(initial.session, renderer);
      useUi.getState().set({
        sessionKind: initial.kind,
        world: initial.world,
      });
    }
  }, [initial]);

  const begin = (config: Parameters<typeof startSession>[0], world: WorldSession | null, kind: 'synthetic' | 'server'): void => {
    if (active) active.session.stop();
    const s = startSession(config);
    setActive({ session: s, world, kind });
    useUi.getState().set({ sessionKind: kind, world, controlError: null, dataVersion: 0 });
    installDebugHandle(s, renderer);
    goTo('world');
  };

  const disconnect = (): void => {
    if (active) active.session.stop();
    setActive(null);
    useUi.getState().set({ sessionKind: 'none', world: null, status: null, connection: { state: 'idle', attempts: 0, lastSeq: null, detail: '' } });
    goTo('world');
  };

  disconnectRef.current = disconnect;

  if (!active) {
    return (
      <div className="app connect-app">
        <ConnectScreen
          onSynthetic={() =>
            begin(
              { source: 'synthetic', url: '', worldId: null, seed: 7, map: 128, agents: 600, speed: 1, paused: false, lod: 'auto' },
              null,
              'synthetic',
            )
          }
          onServerWorld={(config, world) => begin(config, world, 'server')}
        />
      </div>
    );
  }

  return (
    <AppContext.Provider value={ctx}>
      <div className="app">
        <NavRail />
        {screen === 'world' ? (
          <main className="world-screen" data-testid="screen-world">
            <WorldView />
            <Hud />
            <DataLabelBanner />
            <OverlayPanel />
            <EventFeed />
            <Inspector />
            <Timeline />
            <InterventionMarks />
            <InterventionPanel />
            <ControlError />
          </main>
        ) : (
          <div className="screen-host" data-testid={`screen-${screen}`}>
            {screen === 'dashboard' && <DashboardScreen />}
            {screen === 'genealogy' && <GenealogyScreen />}
            {screen === 'communication' && <CommunicationScreen />}
            {screen === 'technology' && <TechnologyScreen />}
            {screen === 'timeline' && <TimelineScreen />}
            {screen === 'branches' && <BranchesScreen />}
            {screen === 'replay' && <ReplayScreen />}
            {screen === 'lab' && <LabScreen />}
            <ControlError />
          </div>
        )}
        <button type="button" className="disconnect" data-testid="disconnect" onClick={disconnect} title="Close this session and return to the connection screen">
          ⏻ end session
        </button>
      </div>
    </AppContext.Provider>
  );
}
