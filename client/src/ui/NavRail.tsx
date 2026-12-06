import { useUi, type Screen } from '../state/store';

export const SCREENS: { id: Screen; label: string; glyph: string }[] = [
  { id: 'world', label: 'World', glyph: '◉' },
  { id: 'dashboard', label: 'Civilization', glyph: '▦' },
  { id: 'genealogy', label: 'Genealogy', glyph: '⟟' },
  { id: 'communication', label: 'Communication', glyph: '◌' },
  { id: 'technology', label: 'Technology', glyph: '⬡' },
  { id: 'timeline', label: 'Timeline', glyph: '⟿' },
  { id: 'branches', label: 'Branches', glyph: '⑂' },
  { id: 'replay', label: 'Replay', glyph: '⏴⏵' },
  { id: 'lab', label: 'Laboratory', glyph: '⚗' },
];

export function NavRail() {
  const screen = useUi((s) => s.screen);
  const set = useUi((s) => s.set);
  return (
    <nav className="rail" aria-label="Screens">
      <ul>
        {SCREENS.map((s) => (
          <li key={s.id}>
            <button
              type="button"
              className={screen === s.id ? 'rail-btn active' : 'rail-btn'}
              aria-current={screen === s.id ? 'page' : undefined}
              data-testid={`nav-${s.id}`}
              onClick={() => {
                set({ screen: s.id });
                window.location.hash = s.id === 'world' ? '' : s.id;
              }}
            >
              <span className="rail-glyph" aria-hidden="true">
                {s.glyph}
              </span>
              <span className="rail-label">{s.label}</span>
            </button>
          </li>
        ))}
      </ul>
    </nav>
  );
}
