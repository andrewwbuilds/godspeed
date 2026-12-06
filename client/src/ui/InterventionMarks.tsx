import { useEffect, useRef } from 'react';
import { describeIntervention } from '../api/control';
import { useWorldControl } from '../api/useWorldControl';
import { worldToScreen } from '../render/camera';
import { useUi } from '../state/store';
import { useApp } from './context';

const WINDOW_TICKS = 120;
const COLORS: Record<string, string> = {
  add_resource: '#b6ff6a',
  remove_resource: '#ff5a6e',
  set_terrain: '#bfefff',
  set_regrowth_rate: '#ffc46b',
};

/**
 * Outlines recently applied intervention regions on the world view. The environmental change
 * itself arrives through the stream's terrain/resource deltas; this only annotates where.
 */
export function InterventionMarks() {
  const worldId = useUi((s) => s.world?.id ?? null);
  const tick = useUi((s) => s.tick);
  const { renderer } = useApp();
  const host = useRef<HTMLDivElement | null>(null);
  const branchId = useUi((s) => s.world?.branchId ?? null);
  const { data } = useWorldControl(worldId, { enabled: worldId != null, pollMs: 4000, branchId });

  const marks = data.interventions
    .filter((r) => r.status === 'applied' && r.applied_tick != null && r.applied_tick >= tick - WINDOW_TICKS)
    .map((r) => ({ record: r, region: r.region ?? ([0, 0, data.bounds.height, data.bounds.width] as [number, number, number, number]) }));

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    let raf = 0;
    const place = (): void => {
      const cam = renderer.current?.camera;
      const nodes = el.querySelectorAll<HTMLElement>('[data-marks]');
      if (cam) {
        for (const node of nodes) {
          const r0 = Number(node.dataset.r0);
          const c0 = Number(node.dataset.c0);
          const r1 = Number(node.dataset.r1);
          const c1 = Number(node.dataset.c1);
          const a = [0, 0];
          const b = [0, 0];
          worldToScreen(cam, c0, r0, a);
          worldToScreen(cam, c1, r1, b);
          node.style.transform = `translate(${a[0]}px, ${a[1]}px)`;
          node.style.width = `${Math.max(2, b[0]! - a[0]!)}px`;
          node.style.height = `${Math.max(2, b[1]! - a[1]!)}px`;
        }
      }
      raf = requestAnimationFrame(place);
    };
    raf = requestAnimationFrame(place);
    return () => cancelAnimationFrame(raf);
  }, [renderer, marks.length]);

  if (marks.length === 0) return <div ref={host} className="intervention-marks" aria-hidden="true" />;
  return (
    <div ref={host} className="intervention-marks" data-testid="intervention-marks" aria-hidden="true">
      {marks.map(({ record: m, region }) => {
        const [r0, c0, r1, c1] = region;
        return (
          <div
            key={m.intervention_id}
            data-marks="1"
            data-r0={r0}
            data-c0={c0}
            data-r1={r1}
            data-c1={c1}
            className="intervention-mark"
            style={{ borderColor: COLORS[m.intervention_type] ?? '#ffffff' }}
          >
            <span className="intervention-mark-tag" title={describeIntervention(m)}>
              {m.intervention_type} @t{m.applied_tick}
            </span>
          </div>
        );
      })}
    </div>
  );
}
