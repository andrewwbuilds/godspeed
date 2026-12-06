import { useEffect, useRef } from 'react';
import { WorldRenderer } from '../render/WorldRenderer';
import { useUi } from '../state/store';
import { useApp } from './context';

/** Hosts the Pixi canvas and translates pointer input into camera moves and selection. */
export function WorldView() {
  const host = useRef<HTMLDivElement>(null);
  const { session, renderer } = useApp();

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    const r = new WorldRenderer(session.model);
    renderer.current = r;
    void r.init(el);

    let drag: { x: number; y: number; moved: boolean; region: boolean; id: number } | null = null;
    const local = (e: PointerEvent | WheelEvent): [number, number] => {
      const b = el.getBoundingClientRect();
      return [e.clientX - b.left, e.clientY - b.top];
    };
    const onDown = (e: PointerEvent): void => {
      if (e.button !== 0 && e.button !== 1) return;
      const [x, y] = local(e);
      drag = { x, y, moved: false, region: e.shiftKey, id: e.pointerId };
      el.setPointerCapture(e.pointerId);
    };
    const onMove = (e: PointerEvent): void => {
      if (!drag || e.pointerId !== drag.id) return;
      const [x, y] = local(e);
      if (Math.abs(x - drag.x) + Math.abs(y - drag.y) > 4) drag.moved = true;
      if (drag.region) {
        const a = r.screenToWorld(drag.x, drag.y);
        const b = r.screenToWorld(x, y);
        if (a && b) r.setDragRegion({ r0: Math.min(a.row, b.row), c0: Math.min(a.col, b.col), r1: Math.max(a.row, b.row), c1: Math.max(a.col, b.col) });
      } else if (drag.moved) {
        r.pan(x - drag.x, y - drag.y);
        drag.x = x;
        drag.y = y;
        if (useUi.getState().follow) useUi.getState().set({ follow: false });
      }
    };
    const onUp = (e: PointerEvent): void => {
      if (!drag || e.pointerId !== drag.id) return;
      const [x, y] = local(e);
      const ui = useUi.getState();
      if (drag.region) {
        r.setDragRegion(null);
        const a = r.screenToWorld(drag.x, drag.y);
        const b = r.screenToWorld(x, y);
        if (a && b && drag.moved) {
          ui.select({ kind: 'region', r0: Math.min(a.row, b.row), c0: Math.min(a.col, b.col), r1: Math.max(a.row, b.row), c1: Math.max(a.col, b.col) });
        }
      } else if (!drag.moved) {
        const hit = r.pick(x, y);
        ui.select(hit ? { kind: hit.kind, id: hit.id } : null);
      }
      drag = null;
    };
    const onWheel = (e: WheelEvent): void => {
      e.preventDefault();
      const [x, y] = local(e);
      r.zoom(x, y, Math.exp(-e.deltaY * 0.0015));
    };
    el.addEventListener('pointerdown', onDown);
    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerup', onUp);
    el.addEventListener('pointercancel', onUp);
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => {
      el.removeEventListener('pointerdown', onDown);
      el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerup', onUp);
      el.removeEventListener('pointercancel', onUp);
      el.removeEventListener('wheel', onWheel);
      renderer.current = null;
      r.destroy();
    };
  }, [session, renderer]);

  return <div ref={host} className="world-host" data-testid="world-host" />;
}
