import { useEffect, useRef } from 'react';
import uPlot from 'uplot';
import 'uplot/dist/uPlot.min.css';

export interface ChartSeries {
  label: string;
  data: Array<number | null>;
  stroke: string;
  width?: number;
  dash?: number[];
  fill?: string;
}

const AXIS = {
  stroke: '#8a95a3',
  grid: { stroke: 'rgba(196,226,255,0.08)', width: 1 },
  ticks: { stroke: 'rgba(196,226,255,0.16)', width: 1 },
  font: '10px "IBM Plex Mono", monospace',
};

/**
 * uPlot canvas chart. Chosen over SVG/React chart libraries (Recharts, Chart.js, D3): uPlot draws
 * into a single canvas, keeps memory flat for thousands of points, is ~48 kB minified and ships
 * first-party TS types, which matters for the dashboard trends at 10k agents.
 */
export function Chart({
  x,
  series,
  height = 150,
  xLabel,
  yLabel,
  yFormat,
  xFormat,
}: {
  x: number[];
  series: ChartSeries[];
  height?: number;
  xLabel?: string;
  yLabel?: string;
  yFormat?: (v: number) => string;
  xFormat?: (v: number) => string;
}) {
  const host = useRef<HTMLDivElement | null>(null);
  const plot = useRef<uPlot | null>(null);

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    const width = Math.max(120, el.clientWidth);
    const data: uPlot.AlignedData = [x, ...series.map((s) => s.data)];
    const opts: uPlot.Options = {
      width,
      height,
      padding: [8, 8, 0, 0],
      cursor: { show: true, x: true, y: false, points: { size: 4 } },
      legend: { show: series.length > 1, live: true },
      series: [
        {},
        ...series.map((sr) => ({
          label: sr.label,
          stroke: sr.stroke,
          width: sr.width ?? 1,
          dash: sr.dash,
          fill: sr.fill,
        })),
      ],
      scales: { x: { time: false } },
      axes: [
        { ...AXIS, label: xLabel, labelSize: 14, size: 26, values: (_u, vals) => vals.map((v) => (xFormat ? xFormat(v) : v.toLocaleString('en-US'))) },
        { ...AXIS, label: yLabel, labelSize: 14, size: 44, values: (_u, vals) => vals.map((v) => (yFormat ? yFormat(v) : v.toLocaleString('en-US'))) },
      ],
    };
    const made = new uPlot(
      opts,
      data,
      el,
    );
    plot.current = made;
    const ro = new ResizeObserver(() => {
      const w = Math.max(120, el.clientWidth);
      if (plot.current && w !== plot.current.width) plot.current.setSize({ width: w, height });
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
      made.destroy();
      plot.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [JSON.stringify(x), JSON.stringify(series.map((s) => s.label)), height]);

  useEffect(() => {
    const p = plot.current;
    if (!p) return;
    p.setData([x, ...series.map((s) => s.data)] as uPlot.AlignedData);
  }, [x, series]);

  return (
    <div className="chart" ref={host} style={{ minHeight: height }} data-testid="chart">
      <span className="sr-only">{`chart with ${series.length} series and ${x.length} points`}</span>
    </div>
  );
}
