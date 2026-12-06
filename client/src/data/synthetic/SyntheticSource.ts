import type { ControlCommand, SourceMessage } from '../../domain/types';
import type { DataSource, DataSourceHandlers } from '../DataSource';
import { SyntheticDriver, refreeze, type DriverConfig } from './SyntheticDriver';

/** SYNTHETIC / MOCK data source. Runs the fixture in a Web Worker when available. */
export class SyntheticSource implements DataSource {
  readonly kind = 'synthetic' as const;
  private worker: Worker | null = null;
  private inline: SyntheticDriver | null = null;

  constructor(private readonly cfg: DriverConfig) {}

  start(h: DataSourceHandlers): void {
    h.onConnection({ state: 'open', attempts: 0, lastSeq: null, detail: 'local synthetic fixture' });
    if (typeof Worker !== 'undefined') {
      this.worker = new Worker(new URL('./synthetic.worker.ts', import.meta.url), { type: 'module' });
      this.worker.onmessage = (ev: MessageEvent<SourceMessage>) => h.onMessage(refreeze(ev.data));
      this.worker.postMessage({ type: 'init', cfg: this.cfg });
    } else {
      this.inline = new SyntheticDriver(this.cfg, (m) => h.onMessage(m));
      this.inline.start();
    }
  }

  stop(): void {
    this.worker?.terminate();
    this.worker = null;
    this.inline?.stop();
    this.inline = null;
  }

  send(cmd: ControlCommand): void {
    this.worker?.postMessage({ type: 'cmd', cmd });
    this.inline?.command(cmd);
  }
}
