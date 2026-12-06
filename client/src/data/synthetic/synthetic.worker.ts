/// <reference lib="webworker" />
import type { ControlCommand } from '../../domain/types';
import { SyntheticDriver, transferablesOf, type DriverConfig } from './SyntheticDriver';

declare const self: DedicatedWorkerGlobalScope;

let driver: SyntheticDriver | null = null;

self.onmessage = (ev: MessageEvent<{ type: 'init'; cfg: DriverConfig } | { type: 'cmd'; cmd: ControlCommand }>) => {
  const data = ev.data;
  if (data.type === 'init') {
    driver?.stop();
    driver = new SyntheticDriver(data.cfg, (msg) => self.postMessage(msg, transferablesOf(msg)));
    driver.start();
  } else if (data.type === 'cmd') {
    driver?.command(data.cmd);
  }
};
