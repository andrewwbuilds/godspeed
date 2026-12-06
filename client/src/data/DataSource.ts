import type { ConnectionInfo, ControlCommand, SourceMessage } from '../domain/types';

export interface DataSourceHandlers {
  onMessage(msg: SourceMessage): void;
  onConnection(info: ConnectionInfo): void;
}

/** A stream of authoritative world data plus a control channel. */
export interface DataSource {
  readonly kind: 'synthetic' | 'websocket';
  start(handlers: DataSourceHandlers): void;
  stop(): void;
  send(cmd: ControlCommand): void;
}
