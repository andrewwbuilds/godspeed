import { GodseedApi, ApiError } from './generated/client';

export { ApiError };

/**
 * Server base URL. Empty = same origin: `vite dev`/`vite preview` proxy /worlds, /adapters, ...
 * to the FastAPI server (see vite.config.ts, GODSPEED_API). `?api=http://host:8000` overrides it
 * for a server on another origin (the server allows the Vite origins through CORS).
 */
export function apiBase(): string {
  if (typeof window === 'undefined') return '';
  const fromQuery = new URLSearchParams(window.location.search).get('api');
  const fromEnv = import.meta.env.VITE_API_BASE as string | undefined;
  return (fromQuery ?? fromEnv ?? '').replace(/\/+$/, '');
}

export function createApi(base: string = apiBase()): GodseedApi {
  return new GodseedApi(base);
}

export function streamUrlFor(worldId: number, base: string = apiBase()): string {
  return createApi(base).streamUrl(worldId);
}

/** Human-readable message for any failed API call. Never hides the status code. */
export function describeApiError(e: unknown): string {
  if (e instanceof ApiError) {
    const hint =
      e.status === 409
        ? 'The world is not in a state that allows this.'
        : e.status === 422
          ? 'The server rejected these values.'
          : e.status === 404
            ? 'The server has no such world or data.'
            : e.status === 503
              ? 'The server cannot run this adapter right now.'
              : '';
    const tail = e.code && e.code !== 'http_error' ? ` [${e.code}]` : '';
    return `${hint} ${e.message}${tail} (HTTP ${e.status})`.trim();
  }
  if (e instanceof TypeError && /fetch/i.test(e.message)) {
    return 'Cannot reach the server. Is it running, and is the API URL reachable from this browser?';
  }
  return e instanceof Error ? e.message : String(e);
}

export function isApiError(e: unknown): e is ApiError {
  return e instanceof ApiError;
}
