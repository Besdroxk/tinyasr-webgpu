/** Cross-origin isolation through public/sw.js, for hosts that can't send the headers. The dev server sends them itself. */
export function register(): Promise<unknown> {
  if (import.meta.env.DEV || !('serviceWorker' in navigator)) return Promise.resolve();
  return navigator.serviceWorker.register(import.meta.env.BASE_URL.replace(/\/?$/, '/') + 'sw.js').then(() => navigator.serviceWorker.ready).catch(() => undefined);
}

/** A first visit is not isolated yet: reloads once, unless `busy()`. Without isolation everything works on one thread. */
export async function isolate(busy: () => boolean): Promise<void> {
  const KEY = 'isolation-tried';
  if (crossOriginIsolated) { sessionStorage.removeItem(KEY); return; }
  if (import.meta.env.DEV || !('serviceWorker' in navigator) || sessionStorage.getItem(KEY)) return;
  if (!(await register()) || busy()) return;
  sessionStorage.setItem(KEY, '1');
  location.reload();
}
