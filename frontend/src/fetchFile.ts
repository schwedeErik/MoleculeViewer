/** How long to wait before each new try, in ms. */
const PAUSES = [300, 1000, 3000];

/** Too many requests, or a fault of the server that may pass; a missing file stays missing. */
const mayPass = ({ status }: Response) => status === 429 || status >= 500;

/**
 * ``fetch`` for the files of a map, with a few more tries when one fails. Large views need more than 500 files
 * at once, and of several thousand requests to a file host one can fail for no lasting reason.
 */
export async function fetchFile(url: string): Promise<Response> {
  let res = await fetch(url).catch(() => null);
  for (const pause of PAUSES) {
    if (res && !mayPass(res)) return res;
    await new Promise((resolve) => setTimeout(resolve, pause));
    // Not from the browser's cache, which can have kept the failure.
    res = await fetch(url, { cache: 'reload' }).catch(() => null);
  }
  if (!res) throw new Error(`${url}: no answer`);
  return res;
}
