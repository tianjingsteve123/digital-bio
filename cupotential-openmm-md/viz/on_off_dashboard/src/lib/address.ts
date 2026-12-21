/**
 * The address of the page as a record of what is on screen: the mode, the selection of the
 * workbench, the scene of the story and the section of the report are written into the query and
 * the fragment (history.replaceState, so nothing is added to the history), and read again when
 * the page loads. A reload therefore returns to the same view, and a link can be sent.
 *
 * Changing the query or the fragment of a file:// page is allowed; a host that refuses (some
 * embedded browsers do) is left alone: the page works the same, only its address stays as it was.
 */

/** Set (a string) or remove (null) query parameters, and set the fragment when one is given ("" removes it). */
export function setAddress(params: Record<string, string | null>, hash?: string): void {
  try {
    const url = new URL(window.location.href);
    for (const [name, value] of Object.entries(params)) {
      if (value === null || value === "") url.searchParams.delete(name);
      else url.searchParams.set(name, value);
    }
    if (hash !== undefined) url.hash = hash ? `#${hash}` : "";
    if (url.href !== window.location.href) window.history.replaceState(window.history.state, "", url.href);
  } catch {
    // the host does not let the page touch its address: nothing depends on it
  }
}

/** The fragment of the address without its "#", or null. */
export function addressHash(): string | null {
  try {
    const hash = window.location.hash.replace(/^#/, "");
    return hash ? decodeURIComponent(hash) : null;
  } catch {
    return null;
  }
}

/** ?autoplay=0: nothing starts by itself, in any mode (a presenter who wants to press play; the page check, which wants a page at rest). */
export function autoplayAllowed(): boolean {
  try {
    return new URLSearchParams(window.location.search).get("autoplay") !== "0";
  } catch {
    return true;
  }
}
