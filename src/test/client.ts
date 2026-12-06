import { vi } from "vitest";

/**
 * Stands in for `window.location`: jsdom does not let code navigate, and the
 * components under test do. What they do to it is then there to be read.
 */
export function stubLocation(url = "http://localhost:3000/") {
  const parsed = new URL(url);
  const location = {
    href: url,
    pathname: parsed.pathname,
    search: parsed.search,
    assign: vi.fn(),
    toString: () => location.href,
  };
  vi.stubGlobal("location", location);
  return location;
}

/** jsdom has no matchMedia; sonner and the install prompt ask it. */
export function stubMatchMedia() {
  vi.stubGlobal(
    "matchMedia",
    (query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addEventListener: () => {},
      removeEventListener: () => {},
      addListener: () => {},
      removeListener: () => {},
      dispatchEvent: () => false,
    })
  );
}

/**
 * jsdom has no PointerEvent, and the switch of the UI library forwards its
 * click as one, so a click on a switch would stop there. A MouseEvent stands in.
 */
export function stubPointerEvent() {
  vi.stubGlobal("PointerEvent", MouseEvent);
}

/**
 * The size charts find: jsdom lays nothing out, so an element has no width or
 * height and no ResizeObserver to report one. Call `restoreChartSize` when the
 * tests are done.
 */
export function stubChartSize(width = 640, height = 260) {
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    }
  );
  const element = globalThis.Element.prototype;
  const before = {
    width: Object.getOwnPropertyDescriptor(element, "clientWidth"),
    height: Object.getOwnPropertyDescriptor(element, "clientHeight"),
  };
  Object.defineProperty(element, "clientWidth", { configurable: true, get: () => width });
  Object.defineProperty(element, "clientHeight", { configurable: true, get: () => height });
  return () => {
    for (const [key, descriptor] of Object.entries(before)) {
      if (descriptor) Object.defineProperty(element, key, descriptor);
      else delete (element as unknown as Record<string, unknown>)[key];
    }
  };
}

/**
 * Stands in for saving a file: jsdom makes no object URLs and a link click
 * downloads nothing, so each download's name and contents are kept instead.
 * `read()` gives what was saved so far, oldest first, without the UTF-8 mark.
 * Call `restore` when the tests are done.
 */
export function stubDownloads() {
  const saved: { name: string; blob: Blob | null }[] = [];
  let created: Blob | null = null;
  const key = "createObjectURL";
  const before = Object.getOwnPropertyDescriptor(URL, key);
  Object.defineProperty(URL, key, {
    configurable: true,
    writable: true,
    value: (blob: Blob) => {
      created = blob;
      return "blob:test";
    },
  });
  // Releasing the URL goes the same way: there is nothing to release.
  const beforeRevoke = Object.getOwnPropertyDescriptor(URL, "revokeObjectURL");
  Object.defineProperty(URL, "revokeObjectURL", {
    configurable: true,
    writable: true,
    value: () => {},
  });
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (
    this: HTMLAnchorElement
  ) {
    saved.push({ name: this.download, blob: created });
  });

  const read = () =>
    Promise.all(
      saved.map(
        (file) =>
          new Promise<{ name: string; text: string }>((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () =>
              resolve({ name: file.name, text: String(reader.result).replace(/^\uFEFF/, "") });
            reader.onerror = () => reject(reader.error);
            reader.readAsText(file.blob as Blob);
          })
      )
    );

  const restore = () => {
    if (before) Object.defineProperty(URL, key, before);
    else delete (URL as unknown as Record<string, unknown>)[key];
    if (beforeRevoke) Object.defineProperty(URL, "revokeObjectURL", beforeRevoke);
    else delete (URL as unknown as Record<string, unknown>).revokeObjectURL;
  };

  return { read, restore };
}

/**
 * Stands in for the network next-auth/react talks to. Plain responses, so that
 * nothing here depends on real timers.
 */
export function stubNextAuth() {
  let session: object | null = null;
  let signOutsFail = false;
  const signOuts: string[] = [];

  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string | URL, init?: RequestInit) => {
      const path = new URL(String(input), "http://localhost:3000").pathname;
      const json = (body: unknown) => ({ ok: true, status: 200, json: async () => body });

      if (path === "/api/auth/csrf") return json({ csrfToken: "csrf-token" });
      if (path === "/api/auth/signout") {
        if (signOutsFail) throw new TypeError("fetch failed");
        const body = String(init?.body);
        signOuts.push(body);
        // As the server does: back to where the caller asked to go.
        return json({ url: new URLSearchParams(body).get("callbackUrl") ?? "/" });
      }
      if (path === "/api/auth/session") return json(session);
      return json({}); // whatever else the mounted providers fetch
    })
  );

  return {
    /** What GET /api/auth/session answers from now on. */
    setSession(value: object | null) {
      session = value;
    },
    /** From now on, POST /api/auth/signout fails, as it does offline. */
    failSignOuts() {
      signOutsFail = true;
    },
    /** The bodies of the POST /api/auth/signout requests made so far. */
    signOuts: () => signOuts,
  };
}

/** What the Toaster is showing. */
export function toasts() {
  return [...document.querySelectorAll("[data-sonner-toast]")].map((toast) => toast.textContent ?? "");
}
