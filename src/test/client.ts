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
