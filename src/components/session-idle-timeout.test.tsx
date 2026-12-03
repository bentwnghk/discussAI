// @vitest-environment jsdom
import { act, cleanup, render } from "@testing-library/react";
import type { Session } from "next-auth";
import { SessionProvider, __NEXTAUTH } from "next-auth/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { SessionIdleTimeout } from "@/components/session-idle-timeout";
import { stubLocation, stubNextAuth } from "@/test/client";

const MINUTE = 60_000;
const START = Date.parse("2026-12-03T10:00:00Z"); // the clock starts here
const ACTIVITY_KEY = "discussai:lastActivity";
const IDLE_SIGN_OUT_KEY = "discussai:idleSignOutAt";

let auth: ReturnType<typeof stubNextAuth>;
let location: ReturnType<typeof stubLocation>;
let button: HTMLButtonElement;

beforeEach(() => {
  // Only the interval and the clock: React and next-auth keep their own timers.
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval", "Date"] });
  vi.setSystemTime(START);
  localStorage.clear();
  sessionStorage.clear();
  auth = stubNextAuth();
  location = stubLocation("http://localhost:3000/discuss");
  // A target for activity events. Outside what React renders, because
  // createRoot() clears its container.
  button = document.createElement("button");
  document.body.appendChild(button);
});

afterEach(() => {
  cleanup();
  button.remove();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  localStorage.clear();
  sessionStorage.clear();
});

const signedIn = (): Session => ({
  user: { id: "u1", name: "A", email: "a@example.com" },
  expires: new Date(Date.now() + 60 * MINUTE).toISOString(),
});
/** The tracker as src/components/providers.tsx mounts it. */
const mount = (session: Session | null = signedIn(), timeoutMinutes = 60) =>
  render(
    <SessionProvider session={session}>
      <SessionIdleTimeout timeoutMinutes={timeoutMinutes} />
    </SessionProvider>
  );
/** Time passes, and with it the tracker's interval runs. */
const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
/** Time passes without the interval getting a chance to run. */
const jump = (ms: number) => act(async () => { vi.setSystemTime(START + ms); });
/** Lets what the tracker started on mount run to completion. */
const flush = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
const fire = (type: string) => act(async () => { button.dispatchEvent(new Event(type)); });
const stored = () => Number(localStorage.getItem(ACTIVITY_KEY));
const signOuts = () => auth.signOuts();

describe("SessionIdleTimeout", () => {
  test("stays signed in while the user is within the timeout", async () => {
    mount();

    await advance(59 * MINUTE);

    expect(signOuts()).toEqual([]);
    expect(location.assign).not.toHaveBeenCalled();
  });

  test("signs out once the timeout has passed, landing on /", async () => {
    mount();

    await advance(61 * MINUTE);

    expect(signOuts()).toEqual([expect.stringMatching(/callbackUrl=%2F$/)]);
    expect(location.href).toBe("/"); // where the server sends it
    // The landing page is told why, at the moment of the sign-out: the first
    // tick at which the hour had passed.
    expect(Number(sessionStorage.getItem(IDLE_SIGN_OUT_KEY))).toBeGreaterThanOrEqual(START + 60 * MINUTE);
    expect(Number(sessionStorage.getItem(IDLE_SIGN_OUT_KEY))).toBeLessThanOrEqual(Date.now());
    // The timer is gone: later ticks change nothing.
    await advance(61 * MINUTE);
    expect(signOuts()).toHaveLength(1);
  });

  test("activity postpones the sign-out", async () => {
    mount();
    await advance(59 * MINUTE);
    await fire("mousemove");
    await advance(59 * MINUTE); // two hours in, an hour since the mouse moved
    expect(signOuts()).toEqual([]);

    await fire("keydown");
    await advance(30 * MINUTE);
    expect(signOuts()).toEqual([]);

    await advance(31 * MINUTE); // an hour since the key press
    expect(signOuts()).toHaveLength(1);
  });

  test("writes activity where other tabs can read it", async () => {
    mount();
    expect(localStorage.getItem(ACTIVITY_KEY)).toBeNull(); // only input counts, not mounting

    for (const type of ["pointerdown", "scroll", "timeupdate"]) {
      await advance(10 * MINUTE);
      await fire(type);
      expect(stored()).toBe(Date.now());
    }
  });

  test("counts activity in another tab", async () => {
    mount();
    await advance(59 * MINUTE);
    const otherTabWasActiveAt = Date.now() - 30 * MINUTE;
    await act(async () => {
      window.dispatchEvent(
        new StorageEvent("storage", { key: ACTIVITY_KEY, newValue: String(otherTabWasActiveAt) })
      );
    });

    // An hour and nineteen minutes since this tab's own clock started, but
    // only fifty since the other tab's last activity.
    await advance(20 * MINUTE);
    expect(signOuts()).toEqual([]);

    await advance(11 * MINUTE); // an hour after the other tab's activity
    expect(signOuts()).toHaveLength(1);
  });

  test("ends a session that is resumed after the timeout, at once", async () => {
    // The browser was closed for two hours with the session cookie still valid.
    localStorage.setItem(ACTIVITY_KEY, String(START - 2 * 60 * MINUTE));

    mount(); // checks on mount, before any tick
    await flush();

    expect(signOuts()).toHaveLength(1);
    expect(location.href).toBe("/");
  });

  test("the sign-in click starts the clock, so an old timestamp cannot end the new session", async () => {
    localStorage.setItem(ACTIVITY_KEY, String(START - 3 * 60 * MINUTE)); // from an earlier session
    mount(null); // the login page
    await advance(60 * MINUTE); // idle, but signed out all along: nothing to end
    expect(signOuts()).toEqual([]);
    await fire("pointerdown"); // "Continue with Google"
    expect(stored()).toBe(Date.now());

    cleanup(); // off to Google
    await advance(20_000); // and back
    mount(signedIn());

    expect(signOuts()).toEqual([]);
    expect(location.assign).not.toHaveBeenCalled();
  });

  test("signed out all along, an old timestamp never redirects: no loop on the landing page", async () => {
    localStorage.setItem(ACTIVITY_KEY, String(START - 5 * 60 * MINUTE));

    mount(null);
    await advance(60 * MINUTE);

    expect(signOuts()).toEqual([]);
    expect(location.assign).not.toHaveBeenCalled();
    expect(location.href).toBe("http://localhost:3000/discuss");
    expect(sessionStorage.getItem(IDLE_SIGN_OUT_KEY)).toBeNull();
  });

  test("after another tab signed the user out, this tab still lands on /", async () => {
    mount();
    await advance(59 * MINUTE); // this tab has not timed out yet
    // Another tab does, and next-auth broadcasts its sign-out: this tab's
    // session becomes null.
    auth.setSession(null);
    await act(async () => { await __NEXTAUTH._getSession({ event: "storage" }); });
    await advance(2 * MINUTE); // the first tick past the hour

    expect(signOuts()).toEqual([]); // nothing left to sign out
    expect(location.assign).toHaveBeenCalledWith("/");
    expect(sessionStorage.getItem(IDLE_SIGN_OUT_KEY)).not.toBeNull();
  });

  test("a long-idle tab is caught on return, without waiting for the interval", async () => {
    mount();
    await jump(90 * MINUTE); // a hidden tab: timers throttled, time gone by
    // visibilitychange runs regardless.
    Object.defineProperty(document, "visibilityState", { value: "visible", configurable: true });
    await act(async () => { document.dispatchEvent(new Event("visibilitychange")); });

    expect(signOuts()).toHaveLength(1);
  });

  test("when the sign-out request fails, still leaves for / and restarts the clock", async () => {
    auth.failSignOuts();
    mount();
    await advance(61 * MINUTE);

    expect(location.assign).toHaveBeenCalledWith("/");
    // Otherwise the landing page would send a still-valid session straight back:
    // the clock restarted at the sign-out, not where the old activity left it.
    expect(stored()).toBeGreaterThanOrEqual(START + 60 * MINUTE);
  });

  test("a timeout of 0 disables it", async () => {
    localStorage.setItem(ACTIVITY_KEY, String(START - 9 * 60 * MINUTE));
    mount(signedIn(), 0);
    await advance(9 * 60 * MINUTE);

    expect(signOuts()).toEqual([]);
    expect(vi.getTimerCount()).toBe(0);
  });

  test("without localStorage, the timeout still works from this tab's own activity", async () => {
    const getItem = Storage.prototype.getItem;
    const setItem = Storage.prototype.setItem;
    Storage.prototype.getItem = () => { throw new DOMException("denied"); };
    Storage.prototype.setItem = () => { throw new DOMException("denied"); };
    try {
      mount();
      await fire("mousemove");
      await advance(59 * MINUTE);
      expect(signOuts()).toEqual([]);

      await advance(2 * MINUTE);
      expect(signOuts()).toHaveLength(1);
    } finally {
      Storage.prototype.getItem = getItem;
      Storage.prototype.setItem = setItem;
    }
  });
});
