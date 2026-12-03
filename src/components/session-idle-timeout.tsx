"use client";

import { useEffect, useRef } from "react";
import { useSession, signOut } from "next-auth/react";

/**
 * Signs the user out after `timeoutMinutes` without activity in any tab of
 * this browser, landing on the home page (as signing out by hand does).
 *
 * Activity is recorded whether or not the user is signed in, so that the
 * sign-in click itself starts the clock. Otherwise the timestamp left by a
 * previous session would end the new one straight away.
 */

/** Where an idle sign-out lands. */
const LANDING_PATH = "/";
/**
 * When the user was signed out for inactivity, for SignedOutNotice to read on
 * the landing page. Session storage, because it is this tab that lands there.
 */
const IDLE_SIGN_OUT_KEY = "discussai:idleSignOutAt";
/** How long after the sign-out the landing page still explains it. */
const NOTICE_WINDOW_MS = 2 * 60_000;

/** Last activity, shared by every tab of this origin. */
const ACTIVITY_KEY = "discussai:lastActivity";
/** Writes to shared storage are at least this far apart; memory is updated on every event. */
const WRITE_INTERVAL_MS = 5_000;
/** How often a tab checks for idleness. */
const CHECK_INTERVAL_MS = 10_000;

// Listed on the document in capture phase, so that events which do not bubble
// (scrolling inside a container, audio playback) count as well.
const ACTIVITY_EVENTS: Array<keyof DocumentEventMap> = [
  "pointerdown",
  "keydown",
  "mousemove",
  "scroll",
  "timeupdate",
];

function readLastActivity(): number | null {
  try {
    const value = Number(localStorage.getItem(ACTIVITY_KEY));
    return Number.isFinite(value) && value > 0 ? value : null;
  } catch {
    return null;
  }
}

function writeLastActivity(timestamp: number) {
  try {
    localStorage.setItem(ACTIVITY_KEY, String(timestamp));
  } catch {
    // Storage unavailable (e.g. private mode): only this tab then knows about activity.
  }
}

function rememberIdleSignOut() {
  try {
    sessionStorage.setItem(IDLE_SIGN_OUT_KEY, String(Date.now()));
  } catch {
    // Storage unavailable: the user is then simply not told why.
  }
}

/** Whether the user was signed out for inactivity just now. Forgets it either way. */
export function takeIdleSignOut(): boolean {
  try {
    const at = Number(sessionStorage.getItem(IDLE_SIGN_OUT_KEY));
    sessionStorage.removeItem(IDLE_SIGN_OUT_KEY);
    return Date.now() - at < NOTICE_WINDOW_MS;
  } catch {
    return false;
  }
}

export function SessionIdleTimeout({ timeoutMinutes }: { timeoutMinutes: number }) {
  const { status } = useSession();
  // Read by the interval, which is set up once, so they hold the live values
  // instead of the effect re-running on every change.
  const isAuthenticated = useRef(false);
  // Whether this tab ever held a session. After another tab has signed the
  // user out, this tab should still end up at the login page.
  const hadSession = useRef(false);

  useEffect(() => {
    isAuthenticated.current = status === "authenticated";
    hadSession.current = hadSession.current || isAuthenticated.current;
  }, [status]);

  useEffect(() => {
    if (timeoutMinutes <= 0) return;
    const timeoutMs = timeoutMinutes * 60_000;

    let lastActivity = readLastActivity() ?? Date.now();
    let lastWrite = 0;

    const recordActivity = () => {
      const now = Date.now();
      lastActivity = now;
      if (now - lastWrite < WRITE_INTERVAL_MS) return;
      lastWrite = now;
      writeLastActivity(now);
    };

    // Other tabs report their activity through the storage event.
    const onStorage = (event: StorageEvent) => {
      const value = event.newValue ? Number(event.newValue) : NaN;
      if (Number.isFinite(value) && value > lastActivity) lastActivity = value;
    };

    const isIdle = () =>
      Date.now() - Math.max(lastActivity, readLastActivity() ?? 0) >= timeoutMs;

    let ending = false;
    const endIfIdle = async () => {
      if (ending || !isIdle()) return;
      // Signed out all along: there is no session to end (and leaving for the
      // landing page from there would only reload it, in a loop).
      if (!isAuthenticated.current && !hadSession.current) return;
      ending = true;
      clearInterval(timer);
      rememberIdleSignOut();

      if (isAuthenticated.current) {
        try {
          await signOut({ callbackUrl: LANDING_PATH });
          return;
        } catch {
          // Offline, most likely. Leave the page anyway.
        }
      }
      // If the session cookie survived, the landing page passes a signed-in
      // user straight back to the app. Restart the clock so that this cannot loop.
      writeLastActivity(Date.now());
      // A full navigation on purpose, where the router would keep the page and
      // its state alive: the ended session must not stay in memory.
      // eslint-disable-next-line @next/next/no-location-assign-relative-destination -- leaves the app altogether
      window.location.assign(LANDING_PATH);
    };

    const timer = setInterval(() => void endIfIdle(), CHECK_INTERVAL_MS);
    const onVisible = () => {
      // Browsers throttle timers in background tabs, so check on return too.
      if (document.visibilityState === "visible") void endIfIdle();
    };

    for (const type of ACTIVITY_EVENTS) {
      document.addEventListener(type, recordActivity, { capture: true, passive: true });
    }
    window.addEventListener("storage", onStorage);
    document.addEventListener("visibilitychange", onVisible);
    void endIfIdle();

    return () => {
      clearInterval(timer);
      for (const type of ACTIVITY_EVENTS) {
        document.removeEventListener(type, recordActivity, { capture: true });
      }
      window.removeEventListener("storage", onStorage);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [timeoutMinutes]);

  return null;
}
