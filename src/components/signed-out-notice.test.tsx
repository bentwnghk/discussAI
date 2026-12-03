// @vitest-environment jsdom
import { act, cleanup, render, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { Providers } from "@/components/providers";
import { SignedOutNotice } from "@/components/signed-out-notice";
import { Toaster } from "@/components/ui/sonner";
import { stubLocation, stubMatchMedia, stubNextAuth, toasts } from "@/test/client";

const MINUTE = 60_000;
const START = Date.parse("2026-12-03T10:00:00Z");
const IDLE_SIGN_OUT_KEY = "discussai:idleSignOutAt";
const IDLE_MESSAGE = "You were signed out after 60 minutes of inactivity.";
const EXPIRED_MESSAGE = "Your session has expired or was ended on another device.";

let history: { replaceState: ReturnType<typeof vi.fn> };

beforeEach(() => {
  vi.setSystemTime(START);
  localStorage.clear();
  sessionStorage.clear();
  stubNextAuth();
  stubMatchMedia();
  history = { replaceState: vi.fn() };
  vi.stubGlobal("history", history);
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  localStorage.clear();
  sessionStorage.clear();
});

/** The landing page, mounted the way the app mounts it (Toaster included). */
const landing = (url = "http://localhost:3000/", idleTimeoutMinutes = 60) => {
  stubLocation(url);
  return render(
    <Providers session={null} idleTimeoutMinutes={idleTimeoutMinutes}>
      <h1>Landing page</h1>
    </Providers>
  );
};
/** Effects have run and the Toaster has had time to show what it was given. */
const settle = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 50)); });

describe("SignedOutNotice", () => {
  test("after an idle sign-out, the landing page says why, once", async () => {
    sessionStorage.setItem(IDLE_SIGN_OUT_KEY, String(START));

    const first = landing();
    await waitFor(() => expect(toasts()).toEqual([IDLE_MESSAGE]));
    expect(history.replaceState).not.toHaveBeenCalled();
    expect(sessionStorage.getItem(IDLE_SIGN_OUT_KEY)).toBeNull(); // forgotten

    first.unmount();
    landing(); // a reload of the page stays quiet
    await settle();
    expect(toasts()).toEqual([]);
  });

  test("sent back by the proxy with ?reason=expired, it says why, once, and drops the reason", async () => {
    const page = landing("http://localhost:3000/?reason=expired");

    await waitFor(() => expect(toasts()).toEqual([EXPIRED_MESSAGE]));
    expect(history.replaceState).toHaveBeenCalledWith(null, "", "/"); // without reloading

    page.unmount(); // from now on the address is plain /
    landing();
    await settle();
    expect(toasts()).toEqual([]);
  });

  test("says nothing without an idle sign-out or a reason, nor long after one", async () => {
    landing();
    await settle();
    expect(toasts()).toEqual([]);
    cleanup();

    sessionStorage.setItem(IDLE_SIGN_OUT_KEY, String(START - 10 * MINUTE)); // left by a navigation that never landed
    landing();
    await settle();
    expect(toasts()).toEqual([]);
    expect(sessionStorage.getItem(IDLE_SIGN_OUT_KEY)).toBeNull(); // forgotten either way
  });

  test("the inactivity message carries the configured timeout", async () => {
    sessionStorage.setItem(IDLE_SIGN_OUT_KEY, String(START));

    landing("http://localhost:3000/", 45);

    await waitFor(() => expect(toasts()).toEqual(["You were signed out after 45 minutes of inactivity."]));
  });

  test("has to be mounted after the Toaster: sonner drops a toast fired before it subscribes", async () => {
    sessionStorage.setItem(IDLE_SIGN_OUT_KEY, String(START));
    const notice = <SignedOutNotice idleTimeoutMinutes={60} />;
    const toaster = <Toaster position="top-right" richColors />;

    const dropped = render(<>{notice}{toaster}</>); // effects run in tree order
    await settle();
    expect(toasts()).toEqual([]);
    dropped.unmount();

    sessionStorage.setItem(IDLE_SIGN_OUT_KEY, String(START));
    render(<>{toaster}{notice}</>);
    await waitFor(() => expect(toasts()).toEqual([IDLE_MESSAGE]));
  });
});
