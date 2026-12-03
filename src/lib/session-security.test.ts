import { afterEach, describe, expect, test, vi } from "vitest";
import {
  DEFAULT_MAX_CONCURRENT_SESSIONS,
  DEFAULT_SESSION_IDLE_TIMEOUT_MINUTES,
  DEFAULT_SESSION_MAX_AGE_SECONDS,
  getMaxConcurrentSessions,
  getSessionIdleTimeoutMinutes,
  getSessionMaxAgeSeconds,
} from "@/lib/session-security";

// The settings are read each time they are asked for, so a test only sets its value.
afterEach(() => vi.unstubAllEnvs());

describe("getSessionMaxAgeSeconds", () => {
  test("defaults to three days when unset", () => {
    expect(getSessionMaxAgeSeconds()).toBe(259200);
    expect(DEFAULT_SESSION_MAX_AGE_SECONDS).toBe(259200);
  });

  test.each(["3600", " 3600 ", "259200"])("reads %j", (value) => {
    vi.stubEnv("SESSION_MAX_AGE", value);
    expect(getSessionMaxAgeSeconds()).toBe(Number(value.trim()));
  });

  test.each(["", "0", "-5", "1.5", "abc"])("falls back on %j", (value) => {
    vi.stubEnv("SESSION_MAX_AGE", value);
    expect(getSessionMaxAgeSeconds()).toBe(DEFAULT_SESSION_MAX_AGE_SECONDS);
  });
});

describe("getMaxConcurrentSessions", () => {
  test("defaults to 3 when unset", () => {
    expect(getMaxConcurrentSessions()).toBe(3);
    expect(DEFAULT_MAX_CONCURRENT_SESSIONS).toBe(3);
  });

  test.each(["1", " 10 "])("reads %j", (value) => {
    vi.stubEnv("MAX_CONCURRENT_SESSIONS", value);
    expect(getMaxConcurrentSessions()).toBe(Number(value.trim()));
  });

  test.each(["0", " 0 "])("%j means unlimited", (value) => {
    vi.stubEnv("MAX_CONCURRENT_SESSIONS", value);
    expect(getMaxConcurrentSessions()).toBe(0);
  });

  test.each(["", "-1", "2.5", "abc"])("falls back on %j", (value) => {
    vi.stubEnv("MAX_CONCURRENT_SESSIONS", value);
    expect(getMaxConcurrentSessions()).toBe(DEFAULT_MAX_CONCURRENT_SESSIONS);
  });
});

describe("getSessionIdleTimeoutMinutes", () => {
  test("defaults to 30 when unset", () => {
    expect(getSessionIdleTimeoutMinutes()).toBe(30);
    expect(DEFAULT_SESSION_IDLE_TIMEOUT_MINUTES).toBe(30);
  });

  test.each(["60", " 45 "])("reads %j", (value) => {
    vi.stubEnv("SESSION_IDLE_TIMEOUT_MINUTES", value);
    expect(getSessionIdleTimeoutMinutes()).toBe(Number(value.trim()));
  });

  test.each(["0", " 0 "])("%j disables the timeout", (value) => {
    vi.stubEnv("SESSION_IDLE_TIMEOUT_MINUTES", value);
    expect(getSessionIdleTimeoutMinutes()).toBe(0);
  });

  test.each(["", "-1", "7.5", "abc"])("falls back on %j", (value) => {
    vi.stubEnv("SESSION_IDLE_TIMEOUT_MINUTES", value);
    expect(getSessionIdleTimeoutMinutes()).toBe(DEFAULT_SESSION_IDLE_TIMEOUT_MINUTES);
  });
});
