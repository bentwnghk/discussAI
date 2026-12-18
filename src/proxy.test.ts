import { randomUUID } from "node:crypto";
import { encode } from "@auth/core/jwt";
import { NextRequest } from "next/server";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, test, vi } from "vitest";
import { registerUserSession } from "@/lib/db/user-sessions";
import * as schema from "@/lib/db/schema";
import { resetTestDatabase } from "@/test/database";

// The code under test gets a private PostgreSQL instead of the app's connection.
const pg = await vi.hoisted(async () => {
  const { createTestDatabase } = await import("@/test/database");
  return createTestDatabase();
});
vi.mock("@/lib/db", () => ({ db: pg.db }));

const BASE = "http://localhost:3000";
const SECRET = "test-secret-test-secret-test-secret-123456";
const COOKIE = "authjs.session-token";
const HOUR = 3_600_000;

// The proxy goes through src/lib/auth.ts, which reads its settings when loaded,
// so it is loaded afresh with them rather than imported here.
let proxy: (request: NextRequest, event: unknown) => Promise<Response>;
let userId: string;

beforeAll(async () => {
  await resetTestDatabase(pg.client);
  userId = randomUUID();
  await pg.db.insert(schema.users).values({ id: userId, email: "a@example.com" });
});

beforeEach(async () => {
  vi.stubEnv("AUTH_SECRET", SECRET);
  vi.stubEnv("AUTH_GOOGLE_ID", "test-client-id");
  vi.stubEnv("AUTH_GOOGLE_SECRET", "test-client-secret");
  vi.stubEnv("NEXTAUTH_URL", BASE);
  vi.stubEnv("SESSION_MAX_AGE", "3600");
  vi.stubEnv("MAX_CONCURRENT_SESSIONS", "2");
  await pg.db.delete(schema.userSessions);
  vi.resetModules();
  proxy = (await import("@/proxy")).default as typeof proxy;
});

afterEach(() => vi.unstubAllEnvs());

afterAll(async () => {
  await pg.client.close();
});

async function visit(path: string, token?: string) {
  const response = await proxy(
    new NextRequest(`${BASE}${path}`, { headers: token ? { cookie: `${COOKIE}=${token}` } : {} }),
    { waitUntil() {} }
  );
  return {
    status: response.status,
    location: response.headers.get("location"),
    body: response.headers.get("content-type")?.includes("json") ? await response.json() : null,
    setCookie: response.headers.getSetCookie(),
  };
}

/** A session cookie holding `claims`, as if Auth.js had issued it. */
const tokenFor = (claims: Record<string, unknown>) =>
  encode({ token: claims, secret: SECRET, salt: COOKIE });

/** What the jwt callback writes at sign-in. */
const signedIn = (extra: Record<string, unknown> = {}) => ({
  sub: userId,
  id: userId,
  name: "A",
  email: "a@example.com",
  picture: null,
  isAdmin: false,
  isSpecialAccess: false,
  sessionStartedAt: Date.now(),
  ...extra,
});

/** A recorded, current session: what a signed-in browser carries. */
async function liveSession() {
  const sessionId = await registerUserSession({
    userId,
    startedAt: new Date(),
    expiresAt: new Date(Date.now() + HOUR),
    maxSessions: 2,
  });
  return tokenFor(signedIn({ sessionId }));
}

const cleared = (setCookie: string[]) => setCookie.some((c) => new RegExp(`^${COOKIE}=;`).test(c));

describe("proxy", () => {
  test("a session past its lifetime lands on / with a reason, and the cookie is cleared", async () => {
    const cookie = await tokenFor(signedIn({ sessionStartedAt: Date.now() - 2 * HOUR }));

    const result = await visit("/discuss", cookie);

    expect(result.status).toBe(307);
    expect(result.location).toBe(`${BASE}/?reason=expired`);
    expect(cleared(result.setCookie)).toBe(true);
  });

  test("a session ended by a newer sign-in lands there too", async () => {
    const cookie = await tokenFor(signedIn({ sessionId: randomUUID() })); // its row is gone

    const result = await visit("/history", cookie);

    expect(result.location).toBe(`${BASE}/?reason=expired`);
    expect(cleared(result.setCookie)).toBe(true);
  });

  test("no session cookie at all is a visitor sent to the landing page, without a reason", async () => {
    const result = await visit("/discuss");

    expect(result.status).toBe(307);
    expect(result.location).toBe(`${BASE}/`);
  });

  test("a live session passes through, and is taken off the login page", async () => {
    const cookie = await liveSession();

    expect((await visit("/discuss", cookie)).status).toBe(200);
    expect((await visit("/login", cookie)).location).toBe(`${BASE}/discuss`);
  });

  test("API routes answer 401 JSON, redirected nowhere, without a usable session", async () => {
    const rejected = await tokenFor(signedIn({ sessionStartedAt: Date.now() - 2 * HOUR }));

    for (const token of [undefined, rejected]) {
      const result = await visit("/api/user/credits", token);
      expect(result.status).toBe(401);
      expect(result.location).toBeNull();
      expect(result.body).toEqual({ error: "Unauthorized" });
    }
    expect((await visit("/api/user/credits", await liveSession())).status).not.toBe(401);
  });

  test("public pages stay reachable signed out", async () => {
    for (const path of ["/", "/listen", "/join/AB2CD3EF", "/login"]) {
      expect((await visit(path)).status).toBe(200);
    }
  });
});

// Auth.js reports the fault, as it should. The point is what the proxy does
// about it: a configuration error must deny access, never grant it to everyone
// (CVE-2026-73421).
describe("proxy when Auth.js is misconfigured", () => {
  beforeEach(async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    // As when the variable is missing from the server's environment: docker
    // compose passes an unset AUTH_SECRET through as an empty string.
    vi.stubEnv("AUTH_SECRET", "");
    vi.resetModules();
    proxy = (await import("@/proxy")).default as typeof proxy;
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  test("signed-out visitors are still kept out", async () => {
    expect((await visit("/discuss")).location).toBe(`${BASE}/`);
    // /api/audio relies on the proxy alone for authentication.
    expect((await visit("/api/audio/x.wav")).status).toBe(401);
    expect((await visit("/api/user/credits")).status).toBe(401);
  });

  test("a session cookie is no proof either: without a secret it cannot be checked", async () => {
    const cookie = await tokenFor(signedIn({ sessionId: randomUUID() }));

    const result = await visit("/discuss", cookie);

    expect(result.status).toBe(307);
    expect(result.location).toBe(`${BASE}/?reason=expired`);
  });

  test("public pages still render", async () => {
    for (const path of ["/", "/listen", "/join/AB2CD3EF", "/login"]) {
      expect((await visit(path)).status).toBe(200);
    }
  });
});
