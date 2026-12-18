import { randomUUID } from "node:crypto";
import { asc, eq } from "drizzle-orm";
import { decode, encode } from "@auth/core/jwt";
import { NextRequest } from "next/server";
import { afterAll, afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { readSql, resetTestDatabase } from "@/test/database";
import { registerUserSession } from "@/lib/db/user-sessions";
import * as schema from "@/lib/db/schema";

// The code under test gets a private PostgreSQL instead of the app's connection.
const pg = await vi.hoisted(async () => {
  const { createTestDatabase } = await import("@/test/database");
  return createTestDatabase();
});
vi.mock("@/lib/db", () => ({ db: pg.db }));

const HOUR = 3_600_000;
const BASE = "http://localhost:3000";
const SECRET = "test-secret-test-secret-test-secret-123456";
const ISSUER = "https://accounts.google.com";
const COOKIE = "authjs.session-token";

// src/lib/auth.ts reads the settings when it is loaded, so it is loaded afresh
// for each setting under test rather than imported here.
let auth: typeof import("@/lib/auth");

// ---- Google, as far as Auth.js is concerned -----------------------------------
let googleUser = { sub: "", email: "" };
let tokenExchanges = 0;

function stubGoogle() {
  tokenExchanges = 0;
  const base64url = (value: unknown) =>
    Buffer.from(JSON.stringify(value)).toString("base64url");

  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url === `${ISSUER}/.well-known/openid-configuration`) {
        return Response.json({
          issuer: ISSUER,
          authorization_endpoint: `${ISSUER}/o/oauth2/v2/auth`,
          token_endpoint: "https://oauth2.googleapis.com/token",
          userinfo_endpoint: "https://openidconnect.googleapis.com/v1/userinfo",
          jwks_uri: "https://www.googleapis.com/oauth2/v3/certs",
        });
      }
      if (url === "https://oauth2.googleapis.com/token") {
        tokenExchanges++;
        const now = Math.floor(Date.now() / 1000);
        return Response.json({
          access_token: "access-token",
          token_type: "Bearer",
          expires_in: 3599,
          scope: "openid profile email",
          // Auth.js takes the profile from the ID token's claims.
          id_token: `${base64url({ alg: "RS256", kid: "key" })}.${base64url({
            iss: ISSUER,
            aud: process.env.AUTH_GOOGLE_ID,
            sub: googleUser.sub,
            email: googleUser.email,
            email_verified: true,
            name: "Student",
            iat: now,
            exp: now + 3600,
          })}.signature`,
        });
      }
      return new Response(`Unexpected request to ${url}`, { status: 500 });
    })
  );
}

// ---- a browser: its cookie jar --------------------------------------------------
function newBrowser() {
  return { jar: new Map<string, string>() };
}
type Browser = ReturnType<typeof newBrowser>;

const cookieHeader = (browser: Browser) =>
  [...browser.jar].map(([name, value]) => `${name}=${value}`).join("; ");

function keepCookies(browser: Browser, response: Response) {
  for (const setCookie of response.headers.getSetCookie()) {
    const [pair, ...attributes] = setCookie.split(";");
    const index = pair.indexOf("=");
    const name = pair.slice(0, index).trim();
    if (attributes.some((a) => /expires=Thu, 01 Jan 1970/i.test(a))) browser.jar.delete(name);
    else browser.jar.set(name, pair.slice(index + 1));
  }
}

afterAll(async () => {
  await pg.client.close();
});

/** What Auth.js puts in the session cookie at sign-in. */
type SessionClaims = Record<string, unknown> & { sub: string };

/**
 * "Continue with Google", the redirect to Google, and back with a code. Each
 * call is a browser with an empty cookie jar, i.e. another person or device,
 * unless one is passed to sign in again from the same browser.
 */
async function signInAs(sub: string, email: string, browser = newBrowser()) {
  googleUser = { sub, email };
  const csrfResponse = await auth.handlers.GET(new NextRequest(`${BASE}/api/auth/csrf`));
  keepCookies(browser, csrfResponse);
  const { csrfToken } = await csrfResponse.json();

  const start = await auth.handlers.POST(
    new NextRequest(`${BASE}/api/auth/signin/google`, {
      method: "POST",
      headers: {
        "content-type": "application/x-www-form-urlencoded",
        "x-auth-return-redirect": "1",
        cookie: cookieHeader(browser),
      },
      body: new URLSearchParams({ csrfToken, callbackUrl: "/discuss" }),
    })
  );
  keepCookies(browser, start);
  await start.json();

  // Google here is set up with PKCE only, so there is no state parameter.
  const callback = await auth.handlers.GET(
    new NextRequest(`${BASE}/api/auth/callback/google?code=fake-code`, {
      headers: { cookie: cookieHeader(browser) },
    })
  );
  keepCookies(browser, callback);
  const token = browser.jar.get(COOKIE);
  return {
    status: callback.status,
    location: callback.headers.get("location"),
    token,
    claims: (token
      ? await decode({ token, secret: SECRET, salt: COOKIE })
      : null) as SessionClaims | null,
  };
}

/** The session cookie's value for `claims`, as if Auth.js had issued it. */
function tokenFor(claims: SessionClaims) {
  return encode({ token: claims, secret: SECRET, salt: COOKIE });
}

/** What the jwt callback writes at sign-in. */
function signedIn(sub: string, extra: Record<string, unknown> = {}): SessionClaims {
  return {
    name: "Student",
    email: "student@example.com",
    picture: null,
    sub,
    id: sub,
    sessionStartedAt: Date.now(),
    ...extra,
  };
}

async function readSession(token: string | undefined) {
  const response = await auth.handlers.GET(
    new NextRequest(`${BASE}/api/auth/session`, { headers: { cookie: token ? `${COOKIE}=${token}` : "" } })
  );
  return { body: await response.json(), setCookie: response.headers.getSetCookie() };
}

/** Auth.js answers null and clears the cookie when it ends a session. */
const ended = (r: { body: unknown; setCookie: string[] }) =>
  r.body === null && r.setCookie.some((c) => new RegExp(`^${COOKIE}=;`).test(c));

const sessionIds = async (userId: string) =>
  (
    await pg.db
      .select({ id: schema.userSessions.id })
      .from(schema.userSessions)
      .where(eq(schema.userSessions.userId, userId))
      .orderBy(asc(schema.userSessions.createdAt))
  ).map((row) => row.id);

describe.each([2, 1, 0])("MAX_CONCURRENT_SESSIONS = %i", (limit) => {
  // Every sign-in is recorded now, whatever the limit: a ban or a role change
  // must be able to end a session. The limit only decides whether signing in
  // past it ends the oldest sessions.
  const prunes = limit > 0;
  const register = (userId: string, startedAt = Date.now(), maxSessions = limit || 2) =>
    registerUserSession({
      userId,
      startedAt: new Date(startedAt),
      expiresAt: new Date(startedAt + HOUR),
      maxSessions,
    });

  beforeEach(async () => {
    vi.stubEnv("AUTH_SECRET", SECRET);
    vi.stubEnv("AUTH_GOOGLE_ID", "test-client-id");
    vi.stubEnv("AUTH_GOOGLE_SECRET", "test-client-secret");
    vi.stubEnv("NEXTAUTH_URL", BASE);
    vi.stubEnv("SESSION_MAX_AGE", "3600"); // one hour
    vi.stubEnv("MAX_CONCURRENT_SESSIONS", String(limit));
    vi.stubEnv("WELCOME_CREDITS", "20");
    await resetTestDatabase(pg.client);
    stubGoogle();
    vi.resetModules();
    auth = await import("@/lib/auth");
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  test("signing in lands on the app with a session that records its start", async () => {
    const first = await signInAs("google-1", "student@example.com");

    expect(first.status).toBe(302);
    expect(first.location).toBe(`${BASE}/discuss`);
    expect(tokenExchanges).toBe(1);
    expect(first.claims).toMatchObject({ sub: expect.any(String), id: expect.any(String) });
    expect(first.claims!.sessionStartedAt).toBeTypeOf("number");
    expect(Math.abs(Date.now() - (first.claims!.sessionStartedAt as number))).toBeLessThan(30_000);
    expect(typeof first.claims!.sessionId).toBe("string");

    const userId = first.claims!.sub;
    const [row] = await pg.db.select().from(schema.userSessions).where(eq(schema.userSessions.userId, userId));
    expect(row.id).toBe(first.claims!.sessionId);
    expect(row.createdAt.getTime()).toBe(first.claims!.sessionStartedAt);
    expect(row.expiresAt.getTime()).toBe((first.claims!.sessionStartedAt as number) + HOUR);
  });

  test("signing in still creates the user, account, credits and sign-in log", async () => {
    const { claims } = await signInAs("google-1", "student@example.com");
    const userId = claims!.sub;

    const users = await pg.db.select().from(schema.users).where(eq(schema.users.email, "student@example.com"));
    expect(users.map((u) => u.id)).toEqual([userId]);
    // A new user is a student until an admin says otherwise.
    expect(users[0].role).toBe("student");
    expect(users[0].banned).toBe(false);
    const accounts = await pg.db.select().from(schema.accounts).where(eq(schema.accounts.userId, userId));
    expect(accounts.map((a) => a.provider)).toEqual(["google"]);
    const credits = await pg.db.select().from(schema.credits).where(eq(schema.credits.userId, userId));
    expect(credits[0]?.balance).toBe(20);
    const logs = await pg.db.select().from(schema.signInLogs).where(eq(schema.signInLogs.userId, userId));
    expect(logs.map((l) => l.provider)).toEqual(["google"]);
  });

  test("the session is accepted, and expires SESSION_MAX_AGE after it started", async () => {
    const { token, claims } = await signInAs("google-1", "student@example.com");
    const { body } = await readSession(token);

    expect(body.user.id).toBe(claims!.sub);
    expect(Date.parse(body.expires)).toBe((claims!.sessionStartedAt as number) + HOUR);
  });

  test("another device gets its own session, and the oldest session ends past the limit", async () => {
    const first = await signInAs("google-1", "student@example.com");
    const second = await signInAs("google-1", "student@example.com");

    expect(second.claims!.sub).toBe(first.claims!.sub);
    expect(second.claims!.sessionId).not.toBe(first.claims!.sessionId);
    if (!prunes) {
      // No limit: every earlier session survives.
      expect((await readSession(first.token)).body?.user?.id).toBe(first.claims!.sub);
      return expect(await sessionIds(first.claims!.sub)).toHaveLength(2);
    }
    // With a limit of 2 the first session is still one of the two newest.
    const firstAfterSecond = await readSession(first.token);
    if (limit === 2) expect(firstAfterSecond.body?.user?.id).toBe(first.claims!.sub);
    else expect(firstAfterSecond.body).toBeNull(); // signed out on the other device

    const third = await signInAs("google-1", "student@example.com");
    const userId = first.claims!.sub;
    const ids = await sessionIds(userId);
    expect(ids.slice(-limit)).toEqual(
      (limit === 2 ? [second, third] : [third]).map((s) => s.claims!.sessionId)
    );
    expect((await readSession(third.token)).body?.user?.id).toBe(userId);
    expect((await readSession(first.token)).body).toBeNull();
    const secondAfterThird = await readSession(second.token);
    if (limit === 2) expect(secondAfterThird.body?.user?.id).toBe(userId);
    else expect(secondAfterThird.body).toBeNull(); // gone already at a limit of 1
  });

  test("signing in again from a browser that is signed in starts a new session", async () => {
    const browser = newBrowser();
    const first = await signInAs("google-1", "student@example.com", browser);
    const again = await signInAs("google-1", "student@example.com", browser);

    expect(again.location).toBe(`${BASE}/discuss`);
    expect(again.token).not.toBe(first.token);
    expect(again.claims!.sessionStartedAt).not.toBe(first.claims!.sessionStartedAt);
    expect((await readSession(again.token)).body?.user?.id).toBe(first.claims!.sub);
    const ids = await sessionIds(first.claims!.sub);
    expect(ids).toContain(again.claims!.sessionId);
    if (prunes) expect(ids.length).toBeLessThanOrEqual(limit);
  });

  test("another Google account is another user, with their own sessions", async () => {
    const { claims } = await signInAs("google-1", "student@example.com");
    const other = await signInAs("google-2", "teacher@example.com");

    expect(other.claims!.sub).not.toBe(claims!.sub);
    expect(await sessionIds(other.claims!.sub)).toHaveLength(1);
  });

  test("a token from before sessions were tracked is ended", async () => {
    const legacy = signedIn(randomUUID()) as Partial<SessionClaims>;
    delete legacy.sessionStartedAt;

    const result = await readSession(await tokenFor(legacy as SessionClaims));

    expect(ended(result)).toBe(true);
  });

  test("a session past SESSION_MAX_AGE is ended", async () => {
    const result = await readSession(
      await tokenFor(signedIn(randomUUID(), { sessionStartedAt: Date.now() - 2 * HOUR }))
    );

    expect(ended(result)).toBe(true);
  });

  test("a session that was never recorded is ended", async () => {
    const claims = signedIn(randomUUID());
    expect(ended(await readSession(await tokenFor(claims)))).toBe(true); // no session id at all
    const unknown = signedIn(randomUUID(), { sessionId: randomUUID() });
    expect(ended(await readSession(await tokenFor(unknown)))).toBe(true);
  });

  test("a session survives a failed lookup: a database blip must not sign everyone out", async () => {
    const startedAt = Date.now();
    const userId = randomUUID();
    await pg.db.insert(schema.users).values({ id: userId, email: "a@example.com" });
    const sessionId = await register(userId, startedAt);
    const cookie = await tokenFor(signedIn(userId, { sessionStartedAt: startedAt, sessionId }));
    const error = vi.spyOn(console, "error").mockImplementation(() => {});

    await pg.client.exec(`DROP TABLE "user_sessions"`);
    try {
      const result = await readSession(cookie);
      expect(result.body?.user?.id).toBe(userId);
      expect(result.setCookie.some((c) => new RegExp(`^${COOKIE}=;`).test(c))).toBe(false);
      expect(error).toHaveBeenCalledTimes(1);
    } finally {
      error.mockRestore();
    }
  });

  test("signing out deletes the session", async () => {
    const startedAt = Date.now();
    const userId = randomUUID();
    await pg.db.insert(schema.users).values({ id: userId, email: "a@example.com" });
    const sessionId = await register(userId, startedAt);
    const browser = newBrowser();
    const csrfResponse = await auth.handlers.GET(new NextRequest(`${BASE}/api/auth/csrf`));
    keepCookies(browser, csrfResponse);
    const { csrfToken } = await csrfResponse.json();
    browser.jar.set(
      COOKIE,
      await encode({ token: signedIn(userId, { sessionStartedAt: startedAt, sessionId }), secret: SECRET, salt: COOKIE })
    );

    const response = await auth.handlers.POST(
      new NextRequest(`${BASE}/api/auth/signout`, {
        method: "POST",
        headers: { "content-type": "application/x-www-form-urlencoded", cookie: cookieHeader(browser) },
        body: new URLSearchParams({ csrfToken, callbackUrl: "/" }),
      })
    );

    expect(response.status).toBe(302);
    expect(await sessionIds(userId)).toEqual([]);
    expect(response.headers.getSetCookie().some((c) => new RegExp(`^${COOKIE}=;`).test(c))).toBe(true);
  });

  test("without the session table, signing in fails loudly and sets no session", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.spyOn(console, "debug").mockImplementation(() => {});
    await pg.client.exec(`DROP TABLE "user_sessions"`);
    let result: Awaited<ReturnType<typeof signInAs>>;
    try {
      result = await signInAs("google-3", "late@example.com");
    } finally {
      await pg.client.exec(readSql("scripts/migrate-add-user-sessions.sql"));
    }

    expect(result.status).toBe(302);
    expect(result.location).toMatch(/\/auth\/error\?error=/);
    expect(result.token).toBeUndefined();
    expect(result.claims).toBeNull();
    expect(result.location).not.toBe(`${BASE}/discuss`);
    // The error names the fix.
    const logged = vi.mocked(console.error).mock.calls.flat().map(String).join("\n");
    expect(logged).toMatch(/Could not record the session\. Has scripts\/migrate-add-user-sessions\.sql been applied\?/);

    // Works again once the table is there.
    const retry = await signInAs("google-3", "late@example.com");
    expect(retry.location).toBe(`${BASE}/discuss`);
    expect((await readSession(retry.token)).body?.user?.id).toBe(retry.claims!.sub);
  });

  test("signing in with an email domain a school lists places the user in that school", async () => {
    const schoolId = randomUUID();
    await pg.db.insert(schema.schools).values({
      id: schoolId,
      name: "St. Mary's College",
      domains: ["saintmary.edu.hk"],
    });

    const { claims } = await signInAs("google-9", "anyone@saintmary.edu.hk");
    const [user] = await pg.db.select().from(schema.users).where(eq(schema.users.id, claims!.sub));
    expect(user.schoolId).toBe(schoolId);
    expect(user.schoolManuallyRemoved).toBe(false);
    expect(user.role).toBe("student");
  });

  test("signing in with an unlisted domain leaves the user without a school", async () => {
    const { claims } = await signInAs("google-9", "anyone@gmail.com");
    const [user] = await pg.db.select().from(schema.users).where(eq(schema.users.id, claims!.sub));
    expect(user.schoolId).toBeNull();
  });

  test("an admin's removal sticks: the domain does not put the user back", async () => {
    const schoolId = randomUUID();
    await pg.db.insert(schema.schools).values({
      id: schoolId,
      name: "St. Mary's College",
      domains: ["saintmary.edu.hk"],
    });
    const { claims } = await signInAs("google-9", "anyone@saintmary.edu.hk");
    expect(
      (
        await pg.db
          .select({ schoolId: schema.users.schoolId })
          .from(schema.users)
          .where(eq(schema.users.id, claims!.sub))
      )[0].schoolId
    ).toBe(schoolId);

    // What the admin's "remove from school" does.
    await pg.db
      .update(schema.users)
      .set({ schoolId: null, schoolManuallyRemoved: true })
      .where(eq(schema.users.id, claims!.sub));

    const again = await signInAs("google-9", "anyone@saintmary.edu.hk");
    expect(again.location).toBe(`${BASE}/discuss`);
    const [user] = await pg.db.select().from(schema.users).where(eq(schema.users.id, claims!.sub));
    expect(user.schoolId).toBeNull();
    expect(user.schoolManuallyRemoved).toBe(true);
  });

  test("an ADMIN_EMAIL user signs in as a super-admin", async () => {
    vi.stubEnv("ADMIN_EMAIL", "boss@example.com");
    vi.resetModules();
    auth = await import("@/lib/auth");

    const { claims } = await signInAs("google-4", "boss@example.com");
    const [user] = await pg.db.select().from(schema.users).where(eq(schema.users.id, claims!.sub));
    expect(user.role).toBe("super-admin");
  });

  test("a banned user is refused at sign-in and their session ends", async () => {
    const first = await signInAs("google-5", "banned@example.com");
    const userId = first.claims!.sub;
    expect((await readSession(first.token)).body?.user?.id).toBe(userId);

    // What the dashboard's Ban action does: the flag plus ending the sessions.
    await pg.db.update(schema.users).set({ banned: true }).where(eq(schema.users.id, userId));
    await pg.db.delete(schema.userSessions).where(eq(schema.userSessions.userId, userId));

    const result = await readSession(first.token);
    expect(ended(result)).toBe(true);

    const retry = await signInAs("google-5", "banned@example.com");
    expect(retry.location).not.toBe(`${BASE}/discuss`);
    expect(retry.location).toMatch(/\/auth\/error\?error=/);
    expect(retry.token).toBeUndefined();
  });
});
