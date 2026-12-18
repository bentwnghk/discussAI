import { auth } from "@/lib/auth";
import type { NextAuthRequest } from "next-auth";
import { NextResponse } from "next/server";

// NextAuth's session cookie: on HTTPS it carries the "__Secure-" prefix, and a
// large one is split into chunks ("authjs.session-token.0", ".1", ...).
const SESSION_COOKIE = /^(?:__Secure-)?authjs\.session-token(?:\.\d+)?$/;

/**
 * Whether the request carries a real session. Deliberately more than a bare
 * `req.auth`: should Auth.js ever hand over something other than a session
 * there (a configuration error used to surface as a truthy error object,
 * opening every route to every visitor: CVE-2026-73421, fixed in next-auth
 * beta.32), it has no user, and is not taken for a session.
 */
const isSignedIn = (req: NextAuthRequest) => Boolean(req.auth?.user);

export default auth((req) => {
  const { pathname } = req.nextUrl;
  const isAuthPage = pathname.startsWith("/login") || pathname.startsWith("/auth");
  const isApiRoute = pathname.startsWith("/api");

  if (isApiRoute) {
    if (pathname.startsWith("/api/auth") || pathname.startsWith("/api/stripe/webhook") || pathname.startsWith("/api/cron") || pathname.startsWith("/api/public")) return NextResponse.next();
    if (!isSignedIn(req)) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }
    return NextResponse.next();
  }

  // Class join links are public: a signed-out visitor signs in right there and
  // returns to the link, as on /listen.
  if (!isSignedIn(req) && !isAuthPage && pathname !== "/" && !pathname.startsWith("/listen") && !pathname.startsWith("/join")) {
    // Both land on the landing page, where signing in starts: a session cookie
    // that NextAuth has just rejected (expired, or ended by a newer sign-in on
    // another device) with a reason, which the page then states, and a request
    // without any cookie, a visitor who simply has to sign in, without one.
    const sessionCookie = req.cookies.getAll().some((cookie) => SESSION_COOKIE.test(cookie.name));
    return NextResponse.redirect(
      sessionCookie ? new URL("/?reason=expired", req.url) : new URL("/", req.url)
    );
  }

  if (isSignedIn(req) && isAuthPage) {
    return NextResponse.redirect(new URL("/discuss", req.url));
  }

  return NextResponse.next();
});

export const config = {
  matcher: [
    // API routes always pass through here, whatever the path looks like:
    // some (e.g. /api/audio) rely on this alone for authentication.
    "/api/:path*",
    // Everything else except static assets. Those have to reach signed-out
    // visitors too: redirect them and the service worker and app icons fail
    // to load, so the app can't be installed from the landing page.
    "/((?!_next/static|_next/image|manifest.json|examples|sw\\.js|scripts/|.*\\.(?:png|svg|ico|jpe?g|gif|webp|avif|woff2?|ttf|otf)$).*)",
  ],
};
