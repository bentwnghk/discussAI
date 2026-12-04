import { beforeEach, describe, expect, test, vi } from "vitest";
import AppLayout from "@/app/(app)/layout";

// The layout asks Auth.js for the session, and answers with next/navigation's
// redirect(), which works by throwing. Neither needs the real thing here.
const { auth, redirect } = vi.hoisted(() => ({
  auth: vi.fn(),
  redirect: vi.fn((url: string) => {
    throw new Error(`redirected to ${url}`);
  }),
}));
vi.mock("@/lib/auth", () => ({ auth }));
vi.mock("next/navigation", () => ({ redirect }));

// The proxy turns away requests without a session first, so this guard only
// fires for a session dropped in between. It has to agree with the proxy on
// where that visitor goes.
describe("(app) layout", () => {
  beforeEach(() => {
    auth.mockReset();
    redirect.mockClear();
  });

  test("a request that arrives without a session is sent to the landing page", async () => {
    auth.mockResolvedValue(null);

    await expect(AppLayout({ children: null })).rejects.toThrow("redirected to /");

    expect(redirect).toHaveBeenCalledWith("/");
  });

  test("renders the page for a signed-in user", async () => {
    auth.mockResolvedValue({ user: { id: "u1" }, expires: "2026-12-04T00:00:00.000Z" });

    const page = await AppLayout({ children: "page" });

    expect(redirect).not.toHaveBeenCalled();
    expect(page.props.children).toBe("page");
  });
});
