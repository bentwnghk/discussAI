import { describe, expect, test } from "vitest";
import { SSE_HEADERS } from "@/lib/sse";

// Not something a unit test can watch on the wire: with this directive the
// server sends each event as written, without it gzip holds the whole stream
// back until it ends (Next.js 16.5, measured against next start and the
// standalone server). This pins the header so that it is not tidied away.
describe("SSE_HEADERS", () => {
  test("tells compressors to leave the stream alone", () => {
    expect(SSE_HEADERS["Content-Type"]).toBe("text/event-stream");
    expect(SSE_HEADERS["Cache-Control"]).toMatch(/(?:^|,)\s*no-transform\b/);
  });
});
