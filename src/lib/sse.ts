/**
 * The headers of a server-sent event stream, as /api/generate and
 * /api/respond send one.
 *
 * `no-transform` is what keeps the stream a stream. Since Next.js 16.5 the
 * server compresses route handler responses, and gzip holds a stream back
 * until it ends: every event of a discussion would then arrive at once, at the
 * finish, instead of as it is generated. The directive (RFC 9111, 5.2.2.4)
 * tells compressors to send the body as it is.
 */
export const SSE_HEADERS = {
  "Content-Type": "text/event-stream",
  "Cache-Control": "no-cache, no-transform",
  Connection: "keep-alive",
} as const;
