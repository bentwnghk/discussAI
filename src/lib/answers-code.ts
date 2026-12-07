import { createHmac } from "node:crypto";

const ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";

/**
 * The code a student must enter to download the teacher copy (with answers) of
 * a session kept from `sessionId` ("Keep as mine" on /listen). Derived from the
 * session id and the server secret, so it is stable without being stored and
 * the source session row does not have to exist any more. The owner sees it on
 * their worksheet card and hands it out in class.
 */
export function answersCodeFor(sessionId: string): string {
  const secret = process.env.AUTH_SECRET ?? process.env.NEXTAUTH_SECRET ?? "";
  const digest = createHmac("sha256", secret).update(`answers-code:v1:${sessionId}`).digest();
  return Array.from(digest.subarray(0, 6), (byte) => ALPHABET[byte % ALPHABET.length]).join("");
}
