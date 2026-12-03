"use client";

import { useEffect } from "react";
import { toast } from "sonner";
import { takeIdleSignOut } from "@/components/session-idle-timeout";

/**
 * Tells the user, once, why they are back on the landing page: signed out
 * there for inactivity (see SessionIdleTimeout), or sent there by the proxy
 * because their session was rejected ("/" with ?reason=expired).
 *
 * Mounted right after the Toaster in src/components/providers.tsx: sonner drops
 * a toast fired before the Toaster has subscribed, and effects run in tree order.
 */
export function SignedOutNotice({ idleTimeoutMinutes }: { idleTimeoutMinutes: number }) {
  useEffect(() => {
    if (takeIdleSignOut()) {
      toast.info(`You were signed out after ${idleTimeoutMinutes} minutes of inactivity.`);
      return;
    }
    // Expired, or ended by a newer sign-in on another device.
    if (new URLSearchParams(window.location.search).get("reason") === "expired") {
      toast.info("Your session has expired or was ended on another device.");
      // Said once: drop the reason from the address bar, without reloading.
      window.history.replaceState(null, "", "/");
    }
  }, [idleTimeoutMinutes]);

  return null;
}
