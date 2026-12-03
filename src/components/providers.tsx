"use client";

import { SessionProvider } from "next-auth/react";
import type { Session } from "next-auth";
import { Toaster } from "@/components/ui/sonner";
import { ApiKeyProvider } from "@/hooks/use-api-key";
import { CreditsProvider } from "@/hooks/use-credits";
import { PWAInstallPrompt } from "@/components/pwa-install-prompt";
import { ServiceWorkerRegistrar } from "@/components/service-worker-registrar";
import { SessionIdleTimeout } from "@/components/session-idle-timeout";
import { SignedOutNotice } from "@/components/signed-out-notice";

interface ProvidersProps {
  children: React.ReactNode;
  /**
   * The session read on the server. Passing it in means `useSession()` knows
   * the user on the first render instead of starting as "loading" and then
   * fetching /api/auth/session.
   */
  session: Session | null;
  /**
   * Minutes without user activity before the browser signs the user out
   * (SESSION_IDLE_TIMEOUT_MINUTES). Read on the server; `0` disables it.
   */
  idleTimeoutMinutes: number;
}

export function Providers({ children, session, idleTimeoutMinutes }: ProvidersProps) {
  return (
    <SessionProvider session={session}>
      <ApiKeyProvider>
        <CreditsProvider>{children}</CreditsProvider>
      </ApiKeyProvider>
      <SessionIdleTimeout timeoutMinutes={idleTimeoutMinutes} />
      <ServiceWorkerRegistrar />
      <PWAInstallPrompt />
      <Toaster position="top-right" richColors />
      {/* After the Toaster, which it uses: sonner drops a toast fired before the
          Toaster has subscribed, and effects run in this order. */}
      <SignedOutNotice idleTimeoutMinutes={idleTimeoutMinutes} />
    </SessionProvider>
  );
}
