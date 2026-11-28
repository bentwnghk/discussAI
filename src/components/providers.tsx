"use client";

import { SessionProvider } from "next-auth/react";
import type { Session } from "next-auth";
import { Toaster } from "@/components/ui/sonner";
import { ApiKeyProvider } from "@/hooks/use-api-key";
import { CreditsProvider } from "@/hooks/use-credits";
import { PWAInstallPrompt } from "@/components/pwa-install-prompt";
import { ServiceWorkerRegistrar } from "@/components/service-worker-registrar";

interface ProvidersProps {
  children: React.ReactNode;
  /**
   * The session read on the server. Passing it in means `useSession()` knows
   * the user on the first render instead of starting as "loading" and then
   * fetching /api/auth/session.
   */
  session: Session | null;
}

export function Providers({ children, session }: ProvidersProps) {
  return (
    <SessionProvider session={session}>
      <ApiKeyProvider>
        <CreditsProvider>{children}</CreditsProvider>
      </ApiKeyProvider>
      <ServiceWorkerRegistrar />
      <PWAInstallPrompt />
      <Toaster position="top-right" richColors />
    </SessionProvider>
  );
}
