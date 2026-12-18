"use client";

import { useState } from "react";
import { useSession, signIn } from "next-auth/react";
import { Button } from "@/components/ui/button";
import { Loader2, LogIn, CheckCircle2, XCircle } from "lucide-react";

interface JoinClassProps {
  code: string;
  /** Whether a session cookie was on the request (the page asks the server). */
  signedIn: boolean;
  name: string;
  form: string | null;
  schoolName: string;
  teacherName: string | null;
}

type JoinState =
  | { kind: "idle" }
  | { kind: "joining" }
  | { kind: "joined"; className: string }
  | { kind: "rejected"; reason: string };

/**
 * The join card: who is being joined, and the one button. Signing in comes
 * back to this same link, so a visitor who has no session yet loses nothing.
 */
export function JoinClass({
  code,
  signedIn,
  name,
  form,
  schoolName,
  teacherName,
}: JoinClassProps) {
  const { status } = useSession();
  const [state, setState] = useState<JoinState>({ kind: "idle" });

  const authed = signedIn && status !== "unauthenticated";

  async function join() {
    setState({ kind: "joining" });
    try {
      const res = await fetch("/api/classes/join", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setState({ kind: "rejected", reason: data.error || "You cannot join this class." });
        return;
      }
      setState({ kind: "joined", className: data.className ?? name });
    } catch {
      setState({ kind: "rejected", reason: "Something went wrong. Try again." });
    }
  }

  const title = form ? `${form} · ${name}` : name;

  return (
    <div className="mt-4 space-y-3">
      <h1 className="text-xl font-bold font-heading">{title}</h1>
      <p className="text-sm text-muted-foreground">
        {schoolName}
        {teacherName ? <span className="block">Teacher: {teacherName}</span> : null}
      </p>

      {!authed ? (
        <Button
          className="w-full font-heading"
          onClick={() =>
            signIn("google", { callbackUrl: `/join/${encodeURIComponent(code)}` })
          }
        >
          <LogIn className="mr-2 h-4 w-4" />
          Sign in to join
        </Button>
      ) : state.kind === "joined" ? (
        <p className="flex items-center justify-center gap-2 text-sm font-medium text-green-600 dark:text-green-400">
          <CheckCircle2 className="h-4 w-4" />
          You joined {state.className}.
        </p>
      ) : state.kind === "rejected" ? (
        <p className="flex items-start justify-center gap-2 text-sm text-muted-foreground">
          <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-destructive" />
          <span>{state.reason}</span>
        </p>
      ) : (
        <Button
          className="w-full font-heading"
          onClick={join}
          disabled={state.kind === "joining"}
        >
          {state.kind === "joining" && (
            <Loader2 className="mr-2 h-4 w-4 animate-spin" />
          )}
          Join class
        </Button>
      )}
    </div>
  );
}
