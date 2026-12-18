"use client";

import { useState } from "react";
import Link from "next/link";
import { useSession, signOut, signIn } from "next-auth/react";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Avatar, AvatarFallback, AvatarImage } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { SettingsDialog } from "@/components/settings-dialog";
import { Settings, LogOut, Users, User, History, LogIn, Coins, ShieldCheck, Sparkles } from "lucide-react";
import { useCredits } from "@/hooks/use-credits";
import { formatCredits } from "@/lib/utils";
import type { ViewerSummary } from "@/lib/db/staff";
import { isStaffRole } from "@/lib/roles";
import { classLabel } from "@/components/admin/labels";

interface HeaderProps {
  /**
   * The signed-in user's role and memberships, read from the database by the
   * root layout — never from the session cookie, so a role change shows on
   * the next page load. Null for a signed-out visitor.
   */
  viewer: ViewerSummary | null;
}

export function Header({ viewer }: HeaderProps) {
  const { data: session } = useSession();
  const { balance } = useCredits();
  const [settingsOpen, setSettingsOpen] = useState(false);

  const staff = isStaffRole(viewer?.role);

  return (
    <header className="sticky top-0 z-50 w-full border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60">
      <div className="container mx-auto flex h-16 items-center justify-between px-4">
        <Link href="/" className="flex items-center gap-2">
          <span className="text-xl font-bold font-heading">Mr.🆖 DiscussAI</span>
          <span className="hidden sm:inline text-sm text-muted-foreground">
            HKDSE Oral Practice
          </span>
        </Link>

        {session?.user ? (
          <div className="flex items-center gap-4">
            <nav className="hidden md:flex items-center gap-4">
                <Link href="/discuss">
                <Button variant="ghost" size="sm" className="font-heading h-auto min-h-[2.25rem] py-1">
                  <Users className="mr-2 h-4 w-4 shrink-0" />
                  <span className="text-left leading-tight">Group<br/>Discussion</span>
                </Button>
              </Link>
              <Link href="/respond">
                <Button variant="ghost" size="sm" className="font-heading h-auto min-h-[2.25rem] py-1">
                  <User className="mr-2 h-4 w-4 shrink-0" />
                  <span className="text-left leading-tight">Individual<br/>Response</span>
                </Button>
              </Link>
              <Link href="/history">
                <Button variant="ghost" size="sm" className="font-heading">
                  <History className="mr-2 h-4 w-4" />
                  History
                </Button>
              </Link>
              <Link href="/credits">
                <Button variant="ghost" size="sm" className="font-heading">
                  <Coins className="mr-2 h-4 w-4" />
                  {balance !== null ? `${formatCredits(balance)} Credits` : "Credits"}
                </Button>
              </Link>
            </nav>
            <DropdownMenu>
              <DropdownMenuTrigger
                className="relative flex h-8 w-8 items-center justify-center rounded-full hover:bg-accent"
              >
                <Avatar className="h-8 w-8">
                  <AvatarImage
                    src={session.user.image || ""}
                    alt={session.user.name || ""}
                  />
                  <AvatarFallback>
                    {session.user.name?.[0]?.toUpperCase() || "U"}
                  </AvatarFallback>
                </Avatar>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="min-w-[16rem]">
                <div className="flex items-center gap-2 px-2 py-1.5 text-sm font-medium">
                  <span className="truncate">{session.user.name}</span>
                  {viewer?.subscriber && (
                    <Badge
                      variant="secondary"
                      className="shrink-0 gap-1 border-amber-300/60 bg-amber-100 text-amber-800 dark:border-amber-400/30 dark:bg-amber-400/15 dark:text-amber-300"
                    >
                      <Sparkles data-icon="inline-start" />
                      Subscriber
                    </Badge>
                  )}
                </div>
                <div className="px-2 py-1.5 text-xs text-muted-foreground">
                  {session.user.email}
                </div>
                {viewer?.schoolName && (
                  <div className="px-2 pb-1.5 text-xs text-muted-foreground">
                    {viewer.schoolName}
                    {viewer.classes.length > 0 && (
                      <span className="block truncate">
                        {viewer.classes.map(classLabel).join(", ")}
                      </span>
                    )}
                  </div>
                )}
                <DropdownMenuSeparator />
                <DropdownMenuItem className="md:hidden font-heading">
                  <Link href="/discuss" className="flex items-center w-full">
                    <Users className="mr-2 h-4 w-4" />
                    Group Discussion
                  </Link>
                </DropdownMenuItem>
                <DropdownMenuItem className="md:hidden font-heading">
                  <Link href="/respond" className="flex items-center w-full">
                    <User className="mr-2 h-4 w-4" />
                    Individual Response
                  </Link>
                </DropdownMenuItem>
                <DropdownMenuItem className="md:hidden font-heading">
                  <Link href="/history" className="flex items-center w-full">
                    <History className="mr-2 h-4 w-4" />
                    History
                  </Link>
                </DropdownMenuItem>
                <DropdownMenuItem className="md:hidden font-heading">
                  <Link href="/credits" className="flex items-center w-full">
                    <Coins className="mr-2 h-4 w-4" />
                    {balance !== null ? `${formatCredits(balance)} Credits` : "Credits"}
                  </Link>
                </DropdownMenuItem>
                <DropdownMenuSeparator className="md:hidden" />
                {staff && (
                  <DropdownMenuItem className="font-heading">
                    <Link href="/admin" className="flex items-center w-full">
                      <ShieldCheck className="mr-2 h-4 w-4" />
                      Dashboard
                    </Link>
                  </DropdownMenuItem>
                )}
                {staff && <DropdownMenuSeparator />}
                <DropdownMenuItem className="font-heading" onClick={() => setSettingsOpen(true)}>
                  <Settings className="mr-2 h-4 w-4" />
                  Settings
                </DropdownMenuItem>
                <DropdownMenuSeparator />
                <DropdownMenuItem
                  className="font-heading"
                  onClick={() => signOut({ callbackUrl: "/" })}
                >
                  <LogOut className="mr-2 h-4 w-4" />
                  Sign out
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
            <SettingsDialog
              open={settingsOpen}
              onOpenChange={setSettingsOpen}
            />
          </div>
        ) : (
          <Button size="sm" onClick={() => signIn("google", { callbackUrl: "/discuss" })}>
            <LogIn className="mr-2 h-4 w-4" />
            Sign in
          </Button>
        )}
      </div>
    </header>
  );
}
