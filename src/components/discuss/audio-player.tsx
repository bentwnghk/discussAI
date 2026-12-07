"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import QRCode from "qrcode";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Clock, Download, Headphones, KeyRound } from "lucide-react";

interface AudioPlayerProps {
  src: string | null;
  expiryDays?: number | null;
  accessCode?: string | null;
  downloadFileName?: string;
  /** Keep the player in reach at the bottom of the screen once it has scrolled out of view. */
  floatOnScroll?: boolean;
}

export function AudioPlayer({
  src,
  expiryDays,
  accessCode,
  downloadFileName,
  floatOnScroll = false,
}: AudioPlayerProps) {
  const [qr, setQr] = useState<{ code: string; url: string; dataUrl: string } | null>(
    null
  );
  const slotRef = useRef<HTMLDivElement>(null);
  const [scrolledPast, setScrolledPast] = useState(false);
  const floating = floatOnScroll && scrolledPast;

  const hasSrc = !!src;
  useEffect(() => {
    const slot = slotRef.current;
    if (!floatOnScroll || !slot) return;
    const observer = new IntersectionObserver(([entry]) => {
      setScrolledPast(!entry.isIntersecting && entry.boundingClientRect.top < 0);
    });
    observer.observe(slot);
    return () => observer.disconnect();
  }, [floatOnScroll, hasSrc]);

  const expiryLabel = useMemo(() => {
    if (expiryDays == null) return null;
    return `Expires in ${Math.max(0, Math.ceil(expiryDays))} days`;
  }, [expiryDays]);

  useEffect(() => {
    if (!accessCode) return;
    const url = `${window.location.origin}/listen?code=${encodeURIComponent(accessCode)}`;
    let cancelled = false;
    QRCode.toDataURL(url, {
      width: 128,
      margin: 1,
      color: { dark: "#000000", light: "#FFFFFF" },
    })
      .then((dataUrl) => {
        if (!cancelled) setQr({ code: accessCode, url, dataUrl });
      })
      .catch(() => {
        if (!cancelled) setQr(null);
      });
    return () => {
      cancelled = true;
    };
  }, [accessCode]);

  if (!src) return null;

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between">
          <CardTitle className="flex items-center gap-2">
            <Headphones className="h-5 w-5" aria-hidden /> Audio 錄音
          </CardTitle>
          <div className="flex items-center gap-2">
            {expiryLabel && (
              <span className="flex items-center gap-1 text-xs text-muted-foreground">
                <Clock className="h-3 w-3" />
                {expiryLabel}
              </span>
            )}
            {downloadFileName && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  const a = document.createElement("a");
                  a.href = src;
                  a.download = downloadFileName;
                  a.click();
                }}
              >
                <Download className="mr-1 h-3 w-3" />
                Download
              </Button>
            )}
          </div>
        </div>
      </CardHeader>
      <CardContent>
        {/* The slot keeps its height while the player floats, so nothing jumps. */}
        <div ref={slotRef} className="min-h-[54px]">
          <div
            className={
              floating
                ? "fixed inset-x-3 bottom-3 z-40 mx-auto max-w-md rounded-full border bg-card p-1 shadow-lg"
                : undefined
            }
          >
            <audio controls className="w-full" src={src}>
              Your browser does not support the audio element.
            </audio>
          </div>
        </div>
        {accessCode && (
          <div className="mt-3 flex items-center justify-between gap-3 rounded-md bg-muted px-3 py-2">
            <div className="flex min-w-0 items-center gap-2">
              <KeyRound className="size-4 shrink-0 text-muted-foreground" />
              <span className="shrink-0 text-sm text-muted-foreground">Access Code:</span>
              <span className="text-sm font-mono font-bold tracking-widest">
                {accessCode}
              </span>
            </div>
            {qr && qr.code === accessCode && (
              <a
                href={qr.url}
                target="_blank"
                rel="noreferrer"
                title="Scan or click to listen"
                className="shrink-0 rounded bg-white p-0.5"
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={qr.dataUrl} alt={`QR code linking to ${qr.url}`} className="size-12" />
              </a>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
