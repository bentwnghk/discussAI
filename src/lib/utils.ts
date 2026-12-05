import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

/** Formats a credit amount, hiding float noise (credits have one decimal place). */
export function formatCredits(value: number): string {
  return String(Math.round(value * 10) / 10);
}

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

/**
 * Turns a free-form title into a safe part of a download file name:
 * strips what filesystems reject and keeps the result short.
 */
export function filenamePart(title: string): string {
  return title
    .replace(/[\\/:*?"<>|]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 60)
    .trim()
    .replace(/[. ]+$/, "");
}
