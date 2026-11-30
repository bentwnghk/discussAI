import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

/** Formats a credit amount, hiding float noise (credits have one decimal place). */
export function formatCredits(value: number): string {
  return String(Math.round(value * 10) / 10);
}

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}
