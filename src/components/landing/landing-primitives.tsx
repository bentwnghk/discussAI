"use client";

import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type ReactNode,
  type RefObject,
} from "react";
import { signIn } from "next-auth/react";
import { motion, useInView, useReducedMotion, type Variants } from "motion/react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/* ------------------------------------------------------------------ */
/* Motion                                                              */
/* ------------------------------------------------------------------ */

const easeOut: [number, number, number, number] = [0.22, 1, 0.36, 1];

export const cardVariants: Variants = {
  hidden: { opacity: 0, y: 28 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.7, ease: easeOut } },
};

export const heroItemVariants: Variants = {
  hidden: { opacity: 0, y: 24 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.8, ease: easeOut } },
};

/** A word tile set down on the page, as in Sentence Builder. */
export const tileVariants: Variants = {
  hidden: { opacity: 0, y: -30, scale: 0.84, rotate: -4 },
  visible: {
    opacity: 1,
    y: 0,
    scale: 1,
    rotate: 0,
    transition: { type: "spring", stiffness: 420, damping: 24 },
  },
};

/** Container variant that staggers its direct motion children on reveal. */
export const staggerVariants = (stagger: number): Variants => ({
  hidden: {},
  visible: { transition: { staggerChildren: stagger } },
});

const MOTION_LIST = { div: motion.div, ol: motion.ol, ul: motion.ul } as const;

export function AnimatedSection({
  as = "div",
  children,
  className,
  staggerDelay = 0.1,
}: {
  /** A list, when its children are the items that reveal one by one. */
  as?: keyof typeof MOTION_LIST;
  children: ReactNode;
  className?: string;
  staggerDelay?: number;
}) {
  const ref = useRef<HTMLElement>(null);
  const isInView = useInView(ref, { once: true, margin: "-70px" });
  const Motion = MOTION_LIST[as];
  // min-w-0: a grid column holding a mockup must be able to stay as narrow as the screen.
  return (
    <Motion
      ref={ref as never}
      variants={staggerVariants(staggerDelay)}
      initial="hidden"
      animate={isInView ? "visible" : "hidden"}
      className={cn("min-w-0", className)}
    >
      {children}
    </Motion>
  );
}

/* ------------------------------------------------------------------ */
/* Layout                                                              */
/* ------------------------------------------------------------------ */

export const container = "mx-auto w-full max-w-[1240px] px-5 sm:px-8";

export type Accent = "gold" | "sky" | "violet" | "pink" | "teal" | "indigo" | "orange" | "ink";

const ACCENT_BG: Record<Accent, string> = {
  gold: "bg-gold",
  sky: "bg-sky-500",
  violet: "bg-violet-500",
  pink: "bg-pink-500",
  teal: "bg-teal-500",
  indigo: "bg-indigo-500",
  orange: "bg-orange-500",
  ink: "bg-ink dark:bg-chalk",
};

/** A small label above a heading: a colour swatch and a few words in the label face. */
export function Eyebrow({
  accent = "gold",
  dark = false,
  className,
  children,
}: {
  accent?: Accent;
  /** On an ink band. */
  dark?: boolean;
  className?: string;
  children: ReactNode;
}) {
  return (
    <p
      className={cn(
        "flex items-center gap-2.5 font-label text-xs font-medium uppercase tracking-[0.16em]",
        dark ? "text-chalk/75" : "text-muted-foreground",
        className
      )}
    >
      <span aria-hidden className={cn("inline-block size-2 shrink-0 rounded-[3px]", ACCENT_BG[accent])} />
      <span>{children}</span>
    </p>
  );
}

const MARKERS = {
  gold: { light: "rgb(244 180 0 / 0.5)", dark: "rgb(244 180 0 / 0.32)" },
  sky: { light: "rgb(14 165 233 / 0.32)", dark: "rgb(14 165 233 / 0.3)" },
  violet: { light: "rgb(139 92 246 / 0.3)", dark: "rgb(139 92 246 / 0.3)" },
  pink: { light: "rgb(236 72 153 / 0.26)", dark: "rgb(236 72 153 / 0.26)" },
} as const;

/** A highlighter stroke under a phrase: what a student marks in their notes. */
export function Marker({
  color = "gold",
  children,
}: {
  color?: keyof typeof MARKERS;
  children: ReactNode;
}) {
  return (
    <span
      className="landing-marker"
      style={{ "--marker-light": MARKERS[color].light, "--marker-dark": MARKERS[color].dark } as CSSProperties}
    >
      {children}
    </span>
  );
}

/** A word tile, as Sentence Builder hands them out: rounded, with a thick lower edge. */
export function Tile({
  tone = "paper",
  className,
  children,
}: {
  tone?: "paper" | "gold" | "sheet";
  className?: string;
  children: ReactNode;
}) {
  return (
    <span
      className={cn(
        "inline-block rounded-[0.2em] border-[0.035em] border-b-[0.1em] px-[0.25em] pb-[0.13em] pt-[0.16em] leading-none",
        tone === "paper" && "border-neutral-200 border-b-neutral-300 bg-chalk text-ink shadow-[0_0.14em_0.35em_rgb(0_0_0/0.28)]",
        tone === "gold" && "border-[#d39c00] border-b-[#ad7f00] bg-gold text-ink shadow-[0_0.14em_0.4em_rgb(244_180_0/0.35)]",
        tone === "sheet" &&
          "border-rule bg-sheet text-foreground shadow-[0_1px_0_0_var(--landing-rule)] dark:shadow-none",
        className
      )}
    >
      {children}
    </span>
  );
}

/** A small tag in the label face, shaped like a tile. */
export function Tag({ className, children }: { className?: string; children: ReactNode }) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-md border border-b-2 border-rule bg-sheet px-2 py-0.5 font-label text-[11px] font-medium leading-5 text-foreground/80",
        className
      )}
    >
      {children}
    </span>
  );
}

/* ------------------------------------------------------------------ */
/* Headings                                                            */
/* ------------------------------------------------------------------ */

/** A band's heading: the title on the left, and on a wide screen its description beside it. */
export function SectionHeading({
  eyebrow,
  accent = "gold",
  title,
  description,
  dark = false,
  className,
}: {
  eyebrow: ReactNode;
  accent?: Accent;
  title: ReactNode;
  description?: ReactNode;
  dark?: boolean;
  className?: string;
}) {
  return (
    <AnimatedSection className={cn("lg:grid lg:grid-cols-12 lg:items-end lg:gap-x-10", className)} staggerDelay={0.08}>
      <motion.div variants={cardVariants} className="lg:col-span-7">
        <Eyebrow accent={accent} dark={dark}>
          {eyebrow}
        </Eyebrow>
        <h2
          className={cn(
            "mt-4 font-display text-[2.5rem] leading-[1.02] font-extrabold tracking-[-0.03em] text-balance sm:text-5xl lg:text-[3.4rem]",
            dark ? "text-chalk" : "text-foreground"
          )}
        >
          {title}
        </h2>
      </motion.div>
      {description && (
        <motion.p
          variants={cardVariants}
          className={cn(
            "mt-5 max-w-2xl text-lg leading-relaxed lg:col-span-5 lg:mt-0 lg:pb-1.5",
            dark ? "text-chalk/70" : "text-muted-foreground"
          )}
        >
          {description}
        </motion.p>
      )}
    </AnimatedSection>
  );
}

/* ------------------------------------------------------------------ */
/* A frame drawn at a fixed size and scaled to the width it is given     */
/* ------------------------------------------------------------------ */

/**
 * A canvas laid out at exactly `width` × `height` and scaled to fit the room
 * it has, so a mockup reads the same at every size, like a picture. Give it a
 * fixed `scale` when it sits inside another fixed-size canvas.
 */
export function ScaledFrame({
  width,
  height,
  scale: fixedScale,
  maxScale = 1,
  className,
  style,
  children,
}: {
  width: number;
  height: number;
  scale?: number;
  /** Never drawn larger than this, however much room there is. */
  maxScale?: number;
  className?: string;
  style?: CSSProperties;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [measured, setMeasured] = useState(maxScale);

  useLayoutEffect(() => {
    if (fixedScale !== undefined) return;
    const el = ref.current;
    if (!el) return;
    const update = () => setMeasured(Math.min(maxScale, el.clientWidth / width));
    update();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, [fixedScale, maxScale, width]);

  const scale = fixedScale ?? measured;
  return (
    <div
      ref={ref}
      className={cn("relative", className)}
      style={{
        ...style,
        aspectRatio: `${width} / ${height}`,
        maxWidth: width * maxScale,
        // The canvas is out of the flow, so the frame takes the width it is given
        // itself; and a box with an aspect ratio is never shorter than its content
        // unless told so.
        ...(fixedScale === undefined
          ? { width: "100%", minHeight: 0 }
          : { width: width * scale, height: height * scale }),
      }}
    >
      <div
        // Out of the flow, so the canvas never widens whatever holds the frame.
        style={{
          position: "absolute",
          top: 0,
          left: 0,
          width,
          height,
          transform: `scale(${scale})`,
          transformOrigin: "top left",
        }}
      >
        {children}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Tabs that move on by themselves                                     */
/* ------------------------------------------------------------------ */

/**
 * Which of `count` tabs is showing. The tabs advance on their own while the
 * showcase holding `ref` is on screen, and stop for good once the visitor
 * picks one. Pass `onKeyDown` to the tab list.
 */
export function useRotatingTabs(
  count: number,
  ref: RefObject<HTMLElement | null>,
  interval = 6000
) {
  const [active, setActive] = useState(0);
  const [paused, setPaused] = useState(false);
  const [chosen, setChosen] = useState(false);
  const reduced = useReducedMotion();
  const inView = useInView(ref, { margin: "-10% 0px -10% 0px" });
  const rotating = !reduced && !chosen;

  useEffect(() => {
    if (!rotating || paused || !inView) return;
    const id = window.setInterval(() => setActive((index) => (index + 1) % count), interval);
    return () => window.clearInterval(id);
  }, [rotating, paused, inView, interval, count]);

  const select = useCallback((index: number) => {
    setActive(index);
    setChosen(true);
  }, []);

  const onKeyDown = (event: KeyboardEvent<HTMLElement>) => {
    const last = count - 1;
    let next: number | null = null;
    switch (event.key) {
      case "ArrowRight":
      case "ArrowDown":
        next = active === last ? 0 : active + 1;
        break;
      case "ArrowLeft":
      case "ArrowUp":
        next = active === 0 ? last : active - 1;
        break;
      case "Home":
        next = 0;
        break;
      case "End":
        next = last;
        break;
    }
    if (next === null) return;
    event.preventDefault();
    select(next);
    // Focus follows the selection, as it does in any tab list.
    event.currentTarget.querySelectorAll<HTMLElement>('[role="tab"]')[next]?.focus();
  };

  return { active, select, onKeyDown, paused, setPaused, rotating };
}

/* ------------------------------------------------------------------ */
/* Sign-in                                                             */
/* ------------------------------------------------------------------ */

/** The gold button that starts sign-in; the same on every band. */
export function SignInButton({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <Button
      onClick={() => signIn("google", { callbackUrl: "/discuss" })}
      className={cn(
        "h-12 rounded-xl border-0 bg-gold px-6 text-base font-bold text-ink transition-[background-color,transform,box-shadow] hover:-translate-y-0.5 hover:bg-[#ffc61f] focus-visible:ring-2 focus-visible:ring-gold/70 focus-visible:ring-offset-2 active:translate-y-0 sm:px-7",
        className
      )}
    >
      {children}
    </Button>
  );
}

export function GoogleIcon() {
  return (
    <svg className="mr-2 h-5 w-5" viewBox="0 0 24 24" aria-hidden="true">
      <path
        d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92a5.06 5.06 0 0 1-2.2 3.32v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.1z"
        fill="#4285F4"
      />
      <path
        d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"
        fill="#34A853"
      />
      <path
        d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"
        fill="#FBBC05"
      />
      <path
        d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"
        fill="#EA4335"
      />
    </svg>
  );
}
