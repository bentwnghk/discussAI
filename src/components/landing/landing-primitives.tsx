"use client";

import { useRef, type ReactNode } from "react";
import { motion, useInView } from "motion/react";
import { cn } from "@/lib/utils";

const easeOut: [number, number, number, number] = [0.25, 0.46, 0.45, 0.94];

export const cardVariants = {
  hidden: { opacity: 0, y: 40, scale: 0.95 },
  visible: {
    opacity: 1,
    y: 0,
    scale: 1,
    transition: { duration: 0.6, ease: easeOut },
  },
};

export const heroItemVariants = {
  hidden: { opacity: 0, y: 30, filter: "blur(10px)" },
  visible: {
    opacity: 1,
    y: 0,
    filter: "blur(0px)",
    transition: { duration: 0.7, ease: easeOut },
  },
};

export const sectionTitleVariants = {
  hidden: { opacity: 0, x: -30 },
  visible: { opacity: 1, x: 0, transition: { duration: 0.6 } },
};

export const pillVariants = {
  hidden: { opacity: 0, scale: 0.8 },
  visible: { opacity: 1, scale: 1, transition: { duration: 0.4 } },
};

/** Container variant that staggers its direct motion children on reveal. */
export const staggerVariants = (stagger: number) => ({
  hidden: {},
  visible: { transition: { staggerChildren: stagger } },
});

export function AnimatedSection({
  children,
  className,
  staggerDelay = 0.12,
}: {
  children: ReactNode;
  className?: string;
  staggerDelay?: number;
}) {
  const ref = useRef(null);
  const isInView = useInView(ref, { once: true, margin: "-80px" });
  return (
    <motion.div
      ref={ref}
      variants={staggerVariants(staggerDelay)}
      initial="hidden"
      animate={isInView ? "visible" : "hidden"}
      className={className}
    >
      {children}
    </motion.div>
  );
}

function seededRandom(seed: number) {
  const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
}

function generateGalaxyData() {
  const stars: { x: number; y: number; r: number; o: number }[] = [];
  for (let i = 0; i < 120; i++) {
    stars.push({
      x: seededRandom(i * 2) * 1000,
      y: seededRandom(i * 2 + 1) * 1000,
      r: seededRandom(i * 3) * 2.5 + 0.8,
      o: seededRandom(i * 5) * 0.5 + 0.15,
    });
  }
  const lines: { x1: number; y1: number; x2: number; y2: number; o: number }[] = [];
  const maxDist = 180;
  for (let i = 0; i < stars.length; i++) {
    for (let j = i + 1; j < stars.length; j++) {
      const dx = stars[i].x - stars[j].x;
      const dy = stars[i].y - stars[j].y;
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d < maxDist) {
        lines.push({
          x1: stars[i].x,
          y1: stars[i].y,
          x2: stars[j].x,
          y2: stars[j].y,
          o: (1 - d / maxDist) * 0.25,
        });
      }
    }
  }
  return { stars, lines };
}

const galaxyData = generateGalaxyData();

export function GalaxyBackground() {
  const { stars, lines } = galaxyData;

  return (
    <div className="pointer-events-none absolute inset-0 overflow-hidden">
      <svg
        viewBox="0 0 1000 1000"
        className="absolute inset-0 h-full w-full"
        preserveAspectRatio="xMidYMid slice"
        aria-hidden="true"
      >
        {lines.map((l, i) => (
          <line
            key={`l-${i}`}
            x1={l.x1}
            y1={l.y1}
            x2={l.x2}
            y2={l.y2}
            stroke="currentColor"
            className="text-white/20 dark:text-white/10"
            strokeWidth="0.5"
            opacity={l.o}
          />
        ))}
        {stars.map((s, i) => (
          <circle
            key={`s-${i}`}
            cx={s.x}
            cy={s.y}
            r={s.r}
            className="text-white/60 dark:text-white/40"
            fill="currentColor"
            opacity={s.o}
          />
        ))}
      </svg>
    </div>
  );
}

export function WaveDivider({ flip = false }: { flip?: boolean }) {
  return (
    <div className={`w-full overflow-hidden leading-[0] ${flip ? "rotate-180" : ""}`}>
      <svg
        viewBox="0 0 1440 100"
        preserveAspectRatio="none"
        className="relative block h-[60px] w-full"
        aria-hidden="true"
      >
        <path
          d="M0,40 C360,100 720,0 1080,60 C1260,80 1380,40 1440,50 L1440,100 L0,100 Z"
          className="fill-background"
        />
      </svg>
    </div>
  );
}

export const glassBase =
  "bg-white/[0.08] dark:bg-white/[0.04] backdrop-blur-xl border border-white/[0.15] dark:border-white/[0.08] shadow-[inset_0_0_20px_rgba(255,255,255,0.05)]";
export const glassCard = `${glassBase} bg-emerald-50/[0.06] dark:bg-emerald-900/[0.03]`;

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

/** Icon + title + description row that reveals as part of a staggered section. */
export function FeatureItem({
  icon: Icon,
  title,
  children,
}: {
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  children: ReactNode;
}) {
  return (
    <motion.div variants={cardVariants} className="flex items-start gap-4">
      <div className="shrink-0 rounded-xl bg-emerald-100 p-2.5 text-emerald-600 dark:bg-emerald-900/30 dark:text-emerald-400">
        <Icon className="h-5 w-5" />
      </div>
      <div>
        <h3 className="font-semibold">{title}</h3>
        <p className="mt-0.5 text-sm leading-relaxed text-muted-foreground">
          {children}
        </p>
      </div>
    </motion.div>
  );
}

interface SectionHeadingProps {
  eyebrow: string;
  /** Short highlighted label shown next to the eyebrow, e.g. "New". */
  badge?: string;
  title: string;
  description?: string;
  className?: string;
}

export function SectionHeading({
  eyebrow,
  badge,
  title,
  description,
  className,
}: SectionHeadingProps) {
  return (
    <AnimatedSection className={className}>
      <motion.span
        variants={sectionTitleVariants}
        className="mb-3 flex justify-center"
      >
        <span className="inline-flex flex-wrap items-center justify-center gap-2 text-xs font-semibold uppercase tracking-widest text-emerald-600 dark:text-emerald-400">
          {eyebrow}
          {badge && (
            <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-bold leading-4 tracking-normal text-emerald-700 dark:bg-emerald-400/15 dark:text-emerald-300">
              {badge}
            </span>
          )}
        </span>
      </motion.span>
      <motion.h2
        variants={sectionTitleVariants}
        className="mb-4 text-center text-3xl font-bold tracking-tight sm:text-5xl"
      >
        {title}
      </motion.h2>
      <motion.div
        variants={sectionTitleVariants}
        className={cn(
          "mx-auto h-1 w-24 rounded-full bg-gradient-to-r from-emerald-500 to-teal-500",
          description ? "mb-4" : "mb-12"
        )}
      />
      {description && (
        <motion.p
          variants={sectionTitleVariants}
          className="mx-auto mb-12 max-w-2xl text-center text-muted-foreground"
        >
          {description}
        </motion.p>
      )}
    </AnimatedSection>
  );
}
