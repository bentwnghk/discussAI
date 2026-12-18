## Mr.🆖 DiscussAI

### __Your AI-Powered HKDSE Oral Discussion Coach__

_Upload. Discuss. Master._

Transform any HKDSE discussion topic into a realistic 4-person group dialogue with AI-generated conversations, text-to-speech audio, and comprehensive learning notes — designed for Hong Kong secondary students preparing for English oral exams.

![Next.js](https://img.shields.io/badge/Next.js_16-111111?style=flat&logo=nextdotjs&logoColor=white)
![React 19](https://img.shields.io/badge/React_19-61DAFB?style=flat&logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=flat&logo=typescript&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-06B6D4?style=flat&logo=tailwindcss&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=flat&logo=postgresql&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-default.svg)

---

## Why Students & Teachers Love Mr.🆖 DiscussAI

| __Realistic__ | __Interactive__ | __Comprehensive__ | __Convenient__ |
| --- | --- | --- | --- |
| Simulates authentic HKDSE group discussions with 4 virtual students | Listen to full audio playback with distinct voices for each candidate | Learning notes with vocabulary, strategies & key ideas in English + Traditional Chinese | Upload PDFs, DOCX, images or type your own topic |

---

## Your Learning Journey

```
flowchart LR
    subgraph INPUT["📷 Input"]
        A[Upload PDF/DOCX/Image]
        B[Type Discussion Topic]
    end
    
    subgraph GENERATE["🤖 AI Generation"]
        C[Extract Topic & Prompts]
        D[Generate 4-Person Dialogue]
        E[Create Learning Notes]
        F[Produce TTS Audio]
    end
    
    subgraph LEARN["📖 Learn"]
        G[Read Transcript]
        H[Listen to Audio]
        I[Review Vocabulary]
        J[Study Strategies]
    end
    
    subgraph EXPORT["📄 Export"]
        K[Download DOCX]
    end
    
    A & B --> C
    C --> D
    D --> E & F
    D --> G
    F --> H
    E --> I & J
    G & I & J --> K
```

---

## Core Features

### 🎤 1. AI Group Discussion Generator

__Turn any topic into a realistic HKDSE oral discussion.__ The AI generates a natural 4-person dialogue (Candidates A–D) that models authentic interaction strategies and runs 6–7 minutes when spoken aloud.

| Feature | Description |
| --- | --- |
| 🗣️ __4 Virtual Students__ | Distinct voices (nova, alloy, fable, echo) via TTS |
| ⏱️ __6–7 Minute Dialogue__ | ~120–150 words per minute, natural conversational pace |
| 🔄 __Two Modes__ | Normal (fast) and Deeper (reasoning model for richer analysis) |
| 📥 __Flexible Input__ | Upload files (PDF, DOCX, images) or type a topic directly |
| 🎯 __Exam-Aligned__ | Follows HKDSE discussion format with question prompts |

---

### 📊 2. Interaction Strategies Modeled

The generated dialogues demonstrate all key HKDSE discussion strategies:

| Strategy | Example |
| --- | --- |
| 🚀 __Initiating__ | "Let's begin by talking about the reasons why..." |
| 🔄 __Maintaining__ | "What do you think? Any thoughts, Candidate C?" |
| 🔀 __Transitioning__ | "Shall we move on and discuss...?" |
| ✅ __Responding__ | "I agree." / "Sorry, I disagree." |
| 🔁 __Rephrasing__ | "I see what you mean. You were saying that..." |
| ❓ __Clarifying__ | "Did you mean that...?" |

---

### 📝 3. Learning Notes

__Comprehensive bilingual notes for every discussion.__

| Section | Content |
| --- | --- |
| 💡 __Ideas__ | Structured outline of main ideas with question prompt references |
| 📖 __Language__ | 12–15 vocabulary words with English definitions, 繁體中文 translations, and usage examples |
| 🗣️ __Strategies__ | 6–8 interaction strategies with examples and 中文 explanations |

---

### 🔊 4. Text-to-Speech Audio

Listen to the full discussion with distinct AI voices for each candidate.

| Feature | Description |
| --- | --- |
| 🎙️ __4 Distinct Voices__ | nova, alloy, fable, echo — one per candidate |
| ▶️ __Audio Player__ | Play, pause, seek with speaker-highlighted transcript sync |
| 💾 __Persistent Storage__ | Audio saved and accessible for up to 365 days (configurable via `AUDIO_TTL_DAYS`) |

---

### 📷 5. Smart File Processing

Upload any exam paper or reading material and the AI extracts the discussion topic automatically.

| Format | Processing Method |
| --- | --- |
| 📕 __PDF__ | Client-side text extraction + server-side pdf-parse fallback |
| 📗 __DOCX__ | mammoth text extraction |
| 🖼️ __Images__ | OpenAI Vision OCR |

---

### 📜 6. History & Session Management

All your past discussions are saved and accessible anytime.

| Feature | Description |
| --- | --- |
| 📋 __Session List__ | Browse all past discussions with title, date, and mode |
| 🔍 __Full Replay__ | Re-read transcripts and learning notes from any session |
| ▶️ __Audio Replay__ | Listen to saved audio (within TTL) |
| 📤 __Export__ | Download any session as a formatted DOCX document |

---

### 📄 7. DOCX Export

Download your discussions and notes for offline study.

| Export Content | Description |
| --- | --- |
| 🗣️ __Transcript__ | Full dialogue with speaker labels and color coding |
| 📖 __Learning Notes__ | Ideas, vocabulary table, and communication strategies |
| 🎧 __Access Code__ | Each export includes a unique access code for online audio playback |

---

### 🎧 8. Access Code Listening

__Share discussion audio via unique access codes.__ Each exported DOCX contains a unique access code that can be used on the public `/listen` page to replay the audio — no login required.

| Feature | Description |
| --- | --- |
| 📝 __Access Code__ | Unique 6-character code included in every DOCX export |
| 🔓 __No Login Required__ | Public `/listen` page accessible without authentication |
| ▶️ __Audio Playback__ | Stream discussion audio directly in the browser |
| 📋 __Transcript View__ | Full transcript displayed alongside audio player |

---

### 📱 9. Progressive Web App (PWA)

__Install Mr.🆖 DiscussAI on any device for a native app-like experience.__

| Feature | Description |
| --- | --- |
| 📲 __Installable__ | Add to home screen on Android, iOS (Safari), and desktop browsers |
| 🔄 __Offline Caching__ | Serwist-powered precaching with runtime caching strategies |
| 🖼️ __App Icons__ | SVG, 192x192, 512x512 icons + maskable variants for all platforms |
| 🍎 __iOS Support__ | Custom install prompt with step-by-step Safari instructions |
| 🤖 __Android/Desktop__ | Native "Install App" prompt via `react-use-pwa-install` |
| 🔕 __Dismissable__ | Session-persistent dismiss — prompt won't reappear until next visit |

---

## PWA Technical Details

### Architecture

The app is a fully installable PWA built with **Serwist** (a service worker library for Next.js):

```
┌─────────────────────────────────────────────────────┐
│  next.config.ts                                     │
│  └─ withSerwistInit() wraps config at build time    │
│     ├─ swSrc: src/app/sw.ts (service worker source) │
│     └─ swDest: public/sw.js (compiled output)       │
├─────────────────────────────────────────────────────┤
│  src/app/manifest.json                              │
│  └─ Web App Manifest (Next.js metadata convention)  │
│     ├─ display: standalone                          │
│     ├─ orientation: portrait                        │
│     └─ 5 icons: SVG + 192/512 PNG + maskable       │
├─────────────────────────────────────────────────────┤
│  src/app/sw.ts (Service Worker)                     │
│  └─ Serwist instance with:                          │
│     ├─ Precaching (build assets)                    │
│     ├─ Runtime caching (defaultCache strategies)    │
│     ├─ skipWaiting + clientsClaim                   │
│     └─ Navigation preload                           │
├─────────────────────────────────────────────────────┤
│  Client Components                                  │
│  ├─ ServiceWorkerRegistrar                          │
│  │  └─ Registers /sw.js on mount                   │
│  └─ PWAInstallPrompt                                │
│     ├─ Android/Desktop: native install prompt       │
│     └─ iOS: manual instructions (Share → Add)       │
├─────────────────────────────────────────────────────┤
│  providers.tsx                                      │
│  └─ Mounts ServiceWorkerRegistrar + PWAInstallPrompt│
│     at app root (outside auth boundaries)           │
└─────────────────────────────────────────────────────┘
```

### Key Libraries

| Library | Version | Purpose |
| --- | --- |
| `serwist` | ^9.5.7 | Service worker generation and runtime caching |
| `@serwist/next` | ^9.5.7 | Next.js integration (build-time SW compilation) |
| `react-use-pwa-install` | ^1.0.3 | React hook for native `beforeinstallprompt` event |

### Web App Manifest (`src/app/manifest.json`)

- **`display: standalone`** — hides browser UI for app-like experience
- **`orientation: portrait`** — optimized for mobile usage
- **`id: mrng-discussai`** — unique PWA identity
- **Icons**: SVG (`logo.svg`) for scalable display + 192x192/512x512 PNG for all platforms + maskable variants for adaptive icons on Android

### Service Worker (`src/app/sw.ts`)

- **Precaching**: Build assets are precached via Serwist's injection manifest (`__SW_MANIFEST`)
- **Runtime caching**: Uses `defaultCache` from `@serwist/next/worker` with standard strategies (CacheFirst for static assets, NetworkFirst for navigation)
- **Lifecycle**: `skipWaiting` and `clientsClaim` ensure new SW versions activate immediately
- **Navigation preload**: Enabled for faster page loads after SW activation

### Build Integration (`next.config.ts`)

Serwist is conditionally applied **only during production builds** (`PHASE_PRODUCTION_BUILD`) to avoid interfering with development:

```ts
if (phase === PHASE_PRODUCTION_BUILD) {
  const withSerwist = withSerwistInit({
    swSrc: "src/app/sw.ts",
    swDest: "public/sw.js",
    register: false, // Manual registration via ServiceWorkerRegistrar
  });
  return withSerwist(nextConfig);
}
```

Manual registration (`register: false`) is used so the app controls when and how the SW is registered via the `ServiceWorkerRegistrar` component.

### Install Prompt Behavior

| Platform | Behavior |
| --- | --- |
| __Android (Chrome)__ | Native install prompt via `beforeinstallprompt` event; "Install App" button |
| __Desktop (Chrome/Edge)__ | Native install prompt; "Install App" button |
| __iOS (Safari)__ | Custom banner with step-by-step instructions (Share → Add to Home Screen) |
| __Already installed__ | Prompt hidden (detects `display-mode: standalone` or `navigator.standalone`) |
| __Dismissed__ | Hidden for current session via `sessionStorage` |

### Proxy Exception

Static assets are excluded from the auth proxy (`src/proxy.ts`) so that signed-out visitors can fetch them. The PWA needs them in order to install: the service worker (`/sw.js`), the app icons and the fonts. API routes are matched whatever their path looks like, so a file extension never bypasses authentication:

```ts
matcher: [
  "/api/:path*",
  "/((?!_next/static|_next/image|manifest.json|examples|sw\\.js|scripts/|.*\\.(?:png|svg|ico|jpe?g|gif|webp|avif|woff2?|ttf|otf)$).*)",
]
```

---

## Dashboard (Schools, Classes & Users)

A role-aware dashboard for managing schools, classes, users and their data. Accessible to staff: `super-admin` (emails in `ADMIN_EMAIL`), `admin`, and `teacher` — roles assigned in the Users tab and stored on the user; students are sent back to the app.

### Access Control

| Layer | Mechanism |
| --- | --- |
| 🔑 __Configuration__ | `ADMIN_EMAIL` env var — comma-separated super-admin emails |
| 🛡️ __Role__ | `user.role` (super-admin / admin / teacher / student), resolved from the database on every request — never from the session cookie, so a role change or ban applies at once (`src/lib/db/staff.ts`) |
| 🚪 __Server Guard__ | `src/app/(app)/admin/layout.tsx` + the page — students are redirected to `/discuss` |
| 🔒 __API Routes__ | Each staff API checks the caller's role and scope in the database before returning data (`src/lib/api-staff.ts` + `src/lib/db/scope.ts`) |
| 📱 __Header__ | "Dashboard" menu item for all staff; the avatar menu shows the user's school and classes |

### Roles

| | super-admin | admin | teacher | student |
| --- | --- | --- | --- | --- |
| Schools (create, domains, monthly credits, delete) | ✓ | | | |
| Users (role, school, classes, ban) | everyone | own school + users in no school | | |
| Classes (create, edit, members, join link) | every school | their school | their own classes | joins by link |
| Usage & Practice | everyone | their school | their classes' students, no cost figures | |
| Purchases & Sign-ins | ✓ | | | |

### Tabs

| Tab | Data | Features |
| --- | --- | --- |
| 🎓 __Classes__ | The viewer's classes with school, teacher, student count | Create, edit (name, form, teacher), delete (admins+), manage members (add students of the class's school, remove), copy or reset the class's join link; a class's "View data" opens the Usage tab filtered to it |
| 👥 __Users__ | Everyone in reach, with role, school, classes, last active | Inline role dropdown (super-admin: any role; admin: teacher/student), school assignment, multi-class editing, ban/unban (banning signs the user out at once and blocks sign-in), search and filters; a user's "View data" opens the Usage tab filtered to them |
| 🏫 __Schools__ | Schools with their email domains, monthly credit grant, user and class counts (super-admin) | Create, edit, delete; a listed domain places users in the school at sign-in; a grant raise tops members up at once, a lowering waits for the 1st |
| 💰 __Usage__ | In-scope sessions with school/class/audience filters | Search; sort; the session's title opens the full discussion (transcript, notes, audio). A teacher is sent no credit or cost figures at all |
| 🎮 __Practice__ | The online practice scores of in-scope students | As described below, plus a Class filter and a Students/Teachers switch |
| 🛒 __Purchases__ | Stripe purchases plus the monthly credit ledger (super-admin) | Grants name the school when a school's grant applies |
| 🔑 __Sign-ins__ | All sign-in events (super-admin) | Sort by user or date |

### Class join links

Every class has a code (shown in the Classes tab) giving a link like `/join/ABC123` — public like `/listen`: a signed-out visitor signs in there and returns to the link. Only accounts whose email domain the class's school lists can join; they join the school too if they had none. Anyone else is told to ask their teacher, and an admin's removal of a student from the school is never undone by the link.

### Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  Configuration                                                   │
│  └─ ADMIN_EMAIL=you@example.com  (env var, super-admin)          │
├──────────────────────────────────────────────────────────────────┤
│  Auth Integration (src/lib/auth.ts)                              │
│  └─ signIn callback: banned users are refused                    │
│  └─ events.signIn: welcome credits → provisionUser (role +       │
│     domain school) → monthly credit sync → sign_in_logs          │
│  └─ jwt callback: records the session (user_sessions) whatever   │
│     MAX_CONCURRENT_SESSIONS is, so a ban can end it              │
├──────────────────────────────────────────────────────────────────┤
│  Data (src/lib/db/)                                              │
│  └─ staff.ts     role, sign-in provisioning, Users listing,      │
│  │               the header's viewer summary                     │
│  └─ scope.ts     canManageUser / canEditClass / sessionScope …   │
│  └─ schools.ts   CRUD, email-domain matching                     │
│  └─ classes.ts   CRUD, membership, join codes, /join rules       │
│  └─ credits.ts   monthly grant = max(school grant, env grant)    │
├──────────────────────────────────────────────────────────────────┤
│  Server-side Guard (src/app/(app)/admin/layout.tsx)              │
│  └─ auth() + role from the database → redirect students          │
├──────────────────────────────────────────────────────────────────┤
│  API Routes (src/app/api/admin/)                                 │
│  └─ schools, users, classes (+members, available-students,       │
│     join-code), discussions (+[id]), practice, purchases,        │
│     sign-ins — every call re-checks role and scope               │
├──────────────────────────────────────────────────────────────────┤
│  Client Dashboard (src/components/admin/dashboard.tsx)           │
│  └─ Tabs by role; Usage and Practice poll every 30 s             │
│  └─ All dates displayed in Asia/Hong_Kong timezone               │
└──────────────────────────────────────────────────────────────────┘
```

### Key Files

| File | Purpose |
| --- | --- |
| `src/lib/roles.ts` | The four roles and their labels |
| `src/lib/admin.ts` | `isAdminEmail()` — parses `ADMIN_EMAIL` (super-admins) |
| `src/lib/auth.ts` | Ban refusal, session recording, sign-in provisioning |
| `src/lib/db/staff.ts` | `getStaffContext` / `getViewerSummary`, provisioning, the Users listing |
| `src/lib/db/scope.ts` | The permission predicates and the session-scope SQL |
| `src/lib/db/schools.ts` | School CRUD, domain normalising and matching |
| `src/lib/db/classes.ts` | Class CRUD, membership, join codes, the join rules |
| `src/lib/db/credits.ts` | The monthly grant (school or env), top-ups, rollover |
| `src/types/next-auth.d.ts` | Session/JWT carry `id` (+ session tracking fields) only |
| `src/app/(app)/admin/layout.tsx` | Server-side staff guard |
| `src/app/(app)/admin/page.tsx` | Reads the viewer, renders the dashboard |
| `src/components/admin/dashboard.tsx` | The tab shell + the shared session dialog |
| `src/components/join/join-class.tsx` | The join card on the public page |
| `src/app/join/[code]/page.tsx` | The public join page |

### Practice tab

Reports how students are doing on the online practice games. It is built from what is already stored — each exercise's **best** score per worksheet (`worksheets[level].scores`), the worksheet's `xp` and its paused runs — so it needs no new table. Only best results are kept, so it cannot show attempt counts, score history or time spent.

| View | What it shows |
| --- | --- |
| 📊 __Overview__ | Six headline numbers (students, best scores, average score, excellent rate, XP, in progress), four charts (average by exercise, scores by result band, score distribution, activity over time) and the top five students |
| 👥 __Students__ | One ranked row per student: the best average of each exercise, the overall average with stars, XP and rank, when they last practised. Rank by average, XP or scores, or sort by any column. A row opens that student's sessions |
| 📝 __Scores__ | One row per recorded best score. A session's title opens what was practised on it, and from there the discussion itself |

**Customising the report**

- __Filters__ — every number, chart and table follows them: search by student, email or session title; a period (all time, the last 7, 30 or 90 days, this month, or a custom range); the session version; the exercise.
- __Charts__ — each swaps between two views: rings or bars by version, bands by exercise or one donut, scores recorded or average score, ten-point ranges or star ratings. The activity chart groups by day, week or month.
- __Tables__ — comfortable or compact rows, and which columns show (`Customise`). The chart and table choices are remembered by the browser.
- __Export CSV__ — downloads the table as it stands: filtered, sorted, with the columns showing. A cell that starts like a spreadsheet formula gets an apostrophe, so opening the file cannot run it.

On a large screen the bar holding the filters, the view switch and the actions stays in view while the page scrolls. The report is fetched whole and filtered in the browser, and polled every 30 s while the tab is on screen, as the Usage tab is. Its charts (`recharts`) load only when the tab is first opened, or hovered.

---

## Credits & Payment System

| Aspect | Details |
| --- | --- |
| 🎁 __Welcome Credits__ | 20 free credits on first sign-in |
| 🗓️ __Monthly Credits__ | A grant at the start of each month: a school's monthly credits for its members, or the special-access env grant — the larger of the two applies (see below) |
| 💰 __Cost per Generation__ | 10 credits per discussion |
| 🔑 __Own API Key__ | Bring your own OpenAI-compatible key to bypass credit charges |
| 💳 __Stripe Payments__ | One-time purchases in HKD (card, Alipay, WeChat Pay) |
| 📊 __Two Plans__ | Configurable Plan A & Plan B with different credit amounts |

### Monthly Credits

A member of a school whose `monthlyCredits` is set, or a user whose email/domain matches `SPECIAL_ACCESS_EMAILS`, receives the grant at the beginning of every month — whichever is larger.

| Aspect | Details |
| --- | --- |
| 🏫 __School grant__ | `schools.monthlyCredits` (edited in the dashboard's Schools tab) — every member of the school receives it, whatever their role |
| 👥 __Special-access grant__ | Emails/domains listed in `SPECIAL_ACCESS_EMAILS` — e.g. `student@school.edu.hk,school.edu.hk,@edu.hk` (an entry without `@` is a domain; exact email entries must match fully) |
| 💰 __How many__ | The larger of the school's grant and `SPECIAL_MONTHLY_CREDITS`, so nobody loses credits when a school is created for their domain |
| 📅 __When__ | Granted on the first sign-in of each month (Hong Kong time), or on the user's next visit if their session spans the month boundary — no cron job needed |
| ⬆️ __Raising a grant__ | Tops members up at once (on their next visit, or immediately when the Schools tab saves); joining a school mid-month grants it too |
| ⬇️ __Lowering a grant__ | Takes effect on the 1st; nothing is clawed back |
| ♻️ __Reset__ | Unused monthly credits are discarded at the start of the next month; they never carry over |
| 🥇 __Spent first__ | Generations consume monthly credits before welcome/purchased credits, so paid credits are never lost |
| 🔁 __Refunds__ | Refunded credits return to the pool they were taken from |
| 🧾 __Ledger__ | Grants and expiries appear in the Purchase History tab on the Credits page and the dashboard's Purchases tab, naming the school when its grant applies |
| 📝 __Changing the list__ | Evaluated at each monthly reset: a newly listed email is granted at its next sign-in; a removed one stops receiving grants the next month (that month's remaining credits are kept) |
| 💳 __Purchased credits__ | Unaffected by the monthly reset — they carry forward as usual |

---

## AI Models Supported

| Provider | Models |
| --- | --- |
| 🟢 __Google Gemini__ | gemini-3-flash |
| 🔵 __OpenAI__ | gpt-5.1, gpt-5-mini |
| 🟣 __DeepSeek__ | deepseek-chat |

### Access Modes

| Mode | Description |
| --- | --- |
| 💰 __Credits Mode__ | Use built-in credits for generation |
| 🔑 __Own API Key__ | Bring your own OpenAI-compatible API key |

---

## Languages

| Language | Code | Status |
| --- | --- | --- |
| 🇬🇧 English | en-US | ✅ Full Support |
| 🇭🇰 繁體中文 | zh-HK | ✅ Full Support (learning notes) |

---

## Tech Stack

| Category | Technology |
| --- | --- |
| ⚡ __Framework__ | Next.js 16 (App Router) |
| ⚛️ __UI Library__ | React 19 |
| 🔷 __Language__ | TypeScript |
| 🎨 __Styling__ | Tailwind CSS v4 + Shadcn UI |
| 🗄️ __Database__ | PostgreSQL 16 + Drizzle ORM |
| 🔐 __Auth__ | NextAuth v5 (Google OAuth, JWT) |
| 🤖 __AI__ | Vercel AI SDK + @ai-sdk/openai |
| 💳 __Payments__ | Stripe |
| 🎭 __Icons__ | Lucide React |
| 🎞️ __Animations__ | Motion (Framer Motion) |
| 🔊 __TTS__ | OpenAI-compatible Speech API |
| 📱 __PWA__ | Serwist (service worker + caching) |
| 📄 __Document Export__ | docx |

---

## Getting Started

### Prerequisites

- Node.js >= 18
- PostgreSQL 16
- Google OAuth credentials
- OpenAI-compatible API key

### Installation

```bash
# Clone the repository
git clone https://github.com/bentwnghk/discussAI.git
cd discussAI

# Install dependencies
npm install

# Copy environment variables
cp .env.example .env.local
# Edit .env.local with your configuration

# Set up the database
npm run db:push

# Start the development server
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) to see the app.

### Tests

```bash
npm test
```

Vitest runs the unit tests that live next to the code they cover. No database server is needed: each test file gets a private PostgreSQL ([PGlite](https://pglite.dev)), and browser code runs in jsdom.

### Docker

```bash
docker compose up --build
```

---

## Project Structure

```
src/
├── proxy.ts                     # Auth proxy (route protection, redirects)
├── app/                        # Next.js App Router
│   ├── manifest.json           # PWA Web App Manifest
│   ├── sw.ts                   # Service worker source (Serwist)
│   ├── (app)/                  # Authenticated routes
│   │   ├── admin/             # Admin dashboard (usage, purchases, sign-ins, practice)
│   │   ├── discuss/            # Main discussion generation page + history detail
│   │   ├── history/            # Session history + detail view
│   │   └── credits/            # Credit purchase page + monthly credits breakdown
│   ├── (auth)/                 # Unauthenticated routes (login, error)
│   ├── listen/                 # Public access code listening page
│   └── api/                    # API route handlers
├── components/
│   ├── pwa-install-prompt.tsx    # PWA install prompt (Android/iOS/Desktop)
│   ├── service-worker-registrar.tsx # Service worker registration
│   ├── providers.tsx             # Client providers (Session, API Key, Credits, PWA, Toaster)
│   ├── settings-dialog.tsx       # Settings dialog
│   ├── sign-in.tsx               # Sign-in component
│   ├── join/                   # The /join/[code] join card
│   ├── discuss/                # Core discussion feature components
│   │   ├── audio-player.tsx    # Audio playback with transcript sync
│   │   ├── file-upload.tsx     # File upload (PDF, DOCX, images)
│   │   ├── learning-notes.tsx  # Learning notes display
│   │   └── transcript-display.tsx # Dialogue transcript renderer
│   ├── landing/                # Landing/marketing page
│   ├── layout/                 # Header, footer
│   ├── admin/                 # Staff dashboard tabs (schools, classes, users, usage, practice, …)
│   └── ui/                     # Shadcn UI primitives
├── hooks/                      # React Context hooks (API key, credits)
├── lib/
│   ├── ai/                     # AI dialogue generation + prompts + schemas
│   ├── audio-ttl.ts            # Audio TTL configuration
│   ├── db/                     # Drizzle ORM setup + schema + queries (staff.ts, scope.ts, schools.ts, classes.ts)
│   ├── export/                 # DOCX export
│   ├── file-processing/        # PDF, DOCX, image OCR processing
│   ├── worksheet/              # Worksheets, online practice scoring, the practice report
│   ├── pdf-client.ts           # Client-side PDF processing
│   ├── tts/                    # Text-to-speech generation
│   ├── auth.ts                 # NextAuth v5 configuration
│   ├── roles.ts                # The user roles (super-admin/admin/teacher/student)
│   ├── admin.ts                # ADMIN_EMAIL → super-admin resolution
│   ├── api-staff.ts            # Staff API guard: session → role + scope from the database
│   ├── special-access.ts       # SPECIAL_ACCESS_EMAILS matching + monthly grant amount
│   ├── stripe.ts               # Stripe client + plan definitions
│   └── utils.ts                # Utility functions (cn)
└── types/                      # TypeScript types + speaker mappings
```

---

## API Routes

| Route | Methods | Purpose |
| --- | --- | --- |
| `/api/generate` | POST | Generate dialogue from topic/file |
| `/api/tts` | POST | Text-to-speech generation |
| `/api/upload-audio` | POST | Upload audio file |
| `/api/audio/[...path]` | GET | Serve audio files (configurable TTL) |
| `/api/history` | GET/POST | List/save discussion sessions |
| `/api/history/[id]` | GET/PATCH/DELETE | Individual session operations |
| `/api/export/docx` | POST | Generate DOCX download |
| `/api/stripe/checkout` | POST | Create Stripe Checkout session |
| `/api/stripe/plans` | GET | List available credit plans |
| `/api/stripe/webhook` | POST | Stripe webhook handler |
| `/api/credits/refund` | POST | Refund credits |
| `/api/user/api-key` | GET/PUT | Manage user API key |
| `/api/user/credits` | GET | Get credit balance (total + monthly portion) |
| `/api/user/purchases` | GET | Get purchase history |
| `/api/admin/discussions` | GET | In-scope discussions for the Usage tab (staff; teachers get no cost figures) |
| `/api/admin/discussions/[id]` | GET | One session's full content for the detail dialog (scope-checked) |
| `/api/admin/purchases` | GET | All purchases + monthly credit ledger (super-admin) |
| `/api/admin/sign-ins` | GET | All sign-in logs (super-admin) |
| `/api/admin/practice` | GET | The practice report: in-scope users + every stored worksheet's best scores, XP and paused runs |
| `/api/admin/schools` | GET/POST | List or create schools (super-admin) |
| `/api/admin/schools/[id]` | PATCH/DELETE | Rename, set domains or the monthly credit grant; delete (super-admin) |
| `/api/admin/users` | GET | The Users tab's rows (super-admin, admin) |
| `/api/admin/users/[id]` | PATCH | Change role, school or banned flag |
| `/api/admin/users/[id]/classes` | PUT | Set the student's classes |
| `/api/admin/classes` | GET/POST | List in-scope classes / create one |
| `/api/admin/classes/[id]` | GET/PATCH/DELETE | Class detail, edit, delete |
| `/api/admin/classes/[id]/members` | GET/POST/DELETE | List, add, remove students |
| `/api/admin/classes/[id]/available-students` | GET | Students of the class's school not in it yet |
| `/api/admin/classes/[id]/join-code` | POST | Reset the join code |
| `/api/classes/join` | GET/POST | The `/join/[code]` link: preview and join |
| `/api/public/session` | GET | Get session by access code (public) |
| `/api/public/audio` | GET | Serve audio by access code (public) |
| `/api/cron/cleanup-audio` | POST | Cleanup expired audio files and ended sign-in sessions |

---

## Environment Variables

See [`.env.example`](.env.example) for the full list. Key variables:

| Variable | Description |
| --- | --- |
| `OPENAI_API_KEY` | AI provider API key |
| `OPENAI_BASE_URL` | OpenAI-compatible endpoint URL |
| `OPENAI_MODEL_NORMAL` | Model for standard discussions |
| `OPENAI_MODEL_DEEP` | Model for deeper analysis |
| `FALLBACK_MODEL` | Last-resort model when a purpose-specific model env var is unset (default: `gpt-4.1-mini`) |
| `DATABASE_URL` | PostgreSQL connection string |
| `AUTH_GOOGLE_ID` / `AUTH_GOOGLE_SECRET` | Google OAuth credentials |
| `SESSION_MAX_AGE` | Session maximum lifetime in seconds, counted from sign-in (default: 259200 = 3 days) |
| `MAX_CONCURRENT_SESSIONS` | Sessions a user may have open at once; older ones end on a new sign-in (default: 3, `0` = unlimited) |
| `SESSION_IDLE_TIMEOUT_MINUTES` | Minutes of inactivity before the browser signs the user out (default: 30, `0` = disabled) |
| `STRIPE_SECRET_KEY` | Stripe API key |
| `STRIPE_PUBLISHABLE_KEY` | Stripe publishable key |
| `STRIPE_WEBHOOK_SECRET` | Stripe webhook signing secret |
| `AUDIO_TTL_DAYS` | Audio file retention period (default: 365) |
| `CRON_SECRET` | Secret for cron job endpoints |
| `ADMIN_EMAIL` | Comma-separated super-admin email addresses |
| `SPECIAL_ACCESS_EMAILS` | Comma-separated emails/domains granted monthly credits (optional; a school's own `monthlyCredits` is the alternative and the larger of the two applies) |
| `SPECIAL_MONTHLY_CREDITS` | Credits granted monthly to those users; `0` disables (default: 0) |
| `NEXTAUTH_URL` | App URL for auth callbacks |

---

## License

MIT License - Free for personal use.

---

## Acknowledgments

- Shadcn UI for beautiful components
- Vercel AI SDK for AI integration
- Drizzle ORM for type-safe database access
- All the amazing open-source libraries that make this possible
