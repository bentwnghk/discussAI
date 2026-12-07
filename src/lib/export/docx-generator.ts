import {
  AlignmentType,
  BorderStyle,
  Document,
  Footer,
  Header,
  HeadingLevel,
  ImageRun,
  LeaderType,
  LevelFormat,
  type IParagraphOptions as ParagraphOptions,
  LineRuleType,
  Packer,
  PageNumber,
  Paragraph,
  ShadingType,
  Table,
  TableCell,
  TableLayoutType,
  TableRow,
  TabStopType,
  TextRun,
  VerticalAlign,
  WidthType,
} from "docx";
import * as cheerio from "cheerio";
import type { Element as DomElement, Text as DomText } from "domhandler";
import type { DialogueItem, LearningNotes } from "@/types";
import { normalizeLearningNotes } from "@/lib/ai/notes-formatter";
import { parseNotesStructure } from "@/lib/ai/notes-structure";
import QRCode from "qrcode";

// ─── Design system (mirrors worksheet-docx.ts) ───────────────────────────────

const PAGE_WIDTH = 11906;
const PAGE_HEIGHT = 16838;
const MARGIN = 1134;
const CONTENT_WIDTH = PAGE_WIDTH - MARGIN * 2;

const FONT = { ascii: "Arial", hAnsi: "Arial", cs: "Arial", eastAsia: "Microsoft JhengHei" };
const INK = "1F2937";
const MUTED = "6B7280";

/** Section accents — one per part of the document, matching the app's tab colours. */
const ACCENT = {
  transcript: "0284C7", // sky    — the Transcript tab
  task: "D97706", // amber  — the Task tab
  ideas: "4F46E5", // indigo — the Ideas tab
  language: "7C3AED", // purple — the Language tab
  strategies: "DB2777", // pink   — the Strategies tab
};

/** Speaker cards, the original pastel fills with a bright left bar. */
const SPEAKER_BG_COLORS: Record<DialogueItem["speaker"], string> = {
  "Candidate A": "EFF6FF",
  "Candidate B": "FEFCE8",
  "Candidate C": "F0FDF4",
  "Candidate D": "FDF2F8",
  Speaker: "EEF2FF",
};

const SPEAKER_BORDER_COLORS: Record<DialogueItem["speaker"], string> = {
  "Candidate A": "60A5FA",
  "Candidate B": "FACC15",
  "Candidate C": "4ADE80",
  "Candidate D": "F472B6",
  Speaker: "818CF8",
};

const ZEBRA = "F9FAFB";
const THIN = { style: BorderStyle.SINGLE, size: 4, color: "D1D5DB" };
const NO_BORDER = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const NO_BORDERS = { top: NO_BORDER, bottom: NO_BORDER, left: NO_BORDER, right: NO_BORDER };

const ORDERED_NUMBERING_REF = "ordered-list";

interface NotesTheme {
  accent: string;
  bg: string;
  exampleBg: string;
}

const IDEAS_THEME: NotesTheme = { accent: ACCENT.ideas, bg: "EEF2FF", exampleBg: "FFFFFF" };
const STRATEGIES_THEME: NotesTheme = { accent: ACCENT.strategies, bg: "FDF2F8", exampleBg: "FFFFFF" };

// ─── Small builders ──────────────────────────────────────────────────────────

function run(
  text: string,
  opts: {
    bold?: boolean;
    italics?: boolean;
    size?: number;
    color?: string;
    /** Background fill painted behind this run (shows through glyph counters). */
    shadingFill?: string;
  } = {}
) {
  return new TextRun({
    text,
    font: FONT,
    size: opts.size ?? 22,
    bold: opts.bold,
    italics: opts.italics,
    color: opts.color ?? INK,
    shading: opts.shadingFill
      ? { type: ShadingType.CLEAR, fill: opts.shadingFill }
      : undefined,
  });
}

function para(children: TextRun[], opts: Omit<ParagraphOptions, "children"> = {}) {
  return new Paragraph({ ...opts, children });
}

function spacer(after = 120) {
  return new Paragraph({ children: [], spacing: { after } });
}

/**
 * Main section heading: accent number + English + Chinese, a right-aligned
 * note, and an accent rule underneath — the notes equivalent of the
 * worksheet's exerciseHeading.
 */
function sectionHeading(opts: {
  number?: number;
  english: string;
  chinese: string;
  accent: string;
  right?: string;
}): Paragraph {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    keepNext: true,
    spacing: { before: 120, after: 160 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 12, color: opts.accent, space: 4 } },
    tabStops: [{ type: TabStopType.RIGHT, position: CONTENT_WIDTH }],
    children: [
      ...(opts.number !== undefined
        ? [run(`${opts.number}  `, { bold: true, size: 30, color: opts.accent })]
        : []),
      run(`${opts.english} `, { bold: true, size: 30 }),
      run(opts.chinese, { bold: true, size: 24, color: MUTED }),
      ...(opts.right
        ? [run("\t"), run(opts.right, { size: 20, color: MUTED })]
        : []),
    ],
  });
}

/** Notes sub-section heading: accent English + muted Chinese, thin accent rule. */
function subHeading(english: string, chinese: string, accent: string): Paragraph {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    keepNext: true,
    spacing: { before: 300, after: 140 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: accent, space: 4 } },
    children: [
      run(`${english} `, { bold: true, size: 26, color: accent }),
      run(chinese, { bold: true, size: 22, color: MUTED }),
    ],
  });
}

/** Tinted card with a left accent bar — the worksheet's instruction box. */
function accentCard(
  accent: string,
  bg: string,
  label: string,
  lines: Paragraph[]
): Table {
  return new Table({
    width: { size: CONTENT_WIDTH, type: WidthType.DXA },
    columnWidths: [CONTENT_WIDTH],
    layout: TableLayoutType.FIXED,
    rows: [
      new TableRow({
        cantSplit: true,
        children: [
          new TableCell({
            width: { size: CONTENT_WIDTH, type: WidthType.DXA },
            shading: { fill: bg, type: ShadingType.CLEAR, color: "auto" },
            margins: { top: 120, bottom: 120, left: 180, right: 180 },
            borders: {
              top: NO_BORDER,
              bottom: NO_BORDER,
              right: NO_BORDER,
              left: { style: BorderStyle.SINGLE, size: 24, color: accent },
            },
            children: [
              para([run(label, { bold: true, size: 20, color: accent })], {
                spacing: { after: 80 },
              }),
              ...lines,
            ],
          }),
        ],
      }),
    ],
  });
}

/** The worksheet's fill-in line for the student's details. */
function nameLine(): Paragraph {
  return new Paragraph({
    spacing: { before: 120, after: 80 },
    tabStops: [
      { type: TabStopType.LEFT, position: 3900, leader: LeaderType.UNDERSCORE },
      { type: TabStopType.LEFT, position: 5900, leader: LeaderType.UNDERSCORE },
      { type: TabStopType.LEFT, position: 7500, leader: LeaderType.UNDERSCORE },
      { type: TabStopType.LEFT, position: CONTENT_WIDTH, leader: LeaderType.UNDERSCORE },
    ],
    children: [
      run("Name: ", { size: 21 }),
      run("\t", {}),
      run("  Class: ", { size: 21 }),
      run("\t", {}),
      run("  No.: ", { size: 21 }),
      run("\t", {}),
      run("  Date: ", { size: 21 }),
      run("\t", {}),
    ],
  });
}

function taskCard(taskText: string): Table {
  return accentCard(
    ACCENT.task,
    "FFFBEB",
    "Task 任務",
    taskText
      .split("\n")
      .map((line) =>
        para([run(line || " ", { size: 19 })], { spacing: { after: 60 } })
      )
  );
}

function listenQuickLink(qr: Buffer, code: string, appOrigin?: string): Table {
  return new Table({
    width: { size: CONTENT_WIDTH, type: WidthType.DXA },
    columnWidths: [CONTENT_WIDTH - 1700, 1700],
    layout: TableLayoutType.FIXED,
    rows: [
      new TableRow({
        cantSplit: true,
        children: [
          new TableCell({
            width: { size: CONTENT_WIDTH - 1700, type: WidthType.DXA },
            borders: NO_BORDERS,
            verticalAlign: VerticalAlign.CENTER,
            children: [
              para([run("Listen to the audio", { bold: true, size: 22 })], {
                spacing: { after: 40 },
              }),
              para(
                [
                  run(
                    `Scan the QR code, or go to the Listen page${
                      appOrigin ? ` (${appOrigin}/listen)` : ""
                    } and enter the access code ${code}.`,
                    { size: 19, color: MUTED }
                  ),
                ],
                { spacing: { after: 0 } }
              ),
            ],
          }),
          new TableCell({
            width: { size: 1700, type: WidthType.DXA },
            borders: NO_BORDERS,
            children: [
              new Paragraph({
                alignment: AlignmentType.RIGHT,
                children: [
                  new ImageRun({
                    type: "png",
                    data: qr,
                    transformation: { width: 82, height: 82 },
                    altText: {
                      title: "Listen QR code",
                      description: "QR code to the audio",
                      name: "listen-qr",
                    },
                  }),
                ],
              }),
            ],
          }),
        ],
      }),
    ],
  });
}

function stripHtml(html: string): string {
  return html
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<[^>]+>/g, "")
    .replace(/&nbsp;/g, " ")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#039;/g, "'")
    .trim();
}

function textParagraph(text: string, indent = 0): Paragraph {
  return para([run(text)], {
    indent: indent > 0 ? { left: indent * 360 } : undefined,
    spacing: { after: 120 },
  });
}

// ─── Transcript ──────────────────────────────────────────────────────────────

/** Dingbat negative circled digits — filled circles with a knocked-out number. */
function circledNumber(n: number): string {
  if (n >= 1 && n <= 10) return String.fromCharCode(0x2775 + n); // ❶–❿
  if (n >= 11 && n <= 20) return String.fromCharCode(0x24ea + n - 10); // ⓫–⓴
  return `${n}.`; // plain number beyond the circled range
}

/** One speaker turn: shaded card with a coloured left bar; the turn number
 * opens the speaker line as a uniformly black filled circle whose knocked-out
 * number shows white (a white strip painted behind the glyph) for clear
 * monochrome printing. */
function speakerTurn(item: DialogueItem, index: number): Table {
  const bg = SPEAKER_BG_COLORS[item.speaker] ?? "FFFFFF";
  const borderColor = SPEAKER_BORDER_COLORS[item.speaker] ?? "000000";

  return new Table({
    rows: [
      new TableRow({
        children: [
          new TableCell({
            children: [
              para(
                [
                  run(circledNumber(index + 1), {
                    bold: true,
                    color: "000000",
                    shadingFill: "FFFFFF",
                  }),
                  run(` ${item.speaker}:`, { bold: true }),
                ],
                { spacing: { after: 60, line: 420, lineRule: LineRuleType.AUTO } }
              ),
              para([run(item.text)], {
                spacing: { after: 0, line: 420, lineRule: LineRuleType.AUTO },
              }),
            ],
            shading: { type: ShadingType.CLEAR, fill: bg },
            borders: {
              left: { style: BorderStyle.SINGLE, size: 24, color: borderColor },
              top: NO_BORDER,
              bottom: NO_BORDER,
              right: NO_BORDER,
            },
            margins: { top: 120, bottom: 120, left: 140, right: 140 },
          }),
        ],
      }),
    ],
    width: { size: 100, type: WidthType.PERCENTAGE },
  });
}

function buildTranscript(
  items: DialogueItem[],
  sessionType?: string
): (Paragraph | Table)[] {
  const out: (Paragraph | Table)[] = [
    sectionHeading({
      number: 1,
      english: "Transcript",
      chinese: "逐字稿",
      accent: ACCENT.transcript,
      right: sessionType === "response" ? undefined : `${items.length} turns`,
    }),
    spacer(120),
  ];

  items.forEach((item, i) => {
    if (sessionType === "response") {
      out.push(
        para([run(item.text)], {
          spacing: { after: 160, line: 420, lineRule: LineRuleType.AUTO },
        })
      );
    } else {
      out.push(speakerTurn(item, i));
      out.push(spacer(160));
    }
  });

  return out;
}

// ─── Inline run types for the line-buffer approach ───────────────────────────

type InlineRun =
  | { kind: "text"; raw: string }
  | { kind: "bold"; text: string }
  | { kind: "italic"; text: string };

/**
 * Converts a buffered "line" (inline runs collected between <br> tags) into a
 * single Paragraph, preserving bullet characters, &nbsp; indentation levels,
 * and mixed bold/italic inline formatting exactly as the UI renders them.
 */
function flushLineBuffer(buffer: InlineRun[]): Paragraph | null {
  if (buffer.length === 0) return null;

  let indentLevel = 0;
  let isBullet = false;

  // Find the index of the first text run — it carries indent/bullet info
  const firstTextIdx = buffer.findIndex((item) => item.kind === "text");

  const runs: TextRun[] = [];

  buffer.forEach((item, idx) => {
    if (idx === firstTextIdx) {
      // ── First text run: extract &nbsp; prefix and bullet char ──
      const raw = (item as { kind: "text"; raw: string }).raw;

      // Strip leading regular whitespace (newlines, tabs, regular spaces — but NOT
      // &nbsp;/\u00a0) so that HTML source line-breaks inserted after <br> tags by
      // the AI don't prevent the &nbsp; indentation prefix from being detected.
      const rawNormalized = raw.replace(/^[\n\r\t ]+/, "");

      // Count leading non-breaking spaces (\u00a0, i.e. &nbsp;) for indentation
      const nbspMatch = rawNormalized.match(/^(\u00a0*)/);
      const nbspCount = nbspMatch ? nbspMatch[1].length : 0;
      indentLevel = Math.floor(nbspCount / 4); // 4 &nbsp; = 1 indent level

      const afterNbsp = rawNormalized.slice(nbspCount);
      const isDashBullet =
        afterNbsp.startsWith("- ") ||  // hyphen-minus
        afterNbsp.startsWith("– ") ||  // en-dash (U+2013)
        afterNbsp.startsWith("— ");    // em-dash (U+2014)
      isBullet = afterNbsp.startsWith("•") || isDashBullet;

      // Dash/hyphen-style bullets signal a sub-level item.
      // When the AI omits &nbsp; prefixes (indentLevel stays 0), fall back to
      // level 1 so these items are always indented below •-level bullets.
      if (isDashBullet && indentLevel === 0) {
        indentLevel = 1;
      }

      const afterBullet = isBullet
        ? afterNbsp.replace(/^[•\-–—]\s*/, "")
        : afterNbsp;

      // Normalize remaining &nbsp; → regular space, then trim leading space
      const finalText = afterBullet.replace(/\u00a0/g, " ").trimStart();
      if (finalText) runs.push(run(finalText));
    } else if (item.kind === "text") {
      // Subsequent text runs: normalize &nbsp; but keep all spacing
      const text = item.raw.replace(/\u00a0/g, " ");
      if (text) runs.push(run(text));
    } else if (item.kind === "bold") {
      if (item.text) runs.push(run(item.text, { bold: true }));
    } else if (item.kind === "italic") {
      if (item.text) runs.push(run(item.text, { italics: true }));
    }
  });

  if (runs.length === 0) return null;

  if (isBullet) {
    return new Paragraph({
      children: runs,
      bullet: { level: Math.min(indentLevel, 8) },
    });
  } else if (indentLevel > 0) {
    return new Paragraph({
      children: runs,
      indent: { left: indentLevel * 720 },
      spacing: { after: 120 },
    });
  } else {
    return new Paragraph({
      children: runs,
      spacing: { after: 120 },
    });
  }
}

/**
 * Parse HTML content into DOCX block elements.
 *
 * Strategy for flat <br>-separated HTML (used in Ideas & Communication
 * Strategies sections):
 *   • Inline nodes (text, <strong>, <em>, <b>, <i>) are buffered until a <br>
 *     is encountered, then flushed as ONE paragraph preserving mixed formatting.
 *   • Two or more consecutive <br> tags emit an empty paragraph (blank line).
 *   • Block elements (table, ul, ol, p, hN) flush the buffer first, then are
 *     emitted as standalone block nodes.
 *
 * Tables MUST be direct section children — never nested inside a Paragraph
 * (invalid OOXML that corrupts the file).
 */
function buildSectionContent(html: string, accent: string = ACCENT.language): (Paragraph | Table)[] {
  const result: (Paragraph | Table)[] = [];
  const $ = cheerio.load(html);
  const nodes = (
    $("body").length > 0 ? $("body").contents() : $.root().contents()
  ).toArray();

  let lineBuffer: InlineRun[] = [];
  let consecutiveBrs = 0;

  const flush = () => {
    const para = flushLineBuffer(lineBuffer);
    if (para) result.push(para);
    lineBuffer = [];
  };

  for (const node of nodes) {
    // ── <br> tag ──────────────────────────────────────────────────────────────
    if (
      node.type === "tag" &&
      (node as DomElement).tagName?.toLowerCase() === "br"
    ) {
      if (consecutiveBrs === 0) {
        // First <br> ends the current line
        flush();
      }
      consecutiveBrs++;
      if (consecutiveBrs >= 2) {
        // Two or more consecutive <br> = blank-line separator
        result.push(new Paragraph({ text: "" }));
      }
      continue;
    }

    // ── Text node ─────────────────────────────────────────────────────────────
    if (node.type === "text") {
      const raw = (node as DomText).data || "";
      // Skip pure-whitespace text nodes (no &nbsp;) WITHOUT resetting
      // consecutiveBrs — a bare "\n" between two <br> tags in the HTML source
      // must not break the consecutive-<br> blank-line detection.
      if (!raw.trim() && !raw.includes("\u00a0")) continue;
      // Only non-whitespace text resets the counter
      consecutiveBrs = 0;
      lineBuffer.push({ kind: "text", raw });
      continue;
    }

    // Any non-<br> non-text node resets the consecutive-<br> counter
    consecutiveBrs = 0;

    if (node.type !== "tag") continue;

    const el = $(node as DomElement);
    const tag = (node as DomElement).tagName?.toLowerCase();

    // ── Block elements: flush the inline buffer first ─────────────────────────
    const BLOCK_TAGS = new Set([
      "table", "ul", "ol", "p",
      "h1", "h2", "h3", "h4", "h5", "h6",
      "div", "blockquote",
    ]);

    if (BLOCK_TAGS.has(tag)) {
      flush();
    }

    switch (tag) {
      // ── TABLE ───────────────────────────────────────────────────────────────
      case "table": {
        const rows = el.find("tr");
        if (rows.length === 0) break;

        const docRows: TableRow[] = [];
        let bodyRowIndex = 0;
        rows.each((_, row) => {
          const cells = $(row).find("th, td");
          const isHeader = $(row).find("th").length > 0;
          // Zebra-stripe even body rows, like the notes UI does
          const zebra = !isHeader && bodyRowIndex % 2 === 1;
          if (!isHeader) bodyRowIndex++;

          const docCells: TableCell[] = [];
          cells.each((_, cell) => {
            const cellText = $(cell).text().trim();
            docCells.push(
              new TableCell({
                children: [
                  para(
                    [run(cellText, { bold: isHeader, color: isHeader ? "FFFFFF" : INK })],
                    { spacing: { after: 0 } }
                  ),
                ],
                ...(isHeader
                  ? { shading: { fill: accent, type: ShadingType.CLEAR, color: "auto" } }
                  : zebra
                    ? { shading: { fill: ZEBRA, type: ShadingType.CLEAR, color: "auto" } }
                    : {}),
                margins: { top: 80, bottom: 80, left: 140, right: 140 },
                borders: { top: THIN, bottom: THIN, left: THIN, right: THIN },
              })
            );
          });
          if (docCells.length > 0)
            docRows.push(
              new TableRow({
                children: docCells,
                ...(isHeader ? { tableHeader: true, cantSplit: true } : {}),
              })
            );
        });

        if (docRows.length > 0) {
          // Table MUST be a direct block child — never inside a Paragraph
          result.push(
            new Table({
              rows: docRows,
              width: { size: 100, type: WidthType.PERCENTAGE },
              layout: TableLayoutType.AUTOFIT,
            })
          );
          result.push(spacer(160));
        }
        break;
      }

      // ── UNORDERED LIST ──────────────────────────────────────────────────────
      case "ul": {
        const processUl = (
          ulEl: ReturnType<typeof $>,
          level: number
        ) => {
          ulEl.children("li").each((_, li) => {
            const liEl = $(li);
            // Collect only the direct text of this <li>, excluding nested list text
            let directText = "";
            liEl.contents().each((_, child) => {
              if (child.type === "text") {
                directText += (child as DomText).data ?? "";
              } else if (child.type === "tag") {
                const childTag = (child as DomElement).tagName?.toLowerCase();
                if (childTag !== "ul" && childTag !== "ol") {
                  directText += $(child).text();
                }
              }
            });
            directText = directText.trim();
            if (directText) {
              result.push(
                new Paragraph({
                  children: [run(directText)],
                  bullet: { level: Math.min(level, 8) },
                })
              );
            }
            // Recurse into nested unordered lists
            liEl.children("ul").each((_, nestedUl) => {
              processUl($(nestedUl), level + 1);
            });
          });
        };
        processUl(el, 0);
        break;
      }

      // ── ORDERED LIST ────────────────────────────────────────────────────────
      case "ol": {
        const processOl = (
          olEl: ReturnType<typeof $>,
          level: number
        ) => {
          olEl.children("li").each((_, li) => {
            const liEl = $(li);
            let directText = "";
            liEl.contents().each((_, child) => {
              if (child.type === "text") {
                directText += (child as DomText).data ?? "";
              } else if (child.type === "tag") {
                const childTag = (child as DomElement).tagName?.toLowerCase();
                if (childTag !== "ul" && childTag !== "ol") {
                  directText += $(child).text();
                }
              }
            });
            directText = directText.trim();
            if (directText) {
              result.push(
                new Paragraph({
                  children: [run(directText)],
                  numbering: {
                    reference: ORDERED_NUMBERING_REF,
                    level: Math.min(level, 8),
                  },
                })
              );
            }
            // Recurse into nested ordered lists
            liEl.children("ol").each((_, nestedOl) => {
              processOl($(nestedOl), level + 1);
            });
            // Also handle ul nested inside ol
            liEl.children("ul").each((_, nestedUl) => {
              const nestedEl = $(nestedUl);
              const recurseUl = (
                ulEl: ReturnType<typeof $>,
                ulLevel: number
              ) => {
                ulEl.children("li").each((_, nestedLi) => {
                  const nestedLiEl = $(nestedLi);
                  let nestedText = "";
                  nestedLiEl.contents().each((_, child) => {
                    if (child.type === "text") {
                      nestedText += (child as DomText).data ?? "";
                    } else if (child.type === "tag") {
                      const childTag = (
                        child as DomElement
                      ).tagName?.toLowerCase();
                      if (childTag !== "ul" && childTag !== "ol") {
                        nestedText += $(child).text();
                      }
                    }
                  });
                  nestedText = nestedText.trim();
                  if (nestedText) {
                    result.push(
                      new Paragraph({
                        children: [run(nestedText)],
                        bullet: { level: Math.min(ulLevel, 8) },
                      })
                    );
                  }
                  nestedLiEl
                    .children("ul")
                    .each((_, deepUl) => recurseUl($(deepUl), ulLevel + 1));
                });
              };
              recurseUl(nestedEl, level + 1);
            });
          });
        };
        processOl(el, 0);
        break;
      }

      // ── HEADINGS ────────────────────────────────────────────────────────────
      case "h1":
      case "h2":
      case "h3":
      case "h4":
      case "h5":
      case "h6": {
        const levelMap: Record<string, (typeof HeadingLevel)[keyof typeof HeadingLevel]> = {
          h1: HeadingLevel.HEADING_1,
          h2: HeadingLevel.HEADING_2,
          h3: HeadingLevel.HEADING_3,
          h4: HeadingLevel.HEADING_4,
          h5: HeadingLevel.HEADING_5,
          h6: HeadingLevel.HEADING_6,
        };
        const text = el.text().trim();
        if (text) result.push(new Paragraph({ text, heading: levelMap[tag] }));
        break;
      }

      // ── BLOCK PARAGRAPH ─────────────────────────────────────────────────────
      case "p": {
        const children: TextRun[] = [];
        el.contents().each((_, child) => {
          if (child.type === "text") {
            const text = (child as DomText).data?.trim() || "";
            if (text) children.push(run(text));
          } else if (child.type === "tag") {
            const childTag = (
              child as DomElement
            ).tagName?.toLowerCase();
            const text = $(child).text().trim();
            if (!text) return;
            if (childTag === "strong" || childTag === "b")
              children.push(run(text, { bold: true }));
            else if (childTag === "em" || childTag === "i")
              children.push(run(text, { italics: true }));
            else children.push(run(text));
          }
        });
        if (children.length > 0)
          result.push(para(children, { spacing: { after: 120 } }));
        else {
          const text = el.text().trim();
          if (text) result.push(textParagraph(text));
        }
        break;
      }

      // ── INLINE ELEMENTS — add to current line buffer ─────────────────────────
      case "strong":
      case "b":
        lineBuffer.push({ kind: "bold", text: el.text() });
        break;

      case "em":
      case "i":
        lineBuffer.push({ kind: "italic", text: el.text() });
        break;

      // ── GENERIC FALLBACK ────────────────────────────────────────────────────
      default: {
        const text = el.text().trim();
        if (text) lineBuffer.push({ kind: "text", raw: text });
        break;
      }
    }
  }

  // Flush any remaining buffered inline content after the last node
  flush();

  // Absolute fallback: if nothing was parsed, render as plain text
  if (result.length === 0) {
    const fallbackText = stripHtml(html);
    if (fallbackText) {
      for (const line of fallbackText.split("\n")) {
        const t = line.trim();
        if (t) result.push(textParagraph(t));
      }
    }
  }

  return result;
}

function htmlToRuns(
  html: string,
  opts: { size?: number; color?: string; italics?: boolean; bold?: boolean } = {}
): TextRun[] {
  const size = opts.size ?? 22;
  const $ = cheerio.load(`<div id="r">${html}</div>`);
  const runs: TextRun[] = [];
  const walk = (node: DomElement | DomText, bold: boolean, italics: boolean) => {
    if (node.type === "text") {
      const text = ((node as DomText).data ?? "").replace(/\u00a0/g, " ");
      if (text) {
        runs.push(
          run(text, {
            size,
            color: opts.color,
            bold: bold || opts.bold,
            italics: italics || opts.italics,
          })
        );
      }
      return;
    }
    if (node.type !== "tag") return;
    const tag = (node as DomElement).tagName?.toLowerCase();
    const b = bold || tag === "strong" || tag === "b";
    const i = italics || tag === "em" || tag === "i";
    for (const child of (node as DomElement).children ?? []) {
      walk(child as DomElement | DomText, b, i);
    }
  };
  for (const child of $("#r").contents().toArray()) {
    walk(child as DomElement | DomText, false, false);
  }
  return runs;
}

function buildVisualNotes(html: string, theme: NotesTheme): (Paragraph | Table)[] {
  const groups = parseNotesStructure(html);
  if (!groups) return buildSectionContent(html, theme.accent);

  const out: (Paragraph | Table)[] = [];
  groups.forEach((group, gi) => {
    const cellChildren: Paragraph[] = [];

    if (group.title) {
      cellChildren.push(
        new Paragraph({
          children: [
            run(`${gi + 1}  `, { bold: true, size: 28, color: theme.accent }),
            ...htmlToRuns(group.title, { size: 26, bold: true }),
          ],
          keepNext: true,
          spacing: { after: 100 },
        })
      );
    }

    for (const item of group.items) {
      const left = item.level * 360;
      if (item.kind === "example") {
        cellChildren.push(
          new Paragraph({
            children: [
              run("“ ", { bold: true, color: theme.accent }),
              ...htmlToRuns(item.html, { bold: true }),
            ],
            indent: { left: left + 240 },
            shading: { type: ShadingType.CLEAR, fill: theme.exampleBg },
            border: { left: { style: BorderStyle.SINGLE, size: 18, color: theme.accent, space: 6 } },
            spacing: { before: 40, after: 80 },
          })
        );
      } else if (item.kind === "zh") {
        cellChildren.push(
          new Paragraph({
            children: htmlToRuns(item.html, { size: 21, color: "475569" }),
            indent: { left: left + 240 },
            spacing: { after: 100 },
          })
        );
      } else if (item.kind === "bullet") {
        cellChildren.push(
          new Paragraph({
            children: htmlToRuns(item.html),
            bullet: { level: Math.min(item.level, 8) },
            spacing: { after: 80 },
          })
        );
      } else {
        cellChildren.push(
          new Paragraph({
            children: htmlToRuns(item.html),
            indent: left ? { left } : undefined,
            spacing: { after: 100 },
          })
        );
      }
    }

    if (cellChildren.length === 0) return;

    out.push(
      new Table({
        rows: [
          new TableRow({
            cantSplit: false,
            children: [
              new TableCell({
                children: cellChildren,
                shading: { type: ShadingType.CLEAR, fill: theme.bg },
                borders: {
                  left: { style: BorderStyle.SINGLE, size: 36, color: theme.accent },
                  top: NO_BORDER,
                  bottom: NO_BORDER,
                  right: NO_BORDER,
                },
                margins: { top: 140, bottom: 100, left: 200, right: 200 },
              }),
            ],
          }),
        ],
        width: { size: 100, type: WidthType.PERCENTAGE },
      })
    );
    out.push(spacer(160));
  });

  return out;
}

// ─── Document assembly ───────────────────────────────────────────────────────

export async function generateDocx(
  items: DialogueItem[],
  notes: LearningNotes,
  title: string = "Group Discussion Notes",
  taskText?: string | null,
  accessCode?: string | null,
  appOrigin?: string,
  sessionType?: string
): Promise<Buffer> {
  // Normalize notes to guaranteed HTML (<br> line structure, <strong>/<em>,
  // real <table> markup). Fixes Word exports of sessions whose notes were
  // generated as markdown/plain text (e.g. by reasoning models) — otherwise
  // buildSectionContent renders them as one giant unformatted paragraph.
  const normalizedNotes = normalizeLearningNotes(notes);

  const baseUrl = appOrigin || "";
  const listenUrl = accessCode
    ? `${baseUrl}/listen?code=${encodeURIComponent(accessCode)}`
    : "";

  const qrBuffer = listenUrl
    ? await QRCode.toBuffer(listenUrl, {
        type: "png",
        width: 200,
        margin: 1,
        color: { dark: "000000", light: "FFFFFF" },
      })
    : null;

  const sessionTypeLabel =
    sessionType === "response"
      ? "Individual Response 個人回應"
      : "Group Discussion 小組討論";
  const generatedAt = new Date().toLocaleString("en-HK", {
    timeZone: "Asia/Hong_Kong",
  });

  const front: (Paragraph | Table)[] = [
    para([run("STUDY NOTES · 學習筆記", { bold: true, size: 18, color: ACCENT.ideas })], {
      spacing: { after: 40 },
    }),
    para([run(title, { bold: true, size: 38 })], { spacing: { after: 60 } }),
    para(
      [
        run(sessionTypeLabel, { size: 21, color: MUTED }),
        run(`   |   Generated ${generatedAt}`, { size: 21, color: MUTED }),
      ],
      { spacing: { after: 80 } }
    ),
    new Paragraph({
      spacing: { after: 160 },
      border: { bottom: { style: BorderStyle.SINGLE, size: 18, color: INK, space: 6 } },
      children: [],
    }),
    nameLine(),
    ...(taskText ? [taskCard(taskText), spacer(200)] : []),
    ...(qrBuffer && accessCode
      ? [listenQuickLink(qrBuffer, accessCode, appOrigin), spacer(120)]
      : []),
  ];

  const pageBreak = new Paragraph({
    children: [],
    pageBreakBefore: true,
    spacing: { after: 0 },
  });

  const doc = new Document({
    creator: "Mr.🆖 DiscussAI",
    title: `${title} – Study Notes`,
    styles: {
      default: {
        document: { run: { font: FONT, size: 22, color: INK } },
        heading1: {
          run: { font: FONT, size: 30, bold: true, color: INK },
          paragraph: { spacing: { before: 240, after: 120 } },
        },
        heading2: {
          run: { font: FONT, size: 26, bold: true, color: INK },
          paragraph: { spacing: { before: 240, after: 120 } },
        },
        heading3: {
          run: { font: FONT, size: 24, bold: true, color: INK },
          paragraph: { spacing: { before: 200, after: 100 } },
        },
      },
    },
    numbering: {
      config: [
        {
          reference: ORDERED_NUMBERING_REF,
          levels: [
            {
              level: 0,
              format: LevelFormat.DECIMAL,
              text: "%1.",
              alignment: AlignmentType.LEFT,
              style: {
                paragraph: {
                  indent: { left: 720, hanging: 360 },
                },
                run: { size: 22 },
              },
            },
            {
              level: 1,
              format: LevelFormat.LOWER_LETTER,
              text: "%2.",
              alignment: AlignmentType.LEFT,
              style: {
                paragraph: {
                  indent: { left: 1440, hanging: 360 },
                },
                run: { size: 22 },
              },
            },
            {
              level: 2,
              format: LevelFormat.LOWER_ROMAN,
              text: "%3.",
              alignment: AlignmentType.LEFT,
              style: {
                paragraph: {
                  indent: { left: 2160, hanging: 360 },
                },
                run: { size: 22 },
              },
            },
          ],
        },
      ],
    },
    sections: [
      {
        properties: {
          page: {
            size: { width: PAGE_WIDTH, height: PAGE_HEIGHT },
            margin: {
              top: MARGIN,
              bottom: MARGIN,
              left: MARGIN,
              right: MARGIN,
              header: 500,
              footer: 500,
            },
          },
        },
        headers: {
          default: new Header({
            children: [
              new Paragraph({
                tabStops: [{ type: TabStopType.RIGHT, position: CONTENT_WIDTH }],
                children: [
                  run("Mr.🆖 DiscussAI", { size: 16, color: MUTED }),
                  run("\tStudy Notes", { size: 16, color: MUTED }),
                ],
              }),
            ],
          }),
        },
        footers: {
          default: new Footer({
            children: [
              new Paragraph({
                alignment: AlignmentType.CENTER,
                children: [
                  new TextRun({
                    children: ["Page ", PageNumber.CURRENT, " of ", PageNumber.TOTAL_PAGES],
                    font: FONT,
                    size: 16,
                    color: MUTED,
                  }),
                ],
              }),
            ],
          }),
        },
        children: [
          ...front,
          pageBreak,
          ...buildTranscript(items, sessionType),
          pageBreak,
          sectionHeading({
            number: 2,
            english: "Study Notes",
            chinese: "學習筆記",
            accent: ACCENT.ideas,
          }),
          spacer(120),
          subHeading("Ideas", "內容要點", ACCENT.ideas),
          ...buildVisualNotes(normalizedNotes.ideas, IDEAS_THEME),
          subHeading("Language", "語言學習", ACCENT.language),
          ...buildSectionContent(normalizedNotes.language, ACCENT.language),
          subHeading("Communication Strategies", "溝通策略", ACCENT.strategies),
          ...buildVisualNotes(normalizedNotes.communication_strategies, STRATEGIES_THEME),
        ],
      },
    ],
  });

  return Packer.toBuffer(doc);
}
