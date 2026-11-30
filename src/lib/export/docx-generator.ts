import {
  Document,
  Paragraph,
  TextRun,
  HeadingLevel,
  Packer,
  Table,
  TableRow,
  TableCell,
  TableLayoutType,
  WidthType,
  AlignmentType,
  ShadingType,
  LevelFormat,
  BorderStyle,
  ImageRun,
} from "docx";
import * as cheerio from "cheerio";
import type { Element as DomElement, Text as DomText } from "domhandler";
import type { DialogueItem, LearningNotes, Speaker } from "@/types";
import { normalizeLearningNotes } from "@/lib/ai/notes-formatter";
import { parseNotesStructure } from "@/lib/ai/notes-structure";
import QRCode from "qrcode";

const SPEAKER_BG_COLORS: Record<Speaker, string> = {
  "Candidate A": "EFF6FF",
  "Candidate B": "FEFCE8",
  "Candidate C": "F0FDF4",
  "Candidate D": "FDF2F8",
};

const SPEAKER_BORDER_COLORS: Record<Speaker, string> = {
  "Candidate A": "60A5FA",
  "Candidate B": "FACC15",
  "Candidate C": "4ADE80",
  "Candidate D": "F472B6",
};

const ORDERED_NUMBERING_REF = "ordered-list";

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
  return new Paragraph({
    children: [new TextRun({ text, size: 22 })],
    indent: indent > 0 ? { left: indent * 360 } : undefined,
    spacing: { after: 120 },
  });
}

function buildTranscriptParagraphs(items: DialogueItem[], qrBuffer?: Buffer | null, accessCode?: string | null, sessionType?: string): (Paragraph | Table)[] {
  const elements: (Paragraph | Table)[] = [];

  const transcriptHeading = sessionType === "response" ? "📄 Transcript 逐字稿" : "📄 Transcript 逐字稿";

  if (qrBuffer) {
    elements.push(
      new Table({
        rows: [
          new TableRow({
            children: [
              new TableCell({
                children: [
                  new Paragraph({
                    text: transcriptHeading,
                    heading: HeadingLevel.HEADING_1,
                  }),
                ],
                borders: {
                  top: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
                  bottom: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
                  left: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
                  right: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
                },
                verticalAlign: "center",
              }),
              new TableCell({
                children: [
                  new Paragraph({
                    children: [
                      new ImageRun({
                        data: qrBuffer,
                        transformation: { width: 100, height: 100 },
                        type: "png",
                      }),
                    ],
                    alignment: AlignmentType.RIGHT,
                  }),
                  ...(accessCode
                    ? [
                        new Paragraph({
                          children: [
                            new TextRun({
                              text: "Scan to listen 🔗",
                              size: 14,
                              color: "999999",
                            }),
                          ],
                          alignment: AlignmentType.RIGHT,
                          spacing: { before: 40 },
                        }),
                        new Paragraph({
                          children: [
                            new TextRun({
                              text: `Access Code: ${accessCode}`,
                              bold: true,
                              size: 16,
                              color: "666666",
                            }),
                          ],
                          alignment: AlignmentType.RIGHT,
                        }),
                      ]
                    : []),
                ],
                borders: {
                  top: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
                  bottom: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
                  left: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
                  right: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
                },
                verticalAlign: "bottom",
              }),
            ],
          }),
        ],
        width: { size: 100, type: WidthType.PERCENTAGE },
      })
    );
  } else {
    elements.push(
      new Paragraph({
        text: transcriptHeading,
        heading: HeadingLevel.HEADING_1,
      })
    );
  }

  elements.push(new Paragraph({ text: "" }));

  for (const item of items) {
    if (sessionType === "response") {
      elements.push(
        new Paragraph({
          children: [new TextRun({ text: item.text, size: 22 })],
          spacing: { after: 160 },
        })
      );
    } else {
      const bgColor =
        SPEAKER_BG_COLORS[item.speaker as Speaker] || "FFFFFF";
      const borderColor =
        SPEAKER_BORDER_COLORS[item.speaker as Speaker] || "000000";

      elements.push(
        new Table({
          rows: [
            new TableRow({
              children: [
                new TableCell({
                  children: [
                    new Paragraph({
                      children: [
                        new TextRun({
                          text: `${item.speaker}:`,
                          bold: true,
                          size: 22,
                        }),
                      ],
                      spacing: { after: 60 },
                    }),
                    new Paragraph({
                      children: [new TextRun({ text: item.text, size: 22 })],
                      spacing: { after: 0 },
                    }),
                  ],
                  shading: { type: ShadingType.CLEAR, fill: bgColor },
                  borders: {
                    left: {
                      style: BorderStyle.SINGLE,
                      size: 24,
                      color: borderColor,
                    },
                    top: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
                    bottom: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
                    right: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
                  },
                  margins: {
                    top: 120,
                    bottom: 120,
                    left: 140,
                    right: 140,
                  },
                }),
              ],
            }),
          ],
          width: { size: 100, type: WidthType.PERCENTAGE },
        })
      );
    }

    elements.push(
      new Paragraph({ text: "", spacing: { after: 100 } })
    );
  }

  return elements;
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
      if (finalText) runs.push(new TextRun({ text: finalText, size: 22 }));
    } else if (item.kind === "text") {
      // Subsequent text runs: normalize &nbsp; but keep all spacing
      const text = item.raw.replace(/\u00a0/g, " ");
      if (text) runs.push(new TextRun({ text, size: 22 }));
    } else if (item.kind === "bold") {
      if (item.text) runs.push(new TextRun({ text: item.text, bold: true, size: 22 }));
    } else if (item.kind === "italic") {
      if (item.text)
        runs.push(new TextRun({ text: item.text, italics: true, size: 22 }));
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
function buildSectionContent(html: string): (Paragraph | Table)[] {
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
        rows.each((_, row) => {
          const cells = $(row).find("th, td");
          const isHeader = $(row).find("th").length > 0;
          const docCells: TableCell[] = [];
          cells.each((_, cell) => {
            const cellText = $(cell).text().trim();
            docCells.push(
              new TableCell({
                children: [
                  new Paragraph({
                    children: [
                      new TextRun({ text: cellText, bold: isHeader, size: 22 }),
                    ],
                  }),
                ],
              })
            );
          });
          if (docCells.length > 0)
            docRows.push(new TableRow({ children: docCells }));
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
          result.push(new Paragraph({ text: "" }));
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
                  children: [new TextRun({ text: directText, size: 22 })],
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
                  children: [new TextRun({ text: directText, size: 22 })],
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
                        children: [new TextRun({ text: nestedText, size: 22 })],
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
            if (text) children.push(new TextRun({ text, size: 22 }));
          } else if (child.type === "tag") {
            const childTag = (
              child as DomElement
            ).tagName?.toLowerCase();
            const text = $(child).text().trim();
            if (!text) return;
            if (childTag === "strong" || childTag === "b")
              children.push(new TextRun({ text, bold: true, size: 22 }));
            else if (childTag === "em" || childTag === "i")
              children.push(new TextRun({ text, italics: true, size: 22 }));
            else children.push(new TextRun({ text, size: 22 }));
          }
        });
        if (children.length > 0)
          result.push(new Paragraph({ children, spacing: { after: 120 } }));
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
          new TextRun({ text, size, color: opts.color, bold: bold || opts.bold, italics: italics || opts.italics })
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

const NO_BORDER = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };

interface NotesTheme {
  accent: string;
  bg: string;
  exampleBg: string;
}

const IDEAS_THEME: NotesTheme = { accent: "4F46E5", bg: "EEF2FF", exampleBg: "FFFFFF" };
const STRATEGIES_THEME: NotesTheme = { accent: "DB2777", bg: "FDF2F8", exampleBg: "FFFFFF" };

function buildVisualNotes(html: string, theme: NotesTheme): (Paragraph | Table)[] {
  const groups = parseNotesStructure(html);
  if (!groups) return buildSectionContent(html);

  const out: (Paragraph | Table)[] = [];
  groups.forEach((group, gi) => {
    const cellChildren: Paragraph[] = [];

    if (group.title) {
      cellChildren.push(
        new Paragraph({
          children: [
            new TextRun({ text: `${gi + 1}  `, bold: true, size: 28, color: theme.accent }),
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
            children: [new TextRun({ text: "“ ", size: 22, bold: true, color: theme.accent }), ...htmlToRuns(item.html, { size: 22, italics: false, bold: true })],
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
            children: htmlToRuns(item.html, { size: 22 }),
            bullet: { level: Math.min(item.level, 8) },
            spacing: { after: 80 },
          })
        );
      } else {
        cellChildren.push(
          new Paragraph({
            children: htmlToRuns(item.html, { size: 22 }),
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
    out.push(new Paragraph({ text: "", spacing: { after: 120 } }));
  });

  return out;
}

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

  const doc = new Document({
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
        children: [
          new Paragraph({
            text: title,
            heading: HeadingLevel.TITLE,
            alignment: AlignmentType.CENTER,
          }),
          new Paragraph({
            children: [
              new TextRun({
                text: `Generated by Mr.🆖 DiscussAI on ${new Date().toLocaleString("en-HK", { timeZone: "Asia/Hong_Kong" })}`,
                size: 20,
                color: "666666",
              }),
            ],
            alignment: AlignmentType.CENTER,
          }),
          new Paragraph({ text: "" }),
          ...(taskText
            ? [
                new Paragraph({
                  text: "📌 Task 任務",
                  heading: HeadingLevel.HEADING_1,
                }),
                new Paragraph({ text: "" }),
                new Table({
                  rows: [
                    new TableRow({
                      children: [
                        new TableCell({
                          children: taskText
                            .split("\n")
                            .map(
                              (line) =>
                                new Paragraph({
                                  children: [new TextRun({ text: line || " ", size: 22 })],
                                  spacing: { after: 60 },
                                })
                            ),
                          borders: {
                            top: { style: BorderStyle.SINGLE, size: 1, color: "999999" },
                            bottom: { style: BorderStyle.SINGLE, size: 1, color: "999999" },
                            left: { style: BorderStyle.SINGLE, size: 1, color: "999999" },
                            right: { style: BorderStyle.SINGLE, size: 1, color: "999999" },
                          },
                          margins: {
                            top: 100,
                            bottom: 100,
                            left: 140,
                            right: 140,
                          },
                        }),
                      ],
                    }),
                  ],
                  width: { size: 100, type: WidthType.PERCENTAGE },
                }),
                new Paragraph({ text: "" }),
              ]
            : []),
          new Paragraph({
            children: [],
            pageBreakBefore: true,
          }),
          ...buildTranscriptParagraphs(items, qrBuffer, accessCode, sessionType),
          new Paragraph({
            children: [],
            pageBreakBefore: true,
          }),
          new Paragraph({
            text: "📚 Study Notes 學習筆記",
            heading: HeadingLevel.HEADING_1,
          }),
          new Paragraph({ text: "" }),
          new Paragraph({
            text: sessionType === "response" ? "💡 Ideas 內容要點" : "💡 Ideas 內容要點",
            heading: HeadingLevel.HEADING_2,
          }),
          ...buildVisualNotes(normalizedNotes.ideas, IDEAS_THEME),
          new Paragraph({ text: "" }),
          new Paragraph({
            text: "📖 Language 語言學習",
            heading: HeadingLevel.HEADING_2,
          }),
          ...buildSectionContent(normalizedNotes.language),
          new Paragraph({ text: "" }),
          new Paragraph({
            text: sessionType === "response" ? "💬 Communication Strategies 溝通策略" : "💬 Communication Strategies 溝通策略",
            heading: HeadingLevel.HEADING_2,
          }),
          ...buildVisualNotes(normalizedNotes.communication_strategies, STRATEGIES_THEME),
        ],
      },
    ],
  });

  return Packer.toBuffer(doc);
}
