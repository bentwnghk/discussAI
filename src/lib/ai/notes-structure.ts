export type NoteItemKind = "bullet" | "example" | "zh" | "text";

export interface NoteItem {
  kind: NoteItemKind;
  level: number;
  html: string;
}

export interface NoteGroup {
  title: string | null;
  items: NoteItem[];
}

const BLOCK_HTML_RE = /<\s*\/?\s*(ul|ol|li|p|div|h[1-6]|table|tr|td|th)\b/i;
const HEADING_RE = /^<(strong|b)>([\s\S]*?)<\/\1>([\s\S]*)$/i;
const BULLET_RE = /^(?:•|·|[-–—*])\s*/;
const NUMBER_RE = /^\d{1,2}[.)]\s*/;
const LEADING_WS_RE = /^(?:\s|&nbsp;|\u00a0)+/;
const CJK_RE = /[\u3400-\u9fff\uf900-\ufaff]/g;
const LATIN_RE = /[A-Za-z]/g;

function plain(html: string): string {
  return html
    .replace(/<[^>]+>/g, "")
    .replace(/&nbsp;/g, " ")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/\s+/g, " ")
    .trim();
}

function emRatio(html: string): number {
  const total = plain(html).length;
  if (total === 0) return 0;
  let emLen = 0;
  for (const m of html.matchAll(/<(em|i)>([\s\S]*?)<\/\1>/gi)) {
    emLen += plain(m[2]).length;
  }
  return emLen / total;
}

function classify(html: string, level: number, isBullet: boolean): NoteItem {
  if (emRatio(html) >= 0.8) return { kind: "example", level, html };
  const text = plain(html);
  const cjk = text.match(CJK_RE)?.length ?? 0;
  const latin = text.match(LATIN_RE)?.length ?? 0;
  if (!isBullet && cjk > latin) return { kind: "zh", level, html };
  return { kind: isBullet ? "bullet" : "text", level, html };
}

/**
 * Turns the flat <br>-separated notes HTML into titled groups of typed items
 * (bullets, example phrases, Chinese explanations) so both the UI and the DOCX
 * export can render them visually. Returns null when the HTML uses real block
 * markup or has no recognisable structure, so callers can fall back to the
 * raw rendering.
 */
export function parseNotesStructure(html: string): NoteGroup[] | null {
  if (!html || BLOCK_HTML_RE.test(html)) return null;

  const groups: NoteGroup[] = [];
  let current: NoteGroup | null = null;
  const ensureGroup = (): NoteGroup => {
    if (!current) {
      current = { title: null, items: [] };
      groups.push(current);
    }
    return current;
  };

  for (const rawLine of html.split(/<br\s*\/?>/i)) {
    if (!plain(rawLine)) continue;

    const ws = rawLine.match(LEADING_WS_RE)?.[0] ?? "";
    const nbsp = (ws.match(/&nbsp;|\u00a0/g) ?? []).length;
    let level = Math.floor(nbsp / 4);
    let line = rawLine.slice(ws.length).trim();

    const heading = level === 0 ? line.match(HEADING_RE) : null;
    if (heading && !BULLET_RE.test(line)) {
      const titleText = plain(heading[2]);
      const total = plain(line).length;
      if (titleText.length <= 140 && titleText.length >= total * 0.3) {
        const title = heading[2].replace(NUMBER_RE, "").trim();
        current = { title, items: [] };
        groups.push(current);
        const rest = heading[3].replace(/^[\s:：\-–—]+/, "").trim();
        if (plain(rest)) current.items.push(classify(rest, 0, false));
        continue;
      }
    }

    const plainStart = plain(line);
    let isBullet = false;
    if (BULLET_RE.test(plainStart)) {
      const dash = /^[-–—*]/.test(plainStart);
      line = line.replace(BULLET_RE, "").trim();
      isBullet = true;
      const hasParent = (current as NoteGroup | null)?.items.some(
        (i) => i.kind === "bullet" && i.level === 0
      );
      if (dash && level === 0 && hasParent) level = 1;
    } else if (NUMBER_RE.test(plainStart) && /^\d/.test(line)) {
      line = line.replace(NUMBER_RE, "").trim();
      isBullet = true;
    }

    if (!plain(line)) continue;
    ensureGroup().items.push(classify(line, Math.min(level, 3), isBullet));
  }

  const nonEmpty = groups.filter((g) => g.title || g.items.length > 0);
  return nonEmpty.length > 0 ? nonEmpty : null;
}
