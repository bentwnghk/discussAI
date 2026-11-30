/**
 * Adds a "play audio" button to the English / Usage Example cells of the
 * Language 語言學習 table.
 *
 * This is a string transform on purpose. The notes are rendered with
 * `dangerouslySetInnerHTML`, and React re-applies that markup on every
 * re-render of the notes (the `__html` object is new each time). Anything
 * appended to the DOM after rendering is wiped by the next re-render, so the
 * buttons have to be part of the markup itself. Running it on the string also
 * gives identical server and client output, with no flash after hydration.
 *
 * It tolerates the usual LLM markup quirks the same way browsers do: optional
 * `<thead>/<tbody>`, attributes on cells, upper-case tags, missing `</td>` or
 * `</tr>`. Only well-formed `<button>…</button>` markup is ever inserted at a
 * tag boundary, so odd input can at worst leave a cell without a button.
 */

const SPEAKER_ICON =
  '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M11 4.702a.705.705 0 0 0-1.203-.498L6.413 7.587A1.4 1.4 0 0 1 5.416 8H3a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2.416a1.4 1.4 0 0 1 .997.413l3.383 3.384A.705.705 0 0 0 11 19.298z"/><path d="M16 9a5 5 0 0 1 0 6"/><path d="M19.364 18.364a9 9 0 0 0 0-12.728"/></svg>';

const SPEAK_BUTTON_HTML = `<button type="button" data-speak="true" class="ml-1.5 inline-flex align-middle rounded-full p-1 text-purple-600 transition-colors hover:bg-purple-100 dark:text-purple-300 dark:hover:bg-purple-500/20" aria-label="Play audio" title="Play audio">${SPEAKER_ICON}</button>`;

const TABLE_RE = /<table[\s/>]/i;
/** HTML comments, or a tag (capturing the closing slash, if any, and the tag name). */
const TOKEN_RE = /<!--[\s\S]*?(?:-->|$)|<(\/?)([a-zA-Z][a-zA-Z0-9-]*)[^>]*>/g;
const TAG_RE = /<[^>]*>/g;

/** Tags that open or close a table, a row or a cell. Everything else is cell content. */
const STRUCTURAL_TAGS = new Set([
  "table",
  "tr",
  "td",
  "th",
  "thead",
  "tbody",
  "tfoot",
  "caption",
  "colgroup",
]);

/** Column headers worth hearing aloud. They may carry extra text ("English 英文"). */
function isSpeakColumn(header: string): boolean {
  if (/[\u4e00-\u9fff]/.test(header.replace(/英文|例句|用法例句|用法/g, ""))) return false;
  return /\benglish\b|\busage\b|\bexample\b|英文|例句/i.test(header);
}

/** Visible text of an HTML fragment: tags stripped, whitespace collapsed. */
function plainText(fragment: string): string {
  return fragment
    .replace(TAG_RE, " ")
    .replace(/&nbsp;/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
}

interface OpenCell {
  /** Position of the cell within its row (0-based, counting both th and td). */
  index: number;
  /** Offset in the source where the cell's content starts. */
  start: number;
}

export function addSpeakButtons(html: string): string {
  if (!TABLE_RE.test(html)) return html;

  let out = "";
  /** Offset in `html` up to which `out` has been filled. */
  let copied = 0;
  let inTable = false;
  /** Depth of tables nested inside a cell: their rows and cells are cell content. */
  let nested = 0;
  /** -1 until the first row starts. Row 0 is the header row. */
  let rowIndex = -1;
  let cellIndex = 0;
  let cell: OpenCell | null = null;
  let headerTexts: string[] = [];
  let speakCols: number[] = [];

  /** Closes the open cell at `end`, adding the button there when the cell is due one. */
  const closeCell = (end: number) => {
    if (!cell) return;
    const text = plainText(html.slice(cell.start, end));
    if (rowIndex === 0) {
      headerTexts[cell.index] = text;
    } else if (nested === 0 && text && speakCols.includes(cell.index)) {
      out += html.slice(copied, end) + SPEAK_BUTTON_HTML;
      copied = end;
    }
    cell = null;
  };

  /** Once the header row is known, decides which columns get a button. */
  const closeRow = () => {
    if (rowIndex !== 0) return;
    speakCols = headerTexts.flatMap((text, i) =>
      text !== undefined && isSpeakColumn(text) ? [i] : []
    );
    // Fallback to the prompted layout: English | 中文 | Usage Example.
    if (speakCols.length === 0 && headerTexts.filter((t) => t !== undefined).length >= 3) {
      speakCols = [0, 2];
    }
  };

  for (const match of html.matchAll(TOKEN_RE)) {
    const [token, slash, rawName] = match;
    if (token.startsWith("<!--")) continue;
    const name = rawName.toLowerCase();
    if (!STRUCTURAL_TAGS.has(name)) continue;
    const start = match.index;
    const end = start + token.length;

    if (!inTable) {
      if (!slash && name === "table") {
        inTable = true;
        nested = 0;
        rowIndex = -1;
        cell = null;
        headerTexts = [];
        speakCols = [];
      }
      continue;
    }

    if (name === "table") {
      if (slash) {
        if (nested > 0) {
          nested--;
          continue;
        }
        closeCell(start);
        inTable = false;
      } else {
        nested++;
      }
      continue;
    }
    if (nested > 0) continue;

    if (name === "tr") {
      closeCell(start);
      closeRow();
      if (!slash) {
        rowIndex++;
        cellIndex = 0;
      }
      continue;
    }
    if (name === "td" || name === "th") {
      closeCell(start);
      if (!slash) {
        // Cells outside any <tr> still form the header row in a browser.
        if (rowIndex === -1) rowIndex = 0;
        cell = { index: cellIndex++, start: end };
      }
      continue;
    }
    // thead / tbody / tfoot / caption / colgroup implicitly close an open cell.
    closeCell(start);
  }
  closeCell(html.length);

  return copied === 0 ? html : out + html.slice(copied);
}
