import {
  AlignmentType,
  BorderStyle,
  Document,
  Footer,
  Header,
  ImageRun,
  LeaderType,
  LineRuleType,
  Packer,
  type IParagraphOptions as ParagraphOptions,
  PageNumber,
  Paragraph,
  ShadingType,
  Table,
  TableLayoutType,
  TableRow,
  TableCell,
  TabStopType,
  TextRun,
  VerticalAlign,
  WidthType,
} from "docx";
import QRCode from "qrcode";
import { splitAtBlanks } from "@/lib/worksheet/build";
import type {
  ContentLevel,
  DialogueItem,
  Worksheet,
  WorksheetExercise,
  WorksheetSentence,
} from "@/types";

const PAGE_WIDTH = 11906;
const PAGE_HEIGHT = 16838;
const MARGIN = 1134;
const CONTENT_WIDTH = PAGE_WIDTH - MARGIN * 2;

const FONT = { ascii: "Arial", hAnsi: "Arial", cs: "Arial", eastAsia: "Microsoft JhengHei" };
const INK = "1F2937";
const MUTED = "6B7280";
const RULE = "9CA3AF";
const ANSWER = "B91C1C";
const ACCENT: Record<WorksheetExercise, string> = {
  blanks: "2563EB",
  scramble: "7C3AED",
  matching: "DB2777",
};
const ACCENT_BG: Record<WorksheetExercise, string> = {
  blanks: "EFF6FF",
  scramble: "F5F3FF",
  matching: "FDF2F8",
};

const CJK_RE = /[\u3400-\u9fff\uf900-\ufaff]/;
const TRAILING_PARENS_RE = /\s*[（(][^()（）]*[)）]\s*$/;

/**
 * Strategies are printed in English only: drop a trailing Chinese name in
 * brackets from worksheets stored before this was the rule. A parenthetical
 * without Chinese (or a strategy with nothing English left) is kept as is.
 */
function englishStrategy(strategy: string): string {
  const english = strategy.replace(TRAILING_PARENS_RE, "").trim();
  return english && CJK_RE.test(strategy.slice(english.length)) ? english : strategy;
}

const SPEAKER_BG: Record<string, string> = {
  "Candidate A": "DBEAFE",
  "Candidate B": "FEF9C3",
  "Candidate C": "DCFCE7",
  "Candidate D": "FCE7F3",
  Speaker: "E0E7FF",
};

const LEVEL_LABEL: Record<ContentLevel, string> = {
  original: "Original",
  simpler: "Simpler",
  advanced: "Advanced",
};

const EXERCISE_ORDER: WorksheetExercise[] = ["blanks", "scramble", "matching"];

const BLANK = "_".repeat(13);
const NO_BORDER = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const NO_BORDERS = { top: NO_BORDER, bottom: NO_BORDER, left: NO_BORDER, right: NO_BORDER };

export interface WorksheetDocxOptions {
  title: string;
  level: ContentLevel;
  sessionType: string;
  items: DialogueItem[];
  worksheet: Worksheet;
  exercises: WorksheetExercise[];
  /** The teacher's copy has every answer filled in. */
  answers: boolean;
  accessCode?: string | null;
  appOrigin?: string;
}

function run(text: string, opts: { bold?: boolean; italics?: boolean; size?: number; color?: string; underline?: boolean } = {}) {
  return new TextRun({
    text,
    font: FONT,
    size: opts.size ?? 22,
    bold: opts.bold,
    italics: opts.italics,
    color: opts.color ?? INK,
    underline: opts.underline ? {} : undefined,
  });
}

function para(children: TextRun[], opts: Omit<ParagraphOptions, "children"> = {}) {
  return new Paragraph({ ...opts, children });
}

function spacer(after = 120) {
  return new Paragraph({ children: [], spacing: { after } });
}

function exerciseHeading(
  kind: WorksheetExercise,
  number: number,
  english: string,
  chinese: string,
  marks: number,
  answers: boolean
) {
  const accent = ACCENT[kind];
  return new Paragraph({
    keepNext: true,
    spacing: { before: 120, after: 120 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 12, color: accent, space: 4 } },
    tabStops: [{ type: TabStopType.RIGHT, position: CONTENT_WIDTH }],
    children: [
      run(`Exercise ${number}`, { bold: true, size: 30, color: accent }),
      run(`   ${english} `, { bold: true, size: 28 }),
      run(chinese, { bold: true, size: 24, color: MUTED }),
      run("\t", {}),
      run(answers ? `${marks} marks` : `Score: ______ / ${marks}`, { size: 20, color: MUTED }),
    ],
  });
}

function instructionBox(kind: WorksheetExercise, lines: string[]) {
  const accent = ACCENT[kind];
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
            shading: { fill: ACCENT_BG[kind], type: ShadingType.CLEAR, color: "auto" },
            margins: { top: 100, bottom: 100, left: 180, right: 180 },
            borders: {
              top: NO_BORDER,
              bottom: NO_BORDER,
              right: NO_BORDER,
              left: { style: BorderStyle.SINGLE, size: 24, color: accent },
            },
            children: [
              para([run("Instructions", { bold: true, size: 20, color: accent })], {
                spacing: { after: 60 },
              }),
              ...lines.map((line) =>
                para([run(line, { size: 21 })], { spacing: { after: 70 } })
              ),
            ],
          }),
        ],
      }),
    ],
  });
}

/** A text with its blanks: underscores for students, the answers for teachers. */
function textWithBlanks(
  text: string,
  blankIndexes: number[],
  answers: boolean,
  size = 22
): TextRun[] {
  return splitAtBlanks(text, blankIndexes).map((part) =>
    part.blank
      ? answers
        ? run(part.text, { bold: true, color: ANSWER, size, underline: true })
        : run(BLANK, { size, color: INK })
      : run(part.text, { size })
  );
}

function qrQuickLink(
  qr: Buffer,
  code: string,
  level: ContentLevel,
  appOrigin?: string
): Table {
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
                    } and enter the access code ${code}.${
                      level === "original" ? "" : ` Choose the ${LEVEL_LABEL[level]} version.`
                    }`,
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

function countBlanks(worksheet: Worksheet): number {
  return worksheet.blanks.reduce((sum, turn) => sum + turn.length, 0);
}

function countScramble(worksheet: Worksheet): number {
  let marks = 0;
  for (const prompt of worksheet.prompts) {
    for (const idea of prompt.ideas) {
      for (const sentence of idea.sentences) {
        marks += sentence.kind === "translate" ? sentence.blanks.length : 1;
      }
    }
  }
  return marks;
}

function buildBlanksExercise(
  number: number,
  items: DialogueItem[],
  worksheet: Worksheet,
  answers: boolean
): (Paragraph | Table)[] {
  const labelWidth = 1750;
  const textWidth = CONTENT_WIDTH - labelWidth;
  const thin = { style: BorderStyle.SINGLE, size: 4, color: "D1D5DB" };

  const rows = items.map((item, i) => {
    const bg = SPEAKER_BG[item.speaker] ?? "F3F4F6";
    return new TableRow({
      cantSplit: true,
      children: [
        new TableCell({
          width: { size: labelWidth, type: WidthType.DXA },
          shading: { fill: bg, type: ShadingType.CLEAR, color: "auto" },
          margins: { top: 100, bottom: 100, left: 120, right: 120 },
          borders: { top: thin, bottom: thin, left: thin, right: thin },
          children: [
            para([run(`${i + 1}`, { bold: true, size: 26 })], { spacing: { after: 0 } }),
            para([run(item.speaker, { bold: true, size: 18, color: MUTED })], { spacing: { after: 0 } }),
          ],
        }),
        new TableCell({
          width: { size: textWidth, type: WidthType.DXA },
          margins: { top: 100, bottom: 100, left: 160, right: 160 },
          borders: { top: thin, bottom: thin, left: thin, right: thin },
          verticalAlign: VerticalAlign.CENTER,
          children: [
            new Paragraph({
              spacing: { line: 420, lineRule: LineRuleType.AUTO },
              children: textWithBlanks(item.text, worksheet.blanks[i] ?? [], answers),
            }),
          ],
        }),
      ],
    });
  });

  return [
    exerciseHeading(
      "blanks",
      number,
      "Fill in the Blanks",
      "填充題",
      countBlanks(worksheet),
      answers
    ),
    instructionBox("blanks", [
      "Listen to the audio and follow the transcript. Fill in each blank with ONE word that you hear.",
      "Some blanks are next to each other: write one word in each blank. The blanks get harder towards the end, so listen carefully!",
    ]),
    spacer(160),
    new Table({
      width: { size: CONTENT_WIDTH, type: WidthType.DXA },
      columnWidths: [labelWidth, textWidth],
      layout: TableLayoutType.FIXED,
      rows,
    }),
    spacer(120),
  ];
}

function scrambleBlock(
  sentence: Extract<WorksheetSentence, { kind: "scramble" }>,
  label: string,
  answers: boolean
): Paragraph[] {
  const out: Paragraph[] = [
    new Paragraph({
      keepNext: true,
      keepLines: true,
      indent: { left: 567, hanging: 567 },
      spacing: { before: 160, after: 60 },
      children: [
        run(`${label}\t`, { bold: true }),
        run("Put the words in the correct order to match the Chinese.", { size: 19, italics: true, color: MUTED }),
      ],
      tabStops: [{ type: TabStopType.LEFT, position: 567 }],
    }),
    ...(sentence.chinese
      ? [
          new Paragraph({
            keepNext: true,
            keepLines: true,
            indent: { left: 567 },
            spacing: { after: 60 },
            children: [run(sentence.chinese, { size: 22, color: MUTED })],
          }),
        ]
      : []),
    new Paragraph({
      keepNext: true,
      keepLines: true,
      indent: { left: 567 },
      spacing: { after: 40 },
      shading: { fill: "F5F3FF", type: ShadingType.CLEAR, color: "auto" },
      border: {
        left: { style: BorderStyle.SINGLE, size: 18, color: ACCENT.scramble, space: 6 },
      },
      children: sentence.scrambled.flatMap((word, i) => [
        ...(i > 0 ? [run("   /   ", { color: ACCENT.scramble, size: 22 })] : []),
        run(word, { bold: true }),
      ]),
    }),
  ];
  out.push(
    new Paragraph({
      indent: { left: 567 },
      keepLines: true,
      spacing: { before: 120, after: 0, line: 480, lineRule: LineRuleType.EXACT },
      border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: RULE, space: 1 } },
      children: answers ? [run(sentence.english, { color: ANSWER, bold: true })] : [],
    }),
    new Paragraph({
      indent: { left: 567 },
      keepLines: true,
      spacing: { before: 0, after: 0, line: 480, lineRule: LineRuleType.EXACT },
      border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: RULE, space: 1 } },
      children: [],
    })
  );
  return out;
}

function translateBlock(
  sentence: Extract<WorksheetSentence, { kind: "translate" }>,
  label: string,
  answers: boolean
): Paragraph[] {
  return [
    new Paragraph({
      keepNext: true,
      keepLines: true,
      indent: { left: 567, hanging: 567 },
      spacing: { before: 160, after: 60 },
      tabStops: [{ type: TabStopType.LEFT, position: 567 }],
      children: [
        run(`${label}\t`, { bold: true }),
        run("Translate into English by filling in the blanks.", {
          size: 19,
          italics: true,
          color: MUTED,
        }),
      ],
    }),
    new Paragraph({
      keepNext: true,
      keepLines: true,
      indent: { left: 567 },
      spacing: { after: 60 },
      shading: { fill: "F5F3FF", type: ShadingType.CLEAR, color: "auto" },
      border: {
        left: { style: BorderStyle.SINGLE, size: 18, color: ACCENT.scramble, space: 6 },
      },
      children: [run(sentence.chinese, { size: 23 })],
    }),
    new Paragraph({
      keepLines: true,
      indent: { left: 567 },
      spacing: { before: 60, after: 60, line: 460, lineRule: LineRuleType.AUTO },
      children: textWithBlanks(sentence.english, sentence.blanks, answers),
    }),
  ];
}

function buildScrambleExercise(
  number: number,
  worksheet: Worksheet,
  answers: boolean
): (Paragraph | Table)[] {
  const out: (Paragraph | Table)[] = [
    exerciseHeading(
      "scramble",
      number,
      "Word Scramble & Translation",
      "重組句子及翻譯",
      countScramble(worksheet),
      answers
    ),
    instructionBox("scramble", [
      "Read each prompt and the ideas about it. For a scrambled sentence, read the Chinese meaning and write the words in the correct order (begin with a capital letter and end with a full stop). For a Chinese sentence, fill in the blanks to complete the English sentence.",
    ]),
    spacer(100),
  ];

  let n = 0;
  worksheet.prompts.forEach((prompt, pi) => {
    out.push(
      new Paragraph({
        keepNext: true,
        spacing: { before: 280, after: 80 },
        shading: { fill: "EDE9FE", type: ShadingType.CLEAR, color: "auto" },
        children: [
          run(` Prompt ${pi + 1} `, { bold: true, color: ACCENT.scramble, size: 22 }),
          run(` ${prompt.prompt}`, { bold: true, size: 22 }),
        ],
      })
    );
    prompt.ideas.forEach((idea, ii) => {
      out.push(
        new Paragraph({
          keepNext: true,
          spacing: { before: 200, after: 0 },
          children: [
            run(`Idea ${String.fromCharCode(65 + ii)}`, {
              bold: true,
              size: 20,
              color: ACCENT.scramble,
            }),
          ],
        })
      );
      idea.sentences.forEach((sentence) => {
        n += 1;
        out.push(
          ...(sentence.kind === "scramble"
            ? scrambleBlock(sentence, `${number}.${n}`, answers)
            : translateBlock(sentence, `${number}.${n}`, answers))
        );
      });
    });
  });

  out.push(spacer(120));
  return out;
}

function buildMatchingExercise(
  number: number,
  worksheet: Worksheet,
  answers: boolean
): (Paragraph | Table)[] {
  const { pairs, order } = worksheet.matching;
  const letterOf = (pairIndex: number) =>
    String.fromCharCode(65 + order.findIndex((p) => p === pairIndex));

  const colA = Math.round(CONTENT_WIDTH * 0.4);
  const gap = 360;
  const colB = CONTENT_WIDTH - colA - gap;
  const thin = { style: BorderStyle.SINGLE, size: 4, color: "D1D5DB" };

  const headerCell = (text: string, width: number) =>
    new TableCell({
      width: { size: width, type: WidthType.DXA },
      shading: { fill: ACCENT.matching, type: ShadingType.CLEAR, color: "auto" },
      margins: { top: 80, bottom: 80, left: 140, right: 140 },
      borders: { top: thin, bottom: thin, left: thin, right: thin },
      children: [para([run(text, { bold: true, color: "FFFFFF", size: 21 })], { spacing: { after: 0 } })],
    });

  const rows: TableRow[] = [
    new TableRow({
      tableHeader: true,
      cantSplit: true,
      children: [
        headerCell("Communication Strategy", colA),
        new TableCell({ width: { size: gap, type: WidthType.DXA }, borders: NO_BORDERS, children: [new Paragraph({ children: [] })] }),
        headerCell("Example from the discussion", colB),
      ],
    }),
  ];

  pairs.forEach((pair, row) => {
    const example = pairs[order[row]];
    rows.push(
      new TableRow({
        cantSplit: true,
        children: [
          new TableCell({
            width: { size: colA, type: WidthType.DXA },
            margins: { top: 110, bottom: 110, left: 140, right: 140 },
            borders: { top: thin, bottom: thin, left: thin, right: thin },
            children: [
              new Paragraph({
                spacing: { after: 100 },
                children: [run(`${row + 1}.  `, { bold: true, color: ACCENT.matching }), run(englishStrategy(pair.strategy), { bold: true, size: 21 })],
              }),
              new Paragraph({
                spacing: { before: 60, after: 0 },
                tabStops: [{ type: TabStopType.LEFT, position: 1100, leader: LeaderType.UNDERSCORE }],
                children: answers
                  ? [run("Answer: ", { size: 19, color: MUTED }), run(letterOf(row), { bold: true, color: ANSWER })]
                  : [run("Answer: ", { size: 19, color: MUTED }), run("\t", { size: 19 })],
              }),
            ],
          }),
          new TableCell({ width: { size: gap, type: WidthType.DXA }, borders: NO_BORDERS, children: [new Paragraph({ children: [] })] }),
          new TableCell({
            width: { size: colB, type: WidthType.DXA },
            margins: { top: 110, bottom: 110, left: 140, right: 140 },
            borders: { top: thin, bottom: thin, left: thin, right: thin },
            shading: { fill: ACCENT_BG.matching, type: ShadingType.CLEAR, color: "auto" },
            verticalAlign: VerticalAlign.CENTER,
            children: [
              new Paragraph({
                spacing: { after: 0 },
                children: [
                  run(`${String.fromCharCode(65 + row)}.  `, { bold: true, color: ACCENT.matching }),
                  run(`“${example.example}”`, { italics: true, size: 21 }),
                ],
              }),
              ...(example.speaker
                ? [
                    new Paragraph({
                      spacing: { before: 40, after: 0 },
                      children: [run(`— ${example.speaker}`, { size: 17, color: MUTED })],
                    }),
                  ]
                : []),
            ],
          }),
        ],
      })
    );
  });

  return [
    exerciseHeading("matching", number, "Matching", "配對題", pairs.length, answers),
    instructionBox("matching", [
      `Each example on the right was said in the discussion. Match each communication strategy (1–${pairs.length}) with the example (A–${String.fromCharCode(64 + pairs.length)}) that shows it. Write the letter on the line. Each example is used once.`,
    ]),
    spacer(160),
    new Table({
      width: { size: CONTENT_WIDTH, type: WidthType.DXA },
      columnWidths: [colA, gap, colB],
      layout: TableLayoutType.FIXED,
      rows,
    }),
    spacer(120),
  ];
}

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

export function selectedExercises(requested: WorksheetExercise[]): WorksheetExercise[] {
  return EXERCISE_ORDER.filter((kind) => requested.includes(kind));
}

export async function generateWorksheetDocx(options: WorksheetDocxOptions): Promise<Buffer> {
  const { title, level, items, worksheet, answers } = options;
  const exercises = selectedExercises(options.exercises);

  const qr =
    options.accessCode && exercises.includes("blanks")
      ? await QRCode.toBuffer(
          `${options.appOrigin ?? ""}/listen?code=${encodeURIComponent(options.accessCode)}`,
          { type: "png", width: 240, margin: 1 }
        )
      : null;

  let totalMarks = 0;
  const body: (Paragraph | Table)[] = [];
  exercises.forEach((kind, index) => {
    const number = index + 1;
    if (index > 0) {
      body.push(new Paragraph({ children: [], pageBreakBefore: true, spacing: { after: 0 } }));
    }
    if (kind === "blanks") {
      totalMarks += countBlanks(worksheet);
      body.push(...buildBlanksExercise(number, items, worksheet, answers));
    } else if (kind === "scramble") {
      totalMarks += countScramble(worksheet);
      body.push(...buildScrambleExercise(number, worksheet, answers));
    } else {
      totalMarks += worksheet.matching.pairs.length;
      body.push(...buildMatchingExercise(number, worksheet, answers));
    }
  });

  const front: (Paragraph | Table)[] = [
    new Paragraph({
      spacing: { after: 40 },
      children: [
        run(answers ? "TEACHER COPY  ·  ANSWER KEY" : "WORKSHEET", {
          bold: true,
          size: 18,
          color: answers ? ANSWER : ACCENT.blanks,
        }),
      ],
    }),
    new Paragraph({
      spacing: { after: 60 },
      children: [run(title, { bold: true, size: 38 })],
    }),
    new Paragraph({
      spacing: { after: 80 },
      children: [
        run("Consolidation Practice", { size: 21, color: MUTED }),
        run(`   |   ${LEVEL_LABEL[level]}`, { size: 21, color: MUTED }),
      ],
    }),
    new Paragraph({
      spacing: { after: 0 },
      border: { bottom: { style: BorderStyle.SINGLE, size: 18, color: INK, space: 6 } },
      children: [],
    }),
    ...(answers
      ? []
      : [
          nameLine(),
          new Paragraph({
            alignment: AlignmentType.RIGHT,
            spacing: { after: 120 },
            children: [run(`Total score:  ______ / ${totalMarks}`, { size: 21, bold: true })],
          }),
        ]),
    ...(qr && options.accessCode
      ? [qrQuickLink(qr, options.accessCode, level, options.appOrigin), spacer(160)]
      : []),
  ];

  const doc = new Document({
    creator: "Mr.🆖 DiscussAI",
    title: `${title} – ${answers ? "Teacher copy" : "Worksheet"}`,
    styles: { default: { document: { run: { font: FONT, size: 22, color: INK } } } },
    sections: [
      {
        properties: {
          page: {
            size: { width: PAGE_WIDTH, height: PAGE_HEIGHT },
            margin: { top: 1134, bottom: 1134, left: MARGIN, right: MARGIN, header: 500, footer: 500 },
          },
        },
        headers: {
          default: new Header({
            children: [
              new Paragraph({
                tabStops: [{ type: TabStopType.RIGHT, position: CONTENT_WIDTH }],
                children: [
                  run("Mr.🆖 DiscussAI", { size: 16, color: MUTED }),
                  run("\t" + (answers ? "Teacher copy" : "Student worksheet"), {
                    size: 16,
                    color: answers ? ANSWER : MUTED,
                  }),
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
                  new TextRun({ children: ["Page ", PageNumber.CURRENT, " of ", PageNumber.TOTAL_PAGES], font: FONT, size: 16, color: MUTED }),
                ],
              }),
            ],
          }),
        },
        children: [...front, ...body],
      },
    ],
  });

  return Packer.toBuffer(doc);
}
