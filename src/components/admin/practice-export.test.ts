// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import {
  csvFilename,
  downloadCsv,
  scoresCsv,
  studentsCsv,
  toCsv,
} from "@/components/admin/practice-export";
import { DEFAULT_FILTERS, scoreRowsIn, type StudentStats } from "@/lib/worksheet/report-stats";
import type { PracticeReportWorksheet } from "@/types";

const sheet = (overrides: Partial<PracticeReportWorksheet> = {}): PracticeReportWorksheet => ({
  sessionId: "s-1",
  title: 'School, "rules"',
  sessionType: "discussion",
  userId: "=Chan",
  userName: "=Chan\nTai Man",
  email: "chan@example.com",
  level: "original",
  createdAt: "2026-11-20T02:00:00.000Z",
  xp: 120,
  scores: {
    blanks: { percent: 80, points: 16, max: 20, stars: 2, playedAt: "2026-12-01T02:00:00.000Z" },
  },
  paused: [],
  practiceCreditsUsed: 0,
  ...overrides,
});

const student = (overrides: Partial<StudentStats> = {}): StudentStats => ({
  userId: "u-1",
  userName: "Chan Tai Man",
  email: "chan@example.com",
  scores: 2,
  average: 85,
  byExercise: { blanks: 90, scramble: null, matching: 80 },
  xp: 240,
  bestRank: "Discussion Pro",
  lastPlayedAt: "2026-12-01T02:00:00.000Z",
  inProgress: 1,
  tutorCredits: 1.5,
  ...overrides,
});

describe("toCsv", () => {
  test("a header row, then one line per row, separated the way spreadsheets expect", () => {
    const csv = toCsv(["Name", "Score"], [["Chan", 80], ["Lee", 95]]);

    expect(csv).toBe("Name,Score\r\nChan,80\r\nLee,95\r\n");
  });

  test("a comma, a quote or a new line inside a cell is quoted", () => {
    expect(toCsv(["A"], [['a,b'], ['say "hi"'], ["two\nlines"]])).toBe(
      'A\r\n"a,b"\r\n"say ""hi"""\r\n"two\nlines"\r\n'
    );
  });

  test("a missing value is an empty cell", () => {
    expect(toCsv(["A", "B", "C"], [[null, undefined, Number.NaN]])).toBe("A,B,C\r\n,,\r\n");
  });

  test("a name or title that starts like a formula cannot run when the file is opened", () => {
    const guarded = toCsv(["A"], [["=SUM(A1:A9)"], ["+1|calc"], ["-2+3"], ["@cmd"], ["\t=1"]]);

    expect(guarded.split("\r\n").slice(1, 6)).toEqual([
      "'=SUM(A1:A9)",
      "'+1|calc",
      "'-2+3",
      "'@cmd",
      "'\t=1",
    ]);
  });

  test("ordinary text and negative numbers are left alone", () => {
    const csv = toCsv(["A", "B"], [["Well done", -5], ["20-12", 0]]);

    expect(csv).toBe("A,B\r\nWell done,-5\r\n20-12,0\r\n");
  });
});

describe("the tables as CSV", () => {
  test("the students table writes the columns it is showing, in the table's order", () => {
    const csv = studentsCsv([student(), student({ userId: "u-2", userName: "Lee" })], [
      "average",
      "xp",
      "student",
    ]);

    // #, name and email are always shown, so they are always written.
    expect(csv.split("\r\n")[0]).toBe("#,Name,Email,Average,XP");
    expect(csv.split("\r\n")[1]).toBe("1,Chan Tai Man,chan@example.com,85,240");
    expect(csv.split("\r\n")[2]).toBe("2,Lee,chan@example.com,85,240");
  });

  test("a column that cannot be hidden is written even when it is left out", () => {
    const csv = studentsCsv([student()], []);

    expect(csv.split("\r\n")[0]).toBe("#,Name,Email");
    expect(csv.split("\r\n")[1]).toBe("1,Chan Tai Man,chan@example.com");
  });

  test("a value a student does not have is left empty", () => {
    const csv = studentsCsv([student()], ["scramble", "blanks"]);

    expect(csv.split("\r\n")[0]).toBe("#,Name,Email,Listen & Fill,Sentence Builder");
    expect(csv.split("\r\n")[1]).toBe("1,Chan Tai Man,chan@example.com,90,");
  });

  test("the scores table writes one line per best score, with a date a spreadsheet reads", () => {
    const csv = scoresCsv(scoreRowsIn([sheet()], DEFAULT_FILTERS), [
      "title",
      "exercise",
      "percent",
      "points",
      "playedAt",
    ]);

    expect(csv.split("\r\n")[0]).toBe("Name,Email,Session,Exercise,Score,Points,Played");
    // A name that starts like a formula gets an apostrophe, and its line break is quoted.
    expect(csv.split("\r\n").slice(1, 3).join("\r\n")).toBe(
      "\"'=Chan\nTai Man\",chan@example.com,\"School, \"\"rules\"\"\",Listen & Fill,80,16 / 20,2026-12-01 10:00\r\n"
    );
  });

  test("the file is named after the table and the day, in Hong Kong", () => {
    expect(csvFilename("students")).toMatch(/^practice-students-\d{4}-\d{2}-\d{2}\.csv$/);
    expect(csvFilename("scores")).toMatch(/^practice-scores-\d{4}-\d{2}-\d{2}\.csv$/);
  });
});

/** The bytes of a saved file; jsdom's Blob cannot read itself, and a text read would hide the mark. */
function bytesOf(blob: Blob): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(new Uint8Array(reader.result as ArrayBuffer));
    reader.onerror = () => reject(reader.error);
    reader.readAsArrayBuffer(blob);
  });
}

describe("downloadCsv", () => {
  let created: Blob[];
  let clicks: string[];

  // jsdom cannot make object URLs, so they are stood in for, and put back.
  const define = (name: "createObjectURL" | "revokeObjectURL", value: unknown) =>
    Object.defineProperty(URL, name, { configurable: true, writable: true, value });

  beforeEach(() => {
    created = [];
    clicks = [];
    define("createObjectURL", (blob: Blob) => {
      created.push(blob);
      return "blob:report";
    });
    define(
      "revokeObjectURL",
      vi.fn((url: string) => {
        expect(url).toBe("blob:report");
      })
    );
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (
      this: HTMLAnchorElement
    ) {
      clicks.push(this.download);
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    delete (URL as unknown as Record<string, unknown>).createObjectURL;
    delete (URL as unknown as Record<string, unknown>).revokeObjectURL;
  });

  test("saves the CSV as a file, marked as UTF-8 for Excel", async () => {
    downloadCsv("practice-scores.csv", "Name,Score\r\n陳,80\r\n");

    expect(clicks).toEqual(["practice-scores.csv"]);
    expect(created).toHaveLength(1);
    expect(created[0]!.type).toBe("text/csv;charset=utf-8");
    // The UTF-8 byte-order mark comes first, so Excel reads the Chinese as Chinese.
    const bytes = await bytesOf(created[0]!);
    expect([...bytes.slice(0, 3)]).toEqual([0xef, 0xbb, 0xbf]);
    expect(new TextDecoder().decode(bytes.subarray(3))).toBe("Name,Score\r\n陳,80\r\n");
  });
});
