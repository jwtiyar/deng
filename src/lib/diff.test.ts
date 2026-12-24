import { describe, expect, it } from "vitest";
import { diffWords } from "./diff";

describe("diffWords", () => {
  it("returns no changes for identical text", () => {
    expect(diffWords("دەنگوباست چۆنە؟", "دەنگوباست چۆنە؟")).toEqual({
      changes: 0,
      removed: [],
      added: [],
    });
  });

  it("reports replaced words in both directions", () => {
    const result = diffWords("دەم ئەسر بڕۆ", "دەباشە بڕۆ");
    expect(result.changes).toBe(2);
    expect(result.removed).toEqual(["دەم", "ئەسر"]);
    expect(result.added).toEqual(["دەباشە"]);
  });

  it("handles insertions and deletions", () => {
    expect(diffWords(" یەک دوو", " یەک".replace(" ", "")).changes).toBe(1);
    expect(diffWords("یەک", "یەک دوو").changes).toBe(1);
  });

  it("bounds displayed samples for untrusted long model output", () => {
    const raw = Array.from({ length: 400 }, (_, index) => `r${index}`).join(" ");
    const corrected = Array.from({ length: 400 }, (_, index) => `c${index}`).join(" ");
    const result = diffWords(raw, corrected);
    expect(result.changes).toBe(400);
    expect(result.removed.length).toBeLessThanOrEqual(12);
    expect(result.added.length).toBeLessThanOrEqual(12);
  });

  it("matches LCS edit counts for exhaustive short inputs", () => {
    const sequences = [""];
    for (let length = 1; length <= 4; length += 1) {
      const prior = sequences.filter((value) => value.length === length - 1);
      for (const prefix of prior) {
        for (const char of ["a", "b"]) sequences.push(prefix + char);
      }
    }
    const lcs = (before: string[], after: string[]) => {
      const table = Array.from(
        { length: before.length + 1 },
        () => new Uint32Array(after.length + 1),
      );
      for (let i = 1; i <= before.length; i += 1) {
        for (let j = 1; j <= after.length; j += 1) {
          table[i][j] = before[i - 1] === after[j - 1]
            ? table[i - 1][j - 1] + 1
            : Math.max(table[i - 1][j], table[i][j - 1]);
        }
      }
      return table[before.length][after.length];
    };

    for (const raw of sequences) {
      for (const corrected of sequences) {
        const before = raw ? raw.split("") : [];
        const after = corrected ? corrected.split("") : [];
        const common = lcs(before, after);
        const result = diffWords(before.join(" "), after.join(" "));
        expect(result.changes, `${raw} -> ${corrected}`).toBe(
          Math.max(before.length - common, after.length - common),
        );
        expect(result.removed).toHaveLength(before.length - common);
        expect(result.added).toHaveLength(after.length - common);
      }
    }
  });
});
