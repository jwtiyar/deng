import { describe, expect, it } from "vitest";
import { formatClock, formatTake } from "./format";

describe("Deng formatting", () => {
  it("formats LTR tape time with tenths", () => {
    expect(formatClock(4.84)).toBe("0:04.8");
    expect(formatClock(65.04)).toBe("1:05.0");
    expect(formatClock(59.96)).toBe("1:00.0");
    expect(formatClock(Number.NaN)).toBe("0:00.0");
  });

  it("formats bounded take numbers", () => {
    expect(formatTake(1)).toBe("0001");
    expect(formatTake(103)).toBe("0103");
    expect(formatTake(0)).toBe("0000");
  });
});
