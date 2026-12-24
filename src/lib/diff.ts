export interface WordDiff {
  changes: number;
  removed: string[];
  added: string[];
}

const SAMPLE_LIMIT = 12;

/** Myers word diff with bounded display samples. */
export function diffWords(raw: string, corrected: string): WordDiff {
  const before = raw.trim() ? raw.trim().split(/\s+/u) : [];
  const after = corrected.trim() ? corrected.trim().split(/\s+/u) : [];
  const removed: string[] = [];
  const added: string[] = [];
  let removedCount = 0;
  let addedCount = 0;

  const recordRemoved = (word: string) => {
    removedCount += 1;
    if (removed.length < SAMPLE_LIMIT) removed.push(word);
  };
  const recordAdded = (word: string) => {
    addedCount += 1;
    if (added.length < SAMPLE_LIMIT) added.push(word);
  };

  const max = before.length + after.length;
  let frontier = new Map<number, number>([[1, 0]]);
  const trace: Map<number, number>[] = [];

  outer: for (let depth = 0; depth <= max; depth += 1) {
    const next = new Map<number, number>();
    for (let diagonal = -depth; diagonal <= depth; diagonal += 2) {
      const down = frontier.get(diagonal + 1) ?? Number.NEGATIVE_INFINITY;
      const left = frontier.get(diagonal - 1) ?? Number.NEGATIVE_INFINITY;
      const useDown =
        diagonal === -depth ||
        (diagonal !== depth && left < down);
      let x = useDown ? down : left + 1;
      let y = x - diagonal;
      while (
        x >= 0 &&
        y >= 0 &&
        x < before.length &&
        y < after.length &&
        before[x] === after[y]
      ) {
        x += 1;
        y += 1;
      }
      next.set(diagonal, x);
      if (x >= before.length && y >= after.length) {
        trace.push(next);
        break outer;
      }
    }
    trace.push(next);
    frontier = next;
  }

  let x = before.length;
  let y = after.length;
  for (let depth = trace.length - 1; depth > 0; depth -= 1) {
    const previous = trace[depth - 1];
    const diagonal = x - y;
    const down = previous.get(diagonal + 1) ?? Number.NEGATIVE_INFINITY;
    const left = previous.get(diagonal - 1) ?? Number.NEGATIVE_INFINITY;
    const previousDiagonal =
      diagonal === -depth || (diagonal !== depth && left < down)
        ? diagonal + 1
        : diagonal - 1;
    const previousX = previous.get(previousDiagonal) ?? 0;
    const previousY = previousX - previousDiagonal;
    while (x > previousX && y > previousY) {
      x -= 1;
      y -= 1;
    }
    if (x === previousX) {
      y -= 1;
      if (y >= 0) recordAdded(after[y]);
    } else {
      x -= 1;
      if (x >= 0) recordRemoved(before[x]);
    }
  }
  while (x > 0 && y > 0) {
    x -= 1;
    y -= 1;
  }
  while (x > 0) {
    x -= 1;
    recordRemoved(before[x]);
  }
  while (y > 0) {
    y -= 1;
    recordAdded(after[y]);
  }

  removed.reverse();
  added.reverse();
  return {
    changes: Math.max(removedCount, addedCount),
    removed,
    added,
  };
}
