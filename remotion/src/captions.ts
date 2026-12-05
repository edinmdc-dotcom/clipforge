import type { CaptionWord } from "./types";

export type Page = {
  words: CaptionWord[];
  /** seconds: when the page appears / disappears */
  start: number;
  end: number;
};

const MAX_WORDS = 3;
const MAX_CHARS = 18;
const PAUSE_BREAK_S = 0.6;
const SENTENCE_END = /[.!?…]["'”’»)]*$/;
const CLAUSE_END = /[,;:]["'”’»)]*$/;

/**
 * Split words into short caption "pages" (1-3 words) that read well on a phone.
 * A page breaks on sentence ends, commas, pauses, or when it gets too long.
 */
export function paginate(words: CaptionWord[]): Page[] {
  const pages: Page[] = [];
  let cur: CaptionWord[] = [];
  const flush = () => {
    if (cur.length) pages.push({ words: cur, start: cur[0].start, end: cur[cur.length - 1].end });
    cur = [];
  };
  words.forEach((w, i) => {
    const chars = cur.reduce((n, x) => n + x.text.length + 1, 0) + w.text.length;
    if (cur.length && (cur.length >= MAX_WORDS || chars > MAX_CHARS)) flush();
    cur.push(w);
    const next = words[i + 1];
    const pause = next ? next.start - w.end : 0;
    if (SENTENCE_END.test(w.text) || CLAUSE_END.test(w.text) || pause > PAUSE_BREAK_S) flush();
  });
  flush();
  // Keep each page on screen until the next one starts (short gaps only),
  // so captions don't flicker between words.
  for (let i = 0; i < pages.length; i++) {
    const next = pages[i + 1];
    const hold = next ? Math.min(next.start, pages[i].end + 0.5) : pages[i].end + 0.4;
    pages[i].end = Math.max(pages[i].end, hold);
  }
  return pages;
}

/** Strip trailing punctuation for display (captions look cleaner without it). */
export function displayText(text: string): string {
  return text.replace(/[.,;:]+$/u, "").toLocaleUpperCase();
}
