import type { Word } from './types.js';

/** The words as running text: spaces between them except where a word is written without one, and around line breaks. */
export function wordsToText(words: readonly Word[]): string {
  let s = '';
  for (const w of words) s += (w.join || !s || s.endsWith('\n') ? '' : ' ') + w.text;
  return s;
}
