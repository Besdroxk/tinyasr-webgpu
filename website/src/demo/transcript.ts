import { wordsToText, type Word } from 'tinyasr-webgpu';

export interface Shown { final: readonly Word[]; open?: readonly Word[]; tail?: readonly Word[] }

/** Draws words into `box`: final ones, open ones (the current sentence, may still change) and the newest ones (streaming pass). */
export class Transcript {
  private shown: Shown = { final: [] };
  private withTimes = false;
  constructor(private readonly box: HTMLElement) {}

  set times(on: boolean) { this.withTimes = on; this.draw(); }

  get text(): string { return wordsToText([...this.shown.final, ...(this.shown.open ?? []), ...(this.shown.tail ?? [])]); }

  show(words: Shown, language?: string): void {
    this.shown = words;
    if (language) this.box.lang = language;
    this.draw();
  }

  private draw(): void {
    const out = document.createDocumentFragment();
    let before = '';
    for (const kind of ['final', 'open', 'tail'] as const) {
      for (const w of this.shown[kind] ?? []) {
        if (!w.join && before && !before.endsWith('\n')) out.append(' ');
        const span = document.createElement('span');
        span.className = kind;
        if (this.withTimes && w.text.trim()) {
          const time = document.createElement('small');
          time.textContent = w.start.toFixed(1);
          span.append(time);
        }
        span.append(w.text);
        out.append(span);
        before = w.text;
      }
    }
    this.box.replaceChildren(out);
  }
}
