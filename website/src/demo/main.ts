import { MODELS, TinyAsr, decodeAudio, type BackendName, type ModelName, type StreamingSession, type Word } from 'tinyasr-webgpu';
import { isolate } from '../isolation';
import { facts, languageName, megabytes, suggestedModel } from './format';
import { Transcript } from './transcript';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const ui = {
  form: $<HTMLFormElement>('load-form'), model: $<HTMLSelectElement>('model'), backend: $<HTMLSelectElement>('backend'), load: $<HTMLButtonElement>('load'), cancel: $<HTMLButtonElement>('cancel'),
  progress: $<HTMLProgressElement>('progress'), status: $('status'), controls: $<HTMLFieldSetElement>('controls'), microphone: $<HTMLButtonElement>('microphone'), file: $<HTMLInputElement>('file'),
  fileLabel: $('file-label'), language: $<HTMLSelectElement>('language'), phrases: $<HTMLInputElement>('phrases'), times: $<HTMLInputElement>('times'), copy: $<HTMLButtonElement>('copy'), transcript: $('transcript'), facts: $('facts'),
};
const query = new URLSearchParams(location.search); // ?model=, ?backend=, ?models=<folder with the model files>
const transcript = new Transcript(ui.transcript);
let asr: TinyAsr | undefined, session: StreamingSession | undefined, loading: AbortController | undefined;

const status = (text: string, failed = false) => { ui.status.textContent = text; ui.status.classList.toggle('failed', failed); };
const failed = (e: unknown) => { if ((e as Error).name === 'AbortError') status('Cancelled.'); else status((e as Error).message, true); };

/** What to listen for, separated by commas. */
const context = () => ({ phrases: ui.phrases.value.split(',').map((p) => p.trim()).filter(Boolean) });

async function showFacts(): Promise<void> {
  if (!asr) { ui.facts.replaceChildren(); return; }
  const rows = facts(asr.info, await asr.memory().catch(() => undefined));
  ui.facts.replaceChildren(...rows.map(([name, value]) => {
    const row = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = name; dd.textContent = value; row.append(dt, dd);
    return row;
  }));
}

async function load(): Promise<void> {
  loading = new AbortController();
  ui.load.disabled = ui.controls.disabled = true;
  ui.cancel.hidden = ui.progress.hidden = false;
  ui.progress.value = 0;
  try {
    await session?.abort();
    await asr?.dispose();
    asr = undefined;
    asr = await TinyAsr.create({
      model: ui.model.value as ModelName,
      backend: ui.backend.value as BackendName | 'auto',
      modelBaseUrl: query.get('models') ?? undefined,
      signal: loading.signal,
      onProgress(p) {
        if (p.asset !== 'model') return;
        if (p.phase === 'load') status('Preparing the model...');
        if (p.phase !== 'download' || !p.total) return;
        ui.progress.value = p.loaded / p.total;
        status(`${p.cached ? 'Reading from the cache' : 'Downloading'}: ${megabytes(p.loaded)} of ${megabytes(p.total)}`);
      },
    });
    const { languages } = asr.info;
    ui.language.replaceChildren(...(languages.length > 1 ? [new Option('Detect', 'auto')] : []), ...languages.map((l) => new Option(languageName(l), l)));
    ui.controls.disabled = false;
    ui.load.textContent = 'Load again';
    status('Ready. Start the microphone or open a file.');
  } catch (e) { failed(e); }
  ui.load.disabled = false;
  ui.cancel.hidden = ui.progress.hidden = true;
  await showFacts();
}

/** While the microphone runs, only it can be used. */
function listening(on: boolean): void {
  ui.microphone.textContent = on ? 'Stop microphone' : 'Start microphone';
  ui.load.disabled = ui.file.disabled = ui.language.disabled = ui.phrases.disabled = on;
  ui.fileLabel.classList.toggle('disabled', on);
  if (!on) session = undefined;
}

async function startMicrophone(recognizer: TinyAsr): Promise<void> {
  const s = (session = recognizer.stream({ language: ui.language.value, context: context() }));
  let open: readonly Word[] = [], tail: readonly Word[] = [];
  s.on('event', (e) => {
    if (e.type === 'partial') ({ open, tail } = e);
    else if (e.type !== 'eou') open = [];
  });
  s.on('update', () => transcript.show({ final: s.committed, open, tail }, s.language));
  s.on('language', (l) => status(`Listening: ${languageName(l.language)}`));
  s.on('error', (e) => { failed(e); listening(false); });
  transcript.show({ final: [] });
  listening(true);
  try {
    await s.startMicrophone();
    status('Listening.');
  } catch (e) {
    await s.abort();
    failed(e);
    listening(false);
  }
}

async function stopMicrophone(s: StreamingSession): Promise<void> {
  ui.microphone.disabled = true;
  try {
    const { words } = await s.finish();
    transcript.show({ final: words });
    status('Stopped.');
  } catch (e) { failed(e); }
  ui.microphone.disabled = false;
  listening(false);
  await showFacts();
}

async function openFile(recognizer: TinyAsr, file: File): Promise<void> {
  ui.controls.disabled = ui.load.disabled = true;
  ui.progress.hidden = false;
  ui.progress.value = 0;
  transcript.show({ final: [] });
  status(`Recognizing ${file.name}...`);
  try {
    const words: Word[] = [];
    const result = await recognizer.transcribe(await decodeAudio(file), {
      language: ui.language.value,
      context: context(),
      onProgress: (p) => { ui.progress.value = p; },
      onSegment: (s) => { words.push(...s.words); transcript.show({ final: words }); },
    });
    transcript.show({ final: result.words }, result.language);
    status(`Done: ${result.duration.toFixed(1)} s of audio in ${result.elapsed.toFixed(2)} s, ${languageName(result.language)}.`);
  } catch (e) { failed(e); }
  ui.controls.disabled = ui.load.disabled = false;
  ui.progress.hidden = true;
  await showFacts();
}

const names = (languages: readonly string[]) => [...new Set(languages.map((l) => languageName(/^(ar|hi|mr|ja)-/.test(l) ? l.slice(0, 2) : l)))].join(', ');
ui.model.append(...Object.entries(MODELS).map(([name, m]) => new Option(`${names(m.languages)} (${megabytes(m.size)})`, name)));
ui.model.value = query.get('model') ?? suggestedModel();
ui.backend.value = query.get('backend') ?? 'auto';
ui.form.addEventListener('submit', (e) => { e.preventDefault(); void load(); });
ui.cancel.addEventListener('click', () => loading?.abort());
ui.times.addEventListener('change', () => { transcript.times = ui.times.checked; });
ui.copy.addEventListener('click', () => { void navigator.clipboard.writeText(transcript.text).then(() => status('Copied.'), failed); });
ui.microphone.addEventListener('click', () => { if (session) void stopMicrophone(session); else if (asr) void startMicrophone(asr); });
ui.file.addEventListener('change', () => {
  const file = ui.file.files?.[0];
  if (file && asr) void openFile(asr, file);
  ui.file.value = '';
});
for (const type of ['dragover', 'drop'] as const) {
  ui.transcript.addEventListener(type, (e) => {
    e.preventDefault();
    const file = type === 'drop' ? e.dataTransfer?.files[0] : undefined;
    if (!file) return;
    if (!asr) status('Download a model first.', true);
    else if (!ui.controls.disabled && !session) void openFile(asr, file);
  });
}
void isolate(() => loading !== undefined);
