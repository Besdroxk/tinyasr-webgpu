import { TinyAsr } from 'tinyasr-webgpu';

const out = document.querySelector<HTMLElement>('#out')!, button = document.querySelector<HTMLButtonElement>('#go')!;
const asr = await TinyAsr.create({
  model: 'en-ru-uk',
  backend: 'auto',
  onProgress: (p) => { if (p.asset === 'model' && p.total) out.textContent = `${p.phase} ${Math.round((100 * p.loaded) / p.total)} %`; },
});
out.textContent = `Ready on ${asr.info.backend}`;
button.disabled = false;
button.onclick = async () => {
  button.disabled = true;
  const session = asr.stream({ language: 'auto' });
  session.on('update', (s) => { out.textContent = `${s.text} [${s.interimText}]`; });
  session.on('error', (e) => { out.textContent = e.message; });
  await session.startMicrophone();
};
