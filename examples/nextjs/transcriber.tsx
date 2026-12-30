'use client';
import { useEffect, useRef, useState } from 'react';
import type { StreamingSession, TinyAsr } from 'tinyasr-webgpu';

/** Live captions. The library is imported in the browser only, when the button is pressed. */
export default function Transcriber() {
  const asr = useRef<TinyAsr | null>(null), session = useRef<StreamingSession | null>(null);
  const [text, setText] = useState(''), [state, setState] = useState<'idle' | 'loading' | 'listening'>('idle');
  useEffect(() => () => { void asr.current?.dispose(); }, []);

  async function toggle() {
    if (state === 'listening') { await session.current?.finish(); setState('idle'); return; }
    setState('loading');
    try {
      const { TinyAsr } = await import('tinyasr-webgpu');
      asr.current ??= await TinyAsr.create({ model: 'en-ru-uk', backend: 'auto' });
      const s = (session.current = asr.current.stream({ language: 'auto' }));
      s.on('update', () => setText(`${s.text} ${s.interimText}`));
      await s.startMicrophone();
      setState('listening');
    } catch (e) { setText(String(e)); setState('idle'); }
  }
  return <><button onClick={toggle} disabled={state === 'loading'}>{state === 'listening' ? 'Stop' : 'Start'}</button><p>{text}</p></>;
}
