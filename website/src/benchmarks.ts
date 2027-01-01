/** The numbers of the front page, straight from the benchmark's results. */
import enRuUk from '../../bench/results/speed-en-ru-uk.json';
import bn from '../../bench/results/speed-bn.json';

const seconds = (v: number) => `${v.toFixed(2)} s`, times = (v: number) => `${v.toFixed(1)}×`;
export const machine = { cpu: enRuUk.cpu.replace(/ \d+-Core Processor/, ''), gpu: 'AMD Radeon RX 6600 XT', audio: enRuUk.audioSeconds };
export const speed = [
  { model: 'English, Russian, Ukrainian', runs: enRuUk.configurations },
  { model: 'Bengali', runs: bn.configurations },
].flatMap(({ model, runs }) => ([1, 4] as const).map((n) => {
  const gpu = runs[n === 1 ? 'webgpu, 1 thread' : 'webgpu, 4 threads'].file60s.beam4s, original = runs[n === 1 ? 'original, 1 thread' : 'original, 4 threads'].file60s.beam4s;
  return { model, threads: n, webgpu: seconds(gpu), original: seconds(original), faster: times(original / gpu) };
}));
