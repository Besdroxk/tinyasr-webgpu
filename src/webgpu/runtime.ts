/** Thin layer over WebGPU: pipelines, pooled buffers, and plans (fixed lists of dispatches that run for any length). */
import type { Kernel } from './kernels.js';

const SLOT = 256; // uniform bytes per dispatch (minUniformBufferOffsetAlignment's largest value)

/** Parameters of one dispatch: up to 4 + 4 + 4 u32, 4 f32, and the workgroup counts. */
export interface Dispatch {
  a?: number[];
  b?: number[];
  c?: number[];
  f?: number[];
  wg: [number, number?, number?];
}

type Data = ArrayBufferView<ArrayBuffer>;

export class Gpu {
  private pipelines = new Map<string, { pipe: GPUComputePipeline; layout: GPUBindGroupLayout }>();
  private layouts = new Map<string, GPUBindGroupLayout>();
  private pending: Promise<unknown>[] = [];
  /** Bytes of the buffers alive now, and the most there were. */
  bytes = 0;
  peakBytes = 0;

  constructor(readonly device: GPUDevice) {}

  buffer(size: number, usage: number = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC): GPUBuffer {
    size = Math.max(16, Math.ceil(size / 16) * 16);
    const { maxStorageBufferBindingSize: most, maxBufferSize } = this.device.limits;
    if (size > maxBufferSize || (usage & GPUBufferUsage.STORAGE && size > most)) {
      throw new RangeError(`a GPU buffer of ${size} bytes exceeds this device's limit (${Math.min(most, maxBufferSize)})`);
    }
    this.bytes += size;
    this.peakBytes = Math.max(this.peakBytes, this.bytes);
    return this.device.createBuffer({ size, usage });
  }

  free(b: GPUBuffer): void {
    this.bytes -= b.size;
    b.destroy();
  }

  /** A storage buffer with this content (written straight from the model file's bytes; padded to 4). */
  upload(data: Data): GPUBuffer {
    const b = this.buffer(data.byteLength);
    this.write(b, data);
    return b;
  }

  write(b: GPUBuffer, data: Data, offset = 0): void {
    const n = data.byteLength & ~3;
    if (n) this.device.queue.writeBuffer(b, offset, data.buffer, data.byteOffset, n);
    if (n < data.byteLength) {
      const tail = new Uint8Array(4);
      tail.set(new Uint8Array(data.buffer, data.byteOffset + n, data.byteLength - n));
      this.device.queue.writeBuffer(b, offset + n, tail);
    }
  }

  private layout(sig: string): GPUBindGroupLayout {
    let l = this.layouts.get(sig);
    if (!l) {
      l = this.device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 64 } },
          ...[...sig].map((c, i): GPUBindGroupLayoutEntry => ({
            binding: i + 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: c === 'r' ? 'read-only-storage' : 'storage' },
          })),
        ],
      });
      this.layouts.set(sig, l);
    }
    return l;
  }

  /** The kernel's pipeline, compiled in the background: `ready` waits for all of them. */
  pipeline(k: Kernel): { pipe: GPUComputePipeline; layout: GPUBindGroupLayout } {
    let e = this.pipelines.get(k.code);
    if (!e) {
      const layout = this.layout(k.sig);
      const slot = { pipe: undefined as unknown as GPUComputePipeline, layout };
      e = slot;
      this.pipelines.set(k.code, e);
      this.pending.push(this.device.createComputePipelineAsync({
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module: this.device.createShaderModule({ code: k.code }), entryPoint: 'main' },
      }).then((p) => { slot.pipe = p; }));
    }
    return e;
  }

  async ready(): Promise<void> {
    while (this.pending.length) await Promise.all(this.pending.splice(0));
  }
}

interface Op<D> {
  label: string;
  entry: { pipe: GPUComputePipeline };
  bind: GPUBindGroup;
  args: (d: D) => Dispatch;
}

/** Temporary buffers of a plan, reused as soon as an earlier step's are done with (all sized for the plan's capacity). */
export class Pool {
  private all: GPUBuffer[] = [];
  private idle: GPUBuffer[] = [];
  constructor(private gpu: Gpu) {}

  take(bytes: number): GPUBuffer {
    // the smallest that fits without wasting more than half
    const fit = this.idle.filter((b) => b.size >= bytes && b.size <= 2 * bytes + 4096).sort((a, b) => a.size - b.size)[0];
    if (fit) {
      this.idle.splice(this.idle.indexOf(fit), 1);
      return fit;
    }
    const b = this.gpu.buffer(bytes);
    this.all.push(b);
    return b;
  }

  give(...bs: GPUBuffer[]): void { this.idle.push(...bs); }
  destroy(): void { this.all.forEach((b) => this.gpu.free(b)); this.all = []; this.idle = []; }
}

/** A list of dispatches whose parameters are functions of the run's dimensions `D`. */
export class Plan<D> {
  private ops: Op<D>[] = [];
  private uniforms?: GPUBuffer;
  private key = '';
  private counts: Uint32Array = new Uint32Array(0);
  /** Set to collect GPU time per step (ns; needs the `timestamp-query` feature): for the benchmarks. */
  static profile: Map<string, number> | undefined;

  constructor(private gpu: Gpu, private maxOps = 1024) {}

  get size(): number { return this.ops.length; }

  add(label: string, k: Kernel, buffers: GPUBuffer[], args: (d: D) => Dispatch): void {
    if (this.ops.length >= this.maxOps) throw new Error('plan too long');
    this.uniforms ??= this.gpu.buffer(this.maxOps * SLOT, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const entry = this.gpu.pipeline(k);
    const bind = this.gpu.device.createBindGroup({
      layout: entry.layout,
      entries: [
        { binding: 0, resource: { buffer: this.uniforms, size: 64 } },
        ...buffers.map((buffer, i) => ({ binding: i + 1, resource: { buffer } })),
      ],
    });
    this.ops.push({ label, entry, bind, args });
  }

  /** Records the plan for dimensions `d` (`key` names them: the parameters are only rewritten when it changes). */
  encode(enc: GPUCommandEncoder, d: D, key: string): (() => Promise<void>) | undefined {
    const { ops, gpu } = this;
    if (!ops.length) return undefined;
    if (key !== this.key) {
      const u32 = new Uint32Array((ops.length * SLOT) / 4), f32 = new Float32Array(u32.buffer);
      this.counts = new Uint32Array(ops.length * 3);
      ops.forEach((op, i) => {
        const { a, b, c, f, wg } = op.args(d), o = (i * SLOT) / 4;
        if (a) u32.set(a, o);
        if (b) u32.set(b, o + 4);
        if (c) u32.set(c, o + 8);
        if (f) f32.set(f, o + 12);
        this.counts.set([wg[0], wg[1] ?? 1, wg[2] ?? 1], i * 3);
      });
      gpu.device.queue.writeBuffer(this.uniforms!, 0, u32);
      this.key = key;
    }
    const prof = Plan.profile;
    const qs = prof && gpu.device.createQuerySet({ type: 'timestamp', count: ops.length * 2 });
    let pass = qs ? undefined : enc.beginComputePass();
    ops.forEach((op, i) => {
      const x = this.counts[i * 3]!, y = this.counts[i * 3 + 1]!, z = this.counts[i * 3 + 2]!;
      if (qs) pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
      if (x && y && z) {
        pass!.setPipeline(op.entry.pipe);
        pass!.setBindGroup(0, op.bind, [i * SLOT]);
        pass!.dispatchWorkgroups(x, y, z);
      }
      if (qs) pass!.end();
    });
    if (!qs) { pass!.end(); return undefined; }
    const size = ops.length * 16;
    const res = gpu.device.createBuffer({ size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const map = gpu.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    enc.resolveQuerySet(qs, 0, ops.length * 2, res, 0);
    enc.copyBufferToBuffer(res, 0, map, 0, size);
    return async () => {
      await map.mapAsync(GPUMapMode.READ);
      const t = new BigUint64Array(map.getMappedRange());
      ops.forEach((op, i) => prof!.set(op.label, (prof!.get(op.label) ?? 0) + Number(t[2 * i + 1]! - t[2 * i]!)));
      map.destroy(); res.destroy(); qs.destroy();
    };
  }

  destroy(): void {
    if (this.uniforms) this.gpu.free(this.uniforms);
    this.uniforms = undefined;
    this.ops = [];
    this.key = '';
  }
}
