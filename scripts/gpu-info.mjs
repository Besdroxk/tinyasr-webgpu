import { create, globals } from 'webgpu'; Object.assign(globalThis, globals);
const gpu = create([]); const a = await gpu.requestAdapter({ powerPreference: 'high-performance' });
console.log(a.info.vendor, a.info.architecture, a.info.description, [...a.features].join(' ')); const l = a.limits;
console.log(l.maxStorageBufferBindingSize, l.maxBufferSize, l.maxComputeInvocationsPerWorkgroup, l.maxStorageBuffersPerShaderStage, l.maxComputeWorkgroupStorageSize); process.exit(0);
