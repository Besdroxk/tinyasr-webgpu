import { Engine } from './engine.js';
import { serve } from './host.js';

serve(new Engine(), globalThis as unknown as Parameters<typeof serve>[1]);
