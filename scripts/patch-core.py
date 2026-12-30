"""Turns the upstream tinyasr sources (argv[1]) into the core used by the WebGPU backend (in place): the encoder is
asynchronous and outside, decoder states are kept by text (history.rs), the decoder has WebAssembly kernels (dot.rs).
Every edit asserts how often it matches, so an upstream change that needs attention fails loudly."""
import re, sys, pathlib
root = pathlib.Path(sys.argv[1]) / 'src'
NOTICE = '// Changed for tinyasr-webgpu by scripts/patch-core.py: an asynchronous encoder outside this library, faster decoding.\n'
def edit(name, subs):
    p = root / name; s = p.read_text(encoding='utf-8').replace('\r\n', '\n')
    for old, new, n in subs:
        c = s.count(old)
        assert c == n, f'{name}: {old!r} found {c}, expected {n}'
        s = s.replace(old, new)
    if not s.startswith(NOTICE): s = NOTICE + s
    p.write_text(s, encoding='utf-8', newline='\n')

DEBUG_CHUNK = '''    /// Encoder output of one feature window (tests).
    #[cfg(feature = "debug")]
    pub fn debug_chunk(&mut self, feats: &[f32]) -> (Vec<f32>, usize) {
        use core::future::Future;
        self.keep_enc = true;
        self.enc.clear();
        let _ = core::pin::pin!(self.chunk(feats)).poll(&mut core::task::Context::from_waker(core::task::Waker::noop()));
        self.chunks += 1;
        let d = self.m.stacks.iter().map(|s| s.dim).max().unwrap_or(1);
        (self.enc.clone(), self.enc.len() / d)
    }

'''
DEBUG_WINDOW = '''    /// Zapformer's streaming window (tests).
    #[cfg(feature = "debug")]
    pub fn debug_window(&self, feats: &[f32], t: usize, lang: usize) -> (Vec<f32>, usize) {
        self.zap.as_ref().map_or((Vec::new(), 0), |z| z.encode(feats, t, &self.lang_vec[lang], self.chunk, self.left))
    }

'''
edit('model.rs', [
  ('pub struct Model {\n    head:', 'pub struct Model {\n    /// The encoder runs outside (WebGPU): (first stack width, encoder output width, Zapformer).\n    pub(crate) ext: Option<(usize, usize, bool)>,\n    head:', 1),
  ('        let (embed, stacks, out_down, zap, d0, enc_dim, pos_dim) = if is_zap {',
   '        let ext = if w.cfg.contains_key("ext_encoder") { Some((w.c("ext_d0", 4, 4096)?, w.c("ext_enc_dim", 4, 65536)?, is_zap)) } else { None };\n        let (embed, stacks, out_down, zap, d0, enc_dim, pos_dim) = if let Some((d0, enc_dim, _)) = ext {\n            (None, Vec::new(), Vec::new(), None, d0, enc_dim, 0usize)\n        } else if is_zap {', 1),
  ('        Ok(Model {\n            head,', '        Ok(Model {\n            ext,\n            head,', 1),
  ('    pub fn encode_full(&self, feats: &[f32], t: usize, lang: usize) -> (Vec<f32>, usize) {\n',
   '    pub async fn encode_full(&self, feats: &[f32], t: usize, lang: usize) -> (Vec<f32>, usize) {\n        if self.ext.is_some() {\n            return crate::ext::encode(crate::ext::FULL, 0, feats, t, lang).await;\n        }\n', 1),
  ('    pub fn full(&self, audio', '    pub async fn full(&self, audio', 1),
  ('    pub fn encode_audio(', '    pub async fn encode_audio(', 1),
  ('    pub fn full_head(', '    pub async fn full_head(', 1),
  ('match self.encode_audio(audio, lang) {', 'match self.encode_audio(audio, lang).await {', 2),
  ('Some(self.encode_full(&feats, t, lang))', 'Some(self.encode_full(&feats, t, lang).await)', 1),
  ('let d = self.zap.as_ref().map_or_else(|| self.stacks.iter().map(|s| s.dim).max().unwrap_or(0), |z| z.enc_dim);',
   'let d = match self.ext { Some((_, d, _)) => d, None => self.zap.as_ref().map_or_else(|| self.stacks.iter().map(|s| s.dim).max().unwrap_or(0), |z| z.enc_dim) };', 1),
  ('    pub fn accept(&mut self, x: &[f32]) -> Vec<Token> {', '    pub async fn accept(&mut self, x: &[f32]) -> Vec<Token> {', 1),
  ('.to_vec());\n            out.extend(t);', '.to_vec()).await;\n            out.extend(t);', 1),
  ('    pub fn finish(&mut self) -> Vec<Token> {', '    pub async fn finish(&mut self) -> Vec<Token> {', 1),
  ('let mut out = self.accept(&pad);', 'let mut out = self.accept(&pad).await;', 1),
  ('out.extend(self.accept(&[]));', 'out.extend(self.accept(&[]).await);', 1),
  ('    fn chunk(&mut self, feats: &[f32]) -> Vec<Token> {', '    async fn chunk(&mut self, feats: &[f32]) -> Vec<Token> {', 1),
  ('        if let Some(z) = &m.zap {\n            // Sliding', '        if m.zap.is_some() || m.ext.is_some_and(|e| e.2) {\n            // Sliding', 1),
  ('            let (enc, te) = z.encode(&self.zap_feats, nf, &m.lang_vec[self.lang], m.chunk, m.left);',
   '            let ((enc, te), enc_dim) = match (&m.zap, m.ext) {\n                (Some(z), _) => (z.encode(&self.zap_feats, nf, &m.lang_vec[self.lang], m.chunk, m.left), z.enc_dim),\n                (None, e) => (crate::ext::encode(crate::ext::WINDOW, self.id, &self.zap_feats, nf, self.lang).await, e.map_or(0, |e| e.1)),\n            };', 1),
  ('let off = (te - take) * z.enc_dim;', 'let off = (te - take) * enc_dim;', 1),
  ('let slice = &enc[off..te * z.enc_dim];', 'let slice = &enc[off..te * enc_dim];', 1),
  ('        let Some(emb) = &m.embed else {\n            return Vec::new();\n        };\n        let (x, tc)',
   '        if m.ext.is_some() {\n            // the encoder keeps this stream\'s state (attention, convolution and front-end caches) on its side\n            let (enc, te) = crate::ext::encode(crate::ext::CHUNK, self.id, feats, win, self.lang).await;\n            if self.keep_enc {\n                self.enc.extend_from_slice(&enc);\n            }\n            return m.greedy(&enc, te, self.lang, &mut self.dec, (self.chunks * m.chunk / 2) as u32);\n        }\n        let Some(emb) = &m.embed else {\n            return Vec::new();\n        };\n        let (x, tc)', 1),
  ('    pub fn window(&self) -> usize {', DEBUG_CHUNK + '    pub fn window(&self) -> usize {', 1),
  ('    pub fn has_head(&self)', DEBUG_WINDOW + '    pub fn has_head(&self)', 1),
  ('pub struct Stream<\'m> {\n    m: &\'m Model,', 'pub struct Stream<\'m> {\n    pub(crate) id: u32,\n    m: &\'m Model,', 1),
  ('        Stream {\n            m,', '        Stream {\n            id: crate::ext::stream_id(),\n            m,', 1),
])
# decoder states are kept by token history (history.rs)
edit('model.rs', [
  ('pub struct Decoding {\n', 'pub struct Decoding {\n    at: crate::history::At, // where its text is in `Model::seen`\n', 1),
  ('pub struct Model {\n    /// The encoder', 'pub struct Model {\n    seen: crate::history::Histories,\n    /// The encoder', 1),
  ('        Ok(Model {\n            ext,', '        Ok(Model {\n            seen: crate::history::Histories::new(),\n            ext,', 1),
  ('        let ctx = vec![0; m.context];\n        let n = m.lstm', """        let ctx = vec![0; m.context];
        {
            let t = m.seen.lock();
            if let Some(at) = t.root(lang) {
                let s = t.node(at);
                return Decoding { at, ctx, out: s.out.clone(), h: s.h.clone(), c: s.c.clone(), lang, skip: 0, run: 0 };
            }
        }
        let n = m.lstm""", 1),
  ('        Decoding { ctx, out, h, c, lang, skip: 0, run: 0 }\n', '        let at = m.seen.lock().put_root(lang, &h, &c, &out);\n        Decoding { at, ctx, out, h, c, lang, skip: 0, run: 0 }\n', 1),
  ('            dec: Decoding::new(m, lang),', '            dec: Decoding { at: Default::default(), ..Decoding::new(m, lang) }, // an endless text, never decoded again', 1),
  ('            dec.lang = lang;\n', '            dec.lang = lang;\n            dec.at = Default::default();\n', 1),
  ('    fn advance(&self, dec: &mut Decoding, id: u32) {\n        dec.ctx.push(id);\n', '    fn advance(&self, dec: &mut Decoding, id: u32) {\n        if self.seen_before(dec, id) {\n            return;\n        }\n        dec.ctx.push(id);\n', 1),
  ('        dec.out = self.decoder_out(&dec.ctx, &dec.h, dec.lang);\n    }\n', """        dec.out = self.decoder_out(&dec.ctx, &dec.h, dec.lang);
        dec.at = self.seen.lock().put(dec.at, id, &dec.h, &dec.c, &dec.out);
    }

    /// `advance` from the kept states, if this text was decoded before.
    fn seen_before(&self, dec: &mut Decoding, id: u32) -> bool {
        let t = self.seen.lock();
        let Some(at) = t.next(dec.at, id) else { return false };
        let s = t.node(at);
        dec.ctx.push(id);
        dec.h.copy_from_slice(&s.h);
        dec.c.copy_from_slice(&s.c);
        dec.out.copy_from_slice(&s.out);
        dec.at = at;
        true
    }

    /// `advance` for several hypotheses: the new texts as one batch.
    fn advance_batch(&self, decs: &mut [&mut Decoding], ids: &[u32], ihc: &mut IhCache) {
        let mut new: Vec<&mut Decoding> = Vec::with_capacity(decs.len());
        let mut new_ids = Vec::with_capacity(decs.len());
        for (dec, &id) in decs.iter_mut().zip(ids) {
            if !self.seen_before(dec, id) {
                new.push(dec);
                new_ids.push(id);
            }
        }
        self.advance_new(&mut new, &new_ids, ihc);
        let mut t = self.seen.lock();
        for (dec, &id) in new.iter_mut().zip(&new_ids) {
            dec.at = t.put(dec.at, id, &dec.h, &dec.c, &dec.out);
        }
    }
""", 1),
  ('    fn advance_batch(&self, decs: &mut [&mut Decoding], ids: &[u32], ihc: &mut IhCache) {\n        let n = decs.len();', '    fn advance_new(&self, decs: &mut [&mut Decoding], ids: &[u32], ihc: &mut IhCache) {\n        let n = decs.len();', 1),
  ("""                for &i in [0].iter().chain(&ids) {
                    l.step(&self.dec_emb.row(i), &mut hs, &mut cs);
                }
""", """                let mut rest = &ids[..];
                {
                    let t = self.seen.lock();
                    if let Some(mut at) = t.root(lang) {
                        while let Some(n) = rest.first().and_then(|&i| t.next(at, i)) {
                            at = n;
                            rest = &rest[1..];
                        }
                        hs.copy_from_slice(&t.node(at).h);
                        cs.copy_from_slice(&t.node(at).c);
                    } else {
                        drop(t);
                        l.step(&self.dec_emb.row(0), &mut hs, &mut cs);
                    }
                }
                for &i in rest {
                    l.step(&self.dec_emb.row(i), &mut hs, &mut cs);
                }
""", 1),
])
# the joiner's output layer: integer products for WebAssembly (dot.rs)
edit('kernels.rs', [
  ("                q[(panel * k + p) * NR + l] = code(j, p);\n", "                q[place8(panel, k, p, l)] = code(j, p);\n", 1),
  ("/// int8 weights with one scale per output row, multiplied in f32:", """/// Where weight (output `panel` * NR + `l`, input `p`) of a `QuantF` is. In WebAssembly the inputs come in pairs, as
/// `dot::panels` takes them.
#[inline(always)]
fn place8(panel: usize, k: usize, p: usize, l: usize) -> usize {
    if pairs8(k) { (panel * k + (p & !1)) * NR + 2 * l + (p & 1) } else { (panel * k + p) * NR + l }
}
/// Whether `dot::panels` multiplies this layer.
const fn pairs8(k: usize) -> bool {
    cfg!(all(target_arch = "wasm32", target_feature = "simd128")) && k % 2 == 0 && k <= 512
}

/// int8 weights with one scale per output row, multiplied in f32:""", 1),
  ("""        for (o, q) in scratch[..k * NR].chunks_exact_mut(NR).zip(q.chunks_exact(NR)) {
""", """        if pairs8(k) {
            for p in 0..k {
                for l in 0..NR {
                    scratch[p * NR + l] = q[place8(0, k, p, l)] as f32 * s[l];
                }
            }
            return &scratch[..k * NR];
        }
        for (o, q) in scratch[..k * NR].chunks_exact_mut(NR).zip(q.chunks_exact(NR)) {
""", 1),
  ("""        let ng = k / g;
        let mask = i8x16_splat(0xf0u8 as i8);
""", """        #[cfg(not(target_feature = "relaxed-simd"))]
        if RP == 1 {
            // SAFETY: the same contract.
            return unsafe { crate::dot::tile::<INT4>(a, sa, w, sw, k, g, &mut t[0]) };
        }
        let ng = k / g;
        let mask = i8x16_splat(0xf0u8 as i8);
""", 1),
  ("""        let (n, k) = (self.n, self.k);
        let w = (jp1 - jp0) * NR;
        // few rows on x86-64""", """        let (n, k) = (self.n, self.k);
        let w = (jp1 - jp0) * NR;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if pairs8(k) {
            return crate::dot::panels(&self.q, &self.s, a, m, n, k, bias, jp0, jp1, o);
        }
        // few rows on x86-64""", 1),
])
edit('session.rs', [
  ('    pub fn push(&mut self, x: &[f32]) -> Vec<Event> {\n        let m = self.m;\n        m.with_threads(|| self.push_here(x))', '    pub async fn push(&mut self, x: &[f32]) -> Vec<Event> {\n        let r = self.push_here(x).await;\n        crate::pool::clear();\n        r', 1),
  ('    fn push_here(', '    async fn push_here(', 1), ('            self.frame(f);', '            self.frame(f).await;', 1),
  ('    pub fn finish(&mut self) -> Vec<Event> {\n        let m = self.m;\n        m.with_threads(|| self.finish_here())', '    pub async fn finish(&mut self) -> Vec<Event> {\n        let r = self.finish_here().await;\n        crate::pool::clear();\n        r', 1),
  ('    fn finish_here(', '    async fn finish_here(', 1), ('            self.frame(&rest);', '            self.frame(&rest).await;', 1),
  ('self.stream.finish();', 'self.stream.finish().await;', 1), ('self.redecode(true);', 'self.redecode(true).await;', 2),
  ('self.redecode(false);', 'self.redecode(false).await;', 1), ('self.close_last();', 'self.close_last().await;', 1),
  ('    fn redecode(', '    async fn redecode(', 1), ('true, self.ctx_graph.as_ref());', 'self.opt.low_cpu, self.ctx_graph.as_ref()).await;', 1),
  ('        // the search on this thread: other threads sleep through its small steps (fewer cycles, a few ms later);\n', '        // the search on all threads (upstream: on this one): with the encoder on the GPU it is most of the time; one in low_cpu mode;\n', 1),
  ('    fn end_sentence(', '    async fn end_sentence(', 1), ('self.end_sentence();', 'self.end_sentence().await;', 2),
  ('    fn close_last(', '    async fn close_last(', 1), ('self.m.eou(&turn, self.lang) else', 'self.m.eou(&turn, self.lang).await else', 1),
  ('    fn frame(&mut self, fr', '    async fn frame(&mut self, fr', 1), ('self.stream.accept(fr);', 'self.stream.accept(fr).await;', 1),
  ('self.m.eou(self.audio(from, self.pos), self.lang) {', 'self.m.eou(self.audio(from, self.pos), self.lang).await {', 1),
  ('self.m.eou(x, self.lang) {', 'self.m.eou(x, self.lang).await {', 1),
  ('    pub fn lang(&self) -> &str {', '    /// The id of this session\'s stream in requests to an external encoder.\n    pub fn stream_id(&self) -> u32 {\n        self.stream.id\n    }\n\n    pub fn lang(&self) -> &str {', 1),
])
edit('file.rs', [
  ('impl Iterator for Transcription<\'_> {\n    type Item = Vec<Word>;\n\n    fn next(&mut self)', 'impl Transcription<\'_> {\n    /// The next decoded piece, if there is one yet.\n    pub async fn next(&mut self)', 1),
  ('m.with_threads(|| self.next_here())', 'self.next_here().await', 3), ('    fn next_here(', '    async fn next_here(', 1),
  ('self.m.asr.encode_audio(&x, self.lang);', 'self.m.asr.encode_audio(&x, self.lang).await;', 1),
  ('self.m.eou(self.audio_slice(from, b), self.lang)', 'self.m.eou(self.audio_slice(from, b), self.lang).await', 1),
  ('self.beam, false, cg), map)\n                }', 'self.beam, false, cg).await, map)\n                }', 1),
  ('(self.m.eou(&turn, self.lang), ws.last_mut())', '(self.m.eou(&turn, self.lang).await, ws.last_mut())', 1),
])
edit('lib.rs', [
  ('mod context;\n', 'mod context;\nmod dot;\npub mod ext;\nmod history;\n', 1), ('    fn eou(&self', '    async fn eou(&self', 1),
  ('self.asr.full_head(turn, lang).1', 'self.asr.full_head(turn, lang).await.1', 1),
])
f = root / 'ffi.rs'; s = f.read_text(encoding='utf-8').replace('\r\n', '\n')
def cut(s, a, b):
    i = s.index(a); j = s.index(b, i); return s[:i] + s[j:]
s = cut(s, '/// Feed n samples (16 kHz); returns the events', '/// The session\'s language code')
s = cut(s, '/// The next piece\'s final words', '/// How far the file is recognized')
s = s.replace('pub struct CSession {\n    m:', 'pub struct CSession {\n    pub(crate) m:').replace('    s: Session<\'static>,\n    out: Vec<u8>', '    pub(crate) s: Session<\'static>')
s = s.replace('pub struct CFile {\n    m:', 'pub struct CFile {\n    pub(crate) m:').replace('    f: Transcription<\'static>,\n    out: Vec<u8>', '    pub(crate) f: Transcription<\'static>')
s = s.replace('CSession { m, s, out: Vec::new() }', 'CSession { m, s }').replace('CFile { m, f, out: Vec::new() }', 'CFile { m, f }')
s = s.replace('fn put(out', 'pub(crate) fn put(out').replace('\nfn words(', '\npub(crate) fn words(').replace('unsafe fn samples', 'pub(crate) unsafe fn samples')
f.write_text(s if s.startswith(NOTICE) else NOTICE + s, encoding='utf-8', newline='\n')

c = root.parent / 'Cargo.toml'
t = c.read_text(encoding='utf-8')
assert t.count('c-api = []') == 1
c.write_text(t.replace('c-api = []', 'c-api = []\n# the original CPU encoder behind dbg_* exports, for the tests\ndebug = []'), encoding='utf-8', newline='\n')
