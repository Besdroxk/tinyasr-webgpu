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

# Corrections that upstream does not have yet (issue and pull request numbers of dkaraush/tinyasr). Each one was measured
# here before it was taken over; docs/upstream.md lists them.
edit('model.rs', [
  # 165: the decoder's context before the first token is padded with zeros in training, not with blanks
  ("/// The decoder's token embeddings (vocabulary x d):", """/// The decoder context before the first token: a zero row, as training pads it.
const NO_TOKEN: u32 = u32::MAX;

fn start_context(n: usize) -> Vec<u32> {
    let mut ctx = vec![NO_TOKEN; n];
    if let Some(last) = ctx.last_mut() {
        *last = 0;
    }
    ctx
}

/// The decoder's token embeddings (vocabulary x d):""", 1),
  ("    fn row_into(&self, id: u32, out: &mut [f32]) {\n", """    fn row_into(&self, id: u32, out: &mut [f32]) {
        if id == NO_TOKEN {
            let (Emb::F32(_, d) | Emb::I8 { d, .. }) = self;
            return out[..*d].fill(0.0);
        }
""", 1),
  ("        let ctx = vec![0; m.context];\n", "        let ctx = start_context(m.context);\n", 1),
  ("            let mut ctx = vec![0u32; self.context];\n            ctx.extend(&ids);", "            let mut ctx = start_context(self.context);\n            ctx.extend(&ids);", 1),
  # 91, 160: on fast speech the beam can end with (almost) no text where greedy has it
  ("""        let search = || {
            if beam > 1 {
                if let Some(dur) = &self.dur {
                    return self.beam_tdt(dur, enc, te, lang, beam, ctx);
                }""", """        let greedy = || self.greedy(enc, te, lang, &mut Decoding::new(self, lang), 0);
        // a beam that lost most of the text: greedy's stays. Looked at only where the beam wrote little for the time.
        let checked = |best: Vec<Token>| {
            if best.len() * SPARSE >= te {
                return best;
            }
            let g = greedy();
            if best.len() * 2 < g.len() { g } else { best }
        };
        let search = || {
            if beam > 1 {
                if let Some(dur) = &self.dur {
                    return checked(self.beam_tdt(dur, enc, te, lang, beam, ctx));
                }""", 1),
  ("                return Model::best(&hyps);\n            }\n            let mut dec = Decoding::new(self, lang);\n            self.greedy(enc, te, lang, &mut dec, 0)\n", "                return checked(Model::best(&hyps));\n            }\n            greedy()\n", 1),
  ("/// Most zero-duration tokens on one frame", "/// Fewer tokens than one in this many encoder frames (40 ms) is little text for speech.\nconst SPARSE: usize = 10;\n\n/// Most zero-duration tokens on one frame", 1),
])
edit('text.rs', [
  # Chinese text can come without any space: one word for the whole region, which then cannot be cut, and is dropped or
  # kept as a whole. The recognizers therefore work on the same units as the output.
  # (units are made again for the output: each keeps the time of its last character)
  ("lp: w.lp, ts: alloc::vec![(0, t)], join: k > 0 || w.join });\n    }\n}\n\n/// Word times", "lp: w.lp, ts: alloc::vec![(0, t), (b1 - b0, te)], join: k > 0 || w.join });\n    }\n}\n\n/// Word times", 1),
  ("/// Timed units inside words, as the model file says", '''/// The words of a decoding as the recognizers keep them: in a language without spaces one per character.
pub fn region_words(pieces: &[String], tk: &[Token], mode: Units) -> Vec<W> {
    let ws = words(pieces, tk, 0.0);
    if mode == Units::Char { units(ws, mode) } else { ws }
}

/// Timed units inside words, as the model file says''', 1),
])
edit('context.rs', [
  # 120, 144, 157: phrases the application names, next to the text that rare words are taken from
  ("""        let refs: Vec<&str> = phrases.iter().map(|s| s.as_str()).collect();
        Self::from_phrases(pieces, allowed_ids, &refs, score)
    }
""", """        let refs: Vec<&str> = phrases.iter().map(|s| s.as_str()).collect();
        Self::build(pieces, allowed_ids, &refs, &[], score)
    }

    /// Both: the rare words of `sources`, and `phrases` as they are.
    pub fn from_hints(pieces: &[String], allowed_ids: &[u32], sources: &[(&str, f32)], phrases: &[&str], score: f32) -> Option<Self> {
        let rare = extract_phrases(pieces, allowed_ids, sources, MAX_PHRASES);
        let refs: Vec<&str> = rare.iter().map(|s| s.as_str()).collect();
        Self::build(pieces, allowed_ids, &refs, phrases, score)
    }
""", 1),
  ("""    /// Returns `None` if none of the phrases encode into >= 2 valid tokens.
    pub fn from_phrases(pieces: &[String], allowed_ids: &[u32], phrases: &[&str], score: f32) -> Option<Self> {
""", """    /// Returns `None` if none of the phrases can be written with the language's tokens.
    pub fn from_phrases(pieces: &[String], allowed_ids: &[u32], phrases: &[&str], score: f32) -> Option<Self> {
        Self::build(pieces, allowed_ids, &[], phrases, score)
    }

    /// `rare`: found words, left out if one token writes them (the model knows those); `named`: explicit phrases.
    fn build(pieces: &[String], allowed_ids: &[u32], rare: &[&str], named: &[&str], score: f32) -> Option<Self> {
""", 1),
  ("        for &raw in phrases.iter().take(MAX_PHRASES * 2) {\n", "        for (&raw, least) in rare.iter().map(|p| (p, 2)).chain(named.iter().take(MAX_NAMED).map(|p| (p, 1))) {\n", 1),
  # a phrase of a script without spaces can begin anywhere, not only where a word does
  ("                if let Some(ids) = bpe.encode_phrase(&v) {\n", """                let inside = if v.starts_with(unspaced) { bpe.encode_from("", &v) } else { None };
                for ids in bpe.encode_phrase(&v).into_iter().chain(inside) {
""", 1),
  ("    fn encode_word(&self, word: &str) -> Option<Vec<u32>> {\n", """    fn encode_word(&self, word: &str) -> Option<Vec<u32>> {
        self.encode_from("▁", word)
    }

    /// `word` after `start`: "▁" where a word begins, "" inside a text without spaces.
    fn encode_from(&self, start: &str, word: &str) -> Option<Vec<u32>> {
""", 1),
  ("        s.push('▁');\n        s.push_str(word);", "        s.push_str(start);\n        s.push_str(word);", 1),
  ("fn to_lower(s: &str) -> String {", """/// A letter of a script written without spaces between words: Chinese, Japanese, Thai, Lao, Burmese, Khmer.
fn unspaced(c: char) -> bool {
    matches!(c, '\\u{0E00}'..='\\u{0EFF}' | '\\u{1000}'..='\\u{109F}' | '\\u{1780}'..='\\u{17FF}')
        || c >= '\\u{2E80}' && c.is_alphabetic() && !('\\u{AC00}'..='\\u{D7A3}').contains(&c)
}

fn to_lower(s: &str) -> String {""", 1),
  ("ids.len() >= 2 && ids.len() <= 12 &&", "ids.len() >= least && ids.len() <= MAX_TOKENS &&", 1),
  ("#[derive(Clone, Debug)]\nstruct Node {", "/// Most explicit phrases of a graph, and most tokens of a phrase.\nconst MAX_NAMED: usize = 1024;\nconst MAX_TOKENS: usize = 20;\n\n#[derive(Clone, Debug)]\nstruct Node {", 1),
])
edit('model.rs', [
  ("    /// Build a per-language context biasing graph from explicit hotword phrases.\n", """    /// Build a per-language context biasing graph from raw text and explicit phrases.
    pub fn build_hints(&self, lang: usize, sources: &[(&str, f32)], phrases: &[&str], score: f32) -> Option<crate::context::ContextGraph> {
        let (_, ids) = self.joiner.out.get(lang)?;
        crate::context::ContextGraph::from_hints(&self.pieces, ids, sources, phrases, score)
    }

    /// Build a per-language context biasing graph from explicit hotword phrases.
""", 1),
  # 158: greedy keeps one text, so context could not change it
  ("        let greedy = || self.greedy(", "        let beam = if ctx.is_some() { beam.max(2) } else { beam };\n        let greedy = || self.greedy(", 1),
])
for f, doc in (('file.rs', "    /// Bias beam search toward explicit hotword phrases."), ('session.rs', "    /// Bias full-context re-decodes toward explicit hotword phrases.")):
    edit(f, [(doc, """    /// Bias toward the rare words of raw text and toward explicit phrases; nothing in both clears it.
    pub fn set_hints(&mut self, sources: &[(&str, f32)], phrases: &[&str], score: f32) {
        self.ctx_graph = self.m.asr.build_hints(self.lang, sources, phrases, score);
    }

""" + doc, 1)])
edit('file.rs', [
  ("words(&self.m.asr.pieces, &tk, 0.0)", "region_words(&self.m.asr.pieces, &tk, self.m.asr.langs[self.lang].units)", 1),
  ("units, words}", "region_words, units}", 1),
])
edit('lib.rs', [
  # 119: without the end-of-turn head its pass over the turn gives nothing
  ("        self.asr.full_head(turn, lang)", "        if !self.asr.has_head() {\n            return None;\n        }\n        self.asr.full_head(turn, lang)", 1),
])
edit('session.rs', [
  # 133: nobody reads what the stream says about the padding at the end
  ("        if !self.skip_stream {\n            self.stream.finish();\n        }\n", "", 1),
  # 30, 132: a re-decode can time the first word after a cut a little before the cut
  ("        let mut open: Vec<W> = all.into_iter().filter(|w| w.t >= o0).collect();\n", """        let frozen = |w: &W| self.last_frozen.iter().any(|(_, f)| *f == norm(&w.w));
        let mut open: Vec<W> = all.into_iter().filter(|w| w.t >= o0 || (w.t >= o0 - BEFORE_CUT && !frozen(w))).collect();
""", 1),
  ("/// Silence after the audio of a full pass", "/// How far before a cut a re-decode may time the first word after it (s).\nconst BEFORE_CUT: f64 = 0.25;\n/// Silence after the audio of a full pass", 1),
  ("words(&self.m.asr.pieces, &self.stoks, 0.0)", "region_words(&self.m.asr.pieces, &self.stoks, self.m.asr.langs[self.lang].units)", 1),
  ("words(&self.m.asr.pieces, &tk, 0.0)", "region_words(&self.m.asr.pieces, &tk, self.m.asr.langs[self.lang].units)", 1),
  ("units, words}", "region_words, units}", 1),
  # 72, 171: past CAP the next re-decode no longer waits for a multiple of the last one's time
  ("            && (self.pos - self.full_at) as f64 >= self.gap\n", "            && ((self.pos - self.full_at) as f64 >= self.gap || (self.pos - self.open0 >= CAP && self.pos - self.full_at >= CAP / 4))\n", 1),
  # 72, 96, 123, 127: past CAP the open region is cut in any case
  ("""            if !heard || !self.prev_ends.iter().any(|(te, w)| (te - ws[j].te).abs() < 0.12 && *w == norm(&ws[j].w)) {
                return;
            }
            let cut = at(j);
            self.freeze(j + 1, cut, SR);
            return;
        }
""", """            let confirmed = heard && self.prev_ends.iter().any(|(te, w)| (te - ws[j].te).abs() < 0.12 && *w == norm(&ws[j].w));
            if confirmed || self.dec_len > CAP {
                let cut = at(j);
                self.freeze(j + 1, cut, SR);
            }
            return;
        }
""", 1),
  ("""        if self.dec_len > CAP && ws.len() > 1 {
            if let Some(j) = longest_pause(ws) {
                let cut = at(j);
                self.freeze(j + 1, cut, CTX);
            }
        }
""", """        if self.dec_len > CAP && ws.len() > 1 {
            let j = longest_pause(ws).unwrap_or(ws.len() - 2);
            let cut = at(j);
            self.freeze(j + 1, cut, CTX);
        } else if self.dec_len > CAP && ws.is_empty() {
            // speech to the VAD, but the model writes nothing: done with this audio, as at the end of a sentence
            self.open0 = self.pos - FR;
            self.ctx_len = 0;
            self.trim();
        }
""", 1),
  # 176, 181: silence before and between turns is kept only as far back as the end-of-turn head listens
  ("        self.vf.push(voiced);\n", """        self.vf.push(voiced);
        let idle = if self.opt.low_cpu { 10 * SR } else { 30 * SR };
        if !self.spoke && self.open.is_empty() && self.pos - self.open0 >= idle + CTX {
            self.open0 = self.pos - idle;
            self.trim();
        }
""", 1),
])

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
  ('let slice = &enc[start * z.enc_dim..end * z.enc_dim];', 'let slice = &enc[start * enc_dim..end * enc_dim];', 1),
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
  ('        let ctx = start_context(m.context);\n        let n = m.lstm', """        let ctx = start_context(m.context);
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
  ('self.redecode(true);', 'self.redecode(true).await;', 2),
  ('self.redecode(false);', 'self.redecode(false).await;', 1), ('self.close_last();', 'self.close_last().await;', 1),
  ('    fn redecode(', '    async fn redecode(', 1), ('let tk = self.m.asr.full(&x, self.lang, beam, true, self.ctx_graph.as_ref());', '// (those refreshes stay greedy, so without context)\n        let ctx = if self.opt.low_cpu && !final_pass { None } else { self.ctx_graph.as_ref() };\n        let tk = self.m.asr.full(&x, self.lang, beam, self.opt.low_cpu, ctx).await;', 1),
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
s = s.replace('fn put(out', 'pub(crate) fn put(out').replace('\nfn words(', '\npub(crate) fn words(').replace('unsafe fn samples', 'pub(crate) unsafe fn samples').replace('\nunsafe fn text<', '\npub(crate) unsafe fn text<')
f.write_text(s if s.startswith(NOTICE) else NOTICE + s, encoding='utf-8', newline='\n')

c = root.parent / 'Cargo.toml'
t = c.read_text(encoding='utf-8')
assert t.count('c-api = []') == 1
c.write_text(t.replace('c-api = []', 'c-api = []\n# the original CPU encoder behind dbg_* exports, for the tests\ndebug = []'), encoding='utf-8', newline='\n')
