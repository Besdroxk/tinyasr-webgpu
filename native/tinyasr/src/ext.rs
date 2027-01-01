//! The encoder outside this library (WebGPU). The recognition code is `async`: where it needs an encoder output it
//! leaves a request and is suspended; the host runs the encoder, hands the output over and resumes it (`Task`).
//! One poll at a time, all from the same thread; the bigger steps inside a poll go to the host's threads, if it gave any.
#![allow(unsafe_code)]

use alloc::{boxed::Box, string::String, vec::Vec};
use core::cell::{Cell, RefCell};
use core::ffi::c_char;
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};

use crate::ffi::{CFile, CSession};

/// Full context: the features of a whole segment.
pub const FULL: u32 = 0;
/// Zapformer streaming: a sliding feature window with the causal chunk mask (no state).
pub const WINDOW: u32 = 1;
/// Zipformer2 streaming: the next chunk of stream `id` (the encoder keeps the stream's state).
pub const CHUNK: u32 = 2;

struct Request {
    kind: u32,
    id: u32,
    t: usize,
    lang: usize,
    feats: Vec<f32>,
}

struct Local<T>(T);
// SAFETY: only the thread that polls touches these; helper threads run nothing but the steps' arithmetic.
unsafe impl<T> Sync for Local<T> {}

static REQ: Local<RefCell<Option<Request>>> = Local(RefCell::new(None));
static RESP: Local<RefCell<Option<(Vec<f32>, usize)>>> = Local(RefCell::new(None));
static NEXT_ID: Local<Cell<u32>> = Local(Cell::new(1));

pub(crate) fn stream_id() -> u32 {
    let id = NEXT_ID.0.get();
    NEXT_ID.0.set(id.wrapping_add(1).max(1));
    id
}

struct Wait;

impl Future for Wait {
    type Output = (Vec<f32>, usize);
    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        match RESP.0.borrow_mut().take() {
            Some(r) => Poll::Ready(r),
            None => Poll::Pending,
        }
    }
}

/// The encoder output (frames x width, frames) for `t` feature frames.
pub(crate) async fn encode(kind: u32, id: u32, feats: &[f32], t: usize, lang: usize) -> (Vec<f32>, usize) {
    *REQ.0.borrow_mut() = Some(Request { kind, id, t, lang, feats: feats[..t * 80].to_vec() });
    Wait.await
}

/// A running call (push, finish, next piece) and the encoder request it waits for.
pub struct Task {
    m: &'static crate::Models,
    f: Pin<Box<dyn Future<Output = Option<String>>>>,
    req: Option<Request>,
    resp: Option<(Vec<f32>, usize)>,
    out: Vec<u8>,
    info: [u32; 5],
}

fn task(m: &'static crate::Models, f: impl Future<Output = Option<String>> + 'static) -> *mut Task {
    Box::into_raw(Box::new(Task { m, f: Box::pin(f), req: None, resp: None, out: Vec::new(), info: [0; 5] }))
}

/// Feed n samples (copied). The session must outlive the task and run one task at a time (so for all three).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_push_task(s: *mut CSession, pcm: *const f32, n: usize) -> *mut Task {
    // SAFETY: the caller's contract above.
    let (s, x) = unsafe { (&mut *s, crate::ffi::samples(pcm, n).to_vec()) };
    task(s.m, async move { Some(crate::ffi::events_json(&s.s.push(&x).await)) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_finish_task(s: *mut CSession) -> *mut Task {
    // SAFETY: as above.
    let s = unsafe { &mut *s };
    task(s.m, async move { Some(crate::ffi::events_json(&s.s.finish().await)) })
}

/// The next piece of a file (no result: more audio is needed, or the end).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_next_task(f: *mut CFile) -> *mut Task {
    // SAFETY: as above.
    let f = unsafe { &mut *f };
    task(f.m, async move {
        let w = f.f.next().await?;
        let mut o = String::new();
        crate::ffi::words(&w, &mut o);
        Some(o)
    })
}

/// Runs the task on. 0: done without a result; 1: done, the result is at `tinyasr_task_result`; 2: it needs the
/// encoder (`tinyasr_task_request`, `tinyasr_task_response`, then poll again).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_task_poll(t: *mut Task) -> u32 {
    // SAFETY: t came from a *_task function and is not done.
    let t = unsafe { &mut *t };
    t.req = None;
    *REQ.0.borrow_mut() = None;
    *RESP.0.borrow_mut() = t.resp.take();
    let (m, f) = (t.m, &mut t.f);
    match m.with_threads(|| f.as_mut().poll(&mut Context::from_waker(Waker::noop()))) {
        Poll::Pending => {
            t.req = REQ.0.borrow_mut().take();
            2
        }
        Poll::Ready(Some(s)) => {
            crate::ffi::put(&mut t.out, &s);
            1
        }
        Poll::Ready(None) => 0,
    }
}

/// The request: kind, stream id, feature frames, language index, address of the features (frames x 80 f32).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_task_request(t: *mut Task) -> *const u32 {
    // SAFETY: as above.
    let t = unsafe { &mut *t };
    let Some(r) = &t.req else { return core::ptr::null() };
    t.info = [r.kind, r.id, r.t as u32, r.lang as u32, r.feats.as_ptr() as usize as u32];
    t.info.as_ptr()
}

/// Room for the encoder output: `frames` x `dim` f32, to be filled before the next poll.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_task_response(t: *mut Task, frames: usize, dim: usize) -> *mut f32 {
    // SAFETY: as above.
    let t = unsafe { &mut *t };
    t.req = None;
    t.resp.insert((vec![0.0; frames * dim], frames)).0.as_mut_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_task_result(t: *const Task) -> *const u8 {
    // SAFETY: as above.
    unsafe { &*t }.out.as_ptr()
}

/// Ends the task (also one that is not done: the call it stands for is then abandoned halfway).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_task_free(t: *mut Task) {
    if !t.is_null() {
        // SAFETY: as above.
        drop(unsafe { Box::from_raw(t) });
    }
}

/// # Safety: every p is null or a NUL-terminated string.
unsafe fn hints(p: [*const c_char; 4], set: impl FnOnce(&[(&str, f32)], &[&str])) {
    let [title, description, caption, phrases] = p.map(|p| unsafe { crate::ffi::text(p) });
    let named: Vec<&str> = phrases.lines().collect();
    set(&[(title, 2.0), (caption, 1.3), (description, 1.0)], &named); // the weights of tinyasr_session_set_context
}

/// As `tinyasr_session_set_context`, with phrases to favour as they are (one per line).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_set_hints(s: *mut CSession, title: *const c_char, description: *const c_char, caption: *const c_char, phrases: *const c_char, score: f32) {
    // SAFETY: s is null or came from tinyasr_session_new; the strings are null or NUL-terminated.
    if let Some(s) = unsafe { s.as_mut() } {
        unsafe { hints([title, description, caption, phrases], |t, p| s.s.set_hints(t, p, score)) };
    }
}

/// As `tinyasr_session_set_hints`, for a recording.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_set_hints(f: *mut CFile, title: *const c_char, description: *const c_char, caption: *const c_char, phrases: *const c_char, score: f32) {
    // SAFETY: as above.
    if let Some(f) = unsafe { f.as_mut() } {
        unsafe { hints([title, description, caption, phrases], |t, p| f.f.set_hints(t, p, score)) };
    }
}

/// The id of a session's stream in `CHUNK` requests.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_stream_id(s: *const CSession) -> u32 {
    // SAFETY: s came from tinyasr_session_new.
    unsafe { &*s }.s.stream_id()
}

/// The original CPU encoder, for the tests (feature `debug`): the same kinds of request, answered here.
#[cfg(feature = "debug")]
pub mod debug {
    use super::*;
    pub struct Cpu {
        m: &'static crate::Models,
        streams: Vec<(u32, crate::model::Stream<'static>)>,
        out: Vec<f32>,
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn dbg_cpu_new(m: *const crate::Models) -> *mut Cpu {
        // SAFETY: m came from tinyasr_load and outlives this.
        Box::into_raw(Box::new(Cpu { m: unsafe { &*m }, streams: Vec::new(), out: Vec::new() }))
    }
    /// Frames of the output, which is at `dbg_cpu_out`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn dbg_cpu_encode(c: *mut Cpu, kind: u32, id: u32, feats: *const f32, t: usize, lang: usize) -> usize {
        // SAFETY: c came from dbg_cpu_new; feats holds t x 80 values.
        let (c, x) = unsafe { (&mut *c, core::slice::from_raw_parts(feats, t * 80)) };
        let m = &c.m.asr;
        let (out, te) = match kind {
            FULL => {
                let mut f = Box::pin(m.encode_full(x, t, lang));
                match f.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
                    Poll::Ready(r) => r,
                    Poll::Pending => return 0,
                }
            }
            WINDOW => m.debug_window(x, t, lang),
            _ => {
                if !c.streams.iter().any(|s| s.0 == id) {
                    c.streams.push((id, m.stream(lang)));
                }
                let s = &mut c.streams.iter_mut().find(|s| s.0 == id).unwrap().1;
                s.debug_chunk(x)
            }
        };
        c.out = out;
        te
    }
    /// The streaming pass alone, as text (what live captions show before a sentence is decoded again).
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn dbg_stream_task(m: *const crate::Models, lang: usize, pcm: *const f32, n: usize) -> *mut Task {
        // SAFETY: m came from tinyasr_load and outlives the task; pcm holds n samples.
        let (m, x): (&'static crate::Models, _) = unsafe { (&*m, crate::ffi::samples(pcm, n).to_vec()) };
        task(m, async move {
            let mut s = m.asr.stream(lang);
            let mut t = Vec::new();
            for f in x.chunks(640) {
                t.extend(s.accept(f).await);
            }
            t.extend(s.finish().await);
            Some(t.iter().filter_map(|t| m.asr.pieces.get(t.id as usize)).map(|p| p.replace('\u{2581}', " ")).collect())
        })
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn dbg_cpu_out(c: *const Cpu) -> *const f32 {
        // SAFETY: as above.
        unsafe { &*c }.out.as_ptr()
    }
}
