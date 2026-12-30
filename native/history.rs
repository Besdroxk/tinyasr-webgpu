//! Decoder states by token history. The decoder (LSTM, context convolution, projections) sees the text alone, never the
//! audio, so its state after "a b c" is the same in every pass. A live session decodes the open sentence again and
//! again, and a file is decoded greedily for the end-of-turn head and then by beam search: they find each other's states
//! here instead of computing them. The states are copies, so the results are the same bits.

use alloc::vec::Vec;
use std::sync::{Mutex, MutexGuard};

/// Histories kept (about 6 KB each); then all are dropped, and the text being decoded comes back in.
const MAX: usize = 1024;

/// A place in the tree; the default is "nowhere": such a decoder's states are not looked up or kept.
#[derive(Clone, Copy, Default)]
pub struct At {
    epoch: u32,
    node: u32,
}

pub struct Node {
    next: Vec<(u32, u32)>,
    pub h: Vec<f32>,
    pub c: Vec<f32>,
    pub out: Vec<f32>,
}

pub struct Tree {
    epoch: u32,
    nodes: Vec<Node>,
    roots: Vec<(usize, u32)>, // by language
}

pub struct Histories(Mutex<Tree>);

impl Histories {
    pub fn new() -> Histories {
        Histories(Mutex::new(Tree { epoch: 1, nodes: Vec::new(), roots: Vec::new() }))
    }
    pub fn lock(&self) -> MutexGuard<'_, Tree> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Tree {
    fn at(&self, node: u32) -> At {
        At { epoch: self.epoch, node }
    }
    pub fn node(&self, a: At) -> &Node {
        &self.nodes[a.node as usize]
    }
    /// The start of every text in language `lang`.
    pub fn root(&self, lang: usize) -> Option<At> {
        self.roots.iter().find(|r| r.0 == lang).map(|r| self.at(r.1))
    }
    /// The history `a` + `token`.
    pub fn next(&self, a: At, token: u32) -> Option<At> {
        if a.epoch != self.epoch {
            return None;
        }
        self.nodes[a.node as usize].next.iter().find(|n| n.0 == token).map(|n| self.at(n.1))
    }
    fn add(&mut self, h: &[f32], c: &[f32], out: &[f32]) -> u32 {
        self.nodes.push(Node { next: Vec::new(), h: h.to_vec(), c: c.to_vec(), out: out.to_vec() });
        self.nodes.len() as u32 - 1
    }
    fn full(&mut self) -> bool {
        let full = self.nodes.len() >= MAX;
        if full {
            self.epoch += 1;
            self.nodes.clear();
            self.roots.clear();
        }
        full
    }
    pub fn put_root(&mut self, lang: usize, h: &[f32], c: &[f32], out: &[f32]) -> At {
        self.full();
        let n = self.add(h, c, out);
        self.roots.push((lang, n));
        self.at(n)
    }
    /// Keeps the state of `a` + `token`.
    pub fn put(&mut self, a: At, token: u32, h: &[f32], c: &[f32], out: &[f32]) -> At {
        if a.epoch != self.epoch || self.full() {
            return At::default();
        }
        let n = self.add(h, c, out);
        self.nodes[a.node as usize].next.push((token, n));
        self.at(n)
    }
}
