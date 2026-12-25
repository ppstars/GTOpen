//! Lightweight f32 scratch buffers for CFR and best-response traversals.
//!
//! Previously backed by a `thread_local!` pool (`RefCell<Vec<Vec<f32>>>`), which
//! serialized multi-threaded CPU traversals on `x86_64-pc-windows-gnu` (the
//! MinGW/winpthreads TLS destructor path contends on a global lock under heavy
//! per-node acquire/drop traffic). The crate uses `mimalloc` as its global
//! allocator, whose per-thread free lists are lock-free and faster even on 1
//! thread while scaling cleanly to 16+ threads.

/// A scratch f32 buffer backed by the global allocator (`mimalloc`).
pub struct Buf {
    v: Vec<f32>,
}

impl Buf {
    #[inline]
    pub fn zeroed(len: usize) -> Buf {
        Buf { v: vec![0.0; len] }
    }

    #[inline]
    pub fn filled(len: usize, value: f32) -> Buf {
        Buf {
            v: vec![value; len],
        }
    }

    /// Contents are arbitrary — caller must overwrite before reading.
    #[inline]
    pub fn for_overwrite(len: usize) -> Buf {
        Buf { v: vec![0.0; len] }
    }
}

impl std::ops::Deref for Buf {
    type Target = [f32];
    #[inline(always)]
    fn deref(&self) -> &[f32] {
        &self.v
    }
}

impl std::ops::DerefMut for Buf {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.v
    }
}

/// Explicit per-thread scratch buffer stack for recursive CFR traversals.
/// Avoids both `mimalloc` per-node zero-fill traffic and Windows GNU TLS locks.
#[derive(Default)]
pub(crate) struct Scratch {
    free: Vec<Vec<f32>>,
}

impl Scratch {
    #[inline]
    pub fn new() -> Self {
        Self {
            free: Vec::with_capacity(16),
        }
    }

    #[inline]
    pub fn take_zeroed(&mut self, len: usize) -> Vec<f32> {
        let mut v = self.free.pop().unwrap_or_default();
        v.clear();
        v.resize(len, 0.0);
        v
    }

    #[inline]
    pub fn take_overwrite(&mut self, len: usize) -> Vec<f32> {
        let mut v = self.free.pop().unwrap_or_default();
        if v.len() < len {
            v.resize(len, 0.0);
        } else {
            v.truncate(len);
        }
        v
    }

    #[inline]
    pub fn put(&mut self, v: Vec<f32>) {
        self.free.push(v);
    }
}
