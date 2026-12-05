//! What shaders wrote goes into title memory on a few threads
//! (`VICTORY_LAND`, on by default; `=0` merges piece by piece on the thread
//! that lands flights, as before).
//!
//! The relay's thread (`crate::host::relay`) was 58-60 ms of a 104 ms frame
//! landing (run record-1): some 1,500 pieces of 64 KiB, 98 MB, fetched from
//! copies in the card's memory, and each of them searched from both ends,
//! cleared room for, read from title memory, copied, merged and compared
//! again while it was put, one after the other; a lock and a protection
//! call to open the guard of each, and the kernel's fault on the first
//! write to each 4 KiB page of memory just made writable again.
//!
//! Here a piece is merged in one pass ([`crate::safecopy::merge`]): what
//! the card holds is compared with what it held 32 bytes at a time, title
//! memory is read only where they differ, just before the dwords that
//! change are stored. The pieces of a landing are cut into jobs for a few
//! threads kept for it ([`Pool`]).
//!
//! What stays in order: pieces in the same 64 KiB of title memory are in
//! one job, in the order they were given (two copies may hold the same
//! title memory); a landing's copies in the card's memory come before its
//! other copies; a landing is done, whole, before the title is told
//! anything and before the next one starts (`Host::relay_land`).
//!
//! With `VICTORY_LAND_BESIDE` (on by default) title memory that is a view of
//! the title's physical pages is written through a view of our own of the
//! same pages ([`crate::inplace::beside`]). The guards (`crate::watch`) are
//! read-only title views: they stay as they are, no protection changes, and
//! [`crate::watch::landed_beside`] notes the blocks written afterwards, so
//! that the next refresh takes them as before.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

/// The unit pieces are cut in (of title memory), and the guards' blocks.
pub(crate) const BLOCK: usize = 64 << 10;
/// The unit title memory is there or not in.
const PAGE: usize = 4096;
/// About this many bytes to a job.
const JOB: usize = 256 << 10;

/// See the file.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_LAND").is_none_or(|v| v != "0") && crate::safecopy::on() && crate::shadow::exact_back()
    })
}

/// How many threads land, the relay's own counted (`VICTORY_LAND_THREADS`).
fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let asked = std::env::var("VICTORY_LAND_THREADS").ok().and_then(|v| v.trim().parse().ok());
        asked.unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| n.get() / 4).clamp(1, 4)).clamp(1, 16)
    })
}

/// Whether views of the title's pages are written through one of ours.
pub(crate) fn beside_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_BESIDE").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    static WATCH_LANDING_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
pub(crate) fn watch_landing_calls() -> u64 { WATCH_LANDING_CALLS.with(std::cell::Cell::get) }
#[cfg(test)]
pub(crate) fn reset_watch_landing_calls() { WATCH_LANDING_CALLS.with(|c| c.set(0)); }

/// Whether pieces an earlier fetch holds as they are now are left out
/// ([`Had`]; `VICTORY_LAND_SKIP=1`, off by default: counted either way).
pub(crate) fn skip_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_SKIP").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line; microseconds first.
pub(crate) mod stat {
    /// Which pieces to fetch; their list recorded and sent.
    pub(crate) const GATHER: usize = 0;
    /// Looking for what shaders wrote to copies in the PC's memory, the part
    /// done while the fetch was on its way.
    pub(crate) const SCAN_BESIDE: usize = 1;
    /// The same, with nothing else to wait for.
    pub(crate) const SCAN: usize = 2;
    /// Merging what was fetched: until the last job is done, and the jobs'
    /// time on all threads.
    pub(crate) const CARD: usize = 3;
    pub(crate) const CARD_ALL: usize = 4;
    /// Merging what the scan found.
    pub(crate) const BACK: usize = 5;
    pub(crate) const BACK_ALL: usize = 6;
    /// In the jobs: waiting for the lock against the title's bytes going in.
    pub(crate) const LOCK: usize = 7;
    /// In the jobs: guards opened before a write, or noted after one.
    pub(crate) const NOTES: usize = 8;
    /// The flights' ranges done with; reading back, resets; what the title
    /// is told; the rest (the line's account).
    pub(crate) const DONE: usize = 9;
    pub(crate) const READ_BACKS: usize = 10;
    pub(crate) const TOLD: usize = 11;
    pub(crate) const REST: usize = 12;
    /// Counts: pieces merged, those with a new byte, their 4 KiB pages,
    /// those with a new byte, blocks of 32 bytes with a new byte, dwords put.
    pub(crate) const PIECES: usize = 13;
    pub(crate) const NEW_PIECES: usize = 14;
    pub(crate) const PAGES: usize = 15;
    pub(crate) const NEW_PAGES: usize = 16;
    pub(crate) const NEW_BLOCKS: usize = 17;
    pub(crate) const DWORDS: usize = 18;
    /// Pieces put through a view of ours, through the title's; pages where
    /// title memory was not there.
    pub(crate) const BESIDE: usize = 19;
    pub(crate) const DIRECT: usize = 20;
    pub(crate) const MISSING: usize = 21;
    /// Bytes asked for twice in a landing (fetched once); pieces and bytes
    /// an earlier fetch held already.
    pub(crate) const TWICE: usize = 22;
    pub(crate) const HAD: usize = 23;
    pub(crate) const HAD_BYTES: usize = 24;
    /// Jobs.
    pub(crate) const JOBS: usize = 25;
    pub(crate) const COUNT: usize = 26;
}

static STATS: [AtomicU64; stat::COUNT] = [const { AtomicU64::new(0) }; stat::COUNT];

pub(crate) fn count(which: usize, n: u64) {
    STATS[which].fetch_add(n, Ordering::Relaxed);
}

/// Adds the microseconds since `from` to `which`; now.
pub(crate) fn spent(which: usize, from: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    count(which, (now - from).as_micros() as u64);
    now
}

/// For the frame-rate line: where landing went, per frame.
pub(crate) fn log(frames: f64) {
    let t: Vec<f64> = TAKEN.iter().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if t[0] > 0.0 {
        tracing::info!(
            "blocks landed in beside the guards per frame: {:.0}, {:.0} of them held by the copy they were landed through, which takes \
             them no more (VICTORY_LAND_TAKEN={})",
            t[0],
            t[1],
            u8::from(taken()),
        );
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if s[stat::PIECES] == 0.0 && s[stat::REST] == 0.0 {
        return;
    }
    let ms = |i: usize| s[i] / 1000.0;
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "landing per frame (VICTORY_LAND={}, {} threads): which pieces to fetch {:.2} ms, then the fetches (the relay's line); \
         looking through copies in the PC's memory {:.2} ms beside them and {:.2} ms more; merging what was fetched {:.2} ms \
         ({:.2} ms on all threads, {:.0} jobs), merging the others {:.2} ms ({:.2} on all threads); of the threads' time \
         {:.2} ms waiting for the title's bytes going in, {:.2} ms opening or noting guards; then ranges done with {:.2} ms, \
         read-backs and lists {:.2}, the title told {:.2}, the rest {:.2}",
        u8::from(on()),
        threads(),
        ms(stat::GATHER),
        ms(stat::SCAN_BESIDE),
        ms(stat::SCAN),
        ms(stat::CARD),
        ms(stat::CARD_ALL),
        s[stat::JOBS],
        ms(stat::BACK),
        ms(stat::BACK_ALL),
        ms(stat::LOCK),
        ms(stat::NOTES),
        ms(stat::DONE),
        ms(stat::READ_BACKS),
        ms(stat::TOLD),
        ms(stat::REST),
    );
    tracing::info!(
        "landed per frame: {:.0} pieces, {:.0} with a new byte; of their {:.0} pages of 4 KiB {:.0} with a new byte ({:.1} MB), \
         {:.1} MB in blocks of 32 bytes with one, {:.2} MB put as dwords; {:.0} pieces through a view of ours \
         (VICTORY_LAND_BESIDE={}), {:.0} through the title's; {:.0} pages not there; asked for twice in a landing {:.1} MB; \
         held already by an earlier fetch {:.0} pieces {:.1} MB (VICTORY_LAND_SKIP={})",
        s[stat::PIECES],
        s[stat::NEW_PIECES],
        s[stat::PAGES],
        s[stat::NEW_PAGES],
        mb(s[stat::NEW_PAGES] * PAGE as f64),
        mb(s[stat::NEW_BLOCKS] * 32.0),
        mb(s[stat::DWORDS] * 4.0),
        s[stat::BESIDE],
        u8::from(beside_on()),
        s[stat::DIRECT],
        s[stat::MISSING],
        mb(s[stat::TWICE]),
        s[stat::HAD],
        mb(s[stat::HAD_BYTES]),
        u8::from(skip_on()),
    );
}

/// Microseconds helpers and callers spin before sleeping on a condvar
/// (`VICTORY_LAND_SPIN`, falling back to `VICTORY_WIDE_SPIN`; 0 = none).
fn spin_us() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_LAND_SPIN")
            .or_else(|_| std::env::var("VICTORY_WIDE_SPIN"))
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// Threads kept for landing, and the work they are at.
/// Uses an odd/even epoch and atomic work-stealing so per-item claiming
/// takes zero mutex locks; mutexes + condvars are touched only on sleep/wake.
struct Pool {
    /// Odd while a batch is published, even while quiescent.
    epoch: AtomicU64,
    /// Next item index to claim (`>= count` when exhausted or cancelled).
    next: std::sync::atomic::AtomicUsize,
    /// Number of items in the active batch.
    count: std::sync::atomic::AtomicUsize,
    /// Helpers currently participating in a batch.
    active: std::sync::atomic::AtomicUsize,
    /// Helpers parked (or about to park) on `more`.
    sleeping: std::sync::atomic::AtomicUsize,
    /// Set by any helper whose call to `work` panicked.
    panicked: std::sync::atomic::AtomicBool,
    /// Active closure pointer; written only while `epoch` is even and
    /// `active == 0` under `turn`, read only while `epoch` is odd and counted
    /// in `active`.
    work: UnsafeCell<Option<Work>>,
    sleep: Mutex<()>,
    more: Condvar,
    idle_lock: Mutex<()>,
    idle: Condvar,
    /// One batch at a time.
    turn: Mutex<()>,
    threads: usize,
}

#[derive(Clone, Copy)]
struct Work(*const (dyn Fn(usize) + Sync));

// SAFETY: the closure may be called from any thread (`Sync`), and
// `Pool::each` keeps it alive until no helper is inside a call.
unsafe impl Send for Work {}

// SAFETY: `work` is written only under `turn` while `epoch` is even and
// `active == 0`, and read by helpers only after observing an odd `epoch`
// while counted in `active`.
unsafe impl Sync for Pool {}

impl Pool {
    fn new(name: &'static str, threads: usize) -> &'static Pool {
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            epoch: AtomicU64::new(0),
            next: std::sync::atomic::AtomicUsize::new(0),
            count: std::sync::atomic::AtomicUsize::new(0),
            active: std::sync::atomic::AtomicUsize::new(0),
            sleeping: std::sync::atomic::AtomicUsize::new(0),
            panicked: std::sync::atomic::AtomicBool::new(false),
            work: UnsafeCell::new(None),
            sleep: Mutex::new(()),
            more: Condvar::new(),
            idle_lock: Mutex::new(()),
            idle: Condvar::new(),
            turn: Mutex::new(()),
            threads,
        }));
        for i in 1..threads {
            // (A helper that is not there is only missed.)
            let _ = std::thread::Builder::new().name(format!("{name}-{i}")).spawn(move || {
                if name == "victory-land" {
                    crate::cores::keep_helper_on_fast_cores(name);
                } else {
                    crate::cores::keep_many_on_fast_cores(name);
                }
                pool.help()
            });
        }
        pool
    }

    fn help(&self) {
        let mut seen = 0u64;
        let spin = spin_us();
        loop {
            let mut e = self.epoch.load(Ordering::Acquire);
            if (e & 1) == 0 || e == seen {
                if spin > 0 {
                    let began = std::time::Instant::now();
                    while ((e & 1) == 0 || e == seen) && (began.elapsed().as_micros() as u64) < spin {
                        for _ in 0..16 {
                            std::hint::spin_loop();
                        }
                        e = self.epoch.load(Ordering::Acquire);
                    }
                }
                if (e & 1) == 0 || e == seen {
                    let mut g = self.sleep.lock().unwrap_or_else(|e| e.into_inner());
                    self.sleeping.fetch_add(1, Ordering::SeqCst);
                    loop {
                        e = self.epoch.load(Ordering::SeqCst);
                        if (e & 1) != 0 && e != seen {
                            break;
                        }
                        g = self.more.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                    self.sleeping.fetch_sub(1, Ordering::SeqCst);
                }
            }
            seen = e;
            self.active.fetch_add(1, Ordering::SeqCst);
            if self.epoch.load(Ordering::SeqCst) != e {
                if self.active.fetch_sub(1, Ordering::SeqCst) == 1 {
                    let _g = self.idle_lock.lock().unwrap_or_else(|e| e.into_inner());
                    drop(_g);
                    self.idle.notify_all();
                }
                continue;
            }
            // SAFETY: `epoch` remained `e` (odd) after incrementing `active`,
            // so `each` cannot clear `work` or return until we decrement `active`.
            let work = unsafe { (*self.work.get()).expect("active epoch holds work") };
            let count = self.count.load(Ordering::Relaxed);
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    break;
                }
                let working = crate::timeline::span("a landing's job");
                // SAFETY: counted in `active`, so `each` has not returned.
                let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*work.0)(i) }));
                working.end();
                if ran.is_err() {
                    self.panicked.store(true, Ordering::Release);
                }
            }
            if self.active.fetch_sub(1, Ordering::SeqCst) == 1 && self.epoch.load(Ordering::SeqCst) != e {
                let _g = self.idle_lock.lock().unwrap_or_else(|e| e.into_inner());
                drop(_g);
                self.idle.notify_all();
            }
        }
    }

    /// Calls `f` with every number below `count`, on the pool's threads and
    /// this one, and returns when every call has.
    fn each(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        if count < 2 || self.threads < 2 {
            (0..count).for_each(f);
            return;
        }
        let _spread = crate::timeline::span("landing: spread over threads");
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the lifetime is left out only until this call returns, and
        // it does not before `epoch` is closed (even) and `active == 0`.
        let work = Work(unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(f)
        });
        // SAFETY: `epoch` is even and `active == 0` under `_turn`.
        unsafe { *self.work.get() = Some(work) };
        self.panicked.store(false, Ordering::Relaxed);
        self.count.store(count, Ordering::Relaxed);
        self.next.store(0, Ordering::Relaxed);
        let active_epoch = self.epoch.load(Ordering::Relaxed) + 1;
        debug_assert!(active_epoch & 1 == 1);
        self.epoch.store(active_epoch, Ordering::SeqCst);
        if self.sleeping.load(Ordering::SeqCst) > 0 {
            let _g = self.sleep.lock().unwrap_or_else(|e| e.into_inner());
            drop(_g);
            if count > self.threads {
                self.more.notify_all();
            } else {
                (1..count).for_each(|_| self.more.notify_one());
            }
        }
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    break;
                }
                f(i);
            }
        }));
        if ran.is_err() {
            // (After a panic here: nothing more is begun.)
            self.next.store(count, Ordering::Release);
        }
        self.epoch.store(active_epoch + 1, Ordering::SeqCst);
        if self.active.load(Ordering::SeqCst) != 0 {
            let spin = spin_us();
            if spin > 0 {
                let began = std::time::Instant::now();
                while self.active.load(Ordering::Acquire) != 0 && (began.elapsed().as_micros() as u64) < spin {
                    for _ in 0..16 {
                        std::hint::spin_loop();
                    }
                }
            }
            if self.active.load(Ordering::SeqCst) != 0 {
                let mut g = self.idle_lock.lock().unwrap_or_else(|e| e.into_inner());
                while self.active.load(Ordering::SeqCst) != 0 {
                    g = self.idle.wait(g).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        // SAFETY: `epoch` is even and `active == 0`; no helper holds `work`.
        unsafe { *self.work.get() = None };
        let panicked = self.panicked.load(Ordering::Acquire);
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        assert!(!panicked, "a job of landing panicked");
    }
}

/// [`Pool::each`] on the threads kept for landing.
pub(crate) fn each(count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::new("victory-land", threads())).each(count, f);
}

/// [`Pool::each`] on threads kept for the title's bytes under flights' writes
/// (`VICTORY_UNDER_THREADS`, 6 with this one).
pub(crate) fn each_under(count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("VICTORY_UNDER_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(6usize);
        Pool::new("victory-under", threads.clamp(1, 16))
    })
    .each(count, f);
}

/// Calls `f` with every number below `count`, on this thread and on threads
/// kept for making descriptors (`VICTORY_VIEW_THREADS`, 4 with this one, 6 for records; 1:
/// on this one alone). Those for `records`, the heaps' records copied as
/// bytes, are others than those for the views picked by index: submissions
/// wait for the first, lists for the second, and each kept the other waiting.
pub(crate) fn each_view(records: bool, count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOLS: [OnceLock<&'static Pool>; 2] = [const { OnceLock::new() }; 2];
    POOLS[usize::from(records)]
        .get_or_init(|| {
            let threads = std::env::var("VICTORY_VIEW_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(if records { 6usize } else { 4 });
            Pool::new(if records { "victory-records" } else { "victory-views" }, threads.clamp(1, 16))
        })
        .each(count, f);
}

/// A piece to land: the copy's number, the title address, its bytes.
pub(crate) type Piece = (u64, usize, usize);

/// `pieces` in the order they are landed: by the 64 KiB block of title
/// memory they lie in, those in one block in the order given (each is
/// within one block). Where one copy alone has pieces in a block, those
/// that overlap or touch are one piece: a landing's flights declare parts
/// of the same memory, and what overlapped came down and was merged twice.
/// Each with the number of the piece given that it begins with.
pub(crate) fn ordered(pieces: &[Piece]) -> Vec<(usize, usize, usize)> {
    let mut order: Vec<usize> = (0..pieces.len()).collect();
    order.sort_by_key(|&i| pieces[i].1 / BLOCK);
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(order.len());
    let mut sorted: Vec<usize> = Vec::new();
    for group in order.chunk_by(|&a, &b| pieces[a].1 / BLOCK == pieces[b].1 / BLOCK) {
        let alone = group.len() > 1 && group.iter().all(|&i| pieces[i].0 == pieces[group[0]].0);
        if !alone {
            out.extend(group.iter().map(|&i| (i, pieces[i].1, pieces[i].2)));
            continue;
        }
        sorted.clear();
        sorted.extend_from_slice(group);
        sorted.sort_by_key(|&i| pieces[i].1);
        let begun = out.len();
        for &i in &sorted {
            let (_, at, len) = pieces[i];
            match out[begun..].last_mut() {
                Some(last) if at <= last.1 + last.2 => {
                    let end = (last.1 + last.2).max(at + len);
                    count(stat::TWICE, (last.2 + len - (end - last.1)) as u64);
                    last.2 = end - last.1;
                }
                _ => out.push((i, at, len)),
            }
        }
    }
    out
}

/// Pieces (title address, bytes; in [`ordered`]'s order) as jobs for `workers`
/// threads: runs that end where a block ends.
pub(crate) fn jobs_for(pieces: &[(usize, usize)], workers: usize) -> Vec<std::ops::Range<usize>> {
    if pieces.is_empty() {
        return Vec::new();
    }
    let target = if workers <= 1 {
        usize::MAX
    } else {
        let total: usize = pieces.iter().map(|&(_, len)| len).sum();
        (total / (workers * 2)).max(JOB)
    };
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let (mut from, mut bytes) = (0, 0);
    for (i, &(at, len)) in pieces.iter().enumerate() {
        let new_block = i == 0 || pieces[i - 1].0 / BLOCK != at / BLOCK;
        if bytes >= target && new_block {
            out.push(from..i);
            (from, bytes) = (i, 0);
        }
        bytes += len;
    }
    if from < pieces.len() {
        out.push(from..pieces.len());
    }
    out
}

/// Pieces (title address, bytes; in [`ordered`]'s order) as jobs: runs of
/// at least [`JOB`] bytes (scaled to [`threads`]) that end where a block ends.
pub(crate) fn jobs(pieces: &[(usize, usize)]) -> Vec<std::ops::Range<usize>> {
    jobs_for(pieces, threads())
}

/// What earlier fetches brought, for as long as a flight they ran behind
/// has not landed: per fetch, the value the host's fence had been given
/// behind the last flight sent before it, and by copy (its number) and
/// piece the offsets it brought.
///
/// A fetch on the drawing queue runs behind everything sent before it, so
/// it brings what those flights' shaders wrote too, and the merge of it put
/// that into title memory. Their own landings flag the same pieces and
/// fetched them again, to find every byte merged. A piece that a fetch held
/// whole, behind the flight that flags it, has nothing more of that flight.
/// (Bytes left out of that merge, the title's that went up behind the
/// fetch, went up behind that flight too, and stand over what it wrote.)
#[derive(Default)]
pub(crate) struct Had(Vec<(u64, std::collections::HashMap<(u64, usize), (usize, usize)>)>);

impl Had {
    /// Flights from the one behind which `fence` is signalled on are landed
    /// next: what is of no use to them is dropped.
    pub(crate) fn landing(&mut self, fence: u64) {
        self.0.retain(|had| had.0 >= fence);
    }

    /// A fetch that ran behind every flight up to `fence` brought (copy,
    /// title address, bytes) `pieces`. They are merged before the next ask.
    pub(crate) fn fetched(&mut self, fence: u64, pieces: impl Iterator<Item = Piece>) {
        let mut all = std::collections::HashMap::new();
        for (copy, at, len) in pieces {
            // (Two parts of a block that do not touch: the longer one.)
            let had = all.entry((copy, at / BLOCK)).or_insert((at, at + len));
            if len > had.1 - had.0 {
                *had = (at, at + len);
            }
        }
        self.0.push((fence, all));
    }

    /// Whether a fetch behind the flight of `fence` brought all of the
    /// piece.
    pub(crate) fn holds(&self, fence: u64, (copy, at, len): Piece) -> bool {
        self.0.iter().any(|(behind, all)| {
            *behind >= fence && all.get(&(copy, at / BLOCK)).is_some_and(|had| had.0 <= at && at + len <= had.1)
        })
    }
}

/// Whether a piece is put through a view of ours while the runtime changes
/// a mapping too (`VICTORY_LAND_ANYTIME=0`: through the title's address, as
/// before).
///
/// While the world streams a change is under way nearly all the time (pages
/// are mapped in groups, eight threads side by side: 28 of 1,620 pieces a
/// frame went through a view of ours in run textures-4, 630 in run n03). Put
/// through the title's address a piece opens the guards of its blocks, 5,000
/// changes of protection a frame, which wait for the address-space lock the
/// mapping wants as well, and every refresh guards them again: the frame went
/// from 105 to 140 ms. The record names a run of a section only while it is
/// mapped there (it is taken out before a view goes and put in when one is
/// there), so the change is one of other memory, or one the title makes of
/// memory its shaders are writing at that moment, which it may not (its
/// fences are signalled after the landing).
fn anytime() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_ANYTIME").is_none_or(|v| v != "0"))
}

/// What a job wrote beside the guards, to be noted ([`Notes::flush`]).
#[derive(Default)]
pub(crate) struct Notes {
    /// Pages of 4 KiB, by number.
    pages: Vec<usize>,
    /// Per piece, from the first such page to the last: address, bytes.
    spans: Vec<(usize, usize)>,
    /// Per piece put beside the guards, all of it: its 64 KiB block and the
    /// copy it was landed through (which the job holds until the flush).
    landed: Vec<(usize, *const crate::shadow::Shadow)>,
}

// SAFETY: the pointers are used by the job that has the notes, in `flush`.
unsafe impl Send for Notes {}

/// Whether a copy a landing went through is noted as up to date with it
/// (`VICTORY_LAND_TAKEN=0`: it is not, and the next refresh copies the 64
/// KiB again and sends them up to the card, as before).
///
/// What a landing puts into title memory the copy holds already: the card
/// wrote it there, and a copy in the card's memory was given it on the CPU's
/// side by the same merge. But the block counted as written, for that copy
/// as for every other one, so the next refresh copied the whole block, sent
/// it up and had the card hash it again: some 900 blocks a frame landed
/// beside the guards, of the 103 MB a frame that went up (run record-1).
///
/// Why it may be left out ([`crate::shadow::Shadow::landed`]): the copy held
/// title memory's bytes of the block before the landing, if it had taken it
/// after the block's last noted write and no write was to be noted (the
/// block's bit, `crate::watch::block_published`), and the landing put the
/// same bytes into both. Only where one copy alone landed in the block.
fn taken() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_TAKEN").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: blocks landed in beside the guards, and
/// those of them the copy was noted as up to date with.
static TAKEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Notes {
    /// Runs `f` with a thread-local `Notes` buffer, preserving its allocated
    /// capacity across calls and clearing all entries (including raw pointers)
    /// before returning or unwinding.
    pub(crate) fn with_reused<R>(f: impl FnOnce(&mut Notes) -> R) -> R {
        thread_local! {
            static NOTES: std::cell::RefCell<Notes> = const {
                std::cell::RefCell::new(Notes { pages: Vec::new(), spans: Vec::new(), landed: Vec::new() })
            };
        }
        struct Clear<'a>(&'a mut Notes);
        impl Drop for Clear<'_> {
            fn drop(&mut self) {
                self.0.pages.clear();
                self.0.spans.clear();
                self.0.landed.clear();
            }
        }
        NOTES.with(|cell| {
            let mut notes = cell.borrow_mut();
            let guard = Clear(&mut notes);
            f(guard.0)
        })
    }

    /// At the end of a job: what it wrote beside the guards is noted.
    pub(crate) fn flush(&mut self) {
        if self.pages.is_empty() {
            return;
        }
        let noting = std::time::Instant::now();
        let (now, blocks) = crate::watch::landed_beside(&self.pages, &self.spans);
        TAKEN[0].fetch_add(blocks.len() as u64, Ordering::Relaxed);
        if taken() {
            for (block, before) in blocks {
                let mut through = self.landed.iter().filter(|l| l.0 == block).map(|l| l.1);
                let Some(copy) = through.next() else {
                    continue;
                };
                if !copy.is_null() && through.all(|other| other == copy) {
                    // SAFETY: the job holds its copies until this is done.
                    let copy = unsafe { &*copy };
                    TAKEN[1].fetch_add(u64::from(copy.landed(block, before, now)), Ordering::Relaxed);
                }
            }
        }
        self.pages.clear();
        self.spans.clear();
        self.landed.clear();
        spent(stat::NOTES, noting);
    }
}

/// Lands one piece: `parts` (offsets from and to) of the bytes at `now`,
/// which the card wrote, go into title memory from `title` on and into
/// `held` ([`crate::safecopy::merge`] says how, and what `take` is). The
/// piece lies in one 64 KiB block of title memory. Returns the bytes put.
///
/// # Safety
/// `now` and `held` are ours from 0 to the last part's end, and nothing but
/// the card writes `now` there, nothing but this call `held`.
pub(crate) unsafe fn piece(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    take: bool,
    notes: &mut Notes,
    copy: *const crate::shadow::Shadow,
) -> u64 {
    // SAFETY: the caller's.
    unsafe { piece_at(title, now, held, parts, take, notes, beside_on(), copy) }
}

/// Coalesces `[from, to)` spans whose 4 KiB pages touch or overlap.
pub(crate) fn coalesce_guard_spans(spans: &mut Vec<(usize, usize)>) {
    if spans.len() <= 1 {
        return;
    }
    if !spans.windows(2).all(|w| w[0].0 <= w[1].0) {
        spans.sort_unstable_by_key(|&(from, _)| from);
    }
    let mut write = 0usize;
    for read in 1..spans.len() {
        let (from, to) = spans[read];
        let last_to = &mut spans[write].1;
        if *last_to > 0 && from / PAGE <= (*last_to - 1) / PAGE + 1 {
            *last_to = (*last_to).max(to);
        } else {
            write += 1;
            spans[write] = (from, to);
        }
    }
    spans.truncate(write + 1);
}

const STAT_KEYS: [usize; 9] = [
    stat::PIECES,
    stat::BESIDE,
    stat::DIRECT,
    stat::NEW_PIECES,
    stat::PAGES,
    stat::NEW_PAGES,
    stat::NEW_BLOCKS,
    stat::DWORDS,
    stat::MISSING,
];

fn flush_stats(s: &mut [u64; 11]) {
    for (i, &key) in STAT_KEYS.iter().enumerate() {
        if s[i] != 0 {
            count(key, s[i]);
        }
    }
    if s[9] != 0 {
        crate::shadow::PUT[0].fetch_add(s[9], Ordering::Relaxed);
    }
    if s[10] != 0 {
        crate::shadow::PUT[2].fetch_add(s[10], Ordering::Relaxed);
    }
    *s = [0; 11];
}

struct DirectPiece {
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: std::ops::Range<usize>,
    differing: u32,
    take: bool,
    tag: usize,
}

/// Thread-local batching state for landing pieces, coalescing `beside.is_none()`
/// guard-opening spans and flushing stats once.
pub(crate) struct Batch {
    parts: Vec<(usize, usize)>,
    direct: Vec<DirectPiece>,
    guard_spans: Vec<(usize, usize)>,
    stats: [u64; 11],
}

impl Batch {
    const fn new() -> Self {
        Self { parts: Vec::new(), direct: Vec::new(), guard_spans: Vec::new(), stats: [0; 11] }
    }

    fn clear(&mut self) {
        self.direct.clear();
        self.parts.clear();
        self.guard_spans.clear();
        self.stats = [0; 11];
    }

    /// Queues or lands one piece; direct (`beside.is_none()`) pieces are scanned
    /// now and coalesced in [`Batch::flush`]. `on_merged(tag, bytes)` runs once per piece.
    ///
    /// # Safety
    /// Same as [`piece`], and `now`/`held` must stay valid until [`Batch::flush`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn push(
        &mut self,
        title: usize,
        now: *const u8,
        held: *mut u8,
        parts: &[(usize, usize)],
        take: bool,
        notes: &mut Notes,
        beside_flag: bool,
        copy: *const crate::shadow::Shadow,
        tag: usize,
        on_merged: &mut impl FnMut(usize, u64),
    ) {
        let Some(end) = parts.last().map(|p| p.1) else {
            on_merged(tag, 0);
            return;
        };
        let mut reading = beside_flag
            .then(|| crate::watch::title_memory_reading_now_in(title, title.saturating_add(end)))
            .flatten();
        let mut beside_addr = if reading.is_some() || beside_flag && anytime() {
            crate::inplace::beside(title, end)
        } else {
            None
        };
        if beside_addr.is_some() && !self.direct.is_empty() {
            // Never hold a `MAPPING` read guard across `watch::landing` / `again_after_change`.
            drop(reading);
            self.flush_direct(on_merged);
            reading = beside_flag
                .then(|| crate::watch::title_memory_reading_now_in(title, title.saturating_add(end)))
                .flatten();
            beside_addr = if reading.is_some() || beside_flag && anytime() {
                crate::inplace::beside(title, end)
            } else {
                None
            };
        }
        if let Some(into) = beside_addr {
            self.stats[0] += 1;
            self.stats[1] += 1;
            let since = crate::watch::changes();
            // SAFETY: caller's; `reading` (if `Some`) keeps mappings stable during the merge.
            let bytes = unsafe { merge_pages(title, now, held, parts, u32::MAX, take, into, since, Some(notes), copy, &mut self.stats) };
            drop(reading);
            on_merged(tag, bytes);
            return;
        }
        drop(reading);
        self.stats[0] += 1;
        self.stats[2] += 1;
        let base = title / PAGE;
        let (mut differing, mut page_count) = (0u32, 0u64);
        for_pages(title, parts, |from, n| {
            page_count += 1;
            // SAFETY: caller's.
            if unsafe { crate::safecopy::differ(now.add(from), held.add(from), n) } {
                let idx = (title + from) / PAGE - base;
                debug_assert!(idx < 32);
                differing |= 1u32 << idx;
            }
        });
        if differing == 0 {
            self.stats[4] += page_count;
            on_merged(tag, 0);
            return;
        }
        let (first, last) = (differing.trailing_zeros() as usize, 31 - differing.leading_zeros() as usize);
        let span_from = ((base + first) * PAGE).max(title);
        let span_to = ((base + last + 1) * PAGE).min(title + end);
        let start = self.parts.len();
        self.parts.extend_from_slice(parts);
        self.guard_spans.push((span_from, span_to));
        self.direct.push(DirectPiece { title, now, held, parts: start..self.parts.len(), differing, take, tag });
    }

    fn flush_direct(&mut self, on_merged: &mut impl FnMut(usize, u64)) {
        if self.direct.is_empty() {
            return;
        }
        coalesce_guard_spans(&mut self.guard_spans);
        let opening = std::time::Instant::now();
        for &(from, to) in &self.guard_spans {
            #[cfg(test)]
            WATCH_LANDING_CALLS.with(|c| c.set(c.get() + 1));
            crate::watch::landing(from, to - from);
        }
        spent(stat::NOTES, opening);
        let since = crate::watch::changes();
        for p in &self.direct {
            // SAFETY: caller's; pointers remain valid until `flush` returns.
            let bytes = unsafe {
                merge_pages(p.title, p.now, p.held, &self.parts[p.parts.clone()], p.differing, p.take, p.title, since, None, std::ptr::null(), &mut self.stats)
            };
            on_merged(p.tag, bytes);
        }
        self.direct.clear();
        self.parts.clear();
        self.guard_spans.clear();
    }

    pub(crate) fn flush(&mut self, on_merged: &mut impl FnMut(usize, u64)) {
        self.flush_direct(on_merged);
        flush_stats(&mut self.stats);
    }
}

pub(crate) fn with_batch<R>(f: impl FnOnce(&mut Batch) -> R) -> R {
    thread_local! {
        static BATCH: std::cell::RefCell<Batch> = const { std::cell::RefCell::new(Batch::new()) };
    }
    struct Clear<'a>(&'a mut Batch);
    impl Drop for Clear<'_> {
        fn drop(&mut self) { self.0.clear(); }
    }
    BATCH.with(|cell| f(Clear(&mut cell.borrow_mut()).0))
}

#[allow(clippy::too_many_arguments)]
unsafe fn merge_pages(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    differing: u32,
    take: bool,
    into: usize,
    since: u64,
    mut notes: Option<&mut Notes>,
    copy: *const crate::shadow::Shadow,
    stats: &mut [u64; 11],
) -> u64 {
    let base = title / PAGE;
    let beside = notes.is_some();
    let (mut pages, mut new_pages, mut blocks, mut dwords, mut missing) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut span: Option<(usize, usize)> = None;
    for_pages(title, parts, |from, n| {
        pages += 1;
        if (differing & (1u32 << ((title + from) / PAGE - base))) == 0 {
            return;
        }
        // SAFETY: caller's; title memory, by an address that shows it (`beside`) or the title's own.
        let merge = |take| unsafe { crate::safecopy::merge(into.wrapping_add(from) as *mut u8, now.add(from), held.add(from), n, take) };
        let mut done = merge(take && beside);
        if !done.there && !beside {
            // Away only while the runtime changes a mapping beside it: the
            // rest of it when that is done. What is still not there then is
            // taken as the caller says.
            let mut put = done.dwords;
            let again = crate::watch::again_after_change(since, || {
                done = merge(false);
                put += done.dwords;
                done.there
            });
            if !again && take {
                done = merge(true);
                put += done.dwords;
            }
            done.dwords = put;
            // (What was new to the first try was new.)
            done.new = done.new.max(1);
        }
        blocks += done.new;
        dwords += done.dwords;
        missing += u64::from(!done.there);
        if done.new > 0 {
            new_pages += 1;
            if let Some(notes) = notes.as_deref_mut() {
                let page = (title + from) / PAGE;
                // (Two parts in one page.)
                if notes.pages.last() != Some(&page) {
                    notes.pages.push(page);
                }
                let s = span.get_or_insert((title + from, title + from + n));
                s.1 = title + from + n;
            }
        }
    });
    if let (Some((from, to)), Some(notes)) = (span, notes) {
        notes.spans.push((from, to - from));
        // Not through a copy that is not to be noted, if that is asked: the
        // block then has two.
        let through = if missing == 0 { copy } else { std::ptr::null() };
        notes.landed.push((title / BLOCK, through));
    }
    stats[3] += u64::from(new_pages > 0);
    stats[4] += pages;
    stats[5] += new_pages;
    stats[6] += blocks;
    stats[7] += dwords;
    stats[8] += missing;
    stats[9] += u64::from(dwords > 0);
    stats[10] += dwords * 4;
    dwords * 4
}

/// [`piece`], and whether a view of ours is looked for.
///
/// # Safety
/// [`piece`]'s.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn piece_at(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    take: bool,
    notes: &mut Notes,
    beside: bool,
    copy: *const crate::shadow::Shadow,
) -> u64 {
    with_batch(|batch| {
        let mut put = 0u64;
        let mut on_merged = |_, bytes| put = bytes;
        // SAFETY: caller's.
        unsafe { batch.push(title, now, held, parts, take, notes, beside, copy, 0, &mut on_merged) };
        batch.flush(&mut on_merged);
        put
    })
}

/// `parts` of a piece that begins at `title`, cut where 4 KiB pages of title
/// memory end: offset and bytes.
fn for_pages(title: usize, parts: &[(usize, usize)], mut f: impl FnMut(usize, usize)) {
    for &(from, to) in parts {
        let mut at = from;
        while at < to {
            let n = (PAGE - (title + at) % PAGE).min(to - at);
            f(at, n);
            at += n;
        }
    }
}

#[cfg(test)]
mod tests;
