//! The Vulkan device, and the surface the host presents into.
//!
//! The desktop front end asks the console's D3D12.X calls to be performed by
//! host D3D12. On Android those same calls have to reach a Vulkan driver, and
//! this module is where that driver starts: a `VkInstance`, the physical
//! device the phone reports, a device with a graphics and a present queue, and
//! a swap chain on the `ANativeWindow` the activity hands us.
//!
//! What is deliberately *not* here is the D3D12 command translation. That is
//! `victory-gpu`'s host side, which is `cfg(windows)` because it is D3D12 on
//! D3D12; a Vulkan backend is a separate and much larger piece of work than
//! getting pictures onto the screen. This file is the surface that backend
//! will sit on, plus one real graphics pipeline drawn into it every frame so
//! that the surface, the driver's compiler, the descriptor set and the
//! uniform buffer are all exercised rather than assumed.

use std::ffi::c_char;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use android_activity::ndk::native_window::NativeWindow;
use anyhow::{Context, Result, anyhow, bail};
use ash::khr;
use ash::vk;
use victory_gpu::vulkan::{self, Blend, D3d12Blend, Graphics, Layouts, Stage, State, Target};

use crate::shader;

/// The stage the executor cares about, from the stage the bake reported.
fn program_stage(stage: victory_dxil::Stage) -> victory_gpu::vulkan::frame::ProgramStage {
    use victory_gpu::vulkan::frame::ProgramStage;
    match stage {
        victory_dxil::Stage::Vertex => ProgramStage::Vertex,
        victory_dxil::Stage::Pixel => ProgramStage::Pixel,
        victory_dxil::Stage::Compute => ProgramStage::Compute,
        _ => ProgramStage::Other,
    }
}



/// The API the instance asks for. Vulkan 1.1 is the floor on Android 10 and
/// up; everything above it stays optional.
// The modules are SPIR-V 1.5, which is Vulkan 1.2 semantics; an instance created for 1.1 cannot use
// them legally. The device reports 1.3, so ask for 1.3 and let the driver downgrade where it must.
const API: u32 = vk::API_VERSION_1_3;

/// The formats we would rather present in, best first. sRGB first because the
/// console's target is linear-light and the driver's conversion is free in the
/// render pass.
const PREFERRED_FORMATS: [vk::Format; 4] = [
    vk::Format::B8G8R8A8_SRGB,
    vk::Format::R8G8B8A8_SRGB,
    vk::Format::B8G8R8A8_UNORM,
    vk::Format::R8G8B8A8_UNORM,
];

/// How many swap chain images we will keep, at most. A phone's memory budget
/// is shared with the title, and three 1440p images is already 24 MB.
const MAX_IMAGES: u32 = 3;

/// What a frame did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Frame {
    /// Acquired, drawn and presented.
    Presented,
    /// The surface no longer matched the window and the swap chain was
    /// rebuilt; the caller should treat this frame as skipped.
    Rebuilt,
}

/// How long one display frame may spend draining the title's queue.
///
/// `VICTORY_DRAIN_MS=<n>`: the budget in milliseconds, defaulting to the shipped 12. The switch
/// exists because the title can offer far more lists than one frame's budget can run: the loader's
/// handoff then fills to its 65 536-command limit and evicts the oldest lists, which are the ones
/// carrying draws. A larger budget lets one frame drain more of them, at the cost of the display
/// frame's own time. The budget is measured from the start of the batch, so it covers the window
/// fill and the pass's begin as well as the lists.
fn drain_budget() -> std::time::Duration {
    static BUDGET: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        let ms = std::env::var("VICTORY_DRAIN_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(12);
        std::time::Duration::from_millis(ms)
    })
}

/// How many presented planes this host keeps a draw for. The title double
/// buffers, and a frame that alternates between two planes must not build a
/// pipeline for each.
const TITLES: usize = 4;

/// How many of the title's lists one display frame may take at most, so a queue
/// that never empties still yields the display thread every so often.
const LISTS_PER_FRAME: u32 = 1024;

/// Where the probe module leaves the page each of the record's distinct window
/// addresses falls in: one word per site at the tail of the 64 KiB binding, so
/// the seed at offset 0 -- the bytes the module reads first and derives
/// everything from -- is never overwritten. `probe3.py` writes site `k` at word
/// `16383 - k`, which is bytes `0xFFF0..0xFFFF` for four sites -- the most the
/// driver takes: six and seven sites are refused on the title's own state.
const PROBE_AT: u64 = 0xFFF0;
/// How many distinct window addresses `record-mask.asm` forms, and so how many
/// page numbers the probe writes.
const PROBE_SITES: usize = 4;

/// The guest region the console's memory window is filled from, and what the
/// probe module left there for the previous one.
///
/// Every console module reaches the console's GPU address window through one
/// storage buffer, and until this scan the host has never put a byte of the
/// guest's memory in it: 64 KiB of zeros, which is exactly what a black frame
/// with working shaders looks like. A region is copied once per display frame
/// at the frame boundary -- never mid-frame, because `set_window` writes through
/// a mapping and the GPU may still be reading it -- and the block that says
/// where console VA 0 lands is written with it.
///
/// Off unless a switch names a region. `VICTORY_WINDOW_R=0x…` fills one range
/// every frame; `VICTORY_WINDOW_SCAN=1` takes one candidate per frame from the
/// commit table's resource starts, the candidate slots' own arguments, and the
/// arena's 4 MiB chunks.
struct WindowScan {
    /// Whether the ranges come from the candidate list rather than one switch.
    scan: bool,
    ranges: Vec<u64>,
    next: usize,
    /// The region the window holds now, and how many of its 16 pages were
    /// readable when it was copied.
    current: Option<u64>,
    pages: u32,
    seed: [u8; 16],
    /// The last score printed, so a frame that repeats one does not repeat it.
    last: Option<(u64, [u64; PROBE_SITES])>,
    said: u64,
    /// The bias the window is filled with, when a switch names one instead of
    /// the region itself: `VICTORY_WINDOW_BASE=0x…` makes console VA `base`
    /// land at window offset 0, so a module whose addresses are console
    /// addresses reads the bytes the region holds. `bias` is the value the last
    /// fill actually wrote, which is what the score un-biases with.
    base: Option<u64>,
    bias: u64,
    /// `VICTORY_SYNTH_SEED=1`: stand in one resource we hold, as the window's
    /// bytes and as console VA zero's base, so the record reads real memory
    /// instead of a zero page. The resource is chosen once and logged, and the
    /// span the chains read is reported by `chain-span` as usual.
    synth: bool,
    /// `VICTORY_WINDOW_PATTERN=1`: fill the window with four colour bands and a
    /// diagonal instead of guest memory. If the record copies what it reads into
    /// what it draws, those colours appear on screen and the copy path is proved
    /// end to end; if the frame stays black, the record's writes are not the
    /// picture and the two are separate problems.
    pattern: bool,
    /// The walk: whether to follow the address the deepest chain formed into
    /// the next region, where that walk is going next, how many hops it has
    /// taken, and every region it has stood in.
    hop: bool,
    hops: u32,
    /// Every distinct page the record's own arithmetic has computed this run,
    /// and how many `chain-span` lines have been printed.
    seen: std::collections::BTreeSet<u64>,
    span_said: u64,
    /// The verdict each candidate region last scored, so a scan prints one line
    /// per region and one more only when this run changes its answer: (verdict,
    /// lowest page, highest page, readable pages). A scan that prints a line a
    /// frame over 256 candidates is a log nobody reads.
    scored: std::collections::HashMap<u64, (&'static str, u64, u64, u32)>,
    scored_said: u64,
    pending: Option<u64>,
    visited: Vec<u64>,
    /// This process's writable mappings, the arena's chunks among them: what
    /// "the address is in the guest arena" is checked against, rather than
    /// guessed at.
    mapped: Vec<(u64, u64)>,
}

/// The resource whose guest range covers `at`, as `(handle, base, bytes)`: the object a GPU write would have landed
/// in, when the page a window is to hold belongs to one.
fn resource_of(
    resources: &std::collections::HashMap<u64, victory_gpu::vulkan::frame::Resource>,
    at: u64,
) -> Option<(u64, u64, u64)> {
    resources
        .iter()
        .find(|(_, entry)| {
            entry.bytes != 0 && at >= entry.address && at < entry.address.saturating_add(entry.bytes)
        })
        .map(|(id, entry)| (*id, entry.address, entry.bytes))
}

impl WindowScan {
    fn from_switch() -> Self {
        let ranges = match std::env::var("VICTORY_WINDOW_R") {
            Ok(text) => {
                let text = text.trim().to_owned();
                let digits = text.strip_prefix("0x").unwrap_or(&text);
                u64::from_str_radix(digits, 16)
                    .ok()
                    .map(|at| vec![at & !0xFFFF])
                    .unwrap_or_default()
            }
            Err(_) => Vec::new(),
        };
        let hop = std::env::var_os("VICTORY_WINDOW_HOP").is_some();
        let base = std::env::var("VICTORY_WINDOW_BASE").ok().and_then(|text| {
            let text = text.trim().to_owned();
            let digits = text.strip_prefix("0x").unwrap_or(&text);
            u64::from_str_radix(digits, 16).ok()
        });
        let scan = hop || (ranges.is_empty() && std::env::var_os("VICTORY_WINDOW_SCAN").is_some());
        WindowScan {
            scan,
            synth: std::env::var_os("VICTORY_SYNTH_SEED").is_some(),
            pattern: std::env::var_os("VICTORY_WINDOW_PATTERN").is_some(),
            ranges,
            next: 0,
            current: None,
            pages: 0,
            seed: [0u8; 16],
            last: None,
            said: 0,
            base,
            bias: 0,
            hop,
            hops: 0,
            seen: std::collections::BTreeSet::new(),
            span_said: 0,
            scored: std::collections::HashMap::new(),
            scored_said: 0,
            pending: None,
            visited: Vec::new(),
            mapped: Vec::new(),
        }
    }

    fn armed(&self) -> bool {
        self.pattern || self.synth || self.scan || !self.ranges.is_empty()
    }

    /// Four vertical bands and a diagonal, as RGBA floats, over a 64x64 grid of
    /// sixteen-byte texels: saturated colours so any of them is unmistakable in a
    /// capture, and a diagonal so a stride or resampling error shows as a shift
    /// rather than as a plausible band.
    fn paint(bytes: &mut [u8]) {
        for texel in 0..bytes.len() / 16 {
            let x = texel % 64;
            let y = texel / 64;
            let (mut r, mut g, mut b) = match x / 16 {
                0 => (1.0f32, 0.0f32, 0.0f32),
                1 => (0.0f32, 1.0f32, 0.0f32),
                2 => (0.0f32, 0.0f32, 1.0f32),
                _ => (1.0f32, 1.0f32, 0.0f32),
            };
            if (x + y) % 32 < 2 {
                r = 1.0f32;
                g = 1.0f32;
                b = 1.0f32;
            }
            let at = texel * 16;
            bytes[at..at + 4].copy_from_slice(&r.to_le_bytes());
            bytes[at + 4..at + 8].copy_from_slice(&g.to_le_bytes());
            bytes[at + 8..at + 12].copy_from_slice(&b.to_le_bytes());
            bytes[at + 12..at + 16].copy_from_slice(&1.0f32.to_le_bytes());
        }
    }

    /// The resource the synthesised seed stands in: the largest texture the
    /// tables hold, otherwise the largest committed resource, because the chains
    /// may read past one page and only a large one covers the span. Logged once
    /// with the source that chose it.
    fn choose_seed(tables: &Tables) -> Option<(u64, u64, &'static str)> {
        // A candidate whose first sixteen bytes are zero is the same seed the
        // window already had, so size alone picks an empty buffer and the record
        // reads zeros whatever the fill does. Size decides only among the
        // resources that hold something.
        let mut held: Option<(u64, u64)> = None;
        let mut texture: Option<(u64, u64)> = None;
        let mut head = [0u8; 16];
        for entry in tables.resources.values() {
            if entry.address == 0 || entry.bytes == 0 {
                continue;
            }
            if !crate::bridge::read_guest(entry.address, &mut head) || head.iter().all(|byte| *byte == 0) {
                continue;
            }
            if held.map(|(_, bytes)| entry.bytes > bytes).unwrap_or(true) {
                held = Some((entry.address, entry.bytes));
            }
            let dimension = u32::from_le_bytes(entry.description[0..4].try_into().unwrap_or([0; 4]));
            if dimension == 3 && texture.map(|(_, bytes)| entry.bytes > bytes).unwrap_or(true) {
                texture = Some((entry.address, entry.bytes));
            }
        }
        match (texture, held) {
            (Some((address, bytes)), _) => Some((address, bytes, "texture")),
            (None, Some((address, bytes))) => Some((address, bytes, "held")),
            _ => None,
        }
    }

    /// The candidates worth filling, in the order they are tried: every
    /// committed resource's start, the four candidate slots' pointer arguments
    /// and their 4 MiB chunk bases, and the arena's own chunks as this process
    /// maps them. Bounded, because a scan that prints hundreds of lines a frame
    /// is a scan nobody reads.
    fn candidates(tables: &Tables, census: &Census) -> Vec<u64> {
        let mut ranges: Vec<u64> = Vec::new();
        let mut add = |at: u64| {
            let page = at & !0xFFFF;
            if page != 0 && ranges.len() < 240 && !ranges.contains(&page) {
                ranges.push(page);
            }
        };
        for entry in tables.resources.values() {
            add(entry.address);
        }
        for slot in [72u32, 71, 74, 139] {
            if let Some((_, argument)) = census.slots.get(&slot) {
                add(*argument);
                add(*argument & !0x3F_FFFF);
            }
        }
        // The arena is FEX's size-class heap: whole 4 MiB chunks for the class
        // allocator and one rounded mapping for every larger allocation. Every
        // writable mapping of a megabyte or more is a candidate; one that is
        // not the arena costs a single frame and says so in its seed.
        for (low, high) in process_mappings(true) {
            if high - low >= 1 << 20 {
                add(low);
            }
        }
        ranges
    }

    /// Keeps the candidates worth a frame: the ones whose first sixteen bytes
    /// are not zeros, with the ones whose first qword is memory this process
    /// owns first. A page that holds nothing, or holds something that is not a
    /// pointer, is one the module would read as nothing -- and the walk gets
    /// one candidate per frame, so spending a frame on it is a frame lost.
    fn screen(ranges: Vec<u64>, mapped: &[(u64, u64)]) -> Vec<u64> {
        let inside = |at: u64| {
            at != 0 && mapped.iter().any(|(low, high)| at >= *low && at < *high)
        };
        let mut pointing = Vec::new();
        let mut other = Vec::new();
        let mut words = [0u8; 16];
        for range in ranges {
            if !crate::bridge::read_guest(range, &mut words) {
                continue;
            }
            if words.iter().all(|byte| *byte == 0) {
                continue;
            }
            let first = u64::from_le_bytes(words[..8].try_into().unwrap_or([0u8; 8]));
            if inside(first) {
                pointing.push(range);
            } else {
                other.push(range);
            }
        }
        tracing::warn!(
            pointing = pointing.len(),
            other = other.len(),
            "the console window candidates, screened"
        );
        pointing.extend(other);
        pointing
    }
}

/// What a module can read: how many storage-buffer variables it declares and how
/// many index chains it forms into them. A state with no storage buffer cannot
/// be reading the console window at all, and that is the difference between a
/// state that needs console memory and one that only needs the resources we hold.
fn module_reads(words: &[u32]) -> (u32, u32) {
    let mut buffers = 0u32;
    let mut chains = 0u32;
    let mut at = 5usize;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        match opcode {
            // OpVariable: result type, result id, storage class.
            59 if length >= 4 => {
                if words[at + 3] == 12 {
                    buffers += 1;
                }
            }
            // OpAccessChain, OpInBoundsAccessChain.
            65 | 66 => chains += 1,
            _ => {}
        }
        at += length;
    }
    (buffers, chains)
}

/// Writes a module's words to the app's own files directory once per word count,
/// so a walk can be run on the module that ships rather than on a variant of it.
/// Analysis only: nothing reads the file back.
fn dump_module(words: &[u32]) {
    // The app's own files directory, by absolute path: the process's working
    // directory is not the data directory, and a relative path here fails with
    // ENOENT in exactly the place the loader writes successfully.
    let path = format!("/data/user/0/com.victory.android/files/victory/module-{}.spv", words.len());
    if std::path::Path::new(&path).exists() {
        return;
    }
    let mut body = Vec::with_capacity(words.len() * 4);
    for word in words {
        body.extend_from_slice(&word.to_le_bytes());
    }
    match std::fs::write(&path, &body) {
        Ok(()) => tracing::warn!(path = %path, words = words.len(), "dump-module"),
        Err(error) => tracing::warn!(path = %path, %error, "dump-module failed"),
    }
}

/// The containers whose own description this host has printed, capped: a scene
/// binds a handful, and a line per container is the whole point.
const DESCRIBED_CAP: usize = 8;
static DESCRIBED: std::sync::Mutex<Vec<[u8; 16]>> = std::sync::Mutex::new(Vec::new());

fn digest_hex(digest: &[u8; 16]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// One line per distinct container, before anything is asked of the converter.
///
/// `dxil_spv_parse_dxil_blob` answers one code for six different checks, so a
/// container has to describe itself for a refusal to say which one fired: this
/// prints the part table and the program header the container declares, and
/// nothing of its payload.
fn note_container(bytes: &[u8]) -> Option<[u8; 16]> {
    let digest = victory_shader::container_digest(bytes)?;
    let mut seen = DESCRIBED.lock().ok()?;
    if seen.contains(&digest) || seen.len() >= DESCRIBED_CAP {
        return Some(digest);
    }
    seen.push(digest);
    drop(seen);
    if let Some(line) = victory_shader::describe_container(bytes) {
        tracing::info!("{line}");
    }
    Some(digest)
}

/// One image's counts in the four fields every judgement line in this host prints: how much of it
/// is not black, how many distinct colours it holds, the most frequent of them as ARGB with its
/// count, and how many pixels it has at all. `None` is an image this host holds no readback of, and
/// it says that in the same position rather than reading as a black frame.
fn judged(summary: Option<&victory_gpu::vulkan::frame::Summary>) -> (u64, usize, String, u64) {
    match summary {
        Some(summary) => (
            summary.total.saturating_sub(summary.black),
            summary.top.len(),
            summary
                .top
                .first()
                .map(|(rgba, count)| {
                    format!(
                        "0x{:02x}{:02x}{:02x}{:02x}:{count}",
                        rgba[3], rgba[0], rgba[1], rgba[2]
                    )
                })
                .unwrap_or_else(|| "none".to_owned()),
            summary.total,
        ),
        None => (0, 0, "no image".to_owned(), 0),
    }
}

/// A stage's words, its entry point, and whether the bake cache supplied them.
///
/// The title's containers carry console machine code where `dxc` writes bitcode -
/// the `DXIL` part declares four bytes, `NOBC`, in the bitcode's place - so the
/// converter cannot read them as they are. `victory_shader::emit` lifts the console
/// code to a DXIL container first and the converter reads that; a container whose
/// bitcode is real still goes straight to the converter.
fn translate_console_or_dxil(bytes: &[u8]) -> Result<(Vec<u32>, String, bool)> {
    if let Some(baked) = crate::baked::lookup(bytes) {
        return Ok((baked.0, baked.1, true));
    }
    let described = note_container(bytes);
    let refusal = |error: anyhow::Error| match victory_shader::describe_container(bytes) {
        Some(line) => error.context(line),
        None => error,
    };
    if victory_shader::carries_console_code(bytes) {
        let host = victory_shader::emit::translate(bytes)
            .map_err(|error| anyhow!("lifting the console code: {error}"))
            .map_err(refusal)?;
        // A refusal here is about the container this host just made, so the line has to
        // describe that one and not the console container it came from: the two share no
        // digest, and "code -2" alone cannot say whether the lift or the converter failed.
        let translation = victory_dxil::translate(&host.dxil)
            .map_err(|error| anyhow!("converting the lifted DXIL: {error:#}"))
            .map_err(|error| match victory_shader::describe_container(&host.dxil) {
                Some(line) => error.context(format!("the lifted module: {line}")),
                None => error,
            })
            .map_err(refusal)?;
        tracing::info!(
            "dxil: emitted from console code digest={} words={} entry={}",
            described.map(|digest| digest_hex(&digest)).unwrap_or_else(|| "none".to_owned()),
            translation.words.len(),
            translation.entry
        );
        return Ok((translation.words, translation.entry, false));
    }
    let translation = victory_dxil::translate(bytes).map_err(refusal)?;
    Ok((translation.words, translation.entry, false))
}

/// This process's own mappings. The guest's addresses are the host's -- one
/// address space -- so an address inside one of these is an address the arena
/// could hold, and one outside every one of them is not. `writable` narrows it
/// to the ones the arena's own allocations are made in.
fn process_mappings(writable: bool) -> Vec<(u64, u64)> {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in maps.lines().take(4096) {
        let mut fields = line.split_whitespace();
        let (Some(range), Some(perms)) = (fields.next(), fields.next()) else {
            continue;
        };
        if writable && !perms.starts_with("rw") {
            continue;
        }
        let Some((low, high)) = range.split_once('-') else {
            continue;
        };
        let (Ok(low), Ok(high)) = (
            u64::from_str_radix(low, 16),
            u64::from_str_radix(high, 16),
        ) else {
            continue;
        };
        out.push((low, high));
        if out.len() >= 512 {
            break;
        }
    }
    out
}

/// The loader's resource and pipeline tables, and the version they were copied
/// at. The title adds thousands of entries while it loads and almost none while
/// it draws, so the copy is rare after the first second.
#[derive(Default)]
struct Tables {
    version: u64,
    resources: std::collections::HashMap<u64, victory_gpu::vulkan::frame::Resource>,
    pipelines: std::collections::HashMap<u64, victory_gpu::vulkan::frame::PipelineState>,
}

/// One frame's identity, shared by every line that describes that frame. Two instruments (`frame-contents`
/// and `presented-states summary`) described one frame and nothing joined them, so not one zero read could be
/// attributed to a pass; this is the join. Incremented once per `draw`, read by both.
static FRAME_ID: AtomicU64 = AtomicU64::new(0);

fn frame_id() -> u64 {
    FRAME_ID.load(Ordering::Relaxed)
}

/// Frames judged, and how many of those were not black, split by the writer's shape (`A`, `B`, `C`, and
/// `unknown` for a writer this host never built). A frame whose last writer is shape `C` says nothing about
/// the compositor, so a single `nonblack` was a number about an unknown mix of passes.
static JUDGED: [AtomicU64; 8] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

fn shape_slot(shape: &str) -> usize {
    match shape {
        "A" => 0,
        "B" => 1,
        "C" => 2,
        _ => 3,
    }
}

fn record_judged(shape: &str, nonblack: u64) {
    let slot = shape_slot(shape);
    JUDGED[slot * 2].fetch_add(1, Ordering::Relaxed);
    if nonblack > 0 {
        JUDGED[slot * 2 + 1].fetch_add(1, Ordering::Relaxed);
    }
}

fn judged_text() -> String {
    let mut out = Vec::new();
    for (slot, name) in [(0usize, "A"), (1, "B"), (2, "C"), (3, "unknown")] {
        let frames = JUDGED[slot * 2].load(Ordering::Relaxed);
        let painted = JUDGED[slot * 2 + 1].load(Ordering::Relaxed);
        out.push(format!("shape{name}={frames} nonblack{name}={painted}"));
    }
    out.join(" ")
}

/// The whole run's draw accounting, exact and cumulative.
///
/// The per-frame drain line is printed one frame in sixty and carries only that
/// frame, so a shift that summed it read a sixtieth of the run as the run: 4,708
/// lists ran and 911 were counted, and no line said which was which. These are
/// running totals over every list taken since launch, so the numbers in them
/// close against the loader's own offered/taken counters.
#[derive(Default)]
struct Census {
    /// The vertex-fed draw and everything else, as `frame.rs` tells them apart.
    white: victory_gpu::vulkan::frame::DrawTally,
    other: victory_gpu::vulkan::frame::DrawTally,
    /// How far the title got: the last command slot it issued, the highest slot index it ever used, and the list
    /// counts at which each last changed. A window that parks after five lists says what the title was doing instead
    /// of only how little it did.
    last_slot: u32,
    last_slot_at_lists: u64,
    highest_slot: u32,
    highest_slot_at_lists: u64,
    /// Lists taken and run, and the four shapes they come in.
    lists: u64,
    lists_empty: u64,
    lists_targetless: u64,
    lists_with_draws: u64,
    lists_errored: u64,
    commands: u64,
    /// Draws the lists recorded, and the draws this host issued.
    draws_recorded: u64,
    draws_issued: u64,
    /// Recorded draws refused, by the guard that refused them.
    no_state: u64,
    no_pipeline: u64,
    no_target: u64,
    zero_count: u64,
    upload_failed: u64,
    /// Lists that reached their target and were cleared: every one of them by
    /// this host, and only some of them because the title recorded a clear.
    cleared_by_host: u64,
    cleared_by_title: u64,
    /// Targets resolved from the copy the loader took of the title's handle array
    /// at record time, the binds still resolved from the title's own memory, and
    /// the binds where that memory, read again at replay, no longer held what was
    /// copied: the use-after-return, counted over the run.
    targets_snapshotted: u64,
    targets_unsnapped: u64,
    targets_pointer_differs: u64,
    /// Declined depth binds by what the handle they name holds, so the next
    /// twenty-seven thousand refused draws have a receipt before they are fixed.
    depth_bindable: u64,
    depth_wrong_kind: u64,
    depth_unrecorded: u64,
    depth_unreadable: u64,
    /// What is left on the target the display shows, and how many draws it took.
    presented_ends_in_draw: u64,
    presented_ends_in_clear: u64,
    presented_absent: u64,
    presented_draws: u64,
    /// The title's clears this run held past the display because they arrived after
    /// the draws into the image they clear.
    deferred_clears: u64,
    /// Batches the drain ended at a present, counted rather than printed: a print cap
    /// once read as a measurement and nearly cost a night.
    batches_cut: u64,
    /// Refused draws by the state handle they name, and states that failed to
    /// build, by handle.
    refused_states: std::collections::HashMap<u64, u64>,
    failed_states: std::collections::HashMap<u64, u64>,
    /// Skips by the site that decided them (the tags in `Report::skipped`).
    skips: std::collections::HashMap<&'static str, u64>,
    /// Issued draws by the target resource they went into, over the whole run:
    /// the picture is one target's, and "does the presented target get any of
    /// them" is a different question from "how many draws ran".
    draws_by_resource: std::collections::HashMap<u64, u64>,
    /// Whether the window showed the image the present named, or fell back to
    /// the last target this host drew into because the named resource has no
    /// image here.
    shown_presented: u64,
    shown_fallback: u64,
    shown_none: u64,
    /// The two reasons a frame can hand the window no view at all: no present was recorded (`presented == 0`), or a
    /// present named a resource this host holds no image for. One number for both was hiding which one it was.
    shown_nopresent: u64,
    shown_noimage: u64,
    /// Frames where the sticky view was stale and the window was given the current target instead.
    shown_stale: u64,
    /// Frames whose last batch bound a **different resource** than the present named.
    /// Not the view comparison above: two views onto one image are not a stale frame,
    /// and a frame that shows one image while the batch drew another is.
    bound_differs: u64,
    /// Lists by command count (0, 1-4, 5-16, 17-64, 65+) and by draws recorded
    /// (0, 1, 2-4, 5+), so "what are these lists" is answered by number.
    by_commands: [u64; 5],
    /// Every command the run recorded, by slot, and the first argument each slot
    /// carried: the calls a drawing list makes, and what each one named.
    slots: std::collections::HashMap<u32, (u64, u64)>,
    slots_other: u64,
    by_draws: [u64; 4],
}

impl Census {
    /// The slot histogram, largest first, capped: a list that binds its buffers
    /// by a call this host does not act on shows up as the slot it used instead.
    fn slots_text(&self) -> String {
        let mut by_count: Vec<(&u32, &(u64, u64))> = self.slots.iter().collect();
        by_count.sort_by(|a, b| b.1.0.cmp(&a.1.0));
        let mut text = String::new();
        for (slot, (count, argument)) in by_count.iter().take(16) {
            if !text.is_empty() {
                text.push(',');
            }
            text.push_str(&format!("{slot}:{count}:0x{argument:x}"));
        }
        // The console's own calls live past the first 64 slots: their top eight
        // by count, with the first argument each carried, are printed apart so a
        // high slot cannot be hidden by the sixteen busiest low ones.
        let mut high: Vec<(&u32, &(u64, u64))> =
            self.slots.iter().filter(|(slot, _)| **slot >= 64).collect();
        high.sort_by(|a, b| b.1.0.cmp(&a.1.0));
        for (slot, (count, argument)) in high.iter().take(8) {
            if !text.is_empty() {
                text.push(';');
            }
            if *slot == high[0].0 {
                text.push_str("high=");
            }
            text.push_str(&format!("{slot}:{count}:0x{argument:x}"));
        }
        if self.slots_other > 0 {
            text.push_str(&format!(",other:{}", self.slots_other));
        }
        if text.is_empty() {
            text.push('-');
        }
        text
    }

    fn add(&mut self, report: &victory_gpu::vulkan::frame::Report) {
        self.lists += 1;
        if report.commands == 0 {
            self.lists_empty += 1;
        }
        self.commands += report.commands as u64;
        self.draws_recorded += report.draws_recorded as u64;
        self.draws_issued += report.draws as u64;
        self.white.add(&report.white);
        self.other.add(&report.other);
        self.no_state += report.refusals.no_state as u64;
        self.no_pipeline += report.refusals.no_pipeline as u64;
        self.no_target += report.refusals.no_target as u64;
        self.zero_count += report.refusals.zero_count as u64;
        self.upload_failed += report.refusals.upload_failed as u64;
        if report.refusals.no_target > 0 {
            self.lists_targetless += 1;
        }
        if report.draws > 0 {
            self.lists_with_draws += 1;
        }
        if report.cleared {
            self.cleared_by_host += 1;
        }
        if report.clear_recorded {
            self.cleared_by_title += 1;
        }
        self.targets_snapshotted += report.targets_snapshotted as u64;
        self.targets_unsnapped += report.targets_unsnapped as u64;
        self.targets_pointer_differs += report.targets_pointer_differs as u64;
        self.depth_bindable += report.depth_bindable as u64;
        self.depth_wrong_kind += report.depth_wrong_kind as u64;
        self.depth_unrecorded += report.depth_unrecorded as u64;
        self.depth_unreadable += report.depth_unreadable as u64;
        for (site, _, _) in &report.skipped {
            *self.skips.entry(*site).or_default() += 1;
        }
        for (state, count) in &report.refused_states {
            *self.refused_states.entry(*state).or_default() += *count as u64;
        }
        for state in &report.failed_states {
            *self.failed_states.entry(*state).or_default() += 1;
        }
        for (slot, count) in report.slots.counts.iter().enumerate() {
            if *count > 0 {
                let entry = self.slots.entry(slot as u32).or_insert((0, 0));
                entry.0 += *count as u64;
                if entry.1 == 0 {
                    entry.1 = report.slots.samples[slot];
                }
            }
        }
        self.slots_other += report.slots_other as u64;
        self.by_commands[match report.commands {
            0 => 0,
            1..=4 => 1,
            5..=16 => 2,
            17..=64 => 3,
            _ => 4,
        }] += 1;
        self.by_draws[match report.draws_recorded {
            0 => 0,
            1 => 1,
            2..=4 => 2,
            _ => 3,
        }] += 1;
    }

    /// The skip counters, largest first: the reason breakdown the drain line's
    /// bare `skipped` never had.
    fn skips_text(&self) -> String {
        let mut rows: Vec<(&str, u64)> = self.skips.iter().map(|(site, n)| (*site, *n)).collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        rows.iter()
            .map(|(site, n)| format!("{site}:{n}"))
            .collect::<Vec<_>>()
            .join(",")
    }

    /// The targets that took the most issued draws, largest first.
    fn targets_text(&self) -> String {
        let mut rows: Vec<(u64, u64)> = self.draws_by_resource.iter().map(|(k, n)| (*k, *n)).collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1));
        rows.iter()
            .take(5)
            .map(|(resource, n)| format!("0x{resource:x}:{n}"))
            .collect::<Vec<_>>()
            .join(",")
    }

    fn states_text(&self) -> String {
        let mut rows: Vec<(u64, u64)> = self.refused_states.iter().map(|(k, n)| (*k, *n)).collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1));
        rows.iter()
            .take(4)
            .map(|(state, n)| format!("0x{state:x}:{n}"))
            .collect::<Vec<_>>()
            .join(",")
    }

    fn failed_text(&self) -> String {
        let mut rows: Vec<(u64, u64)> = self.failed_states.iter().map(|(k, n)| (*k, *n)).collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1));
        rows.iter()
            .take(4)
            .map(|(state, n)| format!("0x{state:x}:{n}"))
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// The tint the spike's pixel stage reads, kept for the life of the process so
/// the resource its root constant view names outlives the draw.
static TINT: std::sync::OnceLock<&'static [f32; 4]> = std::sync::OnceLock::new();

pub struct Renderer {
    entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    swapchain_loader: khr::swapchain::Device,
    queue: vk::Queue,
    queue_family: u32,
    swapchain: vk::SwapchainKHR,
    render_pass: vk::RenderPass,
    extent: vk::Extent2D,
    /// The swap chain's image format, which is also the pass's.
    format: vk::Format,
    views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
    images: Vec<vk::Image>,
    command_pool: vk::CommandPool,
    commands: Vec<vk::CommandBuffer>,
    image_available: vk::Semaphore,
    render_finished: Vec<vk::Semaphore>,
    in_flight: vk::Fence,
    pipeline_cache: Option<vk::PipelineCache>,
    cache_path: PathBuf,
    shaders: Shaders,
    layouts: Layouts,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    pipeline: vk::Pipeline,
    /// What the shader side came to: the fill's stages and, when the title's
    /// image has one, its multi-target clear.
    plan: shader::Plan,
    /// A list held out of this frame because it was nothing but the title's clear
    /// wrapper: it is run at the start of the next drain, after the display has
    /// sampled what the previous frame drew.
    held_list: Option<vulkan::frame::List>,
    /// When the compositor's source texture was last read beside its guest shadow.
    world_checked: Option<Instant>,
    /// Whether the once-a-run line naming every drawn target has been printed.
    targets_named: bool,
    /// Whether the presented frame's writer has had its sampled descriptors
    /// censused: once per run, so the first black frame answers why.
    sampled_named: bool,
    /// When the presented target's own contents were last read back, so the line can be
    /// once a second rather than once a frame.
    frame_shown: Option<Instant>,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// The title's own multi-target pass, when its image has a shader for one.
    offscreen: Option<Offscreen>,
    /// The textured draw, when this driver took its image and its sampler. A
    /// device that refuses them loses the tiles, never the frame.
    overlay: Option<Overlay>,
    /// The title's own closed command lists, run on this device.
    executor: Option<vulkan::frame::Executor>,
    /// The loader's tables as of `tables.version`: one copy per display frame
    /// instead of one per list.
    tables: Tables,
    /// The guest region the console's memory window is filled from, when a
    /// switch names one: see `WindowScan`.
    window: WindowScan,
    /// The states already reported as painting the presented image, so the
    /// census prints each one once rather than once a frame.
    presented_states: std::collections::HashSet<u64>,
    /// The title's own frame, shown over the whole window when one has been
    /// executed: one draw per presented plane, keyed by the plane's view. The
    /// title alternates between two planes, so rebuilding this per frame built
    /// a pipeline and a descriptor pool fifty times a second and destroyed
    /// neither.
    titles: std::collections::HashMap<u64, Overlay>,
    /// The view the title draw currently samples, so it is built once per
    /// target rather than once per frame.
    title_view: Option<vk::ImageView>,
    /// Whether `VICTORY_SHADER_SPIKE` armed the memory-model test, and the view
    /// it drew into once it has: the window keeps showing the triangle while the
    /// title runs beside it.
    spike: bool,
    spike_view: Option<vk::ImageView>,
    uniform: vk::Buffer,
    uniform_memory: vk::DeviceMemory,
    uniform_mapped: *mut u8,
    frames: u64,
    started: Instant,
    last_report: Instant,
    /// Every list taken since launch, by what it did: the exact totals the
    /// per-frame line samples.
    census: Census,
}

/// The non-black texels and distinct dwords in a stretch of guest memory: what the
/// title left behind, counted the way the GPU image is counted. Reads stop at the
/// first failure rather than the frame, and at `cap` bytes.
/// The console's own constants. `GDK_PC_FROM_CBV=1` fills them from the constant buffer the root
/// descriptor table names, taken from guest memory at the address the table's slot holds, so the
/// 144-byte block the painter's module loads thirty-four times carries the title's bytes instead of
/// the forty zeros every arm has sent.
fn console_user_data() -> [u32; 32] {
    let mut words = [0u32; 32];
    if !victory_gpu::vulkan::frame::pc_from_cbv() {
        return words;
    }
    let cbv = victory_gpu::vulkan::frame::pc_cbv_address();
    if cbv == 0 {
        static NONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if NONE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
            tracing::warn!(
                "window-cbv: no constant buffer was recorded for the table, so the block stays zero"
            );
        }
        return words;
    }
    let mut bytes = [0u8; 128];
    if !crate::bridge::read_guest(cbv, &mut bytes) {
        static UNREADABLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if UNREADABLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
            tracing::warn!(
                cbv = format_args!("0x{cbv:x}"),
                "window-cbv: the constant buffer the table names is not readable here; the block stays zero"
            );
        }
        return words;
    }
    for (at, word) in words.iter_mut().enumerate() {
        *word = u32::from_le_bytes([
            bytes[at * 4],
            bytes[at * 4 + 1],
            bytes[at * 4 + 2],
            bytes[at * 4 + 3],
        ]);
    }
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
        let show = |slice: &[u32]| {
            slice
                .iter()
                .map(|word| format!("{word:08x}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        tracing::warn!(
            cbv = format_args!("0x{cbv:x}"),
            nonzero = words.iter().filter(|word| **word != 0).count(),
            d0_7 = %show(&words[..8]),
            d8_15 = %show(&words[8..16]),
            d16_23 = %show(&words[16..24]),
            "window-cbv: the console's user data now come from the constant buffer the table names, with the words it read so the block can be checked by arithmetic"
        );
    }
    words
}

fn count_guest(address: u64, bytes: u64, cap: u64) -> (u64, usize, u64) {
    let mut nonblack = 0u64;
    let mut colours = std::collections::HashMap::<u32, u64>::new();
    let mut block = vec![0u8; 64 * 1024];
    let mut at = 0u64;
    let mut pixels = 0u64;
    while at < bytes.min(cap) {
        let want = ((bytes - at).min(block.len() as u64)) as usize;
        if !crate::bridge::read_guest(address + at, &mut block[..want]) {
            break;
        }
        for pixel in block[..want].chunks_exact(4) {
            let word = u32::from_le_bytes(pixel.try_into().expect("four bytes"));
            if word != 0 {
                nonblack += 1;
            }
            *colours.entry(word).or_default() += 1;
            pixels += 1;
        }
        at += want as u64;
    }
    (nonblack, colours.len(), pixels)
}

impl Renderer {
    /// Creates the instance, the device and the first swap chain for `window`.
    ///
    /// `cache_dir` receives the Vulkan pipeline cache. It is worth persisting
    /// on Adreno: the driver otherwise recompiles the same pipelines on every
    /// launch, which is seconds of stutter on a phone and exactly the cost
    /// `victory warm` avoids on the desktop.
    pub fn new(window: &NativeWindow, cache_dir: &Path, title_dir: &Path) -> Result<Self> {
        // A failure anywhere below abandons the instance rather than
        // half-destroying it: `victory_main` treats a failed start as fatal
        // and the process is on its way out, so there is nothing to keep.
        let entry = ash::Entry::linked();
        let instance = create_instance(&entry)?;
        let surface = unsafe { create_surface(&entry, &instance, window)? };
        let surface_loader = khr::surface::Instance::new(&entry, &instance);
        let (physical, queue_family) = pick_device(&instance, &surface_loader, surface)?;
        let (device, features) = unsafe { create_device(&instance, physical, queue_family)? };
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        // The import allocation matrix, behind a **compile-time** switch: a
        // runtime one let a test silence startup before it could report (47bs).
        #[cfg(feature = "import-test")]
        {
            let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
            unsafe { crate::import::matrix(&instance, &device, &memory, queue, queue_family) };
            unsafe { crate::import::dma(&instance, &device, &memory) };
        }
        let swapchain_loader = khr::swapchain::Device::new(&instance, &device);

        let cache_path = cache_dir.join("vulkan").join("pipeline.bin");
        let pipeline_cache = unsafe { load_pipeline_cache(&device, &cache_path) };

        // Everything the draw needs that does not depend on the size of the
        // window: the shader, the descriptor set that feeds it, and the map it
        // reads its tint from.
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        let plan = shader::compile(features.draw_parameters, Some(title_dir))?;
        // What the modules bind is the only description of the descriptor
        // layouts; the backend reads it rather than assuming the host's one
        // constant buffer at set 0.
        let reflections = plan.fill.reflections();
        let borrowed: Vec<&vulkan::reflect::Module> = reflections.iter().collect();
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let layouts = vulkan::descriptor::layouts(&device, &borrowed, stages)?;
        let shaders = unsafe { create_shader_modules(&device, &plan.fill) }?;
        let descriptor_pool = vulkan::descriptor::pool(&device, &layouts)?;
        let descriptor_set = unsafe { allocate_set(&device, descriptor_pool, &layouts)? };
        let (uniform, uniform_memory, uniform_mapped) =
            unsafe { create_uniform_buffer(&device, &memory)? };
        unsafe { write_uniform_buffer(&device, descriptor_set, &layouts, uniform)? };

        let size = (window.width().max(1) as u32, window.height().max(1) as u32);
        let built = unsafe {
            build_swapchain(&device, &swapchain_loader, &surface_loader, physical, surface, size)
        }?;
        let state = State::screen(built.format);
        let pipeline = unsafe {
            create_pipeline(
                &device,
                built.render_pass,
                layouts.pipeline,
                &shaders,
                pipeline_cache,
                &state,
            )?
        };
        let (offscreen, overlay) = unsafe {
            build_extras(
                &device,
                &memory,
                queue_family,
                queue,
                &built,
                pipeline_cache,
                &plan,
                uniform,
            )
        };

        let (command_pool, commands) = unsafe {
            create_commands(&device, queue_family, built.framebuffers.len())
        }?;
        let image_available =
            unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                .context("creating the frame semaphore")?;
        let render_finished = (0..built.views.len())
            .map(|_| unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) })
            .collect::<Result<Vec<_>, _>>()
            .context("creating the present semaphores")?;
        let in_flight = unsafe {
            device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )
        }
        .context("creating the frame fence")?;

        let now = Instant::now();
        Ok(Renderer {
            entry,
            instance,
            surface_loader,
            surface,
            physical,
            device,
            swapchain_loader,
            queue,
            queue_family,
            swapchain: built.swapchain,
            render_pass: built.render_pass,
            extent: built.extent,
            format: built.format,
            views: built.views,
            framebuffers: built.framebuffers,
            images: built.images,
            command_pool,
            commands,
            image_available,
            render_finished,
            in_flight,
            pipeline_cache,
            cache_path,
            shaders,
            layouts,
            descriptor_pool,
            descriptor_set,
            pipeline,
            plan,
            held_list: None,
            world_checked: None,
            targets_named: false,
            sampled_named: false,
            frame_shown: None,
            memory,
            offscreen,
            overlay,
            executor: None,
            tables: Tables::default(),
            window: WindowScan::from_switch(),
            presented_states: std::collections::HashSet::new(),
            titles: std::collections::HashMap::new(),
            title_view: None,
            spike: std::env::var_os("VICTORY_SHADER_SPIKE").is_some(),
            spike_view: None,
            uniform,
            uniform_memory,
            uniform_mapped,
            frames: 0,
            started: now,
            last_report: now,
            census: Census::default(),
        })
    }

    /// Drains the title's queue for one display frame.
    ///
    /// The title closes a few hundred small lists (barriers, clears, resource
    /// transitions) for every large one, so one list per host frame left the
    /// handoff permanently full and the display permanently behind. A GPU
    /// executes everything recorded between two presents, so this records the
    /// frame's lists into one command buffer, submits once, and waits on one
    /// fence.
    ///
    /// The budget is wall clock rather than a count, and it is checked *between*
    /// lists: a count generous for barrier lists is a hundred times too small
    /// for a frame list, and one slow list must not cost the frame its submit.
    /// Fills the console's memory window from the guest region this frame's
    /// turn names, and scores the region the previous frame ran against from
    /// what the probe module left behind.
    ///
    /// Called once per display frame, before the frame's command buffer is
    /// opened: `set_window` writes the window through a mapping and assumes an
    /// idle device, which is true here and false anywhere inside the frame.
    fn fill_window(&mut self) -> Result<()> {
        // The resolver's own fill, when there is one: the table's page on the table binding and the page its record
        // names on the data binding, each in its own window with its own bias. This is the shape the pixel module
        // asks for -- `b2` indexes its page with plain dword offsets and `b31` carries the bias -- and it runs before
        // the scan below, which exists only to guess a page when nothing has resolved one.
        // `VICTORY_RESOURCE_BUFFERS` first, and on membership alone: a page inside a resource is enough to make that
        // resource's object, fill it once and point the storage bindings at it, whether or not the walk ever accepted
        // a table. Gating this on a resolution is what left the previous build engaged on nothing.
        let places = {
            let (device, memory, resources) = (&self.device, &self.memory, &self.tables.resources);
            match self.executor.as_mut() {
                Some(executor) => unsafe { executor.bind_storage_from_membership(device, memory, resources) },
                None => Vec::new(),
            }
        };
        let bound = !places.is_empty();
        // One line per binding the object took, with the page and where in the object it lives: the fill's own account
        // of where the shader's bytes are now.
        for (binding, page, resource, offset, range) in &places {
            Self::window_source(*page, *resource, *offset, *range, "resource");
            static SAY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if SAY.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                tracing::warn!(binding, page = format_args!("0x{page:x}"), resource = format_args!("0x{resource:x}"),
                    offset = format_args!("0x{offset:x}"), range, "resource-binding: a storage binding the object took");
            }
        }
        // The fragment's own binding is the page the frame reads, so it outranks every guess below and runs
        // before them: the walk's page and the arena base are inferences about where the title put its data,
        // while this is the address the bound view actually covers. It also runs before the walk's own guard,
        // because a disarmed walk used to return from this function with the window never filled at all —
        // `painter-bias: source=unrecorded window_page=0x0` was the whole transparent frame, and no switch
        // could reach past a guard it did not know about.
        // One line at entry, before any guard: an arm that shows no window work at all has to say whether this
        // function was reached, whether the walk was armed, and whether the sampled binding was ever captured.
        {
            static ENTERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if ENTERED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
                let (captured, captured_bytes) = victory_gpu::vulkan::frame::captured_texel();
                tracing::warn!(
                    "window-fill: entered yes armed={} ranges={} frames={} captured=0x{:x} captured_bytes={} captures={}",
                    self.window.armed(),
                    self.window.ranges.len(),
                    self.frames,
                    captured,
                    captured_bytes,
                    victory_gpu::vulkan::frame::texel_captures()
                );
            }
        }
        if victory_gpu::vulkan::frame::window_resource() {
            let (address, size) = victory_gpu::vulkan::frame::captured_texel();
            if address != 0 && size >= 4096 {
                let page = address & !0xFFFFu64;
                let mut bytes = vec![0u8; 1 << 17];
                let mut readable = 0u32;
                for step in 0..32usize {
                    let at = page + (step as u64) * 4096;
                    if at + 4096 <= address.saturating_add(size)
                        && crate::bridge::read_guest(at, &mut bytes[step * 4096..(step + 1) * 4096])
                    {
                        readable += 1;
                    }
                }
                let nonzero = bytes
                    .chunks_exact(4)
                    .filter(|word| *word != [0u8, 0u8, 0u8, 0u8])
                    .count();
                let word = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
                let bias = 0u64.wrapping_sub(page);
                static RES_LINES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let seen = RES_LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if seen < 4 || seen % 600 == 0 {
                    tracing::warn!(
                        window = format_args!("0x{page:x}"),
                        resource = format_args!("0x{address:x}"),
                        bytes = size,
                        readable,
                        nonzero_dwords = nonzero,
                        bias = format_args!("0x{bias:x}"),
                        first_dwords = %format!(
                            "0x{:08x},0x{:08x},0x{:08x},0x{:08x}",
                            word(0), word(4), word(8), word(0xc)
                        ),
                        tail_dwords = %format!(
                            "0x{:08x},0x{:08x}",
                            word((1 << 17) - 8), word((1 << 17) - 4)
                        ),
                        "window-cover: the fragment's own binding, 128 KiB read whole and biassed at its page"
                    );
                }
                if readable != 0 {
                    self.window.base = Some(page);
                    self.window.bias = bias;
                    if let Some(executor) = self.executor.as_mut() {
                        let console = victory_gpu::vulkan::frame::Console {
                            table_base: None,
                            user_data: console_user_data(),
                            window_offset: bias,
                        };
                        unsafe {
                            executor.set_window(
                                &self.device,
                                &self.memory,
                                &|at: u64, out: &mut [u8]| crate::bridge::read_guest(at, out),
                                "window-cover",
                                &bytes,
                                console,
                            )?;
                            executor.seed(Some(console));
                        }
                    }
                    return Ok(());
                }
            }
        }
        let resolved = self
            .executor
            .as_ref()
            .and_then(|executor| executor.resolved_pages());
        if let Some((table_page, data_page)) = resolved {
            victory_gpu::vulkan::frame::note_window_choice("resolved", data_page);
            return self.fill_resolved(table_page, data_page, bound);
        }
        // `VICTORY_WINDOW_SRV=1`: the page a pass that declares only the console window names through
        // its root SRV, instead of the page of the stage that samples. The shipped rule follows the
        // stage that paints, and for the pass that paints the 4K target that stage is the one that
        // *consumes* it -- so the window is biased to the target's own page and every address the pass
        // computes lands on the target's zeros. This switch asks the judge whether the pass's own SRV
        // page is what it reads instead.
        let srv_page = victory_gpu::vulkan::frame::window_srv_page();
        if let Some((srv, page, resource, address)) = srv_page {
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                Self::window_source(page, resource, page.wrapping_sub(address), 1 << 16, "srv-page");
                tracing::warn!(
                    srv = format_args!("0x{srv:x}"),
                    page = format_args!("0x{page:x}"),
                    resource = format_args!("0x{resource:x}"),
                    resource_address = format_args!("0x{address:x}"),
                    bias = format_args!("0x{:016x}", 0u64.wrapping_sub(page)),
                    "window-srv: the window is filled from the root SRV page a window-only pass named, not from the stage that samples"
                );
            }
            victory_gpu::vulkan::frame::note_window_choice("root-srv", page);
            // The frame's console blocks must address the SRV this window now holds, not whichever SRV
            // the next window-only draw names: the live record moves a ring step per frame.
            victory_gpu::vulkan::frame::pin_window_srv(Some((srv, page, resource, address)));
        }
        if srv_page.is_none() {
            victory_gpu::vulkan::frame::pin_window_srv(None);
        }
        // `VICTORY_WINDOW_FROM_WRITERS=1`: the page the title's own writers aimed at most, when nothing above resolved
        // one. The walk guesses from the console's shape and the capture needs a view the module never binds; this is
        // the one page in the run the title is known to have written. Off by default, and the judge is the reading.
        if victory_gpu::vulkan::frame::window_from_writers()
            && let Some(page) = victory_gpu::vulkan::frame::top_writer_page()
        {
            let mut bytes = vec![0u8; victory_gpu::vulkan::frame::WINDOW_BYTES as usize];
            let readable = crate::bridge::read_guest(page, &mut bytes);
            let words: Vec<String> = bytes[..32]
                .chunks_exact(4)
                .map(|word| format!("{:08x}", u32::from_le_bytes([word[0], word[1], word[2], word[3]])))
                .collect();
            let nonzero = bytes
                .chunks_exact(4)
                .filter(|word| *word != [0u8, 0u8, 0u8, 0u8])
                .count();
            static WRITER_LINES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let seen = WRITER_LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if seen < 4 || seen % 600 == 0 {
                tracing::warn!(
                    page = format_args!("0x{page:x}"),
                    readable,
                    nonzero_dwords = nonzero,
                    first_dwords = %words.join(","),
                    "window-from-writers: the page the console's own writes aimed at, filled into the data window at bias 0"
                );
            }
            if readable {
                let console = victory_gpu::vulkan::frame::Console {
                    table_base: None,
                    user_data: console_user_data(),
                    window_offset: 0,
                };
                if let Some(executor) = self.executor.as_mut() {
                    unsafe {
                        executor.set_window(
                            &self.device,
                            &self.memory,
                            &|at: u64, out: &mut [u8]| crate::bridge::read_guest(at, out),
                            "window-from-writers",
                            &bytes,
                            console,
                        )?;
                        executor.seed(Some(console));
                    }
                    victory_gpu::vulkan::frame::note_window_choice("writers", page);
                    return Ok(());
                }
            }
        }
        let sampled_first = srv_page.map(|(_, page, _, _)| page).or_else(|| {
            let page = self
                .executor
                .as_ref()
                .and_then(|executor| executor.sampled_page());
            if let Some(page) = page {
                victory_gpu::vulkan::frame::note_window_choice("sampled-page", page);
            }
            page
        });
        if !self.window.armed() && sampled_first.is_none() {
            return Ok(());
        }
        // The candidate list is grown, never rebuilt: the tables fill in as the
        // title loads, the census's slot arguments arrive with the first list,
        // and the arena maps more chunks as it grows -- so a list built once at
        // the first frame was one candidate long and stayed there.
        if self.window.scan && (self.window.ranges.len() < 4 || self.frames % 120 == 0) {
            self.window.mapped = process_mappings(false);
            let fresh = WindowScan::screen(
                WindowScan::candidates(&self.tables, &self.census),
                &self.window.mapped,
            );
            let before = self.window.ranges.len();
            for range in fresh {
                if self.window.ranges.len() >= 256 {
                    break;
                }
                if !self.window.ranges.contains(&range) {
                    self.window.ranges.push(range);
                }
            }
            if self.window.ranges.len() != before {
                tracing::warn!(
                    ranges = self.window.ranges.len(),
                    mapped = self.window.mapped.len(),
                    "the console window scan is armed"
                );
            }
        }
        // The synthesised seed stands in one resource; chosen once, from the
        // tables the title has committed by the time the first frame is drawn.
        if self.window.synth && self.window.ranges.is_empty() {
            if let Some((address, bytes, source)) = WindowScan::choose_seed(&self.tables) {
                let page = address & !0xFFFF;
                self.window.ranges.push(page);
                self.window.base = Some(address);
                tracing::warn!(
                    resource = format_args!("0x{address:x}"),
                    bytes,
                    source,
                    window = format_args!("0x{page:x}"),
                    "synth-seed"
                );
            }
        }
        if self.window.pattern && self.window.ranges.is_empty() {
            // The pattern does not come from guest memory, so the region is a
            // label: the window's bias still makes console VA `R` land at offset
            // zero, which is what the chains read.
            self.window.ranges.push(0x7000_0000_0000);
        }
        if self.window.ranges.is_empty() && sampled_first.is_none() {
            return Ok(());
        }
        let mut probe = [0u8; PROBE_SITES * 4];
        let read = {
            let Some(executor) = self.executor.as_mut() else {
                return Ok(());
            };
            unsafe { executor.window_read(&self.device, PROBE_AT, &mut probe) }
        };
        if read
            && let Some(range) = self.window.current
        {
            let mut pages = [0u64; PROBE_SITES];
            for (at, page) in pages.iter_mut().enumerate() {
                let word = u32::from_le_bytes(
                    probe[at * 4..at * 4 + 4].try_into().unwrap_or([0u8; 4]),
                );
                *page = (word as u64) << 16;
            }
            self.score_window(range, pages);
        }
        // A hop takes the next frame before the candidate list does, and once
        // the walk has stopped the frame stays in the region it reached: a
        // window that jumps back to a candidate would make the picture move
        // under the walk and the measurement with it.
        let range = if let Some(page) = sampled_first {
            page
        } else if let Some(next) = self.window.pending.take() {
            next
        } else if self.window.hop && self.window.hops > 0 {
            // A walk that has taken its first hop holds the region it reached,
            // so the picture and the seed stop moving while the next hop is
            // looked for.
            self.window.current.unwrap_or(self.window.ranges[0])
        } else {
            // Before its first hop the walk tries one candidate per frame: a
            // candidate that leads nowhere must not hold the walk in place.
            let range = self.window.ranges[self.window.next];
            self.window.next = (self.window.next + 1) % self.window.ranges.len();
            range
        };
        // The page the frame-painting stage samples, when the executor has
        // resolved one. The window has to hold *that* page rather than the region
        // a walk happened to reach, and the sixteen 64 KiB pages from it are read
        // before anything is copied, so the log says whether the addresses a
        // painting stage computes are memory this process can read at all.
        let sampled = sampled_first;
        if let Some(page) = sampled {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                for index in 0..16u64 {
                    let at = page + index * 0x10000;
                    let mut probe = vec![0u8; 4096];
                    let readable = crate::bridge::read_guest(at, &mut probe);
                    let nonzero = if readable {
                        probe.iter().filter(|byte| **byte != 0).count()
                    } else {
                        0
                    };
                    tracing::warn!(
                        addr = format_args!("0x{at:x}"),
                        readable = if readable { "yes" } else { "no" },
                        bytes = if readable { 4096 } else { 0 },
                        nonzero,
                        "window-page"
                    );
                }
            }
            self.window.base = Some(page);
        }
        if sampled.is_none() {
            victory_gpu::vulkan::frame::note_window_choice("scan-range", range);
        }
        let range = sampled.unwrap_or(range);
        // The console's own writers are the only thing that fills this window. When they have
        // written a page, fill from that page: the walk's page is the page the descriptor named,
        // and tonight it named a readable, all-zero page beside a 4K surface.
        // `GDK_WINDOW_ARENA=1`: the fragment indexes an arena by absolute byte address, so the window is
        // bound at the base the push constants name — `(pc[2] << 32) | pc[1]` from the block this host last
        // pushed — and filled from guest memory there. A window biased anywhere else reads out of its own
        // binding and returns zero, which is what every transparent frame tonight was.
        // The arena branch has never run in a window, so it says what it needs where it decides:
        // the switch, a pushed pair, and the page the writers fill are three separate facts, and a
        // window that shows none of the three cannot be read as "the arena is empty".
        {
            static GATE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if GATE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
                let (captured_page, captured_pair) = victory_gpu::vulkan::frame::captured_window();
                let pair_text = match captured_pair {
                    Some((lo, hi)) => format!("(0x{lo:08x}, 0x{hi:08x})"),
                    None => "(none)".to_string(),
                };
                tracing::warn!(
                    "window-gate: arena={} captured_page=0x{:x} captured_pair={} pushed_pair={} evaluated=yes",
                    victory_gpu::vulkan::frame::window_arena(),
                    captured_page,
                    pair_text,
                    victory_gpu::vulkan::frame::pushed_pc1_pc2().is_some()
                );
            }
        }
        let mut arena_bind: Option<(u64, u64, Vec<u8>)> = None;
        let arena_words = if victory_gpu::vulkan::frame::window_arena() {
            // The base the push constants name, from the block this host last pushed; with no push yet — or a
            // block whose pair is zero — the same dword pair in the writers' page, which is what the block is
            // filled from when `GDK_PC_FROM_PAGE` is on. Either way the line says which one it used.
            let pushed = victory_gpu::vulkan::frame::pushed_pc1_pc2().filter(|(pc1, pc2)| (*pc1, *pc2) != (0, 0));
            let (words, base_from) = match pushed {
                Some(words) => (Some(words), "pushed"),
                None => {
                    let page = victory_gpu::vulkan::frame::window_data_page();
                    let mut head = [0u8; 12];
                    let read_page = page != 0 && crate::bridge::read_guest(page, &mut head);
                    let words = if read_page {
                        let word = |at: usize| {
                            u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]])
                        };
                        Some((word(4), word(8)))
                    } else {
                        None
                    };
                    (words.filter(|(pc1, pc2)| (*pc1, *pc2) != (0, 0)), "page")
                }
            };
            match words {
                Some(words) => Some((words, base_from)),
                None => {
                    static NONE_LINES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if NONE_LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                        tracing::warn!(
                            pushed = victory_gpu::vulkan::frame::pushed_pc1_pc2().is_some(),
                            page = format_args!("0x{:x}", victory_gpu::vulkan::frame::window_data_page()),
                            "window-bind: requested=none — no arena base in the pushed block or the writers' page; the window stays where it is"
                        );
                    }
                    None
                }
            }
        } else {
            None
        };
        if let Some(((pc1, pc2), base_from)) = arena_words
        {
            let arena = (u64::from(pc2) << 32) | u64::from(pc1);
            // The page the frame's own index selects, when the host knows it: the whole-page scan
            // found the title's data at the tail of a 128 KiB ring page (`off=0x1fff0`), and a
            // window bound at the arena base with sixteen pages never reaches it.
            let ring_index = victory_gpu::vulkan::frame::window_data_page();
            let arena_page = if ring_index != 0 { ring_index & !0xFFFFu64 } else { arena & !0xFFFFu64 };
            let arena_va = if ring_index != 0 { ring_index } else { arena };
            static ARENA_LINES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let arena_lines = ARENA_LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // The budget bounds the prints, not the work: gating the translation and the fill on it
            // bound the window for eight calls and then quietly left it on the old range.
            if arena_page != 0 {
                // The arena is a console VA: translate it through the loader's own tables and fill from the
                // range that answers. No silent fallback — a window filled from somewhere else has been
                // masking this for hours, so an unbacked arena says so and leaves the window alone.
                let translated = crate::bridge::translate_guest(arena_va);
                // 128 KiB, the ring page's own size: the data sits in its last sixteen bytes.
                let mut bytes = vec![0u8; 1 << 17];
                let mut readable = 0u32;
                if let Some((host, size, kind)) = translated {
                    let host_page = host & !0xFFFFu64;
                    let covered = host.saturating_add(size).saturating_sub(arena_va).min(1 << 17);
                    for page in 0..32usize {
                        let at = host_page + (page as u64) * 4096;
                        if at + 4096 <= host.saturating_add(size)
                            && crate::bridge::read_guest(at, &mut bytes[page * 4096..(page + 1) * 4096])
                        {
                            readable += 1;
                        }
                    }
                    let source = match kind {
                        1 => "title-map",
                        2 => "placed",
                        _ => "other",
                    };
                    if arena_lines < 8 {
                        tracing::warn!(
                            arena = format_args!("0x{arena:x}"),
                            host = format_args!("0x{host:x}"),
                            bytes = size,
                            kind = source,
                            covered,
                            readable,
                            "arena-va: the console VA the push constants name, and the host range it translates to"
                        );
                    }
                    if readable == 0 {
                        static UNBACKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        if UNBACKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                            tracing::warn!(
                                arena = format_args!("0x{arena:x}"),
                                host = format_args!("0x{host:x}"),
                                "window-bind: arena_va_unbacked — it translates to a range nothing readable holds; the window is not refilled"
                            );
                        }
                        return Ok(());
                    }
                    let _ = &mut readable;
                } else {
                    static UNBACKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if UNBACKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                        tracing::warn!(
                            arena = format_args!("0x{arena:x}"),
                            page = format_args!("0x{arena_page:x}"),
                            "window-bind: arena_va_unbacked — no title mapping and no placed resource answers it; the window is not refilled"
                        );
                    }
                    return Ok(());
                }
                let source = if let Some((_, _, kind)) = translated {
                    match kind {
                        1 => "title-map",
                        2 => "placed",
                        _ => "other",
                    }
                } else {
                    "none"
                };
                let bias = 0u64.wrapping_sub(arena_page);
                let word = |bytes: &[u8], at: usize| {
                    u32::from_le_bytes([bytes[at * 4], bytes[at * 4 + 1], bytes[at * 4 + 2], bytes[at * 4 + 3]])
                };
                let (r0, r1) = (word(&bytes, 0), word(&bytes, 1));
                let va2 = ((u64::from(r1) & 0xFFFF) << 32) | (u64::from(r0) & !3u64);
                let second = bias.wrapping_add(va2).wrapping_add(32).wrapping_shr(2) as u32;
                let colour_at = (u64::from(second) * 4) as usize;
                let within = colour_at + 16 <= bytes.len();
                let colour = if within {
                    [word(&bytes, colour_at / 4), word(&bytes, colour_at / 4 + 1), word(&bytes, colour_at / 4 + 2), word(&bytes, colour_at / 4 + 3)]
                } else {
                    [0u32; 4]
                };
                if arena_lines < 8 {
                    tracing::warn!(
                        pc_base = format_args!("0x{arena:x}"),
                        page = format_args!("0x{arena_page:x}"),
                        bias = format_args!("0x{bias:016x}"),
                        readable_pages = readable,
                        source,
                        base_from,
                        first_dwords = %(0..4)
                            .map(|at| format!("{:08x}", word(&bytes, at)))
                            .collect::<Vec<_>>()
                            .join(","),
                        r0 = format_args!("0x{r0:08x}"),
                        r1 = format_args!("0x{r1:08x}"),
                        record_index = format_args!("0x{second:08x}"),
                        within_window = if within { "yes" } else { "no" },
                        colour_record_empty = if colour.iter().all(|word| *word == 0) { "yes" } else { "no" },
                        colour = %colour
                            .iter()
                            .map(|word| format!("{word:08x}"))
                            .collect::<Vec<_>>()
                            .join(","),
                        "window-bind: the window bound at the base the push constants name, and the record the module resolves from it"
                    );
                }
                // The window page, read whole, and the offsets the frame's own module computes from it:
                // a page whose data sits at the end while the index names the start is the picture's
                // answer, and the dwords beside each offset say which it is.
                {
                    let mut firsts: Vec<String> = Vec::new();
                    let mut nonzero = 0u64;
                    for at in 0..bytes.len() / 4 {
                        let held = word(&bytes, at);
                        if held != 0 {
                            nonzero += 1;
                            if firsts.len() < 16 {
                                firsts.push(format!("0x{:x}=0x{:08x}", at * 4, held));
                            }
                        }
                    }
                    let at_record = if colour_at + 4 <= bytes.len() {
                        word(&bytes, colour_at / 4)
                    } else {
                        0
                    };
                    let mut tail_dwords: Vec<String> = Vec::new();
                    for step in 0..4 {
                        let at = 0x1fff0 / 4 + step;
                        if at * 4 + 4 <= bytes.len() {
                            tail_dwords.push(format!("0x{:x}=0x{:08x}", at * 4, word(&bytes, at)));
                        }
                    }
                    tracing::warn!(
                        window = format_args!("0x{arena_page:x}"),
                        arena = format_args!("0x{arena:x}"),
                        ring_index = format_args!("0x{ring_index:x}"),
                        bytes = bytes.len(),
                        base = base_from,
                        record_index = format_args!("0x{second:08x}"),
                        record_offset = format_args!("0x{colour_at:x}"),
                        dword_at_record = format_args!("0x{at_record:08x}"),
                        nonzero_dwords = nonzero,
                        first_dwords = %firsts.join(","),
                        tail_dwords = %tail_dwords.join(","),
                        "window-cover: the page the frame reads, whole, and the offsets its own index names"
                    );
                }
                arena_bind = Some((arena_page, bias, bytes));
            }
        }
        let range = if victory_gpu::vulkan::frame::window_from_pages() {
            match victory_gpu::vulkan::frame::console_window_page() {
                Some(best) if best.writes != 0 => {
                    static FROM_PAGES_LINES: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    const CAP: u64 = 4;
                    let seen = FROM_PAGES_LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if seen < CAP {
                        tracing::warn!(
                            walk = format_args!("0x{range:x}"),
                            writers = format_args!("0x{:x}", best.page),
                            writes = best.writes,
                            slot = best.slot,
                            first = format_args!("0x{:x}", best.first),
                            object = format_args!("0x{:x}", best.object),
                            from = format_args!("0x{:x}", best.from),
                            "window-from-pages: the window is filled from the page the console's own writers wrote, not the page the walk named"
                        );
                    } else if seen == CAP {
                        tracing::warn!(cap = CAP, "window-from-pages: further lines capped");
                    }
                    self.window.base = Some(best.page);
                    best.page
                }
                _ => {
                    static NO_PAGE_LINES: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    const CAP: u64 = 4;
                    let seen = NO_PAGE_LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if seen < CAP {
                        tracing::warn!(
                            walk = format_args!("0x{range:x}"),
                            "window-from-pages: no page the console's own writers wrote; the walk's page stands"
                        );
                    } else if seen == CAP {
                        tracing::warn!(cap = CAP, "window-from-pages: further lines capped");
                    }
                    range
                }
            }
        } else {
            range
        };
        self.window.base = Some(range);
        let mut bytes = vec![0u8; 1 << 16];
        let mut pages = 0u32;
        if self.window.pattern {
            WindowScan::paint(&mut bytes);
            pages = 16;
        } else {
            for page in 0..16usize {
                let at = range + (page as u64) * 4096;
                if crate::bridge::read_guest(at, &mut bytes[page * 4096..(page + 1) * 4096]) {
                    pages += 1;
                }
            }
        }
        self.window.current = Some(range);
        if self.window.hop && self.window.visited.len() < 64 && !self.window.visited.contains(&range) {
            self.window.visited.push(range);
        }
        self.window.pages = pages;
        self.window.seed.copy_from_slice(&bytes[..16]);
        if pages == 0 {
            return Ok(());
        }
        // `window_offset` is the negative of the region, so console VA `R + v`
        // lands at window byte `v`; `user_data[5]` is the base a base-relative
        // module subtracts, and with the window already at `R` it is zero.
        let mut bias = 0u64.wrapping_sub(self.window.base.unwrap_or(range));
        let mut bytes = bytes;
        if let Some((page, arena_bias, arena_bytes)) = arena_bind {
            bias = arena_bias;
            self.window.base = Some(page);
            bytes = arena_bytes;
        }
        self.window.bias = bias;
        let console = victory_gpu::vulkan::frame::Console {
            table_base: None,
            user_data: console_user_data(),
            window_offset: bias,
        };
        let Some(executor) = self.executor.as_mut() else {
            return Ok(());
        };
        unsafe {
            executor.set_window(
                &self.device,
                &self.memory,
                &|at: u64, out: &mut [u8]| crate::bridge::read_guest(at, out),
                "window-fill",
                &bytes,
                console,
            )?
        };
        executor.seed(Some(console));
        Ok(())
    }


    /// Fills both of the painting stage's windows from the pages the resolver named, and says what each holds.
    ///
    /// One page each, sixteen 4 KiB reads per window, and the console's bias is the data window's own: the table
    /// window's bias is zero because the module indexes it with plain dwords.
    fn fill_resolved(&mut self, table_page: u64, data_page: u64, bound: bool) -> Result<()> {
        // `VICTORY_GPU_WINDOW`: a page may belong to a resource, and the only place a GPU write could have landed is
        // that resource's own Vulkan object. Filled from there when this host has one, from the guest bytes
        // otherwise, and every page says which of the two it came from.
        let resources = &self.tables.resources;
        let table_res = resource_of(resources, table_page);
        let data_res = resource_of(resources, data_page);
        let mut filled_gpu = [false; 2];
        // When the membership path has bound a resource's object, the windows are no longer what the shader reads, and
        // it is the object's offsets that say where each page went.
        if victory_gpu::vulkan::frame::gpu_window() {
            for (which, page, resource) in [(0usize, table_page, table_res), (1usize, data_page, data_res)] {
                let Some((id, base, bytes)) = resource else { continue };
                let Some(executor) = self.executor.as_mut() else { continue };
                let (device, memory) = (self.device.clone(), &self.memory);
                if !unsafe { executor.gpu_resource(&device, memory, id, bytes) } {
                    continue;
                }
                let Some((buffer, available)) = executor.gpu_resource_object(id) else { continue };
                let (binding, bias) = if which == 1 {
                    (31u32, 0u64.wrapping_sub(data_page))
                } else {
                    (2u32, 0u64)
                };
                let copied =
                    unsafe { executor.set_window_from_gpu(&device, binding, page, bias, buffer, base, available) }?;
                if let Some(copied) = copied {
                    filled_gpu[which] = true;
                    Self::window_source(page, id, page.wrapping_sub(base), copied, "gpu");
                }
            }
        }
        let mut table = vec![0u8; 1 << 16];
        let mut data = vec![0u8; 1 << 16];
        let mut table_pages = 0u32;
        let mut data_pages = 0u32;
        for page in 0..16usize {
            let at = table_page + (page as u64) * 4096;
            if crate::bridge::read_guest(at, &mut table[page * 4096..(page + 1) * 4096]) {
                table_pages += 1;
            }
            let at = data_page + (page as u64) * 4096;
            if crate::bridge::read_guest(at, &mut data[page * 4096..(page + 1) * 4096]) {
                data_pages += 1;
            }
        }
        static FILLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        const CAP: u64 = 8;
        let filled = FILLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if filled < CAP {
            let detail = self.executor.as_ref().and_then(|executor| executor.resolved_detail());
            tracing::warn!(
                table = format_args!("0x{table_page:x}"),
                data = format_args!("0x{data_page:x}"),
                slot = detail.map(|(_, _, _, slot, _, _)| slot),
                field = detail.map(|(_, _, _, _, field, _)| field),
                at = detail.map(|(_, _, address, _, _, _)| format!("0x{address:x}")),
                records = detail.map(|(_, _, _, _, _, probes)| probes),
                table_pages,
                data_pages,
                bias = format_args!("0x{:x}", 0u64.wrapping_sub(data_page)),
                "resolve-fill: both windows, from the pages the walk named"
            );
        } else if filled == CAP {
            tracing::warn!(cap = CAP, "resolve-fill: further lines capped");
        }
        if table_pages == 0 && data_pages == 0 && !bound {
            return Ok(());
        }
        self.window.base = Some(data_page);
        self.window.current = Some(data_page);
        self.window.pages = data_pages;
        self.window.seed.copy_from_slice(&data[..16]);
        let bias = 0u64.wrapping_sub(data_page);
        self.window.bias = bias;
        let Some(executor) = self.executor.as_mut() else {
            return Ok(());
        };
        if !filled_gpu[0] && !bound {
            unsafe { executor.set_window_for(&self.device, &self.memory, 2, table_page, 0, &table)? };
            Self::window_source(
                table_page,
                table_res.map(|(id, _, _)| id).unwrap_or(0),
                0,
                u64::from(table_pages) * 4096,
                "guest",
            );
        }
        if !filled_gpu[1] && !bound {
            unsafe { executor.set_window_for(&self.device, &self.memory, 31, data_page, bias, &data)? };
            Self::window_source(
                data_page,
                data_res.map(|(id, _, _)| id).unwrap_or(0),
                0,
                u64::from(data_pages) * 4096,
                "guest",
            );
        }
        executor.seed(Some(victory_gpu::vulkan::frame::Console {
            table_base: None,
            user_data: [0u32; 32],
            window_offset: bias,
        }));
        Ok(())
    }

    /// One line per page a window was filled from, with where the bytes came from: the resource's own Vulkan object
    /// (`gpu`) or the guest bytes the title's shadow holds (`guest`), and how many bytes the fill covered.
    fn window_source(page: u64, resource: u64, offset: u64, bytes: u64, from: &'static str) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SAID: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
        const CAP: u64 = 8;
        static LINES: AtomicU64 = AtomicU64::new(0);
        let mut said = SAID.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if said.contains(&page) {
            return;
        }
        if said.len() >= CAP as usize {
            if LINES.fetch_add(1, Ordering::Relaxed) < 1 {
                tracing::warn!(cap = CAP, "window-source: further pages capped");
            }
            return;
        }
        said.push(page);
        tracing::warn!(
            page = format_args!("0x{page:x}"),
            resource = format_args!("0x{resource:x}"),
            offset = format_args!("0x{offset:x}"),
            bytes,
            from,
            "window-source: where a window's bytes came from"
        );
    }

    /// One line per region the probe has an answer for -- the region, its bias,
    /// the seed it holds, the window offsets its chains read -- and, whenever the
    /// set of pages the record computes grows, one `chain-span` line over that
    /// set: how many pages, the lowest and the highest, and the span they cover.
    ///
    /// The address a chain forms is `window_offset + VA`, so the guest address is
    /// what remains once the bias is taken off. The pages are the record's own
    /// address arithmetic, measured instead of guessed at, and the span is what
    /// sizes the binding: 64 KiB is a window we chose, not one the title has.
    fn score_window(&mut self, range: u64, pages: [u64; PROBE_SITES]) {
        let bias = self.window.bias;
        let addrs: [u64; PROBE_SITES] = pages.map(|page| page.wrapping_sub(bias));
        let before = self.window.seen.len();
        for page in addrs.iter().filter(|page| **page != 0) {
            if self.window.seen.len() < 4096 {
                self.window.seen.insert(*page);
            }
        }
        if self.window.seen.len() != before {
            self.report_span();
        }
        let inside = |at: u64| {
            at != 0
                && (self
                    .window
                    .mapped
                    .iter()
                    .any(|(low, high)| at >= *low && at < *high)
                    || self.tables.resources.values().any(|entry| {
                        at >= entry.address && at < entry.address.saturating_add(entry.bytes)
                    }))
        };
        let first = u64::from_le_bytes(self.window.seed[..8].try_into().unwrap_or([0u8; 8]));
        // The candidate scan's question is not whether one address is inside a
        // mapping but whether the record's whole address set lands inside *one*
        // 4 GiB run: a run that fits a 32-bit delta is the known-run case, and a
        // set that straddles one is the directory case. So the verdict is the
        // clustering of the pages the record computed, and the span is printed
        // with it.
        let live: Vec<u64> = addrs.iter().filter(|page| **page != 0).copied().collect();
        let (low, high) = match (live.iter().min(), live.iter().max()) {
            (Some(low), Some(high)) => (*low, *high),
            _ => (0, 0),
        };
        let distinct = live.iter().collect::<std::collections::BTreeSet<_>>().len();
        let block = low & !0xFFFF_FFFF;
        let verdict = if self.window.pages == 0 {
            "outside"
        } else if self.window.seed.iter().all(|byte| *byte == 0) {
            "zero"
        } else if live.is_empty() {
            "nopage"
        } else if high < block.saturating_add(1 << 32) {
            "clustered"
        } else {
            "scattered"
        };
        let changed = self
            .window
            .scored
            .get(&range)
            .is_none_or(|seen| seen.0 != verdict || seen.3 != self.window.pages);
        if changed && self.window.scored_said < 400 {
            self.window.scored_said += 1;
            tracing::warn!(
                res = format_args!("0x{range:x}"),
                base = format_args!("0x{low:x}"),
                pages = self.window.pages,
                distinct,
                span = format_args!("0x{:x}", high.wrapping_sub(low).saturating_add(1 << 16)),
                seed = format_args!("0x{first:x}"),
                in_mapping = inside(first),
                verdict,
                "seed-candidate"
            );
        }
        self.window
            .scored
            .insert(range, (verdict, low, high, self.window.pages));
        if self.window.said >= 32 || self.window.last == Some((range, addrs)) {
            return;
        }
        self.window.said += 1;
        self.window.last = Some((range, addrs));
        let seed: String = self
            .window
            .seed
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let offsets: Vec<String> = addrs
            .iter()
            .filter(|at| **at != 0)
            .map(|at| format!("0x{:x}", at & 0xFFFF))
            .collect();
        let list: Vec<String> = addrs
            .iter()
            .filter(|at| **at != 0)
            .map(|at| format!("0x{at:x}"))
            .collect();
        // Does this process hold bytes at the pages the record computed? That is
        // the difference between a pack that is a copy of the console's own
        // memory and a pack that needs the address directory to find it.
        let mut head = [0u8; 16];
        let readable: Vec<String> = addrs
            .iter()
            .filter(|at| **at != 0)
            .filter(|at| crate::bridge::read_guest(**at, &mut head))
            .map(|at| format!("0x{at:x}"))
            .collect();
        // The walk: the deepest page the record computed is where the seed led,
        // so follow it, four hops at most, and only into memory this process
        // owns -- a hop outside is a finding about the decode, not a failure.
        if self.window.hop && self.window.hops < 4 {
            let deep = addrs.iter().rev().find(|page| **page != 0).copied().unwrap_or(0);
            let from_seed = first & !0xFFFF;
            let next = if inside(from_seed) && from_seed != range {
                from_seed
            } else {
                deep
            };
            let in_window = deep.wrapping_sub(range) < (1 << 16);
            let taken =
                next != 0 && next != range && inside(next) && !self.window.visited.contains(&next);
            if taken {
                self.window.pending = Some(next);
                self.window.hops += 1;
                self.window.visited.push(range);
            }
            tracing::warn!(
                n = self.window.hops,
                R = format_args!("0x{range:x}"),
                seed = format_args!("0x{first:x}"),
                deep = format_args!("0x{deep:x}"),
                next = format_args!("0x{next:x}"),
                in_window = if in_window { "yes" } else { "no" },
                taken,
                "chain-hop"
            );
        }
        tracing::warn!(
            R = format_args!("0x{range:x}"),
            bias = format_args!("0x{bias:x}"),
            pages = self.window.pages,
            seed = %seed,
            q0 = format_args!("0x{first:x}"),
            offs = %offsets.join(","),
            addrs = %list.join(","),
            readable = %if readable.is_empty() { "none".to_string() } else { readable.join(",") },
            verdict,
            "chain-seed"
        );
    }

    /// The span the record's own arithmetic covers, over every page this run has
    /// seen it compute. Eight lines at most: the set grows for a while and then
    /// stops, and a line per frame would bury the window.
    fn report_span(&mut self) {
        let Some(min) = self.window.seen.iter().next().copied() else {
            return;
        };
        let max = self.window.seen.iter().next_back().copied().unwrap_or(min);
        if self.window.span_said >= 8 {
            return;
        }
        self.window.span_said += 1;
        let span = max.wrapping_sub(min).saturating_add(1 << 16);
        tracing::warn!(
            pages = self.window.seen.len(),
            min = format_args!("0x{min:x}"),
            max = format_args!("0x{max:x}"),
            span = format_args!("0x{span:x}"),
            covered_by_64k = if span <= (1 << 16) { "yes" } else { "no" },
            "chain-span"
        );
    }

    fn run_title(&mut self) -> Result<()> {
        let started = Instant::now();
        if self.executor.is_none() {
            let mut executor = unsafe {
                vulkan::frame::Executor::new(&self.device, self.queue, self.queue_family)?
            };
            // The loader records the `Format` the title declared for every view it wrote, and a
            // sampled buffer's view has to be made at exactly that format: the slot itself holds a
            // handle, so this table is the only place the title's word survives.
            vulkan::frame::set_srv_format_lookup(crate::bridge::srv_format_raw);
            vulkan::frame::set_srv_first_lookup(crate::bridge::srv_first_element_raw);
            // The console's own writers land in guest memory through the loader's bounds check: without this the
            // executor has no way to perform a replayed write and counts every one as a refusal.
            executor.writer(crate::bridge::write_guest as fn(u64, &[u8]) -> bool);
            self.executor = Some(executor);
            tracing::info!("the title's command lists run on this device");
        }
        // The loader's tables are copied once per display frame, and only when
        // the loader says they changed. Copying them per list is what made a
        // five-command barrier cost twelve milliseconds.
        self.refresh_tables();

        let mut took = 0u32;
        let mut lists = 0u32;
        let mut draws = 0u32;
        let (mut white_recorded, mut white_issued) = (0u32, 0u32);
        let mut frame_states: Vec<(u64, u32)> = Vec::new();
        // Per-list census: `state-census` says a frame's states and nothing about the lists
        // that produced them, so a frame of ten lists that each returned before their draws
        // looks exactly like a frame with no draws at all. These two count the arms; the line
        // below carries every field of the report for one list.
        let mut lists_ok = 0u32;
        let mut lists_err = 0u32;
        let (mut other_recorded, mut other_issued) = (0u32, 0u32);
        let mut refused = 0u32;
        let mut skipped = 0u32;
        let mut unpiped = 0u32;
        let mut unstated = 0u32;
        let mut target: Option<vk::ImageView> = None;
        let mut why = "budget";
        // `VICTORY_PRESENT_BOUNDARY=1`: end this frame's batch at the title's own
        // present. The batch is drained by list count and time budget, so without
        // this the title's next-frame clear of the image it just presented lands
        // in the same batch and the clear is what the display gets. Off by
        // default; one variable, one run.
        // One present is one batch. The loader stamps every list with the present
        // that offered it, and the drain stops at the first stamp that differs, so the
        // display samples frame N and the next batch opens with frame N+1 -- which the
        // deferral already holds. `VICTORY_PRESENT_BOUNDARY` used to compare list counts
        // to presents here, which collapsed a batch to a single list.
        let mut batch_stamp: Option<u64> = None;

        let translate = |bytes: &[u8]| -> Result<(Vec<u32>, String, bool)> {
            // The title's containers carry console machine code and no bitcode,
            // so a program the bake already translated is the only way this state
            // draws with its own shader; a miss falls through to DXIL and then to
            // the stand-in, which is what an unbaked host does.
            if let Some(baked) = crate::baked::lookup(bytes) {
                // `VICTORY_DUMP_MODULE=1`: the module a state actually ships.
                // With the masked bake installed this is the only path taken, so
                // the dump belongs here and not in the DXIL translation below.
                if std::env::var_os("VICTORY_DUMP_MODULE").is_some() {
                    dump_module(&baked.0);
                }
                return Ok((baked.0, baked.1, true));
            }
            translate_console_or_dxil(bytes)
        };
        let stand_in = |vertex: bool, colour: [f32; 3]| -> Result<(Vec<u32>, String)> {
            let stage = if vertex {
                victory_dxil::Stage::Vertex
            } else {
                victory_dxil::Stage::Pixel
            };
            victory_dxil::stand_in(stage, colour).map(|made| (made.words, made.entry))
        };
        let identify = |block: &[u8]| {
            crate::baked::identity(block).map(|(stage, words, entry)| (program_stage(stage), words, entry))
        };
        let read = |at: u64, out: &mut [u8]| crate::bridge::read_guest(at, out);

        self.fill_window()?;
        let executor = self.executor.as_mut().expect("just made");
        unsafe { executor.begin(&self.device)? };
        // The presents the title has offered when this batch opens: a present
        // after this point ends the batch.
        let _presents = crate::bridge::frame_counts().0;
        loop {
            if lists >= LISTS_PER_FRAME {
                why = "count";
                break;
            }
            if lists > 0 && started.elapsed() >= drain_budget() {
                why = "budget";
                break;
            }
            let mut from_hold = false;
            let list = if let Some(list) = self.held_list.take() {
                from_hold = true;
                list
            } else {
                let Some(list) = crate::bridge::take_frame() else {
                    why = "empty";
                    break;
                };
                list
            };
            took += 1;
            LIST_PRESENT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // The batch's stamp is the first list's, and a list offered by a later present is the
            // next frame's: replayed here it would put its draws and its writes in front of this
            // frame's present. It is held for the next drain instead, and compared before replay.
            if let Some(batch) = batch_stamp {
                if list.present != batch {
                    self.census.batches_cut += 1;
                    note_cut_why("present-crossed");
                    static CROSSED: AtomicU64 = AtomicU64::new(0);
                    let cut = CROSSED.fetch_add(1, Ordering::Relaxed);
                    if cut < 8 || cut % 600 == 0 {
                        tracing::info!(
                            at_list = lists,
                            of_lists = took,
                            stamp = batch,
                            next = list.present,
            "batch ends at a present: the next list is held for the next drain"
                        );
                    }
                    self.held_list = Some(list);
                    LIST_HELD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    why = "present";
                    break;
                }
            } else {
                batch_stamp = Some(list.present);
            }
            // A list that does nothing but run a fullscreen triangle from a state whose
            // fragment module reads no console memory, into a target that already has
            // draws, is the title clearing the image it is about to present. Run in
            // arrival order it wipes what the display is about to sample, so it is held
            // and run at the start of the next drain instead.
            if !from_hold && self.held_list.is_none() {
                match vulkan::frame::wrapper_target(&list) {
                    // A state this host has not recorded must not be held: its
                    // `SetPipelineState` is what records it, and a held list cannot
                    // record it for the lists that follow.
                    Ok((state, target))
                        if self.tables.pipelines.contains_key(&state)
                            && executor.state_no_storage(state) == Some(true)
                            && executor
                                .draws_by_target()
                                .get(&target)
                                .copied()
                                .unwrap_or(0)
                                > 0 =>
                    {
                        static HELD: AtomicU64 = AtomicU64::new(0);
                        if HELD.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(
                                target = format_args!("0x{target:x}"),
                                commands = list.len(),
                                "wrapper-list: the title's clear triangle is held for the next drain"
                            );
                        }
                        self.held_list = Some(list);
                        continue;
                    }
                    Ok(_) => {}
                    Err(reason) => {
                        static SKIPPED: AtomicU64 = AtomicU64::new(0);
                        if SKIPPED.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::info!(
                                reason,
                                commands = list.len(),
                                "wrapper-list: pre-check skipped"
                            );
                        }
                    }
                }
            }
            // How far the title got, taken from the list itself: the last slot it issued and the highest index it has
            // ever used, each with the list count at which it last changed.
            if let Some(last) = list.slots.last() {
                self.census.last_slot = *last;
                self.census.last_slot_at_lists = self.census.lists;
            }
            if let Some(highest) = list.slots.iter().max().copied() {
                if highest > self.census.highest_slot {
                    self.census.highest_slot = highest;
                    self.census.highest_slot_at_lists = self.census.lists;
                }
            }
            static SHAPES: AtomicU64 = AtomicU64::new(0);
            if SHAPES.fetch_add(1, Ordering::Relaxed) < 12 {
                let count = |wanted: &[u32]| {
                    list.slots.iter().filter(|slot| wanted.contains(slot)).count()
                };
                tracing::info!(
                    commands = list.slots.len(),
                    draws = count(&[12, 13]),
                    states = count(&[25]),
                    targets = count(&[50]),
                    clears = count(&[52]),
                    heaps = count(&[32]),
                    "the title's list, by kind of command"
                );
            }
            let report = unsafe {
                executor.run_into(
                    &self.device,
                    &self.memory,
                    &list,
                    &self.tables.resources,
                    &self.tables.pipelines,
                    &translate,
                    &stand_in,
                    &identify,
                    &read,
                    &|handle| crate::bridge::resource_site(handle),
                )
            };
            match report {
                Ok(report) => {
                    draws += report.draws;
                    white_recorded += report.white.recorded;
                    white_issued += report.white.issued;
                    other_recorded += report.other.recorded;
                    other_issued += report.other.issued;
                    // The states that drew, accumulated across the frame: `begin`
                    // runs once per list, so a per-list read is the last list's set.
                    let drained = executor.take_states();
                    let states_this_list = drained.len() as u32;
                    let mut line = format!(
                        "commands={} draws_recorded={} draws_issued={} states={states_this_list} accumulated={} nostate={} nopipe={} notarget={} zerocount={} uploadfailed={} skipped={} target={} target_reason={} first_error=",
                        list.len(),
                        report.draws_recorded,
                        report.draws,
                        frame_states.len(),
                        report.refusals.no_state,
                        report.refusals.no_pipeline,
                        report.refusals.no_target,
                        report.refusals.zero_count,
                        report.refusals.upload_failed,
                        report.skipped.len(),
                        match report.target_resource {
                            Some(target) => format!("0x{target:x}"),
                            None => "none".to_owned(),
                        },
                        match (
                            report.target_resource.is_some(),
                            report.skipped.iter().find(|(site, _, _)| site.starts_with("target")),
                        ) {
                            (true, _) => "resolved".to_owned(),
                            (false, Some((site, _, why))) => format!("{site}: {why}"),
                            (false, None) => "no-target-bound-in-this-list".to_owned(),
                        }
                    );
                    line.push_str(
                        &report
                            .skipped
                            .first()
                            .map(|(site, _, why)| format!("{site}: {why}"))
                            .unwrap_or_else(|| "none".to_owned())
                            .chars()
                            .take(120)
                            .collect::<String>(),
                    );
                    for (state, draws) in drained {
                        match frame_states.iter_mut().find(|(seen, _)| *seen == state) {
                            Some((_, count)) => *count += draws,
                            None => frame_states.push((state, draws)),
                        }
                    }
                    unpiped += report.refusals.no_pipeline;
                    unstated += report.refusals.no_state;
                    skipped += report.skipped.len() as u32;
                    self.census.add(&report);
                    // The reason a recorded draw did not run, said once: a frame
                    // that records hundreds of draws and executes none is the
                    // difference between "the title never drew" and "this host
                    // refused every draw it was given".
                    static REASONS: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    if !report.skipped.is_empty()
                        && REASONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8
                    {
                        for (site, slot, why) in &report.skipped {
                            tracing::info!(site = *site, slot = *slot, why = %why,
                                "a command this host did not run");
                        }
                    }
                    // The per-draw sample print used to be capped at four lines,
                    // and four draws reported beside an empty frame read as a
                    // measurement for two days. It is gone: what the draws are is
                    // counted by class in the census and on the frame line, and no
                    // count in this host is capped.
                    if report.target.is_some() {
                        target = report.target;
                    }
                    for (_, _, why) in &report.skipped {
                        note_skip_why(why);
                    }
                    LIST_SKIPPED.fetch_add(
                        report.skipped.len() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    LIST_EXECUTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    lists += 1;
                    lists_ok += 1;
                    tracing::warn!(
                        "list-census: lists={} ok={} errored={} {}",
                        lists_ok + lists_err,
                        lists_ok,
                        lists_err,
                        line
                    );
                }
                Err(error) => {
                    refused += 1;
                    lists_err += 1;
                    tracing::warn!(
                        "list-census: lists={} ok={} errored={} commands={} draws_recorded=unknown draws_issued=unknown states=unknown accumulated={} nostate=unknown nopipe=unknown notarget=unknown zerocount=unknown uploadfailed=unknown skipped=unknown target=unknown target_reason=unknown first_error={}",
                        lists_ok + lists_err,
                        lists_ok,
                        lists_err,
                        list.len(),
                        frame_states.len(),
                        format_args!("{error:#}").to_string().chars().take(120).collect::<String>()
                    );
                    LIST_REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.census.lists_errored += 1;
                    static LOGGED: AtomicU64 = AtomicU64::new(0);
                    if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                        tracing::warn!(
                            error = format_args!("{error:#}"),
                            commands = list.len(),
                            "the title's list did not run"
                        );
                    }
                }
            }
        }
        {
            // Why this frame's drain stopped, how many lists it took and how long it spent, once
            // per frame -- and beside the capped table, the true totals and the count of each
            // reason, so a capped line is never read as a count.
            static DRAIN_LINES: AtomicU64 = AtomicU64::new(0);
            static DRAIN_FRAMES: AtomicU64 = AtomicU64::new(0);
            static DRAIN_LISTS: AtomicU64 = AtomicU64::new(0);
            static DRAIN_WHY: [AtomicU64; 5] = [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ];
            let slot = match why {
                "count" => 0usize,
                "budget" => 1,
                "empty" => 2,
                "present" => 3,
                _ => 4,
            };
            DRAIN_WHY[slot].fetch_add(1, Ordering::Relaxed);
            let drained = DRAIN_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
            let total = DRAIN_LISTS.fetch_add(u64::from(took), Ordering::Relaxed) + u64::from(took);
            let seen = DRAIN_LINES.fetch_add(1, Ordering::Relaxed);
            if seen < 4096 {
                let (offered, taken, pending) = crate::bridge::frame_counts();
                tracing::warn!(
                    frame = self.frames,
                    why,
                    lists = took,
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    budget_ms = drain_budget().as_millis() as u64,
                    pending,
                    offered,
                    taken,
                    "drain: why this frame's drain stopped, how many lists it took, how long it spent, and what the loader's handoff holds"
                );
            }
            if drained % 600 == 0 {
                tracing::warn!(
                    frames = drained,
                    lists = total,
                    count = DRAIN_WHY[0].load(Ordering::Relaxed),
                    budget = DRAIN_WHY[1].load(Ordering::Relaxed),
                    empty = DRAIN_WHY[2].load(Ordering::Relaxed),
                    present = DRAIN_WHY[3].load(Ordering::Relaxed),
                    other = DRAIN_WHY[4].load(Ordering::Relaxed),
                    "drain-total: every frame so far, the lists they took, and why each drain stopped"
                );
            }
        }
        unsafe { executor.flush(&self.device, &read)? };
        // `VICTORY_CONTROL_TRIANGLE=1`: the host's own magenta triangle, drawn into the target the
        // present will show, through the two stages `compute::control_triangle` assembles and a pass
        // this host builds for them. This is the control the last three arms did not have: it reads
        // nothing of the title's, so a magenta image is this port's own drawing and nothing else.
        //
        // Three lines make the reading, in the order the question is asked:
        //   control-triangle  the population: the draw was submitted, with its count and its state;
        //   control-target    the target judged immediately after that draw, from the GPU;
        //   bound-contents    (below, every frame under this switch) the image the present samples;
        //   control-half      (after that) the same triangle at a half-target viewport over a black
        //                     clear, which must judge as *partially* painted or the judgement is blind.
        let control_triangle = std::env::var_os("VICTORY_CONTROL_TRIANGLE").is_some();
        let control_half = std::env::var_os("VICTORY_CONTROL_HALF").is_some();
        if control_triangle {
            let magenta = [1.0f32, 0.0, 1.0, 1.0];
            match unsafe { executor.control_paint(&self.device, &self.memory, magenta, false) } {
                Ok(paint) => {
                    let (before_nonblack, before_colours, before_top, before_total) =
                        judged(paint.before.as_ref());
                    let (nonblack, colours, top, total) = judged(paint.after.as_ref());
                    tracing::warn!(
                        target = format_args!("0x{:x}", paint.target),
                        source = paint.source,
                        extent = format_args!("{}x{}", paint.extent.0, paint.extent.1),
                        clear = format_args!(
                            "0x{:02x}{:02x}{:02x}{:02x}",
                            (paint.clear[0].clamp(0.0, 1.0) * 255.0) as u8,
                            (paint.clear[1].clamp(0.0, 1.0) * 255.0) as u8,
                            (paint.clear[2].clamp(0.0, 1.0) * 255.0) as u8,
                            (paint.clear[3].clamp(0.0, 1.0) * 255.0) as u8
                        ),
                        viewport = format_args!(
                            "{}x{}@{},{}",
                            paint.viewport[2] as u32, paint.viewport[3] as u32,
                            paint.viewport[0] as i32, paint.viewport[1] as i32
                        ),
                        viewport_kind = if paint.half { "half" } else { "full" },
                        submitted = 1,
                        vertices = 3,
                        instances = 1,
                        sets = 0,
                        vertex_buffers = 0,
                        push_constants = 0,
                        vs_entry = %paint.vertex_entry,
                        fs_entry = %paint.fragment_entry,
                        vs_words = paint.vertex_words,
                        fs_words = paint.fragment_words,
                        nonblack_before = before_nonblack,
                        colours_before = before_colours,
                        top_before = %before_top,
                        total_before = before_total,
                        control = "yes",
                        "control-triangle: the control's own draw was submitted -- our pipeline, our clear, three hard vertices, nothing of the title's"
                    );
                    tracing::warn!(
                        target = format_args!("0x{:x}", paint.target),
                        extent = format_args!("{}x{}", paint.extent.0, paint.extent.1),
                        nonblack,
                        colours,
                        top = %top,
                        total,
                        painted = if total != 0 {
                            format!("{:.3}", nonblack as f64 / total as f64)
                        } else {
                            "no image".to_owned()
                        },
                        control = "yes",
                        "control-target: the target judged immediately after the control's draw"
                    );
                }
                Err(error) => tracing::warn!(
                    error = format_args!("{error:#}"),
                    submitted = 0,
                    "control-triangle: the control's draw did not run, so this frame has no population and says nothing about painting"
                ),
            }
        }
        // The image the batch actually bound, read straight after the draws and
        // **before** the present: not at present time, not on the judged target.
        // Once in sixty frames -- a 4K readback per frame would change the frame
        // rate, and a measurement that changes what it measures is a new variable.
        // The most frequent colour is printed alpha first, because an alpha-zero
        // frame is a transparent frame and that is a different fact from black.
        {
            static BOUND_READS: AtomicU64 = AtomicU64::new(0);
            let which = BOUND_READS.fetch_add(1, Ordering::Relaxed);
            let presented_now = crate::bridge::presented();
            // The first frame that actually drew is read whatever the cadence, so a
            // window that ends early still has one readback of a drawn image: the arm
            // whose question this is answered it once, and its first drawn read had
            // been scheduled for later than that run lasted.
            static DRAWN_READ: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            let first_drawn = executor
                .present_target()
                .is_some_and(|(_, draws, _, _)| draws > 0)
                && !DRAWN_READ.swap(true, Ordering::Relaxed);
            // `VICTORY_CONTROL_TRIANGLE=1` reads this image every frame: under the control the
            // target has just been cleared and painted by this host, so the only thing this line
            // can still be wrong about is which image the present samples.
            if (which % 60 == 0 || first_drawn || control_triangle)
                && let Some((bound, bound_draws, bound_tail, _)) = executor.present_target() {
                match unsafe { executor.summary_of(&self.device, &self.memory, bound) } {
                    Ok(Some(summary)) => tracing::warn!(
                        frame = which,
                        bound = format_args!("0x{bound:x}"),
                        draws = bound_draws,
                        tail = bound_tail.as_str(),
                        extent = format_args!("{}x{}", summary.width, summary.height),
                        nonblack = summary.total.saturating_sub(summary.black),
                        colours = summary.top.len(),
                        top_argb = %summary
                            .top
                            .first()
                            .map(|(rgba, count)| format!(
                                "0x{:02x}{:02x}{:02x}{:02x}:{count}",
                                rgba[3], rgba[0], rgba[1], rgba[2]
                            ))
                            .unwrap_or_else(|| "none".to_owned()),
                        corner_nonblack = summary.corner_nonblack,
                        corner_total = summary.corner_total,
                        corner_alpha = summary.corner_alpha,
                        corner_colours = %summary
                            .corner_colours
                            .iter()
                            .map(|(rgba, count)| format!(
                                "0x{:02x}{:02x}{:02x}{:02x}:{count}",
                                rgba[3], rgba[0], rgba[1], rgba[2]
                            ))
                            .collect::<Vec<_>>()
                            .join(","),
                        presented = format_args!("0x{presented_now:x}"),
                        same_as_presented = if bound == presented_now { "yes" } else { "no" },
                        "bound-contents: the image the batch drew into, after the draws and before the present"
                    ),
                    Ok(None) => tracing::warn!(
                        frame = which,
                        bound = format_args!("0x{bound:x}"),
                        "bound-contents: this host holds no image for the bound target, so there is nothing to read"
                    ),
                    Err(error) => tracing::warn!(
                        frame = which,
                        bound = format_args!("0x{bound:x}"),
                        error = format_args!("{error:#}"),
                        "bound-contents: the readback of the bound target failed"
                    ),
                }
            }
        }
        // `VICTORY_CONTROL_HALF=1`: the same triangle, the same pipeline, over a black clear with a
        // viewport over the left half of the target. A judgement that can only see all-or-nothing
        // reports a whole frame or nothing here; one that can see coverage reports about half, two
        // colours, and the magenta on top -- which is what makes the full-frame line above mean
        // something rather than being a coincidence of the clear.
        if control_triangle && control_half {
            let black = [0.0f32, 0.0, 0.0, 1.0];
            match unsafe { executor.control_paint(&self.device, &self.memory, black, true) } {
                Ok(paint) => {
                    let (nonblack, colours, top, total) = judged(paint.after.as_ref());
                    let painted = if total != 0 {
                        nonblack as f64 / total as f64
                    } else {
                        0.0
                    };
                    // The answer this line exists for: about half the target, and more than one
                    // colour in it. `partial=no` on a frame that painted is the judgement failing
                    // its own arithmetic, and the arm is read as "the instrument cannot see".
                    let partial = (0.35..=0.65).contains(&painted) && colours >= 2;
                    tracing::warn!(
                        target = format_args!("0x{:x}", paint.target),
                        source = paint.source,
                        extent = format_args!("{}x{}", paint.extent.0, paint.extent.1),
                        clear = format_args!("0x{:02x}{:02x}{:02x}{:02x}", 0, 0, 0, 255),
                        viewport = format_args!(
                            "{}x{}@{},{}",
                            paint.viewport[2] as u32, paint.viewport[3] as u32,
                            paint.viewport[0] as i32, paint.viewport[1] as i32
                        ),
                        viewport_kind = "half",
                        submitted = 1,
                        vertices = 3,
                        nonblack,
                        colours,
                        top = %top,
                        total,
                        painted = format!("{painted:.3}"),
                        partial = if partial { "yes" } else { "no" },
                        control = "yes",
                        "control-half: the same triangle at a half-target viewport over a black clear -- a judgement that cannot see partial coverage reports no here"
                    );
                }
                Err(error) => tracing::warn!(
                    error = format_args!("{error:#}"),
                    submitted = 0,
                    "control-half: the half-viewport draw did not run"
                ),
            }
        }
        // Once every sixty frames, the bound object's first four kilobytes are read back and compared with what the
        // upload put there: the line that answers "did any draw write it", not "was it bound".
        {
            let (device, memory) = (&self.device, &self.memory);
            unsafe { executor.resource_dirty(device, memory, 60) };
        }

        // The states that drew in this frame, as the driver was given them, every
        // thirtieth frame: the frame's three states beside each other, so a draw
        // that writes nothing is decided by a printed field and not by a theory.
        {
            static STATE_FRAMES: AtomicU64 = AtomicU64::new(0);
            let which = STATE_FRAMES.fetch_add(1, Ordering::Relaxed);
            if which % 30 == 0 {
                let lines: Vec<String> = frame_states
                    .iter()
                    .filter_map(|(state, draws)| {
                        executor.state_line(*state).map(|line| format!("draws={draws} {line}"))
                    })
                    .collect();
                // `count=0 states=none` was read for two days as "nothing drew". The numbers beside
                // it say which of the two it is: `draws` is what the lists reported, `unpiped` and
                // `unstated` are the draws this host refused for want of a pipeline or a state, and
                // `seen_in_table` is how many of the states that did draw the executor can still
                // name. A zero count with draws=0 is a title that issued none; a zero count with
                // unpiped>0 is this host refusing every one of them, and the reason is that field.
                tracing::warn!(
                    frame = which,
                    count = frame_states.len(),
                    draws,
                    unpiped,
                    unstated,
                    seen_in_table = frame_states
                        .iter()
                        .filter(|(state, _)| executor.state_line(*state).is_some())
                        .count(),
                    reason = if draws == 0 {
                        "no-draw-reported-by-any-list"
                    } else if unpiped != 0 && unpiped >= draws {
                        "every-draw-refused-for-want-of-a-pipeline"
                    } else if unstated != 0 && unstated >= draws {
                        "every-draw-refused-for-want-of-a-state"
                    } else if frame_states.is_empty() {
                        "draws-ran-but-none-registered-a-state"
                    } else {
                        "states-registered"
                    },
                    states = %if lines.is_empty() {
                        "none drew in this batch".to_owned()
                    } else {
                        lines.join(" | ")
                    },
                    "state-census: the states that drew this frame, as the driver saw them"
                );
            }
        }

        // What this frame left on the target the display shows. Every list that
        // reaches its target clears it first, so the last list to touch a target
        // decides what is on it: a target whose last command is a clear is a
        // target the frame wiped, whatever it drew earlier.
        let presented = crate::bridge::presented();
        // `VICTORY_RT_CHECK=auto` compares the image the display was given, and the
        // present is the only place that resource is named.
        if presented != 0
            && let Some(executor) = self.executor.as_mut()
        {
            executor.note_present(presented);
            // `present_watch` is the handle every draw diagnostic compares its target with, and
            // nothing in this host ever set it: `presented=no` on the draw lines and `om_bound_lists=0`
            // on the present line were both reading an unset field, not a frame that never bound the
            // surface. It is named here, where the present already names it.
            executor.watch_present(Some(presented));
        }
        // What this frame did to the image the display samples, drained per frame so the
        // numbers describe one frame: `om_bound_lists=0` in every frame is a title that never
        // asks this host to draw into the surface it presents, which is a different defect from
        // a frame whose draws do run into it and write nothing. `watched` is the handle the last
        // present recorded and `presented` this frame's, so a stale watch is visible rather
        // than assumed to be the same image.
        // `target-contents`: the eight targets that receive the most draws, read back whole. The
        // presented image reading black says nothing about the eight intermediates that take the
        // draws, and a composite that drops what it is given looks exactly like a composite given
        // black. `alpha_written` is beside `nonblack` because it is the difference between "nothing
        // was drawn" and "what was drawn is black": a draw writes alpha 1 over a clear of alpha 0.
        if let Some(executor) = self.executor.as_mut() {
            static CONTENTS: AtomicU64 = AtomicU64::new(0);
            let which = CONTENTS.fetch_add(1, Ordering::Relaxed);
            // The swap chain's own format, read here because the dump's channel order is a fact about this surface
            // and not about the bytes: `rgba8-or-bgra8-as-read` was an admission, and this is the answer.
            let swapchain_format = self.format;
            if which % 60 == 0 {
                let mut ranked: Vec<(u64, u32)> = executor
                    .draws_by_target()
                    .iter()
                    .map(|(target, draws)| (*target, *draws))
                    .collect();
                ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                let seen = ranked.len();
                let (device, memory) = (&self.device, &self.memory);
                for (rank, (target, draws)) in ranked.into_iter().take(8).enumerate() {
                    let read = unsafe { executor.summary_of(device, memory, target) };
                    match read {
                        Ok(Some(summary)) => {
                            // `VICTORY_DUMP_PRESENT=1`: the presented image, whole, written where it can be pulled and
                            // looked at. `screencap` returns the layers behind a SurfaceView on this device, so a
                            // capture is not evidence about the surface and this is: our own readback, the same bytes
                            // `target-contents` counts.
                            if std::env::var_os("VICTORY_DUMP_PRESENT").is_some()
                                && executor.presented_resource() == Some(target)
                            {
                                static DUMPED: AtomicU64 = AtomicU64::new(0);
                                if DUMPED.fetch_add(1, Ordering::Relaxed) == 0 {
                                    let path = "/data/user/0/com.victory.android/files/present-dump.rgba";
                                    match std::fs::write(path, &summary.pixels) {
                                        Ok(()) => tracing::warn!(
                                            "dump-present: path={path} bytes={} extent={}x{} top={} ties={} distinct={} alpha_written={} swapchain={:?} format=rgba8-or-bgra8-as-read frame={}",
                                            summary.pixels.len(),
                                            summary.width,
                                            summary.height,
                                            summary
                                                .top
                                                .first()
                                                .map(|(rgba, count)| format!(
                                                    "0x{:02x}{:02x}{:02x}{:02x}:{count}",
                                                    rgba[3], rgba[0], rgba[1], rgba[2]
                                                ))
                                                .unwrap_or_else(|| "none".to_owned()),
                                            summary.ties,
                                            summary.distinct,
                                            summary.alpha_written,
                                            swapchain_format,
                                            which,
                                        ),
                                        Err(error) => tracing::warn!(
                                            "dump-present: path={path} written=no reason={error} frame={which}"
                                        ),
                                    }
                                    // The readback's own known answer: this host clears the image to a colour it
                                    // chose and reads it back through the same path, after the dump is written so
                                    // the frame is not disturbed before it is saved.
                                    if std::env::var_os("VICTORY_READBACK_CHECK").is_some() {
                                        static CHECKED: AtomicU64 = AtomicU64::new(0);
                                        if CHECKED.fetch_add(1, Ordering::Relaxed) == 0 {
                                            match unsafe {
                                                executor.readback_check(&self.device, &self.memory, target)
                                            } {
                                                Ok(Some(line)) => tracing::warn!("readback-check: {line}"),
                                                Ok(None) => tracing::warn!(
                                                    "readback-check: this host holds no image for that target"
                                                ),
                                                Err(error) => tracing::warn!(
                                                    error = format_args!("{error:#}"),
                                                    "readback-check: the check failed"
                                                ),
                                            }
                                        }
                                    }
                                }
                            }
                            tracing::warn!(
                            "target-contents: frame={} page=0x{:x} rank={rank} of={seen} target=0x{target:x} draws={draws} extent={}x{} total={} nonblack={} colours={} distinct={} ties={} alpha_written={} top={} corner={} readback=full",
                            self.frames,
                            victory_gpu::vulkan::frame::window_data_page(),
                            summary.width,
                            summary.height,
                            summary.total,
                            summary.total.saturating_sub(summary.black),
                            summary.top.len(),
                            summary.distinct,
                            summary.ties,
                            summary.alpha_written,
                            summary
                                .top
                                .first()
                                .map(|(rgba, count)| format!(
                                    "0x{:02x}{:02x}{:02x}{:02x}:{count}",
                                    rgba[3], rgba[0], rgba[1], rgba[2]
                                ))
                                .unwrap_or_else(|| "none".to_owned()),
                            format!(
                                "0x{:02x}{:02x}{:02x}",
                                summary.dominant[0], summary.dominant[1], summary.dominant[2]
                            ),
                            );
                        }
                        Ok(None) => tracing::warn!(
                            "target-contents: rank={rank} of={seen} target=0x{target:x} draws={draws} readback=none why=this-host-holds-no-image"
                        ),
                        Err(error) => tracing::warn!(
                            "target-contents: rank={rank} of={seen} target=0x{target:x} draws={draws} readback=none why={error:#}"
                        ),
                    }
                }
            }
        }

        // `present-sample`: what the draws that write the presented image actually read, per
        // slot, with the image itself read back: a slot that is bound is not a slot with
        // content, and `resource=none` on a declared slot returns zero for every fetch, which
        // with full coverage and a passing write mask is uniform black and nothing else.
        if let Some(executor) = self.executor.as_mut() {
            static SAMPLES: AtomicU64 = AtomicU64::new(0);
            let which = SAMPLES.fetch_add(1, Ordering::Relaxed);
            let slots = executor.take_present_samples();
            if which % 60 == 0 {
                // The absence is printed, not inferred: a draw whose slots are empty samples
                // nothing, and a line that only appears when slots exist cannot say so.
                tracing::warn!(
                    frame = which,
                    slots = slots.len(),
                    "present-sample: how many sampled slots the draws that write the presented image read"
                );
            }
            if !slots.is_empty() && which % 60 == 0 {
                let mut read: Vec<u64> = Vec::new();
                let (device, memory) = (&self.device, &self.memory);
                for (state, set, binding, resource, is_image, declared_images, from_title) in
                    slots.iter().copied()
                {
                    let (loaded, top, colours, nonblack, total, extent) = if resource == 0 {
                        ("none", "none".to_owned(), 0u32, 0u64, 0u64, "none".to_owned())
                    } else if !is_image {
                        ("buffer", "not-an-image".to_owned(), 0u32, 0u64, 0u64, "none".to_owned())
                    } else if read.contains(&resource) {
                        ("already-read", "…".to_owned(), 0u32, 0u64, 0u64, "…".to_owned())
                    } else {
                        read.push(resource);
                        match unsafe { executor.summary_of(device, memory, resource) } {
                            Ok(Some(summary)) => (
                                "yes",
                                summary
                                    .top
                                    .first()
                                    .map(|(rgba, count)| {
                                        format!(
                                            "0x{:02x}{:02x}{:02x}{:02x}:{count}",
                                            rgba[3], rgba[0], rgba[1], rgba[2]
                                        )
                                    })
                                    .unwrap_or_else(|| "none".to_owned()),
                                summary.top.len() as u32,
                                summary.total.saturating_sub(summary.black),
                                summary.total,
                                format!("{}x{}", summary.width, summary.height),
                            ),
                            Ok(None) => ("no-image", "none".to_owned(), 0u32, 0u64, 0u64, "none".to_owned()),
                            Err(_) => ("read-failed", "unknown".to_owned(), 0u32, 0u64, 0u64, "unknown".to_owned()),
                        }
                    };
                    tracing::warn!(
                        draw = format_args!("0x{state:x}"),
                        set,
                        binding,
                        kind = if is_image { "texture" } else { "buffer" },
                        resource = if resource == 0 {
                            "none".to_owned()
                        } else {
                            format!("0x{resource:x}")
                        },
                        loaded,
                        declared_images,
                        from_title = if from_title { "yes" } else { "no" },
                        extent = %extent,
                        top = %top,
                        colours,
                        nonblack,
                        total,
                        "present-sample: one slot of a draw that writes the presented image, with the image read back"
                    );
                }
            }
        }

        if let Some(executor) = self.executor.as_mut() {
            static WRITERS: AtomicU64 = AtomicU64::new(0);
            let which = WRITERS.fetch_add(1, Ordering::Relaxed);
            let (om_bound_lists, draws_into_presented, clears_into_presented) =
                executor.take_present_writers();
            if which % 60 == 0 || draws_into_presented != 0 || clears_into_presented != 0 {
                let presented_now = crate::bridge::presented();
                let watched = executor.watched_present();
                tracing::warn!(
                    frame = which,
                    presented = format_args!("0x{presented_now:x}"),
                    watched = format_args!("0x{:x}", watched.unwrap_or(0)),
                    watched_is_presented = if presented_now != 0 && watched == Some(presented_now) {
                        "yes"
                    } else {
                        "no"
                    },
                    om_bound_lists,
                    draws_into_presented,
                    clears_into_presented,
                    last_write = executor
                        .target_tail()
                        .get(&presented_now)
                        .map(|tail| tail.as_str())
                        .unwrap_or("none"),
                    "present-writers: what this frame did to the image the display samples"
                );
            }
        }

        if let Some(executor) = self.executor.as_ref() {
            match executor.target_tail().get(&presented) {
                Some(victory_gpu::vulkan::frame::Tail::Draw) => self.census.presented_ends_in_draw += 1,
                Some(_) => self.census.presented_ends_in_clear += 1,
                None => self.census.presented_absent += 1,
            }
            self.census.deferred_clears = executor.deferred_clears();
            self.census.presented_draws += executor
                .draws_by_target()
                .get(&presented)
                .copied()
                .unwrap_or(0) as u64;
            for (resource, draws) in executor.draws_by_target() {
                *self.census.draws_by_resource.entry(*resource).or_default() += *draws as u64;
            }
            // Which states paint the image the display shows, and whether each
            // one can read the console window at all. Reported for the states
            // that draw the most, with the presented target's own key printed
            // beside them so the attribution is visible rather than assumed.
            let mut rows: Vec<((u64, u64), u32)> = executor
                .draws_by_state_target()
                .iter()
                .map(|(key, draws)| (*key, *draws))
                .filter(|(_, draws)| *draws > 0)
                .collect();
            rows.sort_by(|a, b| b.1.cmp(&a.1));
            let rows_seen = rows.len();
            let last_writer = executor.last_state_by_target().get(&presented).copied();
            let last_writer_text = last_writer
                .map(|state| {
                    if victory_gpu::vulkan::frame::writer_built(state) {
                        format!("0x{state:x}")
                    } else {
                        format!("unreadable(0x{state:x})")
                    }
                })
                .unwrap_or_else(|| "none".to_owned());
            let mut total = 0;
            let mut windowless = 0;
            let mut named: Vec<String> = Vec::new();
            for ((state, target), draws) in rows.into_iter().take(8) {
                if self.presented_states.contains(&state) {
                    continue;
                }
                // A drawn state that is not in the loader's table still gets a
                // row: its handle and its draws are the fact, and a missing
                // identity is reported as such rather than dropping the row.
                // An unidentified module's counts are unknown, not zero: printing a default as a
                // number in the same field as a real zero is the `unqueried` mistake inside this
                // row, and it would let a pass that reads two storage buffers look like a pass
                // that reads none. The real zeros are still printed as zeros when the module is known.
                let (identity, words, buffers, chains) = match self
                    .tables
                    .pipelines
                    .get(&state)
                    .and_then(|block| crate::baked::identity(&block.bytes))
                {
                    Some((_vertex, words, _entry)) => {
                        let (buffers, chains) = module_reads(&words);
                        let identity: String = words
                            .iter()
                            .take(4)
                            .map(|word| format!("{word:08x}"))
                            .collect();
                        (identity, Some(words.len()), Some(buffers), Some(chains))
                    }
                    None => ("not-in-the-loader-table".to_string(), None, None, None),
                };
                total += 1;
                if buffers == Some(0) {
                    windowless += 1;
                    named.push(format!("0x{state:x}"));
                }
                self.presented_states.insert(state);
                let unknown = "unknown (module not identified)".to_owned();
                let words_field = words.map_or_else(|| unknown.clone(), |words| words.to_string());
                let buffers_field = buffers.map_or_else(|| "unknown".to_owned(), |buffers| buffers.to_string());
                let chains_field = chains.map_or_else(|| "unknown".to_owned(), |chains| chains.to_string());
                tracing::warn!(
                    state = format_args!("0x{state:x}"),
                    identity = %identity,
                    words = %words_field,
                    storage_buffers = %buffers_field,
                    window_chains = %chains_field,
                    draws,
                    target = format_args!("0x{target:x}"),
                    presented = target == presented,
                    "presented-states"
                );
            }
            // `VICTORY_CREATE_CENSUS=1`: the fork, per frame and per writer. The presented image's last
            // writer changes from frame to frame, so this asks the question of every distinct writer this
            // frame names rather than of one state: a 2D texture record covering the address means the
            // directory mislabelled it and the defect is in resource creation; only buffers covering it
            // means D3D12 says the SRV is a buffer, which puts the module/state pairing back in question.
            if std::env::var_os("VICTORY_CREATE_CENSUS").is_some() {
                static CENSUS_FRAMES: AtomicU64 = AtomicU64::new(0);
                const WRITERS_CAP: usize = 8;
                let frame = CENSUS_FRAMES.fetch_add(1, Ordering::Relaxed);
                let mut writers: Vec<u64> = executor
                    .last_state_by_target()
                    .values()
                    .copied()
                    .collect();
                writers.sort_unstable();
                writers.dedup();
                let distinct = writers.len();
                for (row, writer) in writers.iter().take(WRITERS_CAP).enumerate() {
                    let Some((Some(address), table)) =
                        victory_gpu::vulkan::frame::census_state(*writer)
                    else {
                        tracing::warn!(
                            frame,
                            row,
                            last_writer = format_args!("0x{writer:x}"),
                            address = "unknown",
                            distinct,
                            "va-covers: this frame's last writer was never built by this host, so it carries no root SRV"
                        );
                        continue;
                    };
                    let mut covering: Vec<(u64, u64, bool)> = self
                        .tables
                        .resources
                        .iter()
                        .filter(|(_, entry)| {
                            entry.address != 0
                                && address >= entry.address
                                && address < entry.address.saturating_add(entry.bytes.max(1))
                        })
                        .map(|(handle, entry)| (entry.address, *handle, entry.is_buffer()))
                        .collect();
                    covering.sort();
                    let listed: String = covering
                        .iter()
                        .map(|(at, handle, buffer)| {
                            format!(
                                "0x{handle:x}:{}:va0x{at:x}",
                                if *buffer { "buffer" } else { "texture" }
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(",");
                    let verdict = if covering.is_empty() {
                        "none"
                    } else if covering.iter().any(|(_, _, buffer)| !*buffer) {
                        "texture"
                    } else {
                        "buffer-only"
                    };
                    tracing::warn!(
                        frame,
                        row,
                        last_writer = format_args!("0x{writer:x}"),
                        address = format_args!("0x{address:x}"),
                        table = format_args!(
                            "0x{}",
                            table.map(|at| format!("{at:x}")).unwrap_or_else(|| "none".to_owned())
                        ),
                        creates = %if listed.is_empty() { "none".to_owned() } else { listed },
                        covers = covering.len(),
                        verdict,
                        distinct,
                        "va-covers: this frame's last writers, and what the address their root SRV carries is"
                    );
                }
                if distinct > WRITERS_CAP {
                    tracing::warn!(
                        frame,
                        distinct,
                        rows = WRITERS_CAP,
                        "va-covers: further writers capped; distinct is the true count"
                    );
                }
            }
            if total > 0 || last_writer.is_some() {
                tracing::warn!(
                    total,
                    rows_seen,
                    last_writers = executor.last_state_by_target().len(),
                    windowless,
                    names = %named.join(","),
                    presented = format_args!("0x{presented:x}"),
                    last_writer = %last_writer_text,
                    writer_shape = last_writer
                        .map(|state| victory_gpu::vulkan::frame::writer_shape(state))
                        .unwrap_or("unknown"),
                    // The same identity `frame-contents` carries for this frame, and the run's verdict split
                    // by writer shape so a C frame cannot be quoted as a measurement of the compositor.
                    frame = frame_id(),
                    judged = %judged_text(),
                    "presented-states summary"
                );
            }
        }

        // This line prints whether or not anything was recorded. A frame that
        // took no list and a frame that took a hundred and drew nothing are
        // different problems, and the counters have to tell them apart.
        static FRAMES: AtomicU64 = AtomicU64::new(0);
        let frame = FRAMES.fetch_add(1, Ordering::Relaxed);
        let (entries, batched, drew, filled) = self
            .executor
            .as_ref()
            .map(|executor| executor.last_batch())
            .unwrap_or_default();
        let deferred = self
            .executor
            .as_ref()
            .map(|executor| executor.deferred_clears())
            .unwrap_or(0);
        if frame % 60 == 0 {
            tracing::info!(
                took,
                entries,
                lists,
                batched,
                draws,
                drew,
                unpiped,
                unstated,
                targets = filled,
                refused,
                skipped,
                why,
                deferred,
                ms = format_args!("{:.2}", started.elapsed().as_micros() as f64 / 1000.0),
                build = victory_gpu::BUILD_STAMP,
                "the frame's drain"
            );
        }

        // The display gets the resource the last present named, not whichever
        // target a clear filled: a frame is several lists, and the present says
        // which of their targets reaches the screen.
        let named = if presented != 0 {
            self.executor
                .as_ref()
                .and_then(|executor| executor.image_for(presented))
        } else {
            None
        };
        // The present always shows the target the frame is on now. `Surface::draw`'s `target_view` is sticky -- it only
        // moves when a run hands one back -- so a frame whose runs reported no target kept the previous image while
        // `self.current` had already moved. A stale view is what puts an untouched image on screen, so the current
        // target wins, and when that changes what the window shows it is counted and printed.
        let current_target = self
            .executor
            .as_ref()
            .and_then(|executor| executor.present_target());
        let current_view = current_target.and_then(|(resource, _, _, _)| {
            self.executor
                .as_ref()
                .and_then(|executor| executor.image_for(resource))
        });
        // The bound resource and the presented one, compared as **resources**. The
        // stale test above compares views, so two views onto one image read as a
        // stale frame; this is the comparison that has a meaning, and "the batch
        // drew one image and the present named another" is counted only here.
        let bound_resource = current_target.map(|(resource, ..)| resource).unwrap_or(0);
        let bound_differs = bound_resource != 0 && presented != 0 && bound_resource != presented;
        if bound_differs {
            self.census.bound_differs += 1;
        }
        // The present names the resource that reaches the screen. The last bound target is
        // the guess this host made when a present named nothing, and it was allowed to win
        // even when the present named a target this host holds -- which is how a frame got
        // painted into one target and shown from another. When both exist and differ, the
        // title's own word wins, and the choice is counted and printed, because the two
        // look identical on screen and mean opposite things.
        let (named, stale, picked) = match (named, current_view) {
            (Some(presented), Some(current)) if presented != current => {
                (Some(presented), true, "presented")
            }
            (presented, current) => (current.or(presented), false, if current.is_some() { "current" } else { "none" }),
        };
        // Two facts the tail cannot carry on its own: whether the title asked for a
        // clear this host has not run yet, and where the state that last wrote the
        // target came from. A state named only by address is a state nobody can look up.
        // The display's own pass always clears the swapchain image; the question is
        // whether it then sampled a target into it. That is the fourth way a black
        // screen can be produced and the only one that never touches the target.
        if let Some(executor) = self.executor.as_mut() {
            if let Err(error) = unsafe {
                executor.report_composite_source(&self.device, &self.memory)
            } {
                tracing::warn!(error = format_args!("{error:#}"), "rt-check on the composite source did not read");
            }
        }
        // Once per world write, at most every ten seconds: the texture the compositor
        // samples, and every texture uploaded at a target's own size, as the GPU holds
        // them beside the bytes the title left in guest memory.
        let now = Instant::now();
        if self
            .world_checked
            .is_none_or(|last| now.duration_since(last).as_secs() >= 10)
            && let Some(executor) = self.executor.as_mut()
        {
            let mut wanted: Vec<(u64, &str)> = Vec::new();
            for source in executor.composite_sources().values().copied().take(2) {
                wanted.push((source, "world-texture"));
            }
            for source in executor.sampled_full().iter().copied() {
                if !wanted.iter().any(|(seen, _)| *seen == source) {
                    wanted.push((source, "srv-texture"));
                }
            }
            // The decisive one: the largest resource a draw samples -- the presented surface's own
            // texture -- read back by name. Its `gpu_nonblack` answers whether the title's picture
            // is in that image at all; a zero says no draw reached it, and the reason is then a
            // target question rather than a shading one.
            if let Some(source) = executor.scene_target()
                && !wanted.iter().any(|(seen, _)| *seen == source)
            {
                wanted.push((source, "sampled-image"));
            }
            // The painter's own data path: the resource its root SRV lands in. A pass whose
            // signature declares no CBV and no 32-bit constants reads what that address gives it,
            // so this is the resource that decides whether a flat black came from the shading or
            // from the data.
            for source in victory_gpu::vulkan::frame::painter_sources() {
                if !wanted.iter().any(|(seen, _)| *seen == source) {
                    wanted.push((source, "painter-srv"));
                }
            }
            for (source, line) in wanted {
                // Neither the resource table nor a successful target lookup gates this
                // line: the shape comes from the executor's own target when the table has
                // no row, and a readback that fails says so instead of going quiet.
                let (address, bytes) = self
                    .tables
                    .resources
                    .get(&source)
                    .map(|row| (row.address, row.bytes))
                    .or_else(|| {
                        executor.target_shape(source).map(|(base, width, height)| {
                            (base, u64::from(width) * u64::from(height) * 4)
                        })
                    })
                    .unwrap_or((0, 0));
                let drawn = unsafe { executor.summary_of(&self.device, &self.memory, source) };
                let (summary, path) = match drawn {
                    Ok(Some(summary)) => (summary, "target"),
                    other => {
                        let failed = other.err().map(|error| format!("{error:#}"));
                        match unsafe {
                            executor.summary_uploaded(&self.device, &self.memory, source)
                        } {
                            Ok(Some(summary)) => (summary, "upload"),
                            other => {
                                static QUIET: std::sync::atomic::AtomicU64 =
                                    std::sync::atomic::AtomicU64::new(0);
                                if QUIET.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                                    tracing::warn!(
                                        resource = format_args!("0x{source:x}"),
                                        which = line,
                                        target = ?failed,
                                        upload = ?other.err().map(|error| format!("{error:#}")),
                                        "srv-texture: nothing to read back for this resource"
                                    );
                                }
                                continue;
                            }
                        }
                    }
                };
                let (shadow_nonblack, shadow_colours, shadow_pixels) =
                    count_guest(address, bytes, summary.total.saturating_mul(4));
                let gpu_nonblack = summary.total.saturating_sub(summary.black);
                tracing::info!(
                    "{line} resource=0x{source:x} path={path} extent={}x{}                      gpu_nonblack={gpu_nonblack} gpu_colours={} gpu_pixels={} top={}                      shadow_nonblack={shadow_nonblack} shadow_colours={shadow_colours}                      shadow_pixels={shadow_pixels} agree={}",
                    summary.width,
                    summary.height,
                    summary.top.len(),
                    summary.total,
                    summary
                        .top
                        .first()
                        .map(|(rgba, count)| format!(
                            "0x{:02x}{:02x}{:02x}{:02x}:{count}",
                            rgba[3], rgba[0], rgba[1], rgba[2]
                        ))
                        .unwrap_or_else(|| "none".to_owned()),
                    if (gpu_nonblack == 0) == (shadow_nonblack == 0) {
                        "yes"
                    } else {
                        "no"
                    }
                );
            }
            // Once per run, per state that drew: its draw count and what its descriptor
            // set points at, read from the title's own memory. Eight states, most first.
            if !self.targets_named {
                let read = crate::bridge::read_guest as fn(u64, &mut [u8]) -> bool;
                for (key, draws) in executor.drawn_states().into_iter().take(8) {
                    tracing::info!(
                        "state-census state=0x{key:x} draws={draws} {}",
                        executor.state_descriptors(key, &self.tables.resources, &read)
                    );
                }
            }
            if !self.targets_named {
                self.targets_named = true;
                let mut rows: Vec<(u64, u64, u32, u32, u64, u64)> = self
                    .census
                    .draws_by_resource
                    .iter()
                    .filter(|(_, draws)| **draws > 0)
                    .map(|(resource, draws)| {
                        let (base, width, height) =
                            executor.target_shape(*resource).unwrap_or((0, 0, 0));
                        let (address, bytes) = self
                            .tables
                            .resources
                            .get(resource)
                            .map(|row| (row.address, row.bytes))
                            .unwrap_or((base, u64::from(width) * u64::from(height) * 4));
                        (*resource, *draws, width, height, address, bytes)
                    })
                    .collect();
                rows.sort_by(|left, right| right.1.cmp(&left.1));
                for (resource, draws, width, height, address, bytes) in rows {
                    tracing::info!(
                        "target-census resource=0x{resource:x} draws={draws} extent={width}x{height}                          address=0x{address:x} bytes={bytes}"
                    );
                }
            }
            // Once per run: every sampled descriptor the state that painted the presented
            // frame holds, with the image this host made for it and what that image holds.
            // A fragment stage that paints black paints what it read, and a binding with no
            // image behind it is the answer before any shader work is worth doing.
            if !self.sampled_named {
                let last = current_target.and_then(|(_, _, _, last)| last).or_else(|| {
                    executor.drawn_states().first().map(|(state, _)| *state)
                });
                if let Some(state) = last {
                    self.sampled_named = true;
                    let slots = executor.sampled_slots(state);
                    tracing::info!(
                        "sampled-set state=0x{state:x} slots={}",
                        slots.len()
                    );
                    for slot in slots.iter().take(8) {
                        let drawn = unsafe {
                            executor.summary_uploaded(&self.device, &self.memory, slot.resource)
                        };
                        let contents = match drawn {
                            Ok(Some(summary)) => format!(
                                "contents={} nonblack={} colours={} top={}",
                                if summary.total.saturating_sub(summary.black) == 0 {
                                    "zero"
                                } else {
                                    "varies"
                                },
                                summary.total.saturating_sub(summary.black),
                                summary.top.len(),
                                summary
                                    .top
                                    .first()
                                    .map(|(rgba, count)| format!(
                                        "#{:02x}{:02x}{:02x}{:02x}:{count}",
                                        rgba[0], rgba[1], rgba[2], rgba[3]
                                    ))
                                    .unwrap_or_else(|| "none".to_owned())
                            ),
                            Ok(None) => "contents=no-image".to_owned(),
                            Err(error) => format!("contents=unread({error:#})"),
                        };
                        let (format, extent) = match slot.shape {
                            Some((format, extent)) => (
                                format!("{format:?}"),
                                format!("{}x{}", extent.width, extent.height),
                            ),
                            None => ("none".to_owned(), "none".to_owned()),
                        };
                        tracing::info!(
                            "sampled-set state=0x{state:x} set={} binding={} resource=0x{:x} type={:?} image={} format={format} extent={extent} {contents}",
                            slot.set,
                            slot.binding,
                            slot.resource,
                            slot.kind,
                            if slot.image { "yes" } else { "no" }
                        );
                    }
                }
            }
            self.world_checked = Some(now);
        }
        if let Some(executor) = self.executor.as_ref() {
            executor.report_draw_order();
        }
        // Once a second while the frame is black: what the presented target holds at the
        // end of a frame, and the colour the last clear asked for. A target that ends the
        // frame holding the clear's own colour is a frame whose draws painted nothing over
        // it; one that ends black over a clear of another colour had its content drawn.
        if let Some(executor) = self.executor.as_mut()
            && self
                .frame_shown
                .is_none_or(|last| now.duration_since(last).as_secs() >= 1)
        {
            // The image the judge reads is the one the display samples, not the
            // one the present named: for two days every colour number here was a
            // count of a target the screen never showed (`display=… not-target`).
            // The display's view resolves to the resource the title made for it,
            // and when it resolves the judge reads that; `presented` is kept and
            // printed beside it, so "same image" is a fact on the line.
            let display_resource = self
                .title_view
                .and_then(|view| executor.resource_of_view(view));
            let judged = display_resource.unwrap_or(presented);
            let shown = judged;
            if shown != 0 {
                self.frame_shown = Some(now);
                let asked = executor.touch(shown).map(|touch| {
                    format!(
                        "#{:02x}{:02x}{:02x}{:02x}",
                        (touch.colour[0].clamp(0.0, 1.0) * 255.0) as u8,
                        (touch.colour[1].clamp(0.0, 1.0) * 255.0) as u8,
                        (touch.colour[2].clamp(0.0, 1.0) * 255.0) as u8,
                        (touch.colour[3].clamp(0.0, 1.0) * 255.0) as u8
                    )
                });
                // Which resource the display's view belongs to, and whether it is the target
                // the draws wrote: an alias needs no copy, a foreign image needs one, and the
                // two have very different next steps.
                if let Some(view) = self.title_view {
                    let owner = executor.resource_of_view(view);
                    static RESOLVED: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    if RESOLVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 60 == 0 {
                        tracing::warn!(
                            "display-resolve view=0x{} resource={} presented=0x{presented:x} held_for_presented={} target=0x{shown:x} alias={} path={}",
                            vk::Handle::as_raw(view),
                            owner
                                .map(|resource| format!("0x{resource:x}"))
                                .unwrap_or_else(|| "none".to_owned()),
                            if executor.image_for(presented).is_some() { "yes" } else { "no" },
                            if owner == Some(shown) { "yes" } else { "no" },
                            match owner {
                                Some(resource) if resource == shown => "alias",
                                Some(_) => "alias-of-another-target",
                                None => "copy",
                            }
                        );
                    }
                }
                let watched = std::env::var("VICTORY_PRESENT_DRAW").ok().as_deref() == Some("1");
                if watched {
                    executor.watch_present(self.title_view.and_then(|view| executor.resource_of_view(view)));
                }
                let ring = executor.frame_ops(shown);
                if !ring.is_empty() {
                    tracing::info!(
                        "frame-ops target=0x{shown:x} [{}]",
                        ring.join(", ")
                    );
                }
                let writer_here = executor.last_state_by_target().get(&presented).copied();
                let shape_here = writer_here
                    .map(|state| victory_gpu::vulkan::frame::writer_shape(state))
                    .unwrap_or("unknown");
                // A writer this host never built is an address it cannot read: naming it as a writer at all
                // would invite the next reader to decode it as one.
                let writer_here_text = writer_here
                    .map(|state| {
                        if victory_gpu::vulkan::frame::writer_built(state) {
                            format!("0x{state:x}")
                        } else {
                            format!("unreadable(0x{state:x})")
                        }
                    })
                    .unwrap_or_else(|| "none".to_owned());
                // `storage-contents`: the buffers this frame's storage bindings actually read, from the buffer
                // and from the guest page beside it, so a perfectly bound zero cannot pass for a measurement. When
                // there is no buffer at all the line says so instead of printing nothing.
                if victory_gpu::vulkan::frame::create_census() {
                    let described = unsafe {
                        executor.print_storage_contents(
                            &self.device,
                            &|at, out| crate::bridge::read_guest(at, out),
                        )
                    };
                    if described == 0 {
                        tracing::warn!(
                            frame = frame_id(),
                            state = %writer_here_text,
                            declared_storage = writer_here
                                .and_then(victory_gpu::vulkan::frame::storage_declared)
                                .map(|bindings| format!("{bindings}"))
                                .unwrap_or_else(|| "unknown".to_owned()),
                            buffer = "none",
                            reason = "this host made no window for either storage binding, so the judged state read no buffer of ours",
                            "storage-contents: none-seen=yes"
                        );
                    }
                }
                // `heap-dump` / `heap-desc`: the descriptor heap the loader reported, and the raw words of the
                // descriptors the judged state's own table names. Raw, because interpreting a descriptor before the
                // words are on paper is how a stride gets assumed: every row is the 32 bytes the call wrote.
                if victory_gpu::vulkan::frame::create_census() {
                    let heaps = victory_gpu::vulkan::frame::descriptor_heaps();
                    for heap in &heaps {
                        tracing::warn!(
                            frame = frame_id(),
                            heap = format_args!("0x{:x}", heap.handle),
                            base = format_args!("0x{:x}", heap.base),
                            end = format_args!(
                                "0x{:x}",
                                heap.base
                                    + heap.descriptors
                                        * if heap.kind == 2 || heap.kind == 3 { 32 } else { 8 }
                            ),
                            descriptors = heap.descriptors,
                            kind = heap.kind,
                            "heap-dump: a descriptor heap the loader reported, and the span its own create call declared"
                        );
                    }
                    if let Some(table) = writer_here
                        .and_then(victory_gpu::vulkan::frame::census_state)
                        .and_then(|(_, table)| table)
                    {
                        for index in 0..16u64 {
                            let at = table + index * 32;
                            let mut raw = [0u8; 32];
                            let readable = crate::bridge::read_guest(at, &mut raw);
                            let dwords: Vec<u32> = raw
                                .chunks_exact(4)
                                .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                                .collect();
                            let written = dwords.iter().any(|word| *word != 0);
                            let hex: String = dwords
                                .iter()
                                .map(|word| format!("{:08x}", word))
                                .collect::<Vec<_>>()
                                .join(",");
                            let inside = victory_gpu::vulkan::frame::heap_containing(at);
                            let handle = u64::from_le_bytes(raw[8..16].try_into().unwrap_or([0u8; 8]));
                            let at16 = u64::from_le_bytes(raw[16..24].try_into().unwrap_or([0u8; 8]));
                            let by_handle = self.tables.resources.get(&handle);
                            let by_va = resource_of(&self.tables.resources, at16);
                            tracing::warn!(
                                frame = frame_id(),
                                state = %writer_here_text,
                                index,
                                at = format_args!("0x{at:x}"),
                                heap = inside
                                    .map(|(heap, _, descriptor)| format!("0x{:x}:{descriptor}", heap.handle))
                                    .unwrap_or_else(|| "none".to_owned()),
                                readable,
                                first = if written { "written" } else { "none" },
                                raw = %hex,
                                "heap-dump: one descriptor the judged state's table names, all eight dwords"
                            );
                            tracing::warn!(
                                frame = frame_id(),
                                state = %writer_here_text,
                                index,
                                kind = dwords[0],
                                at8 = format_args!("0x{handle:x}"),
                                at16 = format_args!("0x{at16:x}"),
                                record = if by_handle.is_some() {
                                    "create"
                                } else if by_va.is_some() {
                                    "handle"
                                } else {
                                    "none"
                                },
                                size = by_handle
                                    .map(|entry| entry.bytes)
                                    .or_else(|| by_va.map(|(_, _, bytes)| bytes))
                                    .map(|bytes| format!("{bytes}"))
                                    .unwrap_or_else(|| "unknown".to_owned()),
                                dimension = by_handle.map(|entry| entry.dimension()).unwrap_or(0),
                                va = format_args!(
                                    "0x{:x}",
                                    by_handle.map(|entry| entry.address).or_else(|| by_va.map(|(_, base, _)| base)).unwrap_or(0)
                                ),
                                "heap-desc: the resource a descriptor's own words name, and the route that records it"
                            );
                        }
                    }
                }
                match unsafe { executor.summary_of(&self.device, &self.memory, shown) } {
                    Ok(Some(summary)) => {
                        record_judged(shape_here, summary.total.saturating_sub(summary.black));
                        tracing::info!(
                        white_rec = white_recorded,
                        white_iss = white_issued,
                        other_rec = other_recorded,
                        other_iss = other_issued,
                        // The identity pair, per frame: the resource the display's
                        // view samples, the resource the present named, and the one
                        // whose pixels this line counts. A present that names one
                        // image while the display samples another is a frame that is
                        // black with every draw issued, and no count could say so.
                        display_view = format_args!(
                            "0x{}",
                            self.title_view.map(vk::Handle::as_raw).unwrap_or(0)
                        ),
                        display_resource = format_args!(
                            "0x{:x}",
                            display_resource.unwrap_or(0)
                        ),
                        presented = format_args!("0x{presented:x}"),
                        judged_is_display = if display_resource == Some(shown) { "yes" } else { "no" },
                        display_is_presented = if display_resource == Some(presented) { "yes" } else { "no" },
                        // The bound resource beside the presented one, and whether they
                        // differ, per frame: the shape that produces a transparent display
                        // from issued draws.
                        bound = format_args!("0x{bound_resource:x}"),
                        bound_differs = if bound_differs { "yes" } else { "no" },
                        bound_differs_total = self.census.bound_differs,
                        // What the replay put pixels into this batch, and whether
                        // that includes the image the display samples.
                        replay_targets = %executor
                            .batch_draw_targets()
                            .iter()
                            .map(|(at, draws)| format!("0x{at:x}x{draws}"))
                            .collect::<Vec<_>>()
                            .join(","),
                        replay_into_display = if display_resource
                            .is_some_and(|wanted| executor.batch_draw_targets().iter().any(|(at, _)| *at == wanted))
                        {
                            "yes"
                        } else {
                            "no"
                        },
                        judged_layout = executor.target_layout(shown).unwrap_or("not-held"),
                        // The ordering, both halves: the flush carries every target
                        // it filled to `shader-read` and then waits for the fence
                        // before the present samples it, so a missing image is not
                        // a race. Both are measured, neither is assumed.
                        transitions = executor.targets_transitioned(),
                        // The join, and the author: the same `frame=` the summary line carries, the state
                        // whose draw was this target's last write, and that state's shape. `nonblack` is a
                        // measurement of an A or B frame and says nothing about a C fill.
                        frame = frame_id(),
                        last_writer = %writer_here_text,
                        writer_shape = shape_here,
                        submit_waits = if executor.submit_waits_for_fence() { "yes" } else { "no" },
                        "frame-contents target=0x{shown:x} display={} extent={}x{} nonblack={} colours={} top={} clear_asked={} cleared={} covered={}",
                        {
                            // The display draws the view the title handed this host, so the
                            // line names that view and says whether it is the presented
                            // target's own image: a black capture under a painted target is
                            // then either another object or another moment, and no longer a
                            // guess between them.
                            let shown_view = self.title_view.map(vk::Handle::as_raw);
                            let target_view = executor.image_for(shown).map(vk::Handle::as_raw);
                            let sources = executor
                                .composite_sources()
                                .values()
                                .copied()
                                .take(2)
                                .map(|source| format!("0x{source:x}"))
                                .collect::<Vec<_>>()
                                .join(",");
                            match (shown_view, target_view) {
                                (Some(view), Some(target)) => format!(
                                    "0x{view:x}{} (samples={sources})",
                                    if view == target { " is-target" } else { " not-target" }
                                ),
                                (Some(view), None) => format!("0x{view:x} (samples={sources})"),
                                (None, _) => format!("none (samples={sources})"),
                            }
                        },
                        summary.width,
                        summary.height,
                        summary.total.saturating_sub(summary.black),
                        summary.top.len(),
                        summary
                            .top
                            .first()
                            .map(|(rgba, count)| format!(
                                "#{:02x}{:02x}{:02x}{:02x}:{count}",
                                rgba[0], rgba[1], rgba[2], rgba[3]
                            ))
                            .unwrap_or_else(|| "none".to_owned()),
                        asked.unwrap_or_else(|| "none".to_owned()),
                        executor
                            .last_clear(shown)
                            .map(|colour| format!(
                                "0x{:02x}{:02x}{:02x}{:02x}",
                                (colour[0].clamp(0.0, 1.0) * 255.0) as u8,
                                (colour[1].clamp(0.0, 1.0) * 255.0) as u8,
                                (colour[2].clamp(0.0, 1.0) * 255.0) as u8,
                                (colour[3].clamp(0.0, 1.0) * 255.0) as u8
                            ))
                            .unwrap_or_else(|| "none".to_owned()),
                        if watched {
                            // The pixel the image holds most often, taken from the image
                            // itself: the requested clear colour does not survive the float
                            // round trip, and a one-step difference read as a full frame.
                            let baseline = summary
                                .top
                                .first()
                                .map(|(rgba, _)| *rgba)
                                .unwrap_or([0, 0, 0, 255]);
                            // Two counts, because they answer different questions: `covered`
                            // against the image's own most frequent word (a uniform frame reads
                            // zero whatever painted it), and `differing` against the frame's
                            // clear, which is non-zero exactly when something painted.
                            let differing = executor
                                .last_clear(shown)
                                .map(|colour| {
                                    victory_gpu::vulkan::frame::Executor::pixels_differing(
                                        &summary.pixels,
                                        colour,
                                    )
                                })
                                .unwrap_or(0);
                            format!(
                                "{} of {} differing={differing}",
                                victory_gpu::vulkan::frame::Executor::covered(&summary.pixels, baseline),
                                summary.total
                            )
                        } else {
                            "off".to_owned()
                        }
                        );
                    }
                    Ok(None) => {}
                    Err(error) => tracing::warn!(
                        target = format_args!("0x{shown:x}"),
                        error = format_args!("{error:#}"),
                        "frame-contents: the readback did not run"
                    ),
                }
            }
        }
        // The order of the last three draws into each painting target of this batch: a
        // fullscreen quad that comes last every frame is an overlay, not a world.
        if let Some(executor) = self.executor.as_ref() {
            let mut painter: Vec<u64> = executor
                .draws_by_target()
                .iter()
                .filter(|(_, draws)| **draws > 0)
                .map(|(resource, _)| *resource)
                .collect();
            painter.sort_by_key(|resource| std::cmp::Reverse(
                executor.draws_by_target().get(resource).copied().unwrap_or(0)
            ));
            for resource in painter.into_iter().take(2) {
                let last: Vec<String> = executor
                    .recent_states(resource)
                    .into_iter()
                    .map(|state| match executor.state_callsite(state) {
                        Some((door, rva)) => format!("0x{state:x}@0x{rva:x} door{door}"),
                        None => format!("0x{state:x}@unrecorded"),
                    })
                    .collect();
                tracing::info!(
                    resource = format_args!("0x{resource:x}"),
                    draws = executor.draws_by_target().get(&resource).copied().unwrap_or(0),
                    last = %last.join(" "),
                    "paint-order: the last three draws into this target"
                );
            }
        }
        if let Some(executor) = self.executor.as_ref() {
            let shown = if presented != 0 {
                presented
            } else {
                current_target.map(|(resource, ..)| resource).unwrap_or(0)
            };
            if shown != 0
                && let Some(touch) = executor.touch(shown)
            {
                tracing::info!(
                    resource = format_args!("0x{shown:x}"),
                    at_list = touch.at_list,
                    of_lists = touch.of_lists,
                    branch = touch.branch,
                    bits = %format!(
                        "0x{:08x},0x{:08x},0x{:08x},0x{:08x}",
                        touch.colour[0].to_bits(),
                        touch.colour[1].to_bits(),
                        touch.colour[2].to_bits(),
                        touch.colour[3].to_bits()
                    ),
                    deferred = if touch.deferred { "yes" } else { "no" },
                    draws_in_list = touch.draws_in_list,
                    draws_before = touch.draws_before,
                    "present clear"
                );
                if touch.branch == "none" && touch.draws_in_list == 0 {
                    tracing::info!(
                        resource = format_args!("0x{shown:x}"),
                        at_list = touch.at_list,
                        of_lists = touch.of_lists,
                        commands = touch.commands,
                        refused = touch.refused,
                        "touch-no-draw"
                    );
                }
            }
        }
        let display_mode = if stale {
            "fallback"
        } else if named.is_some() {
            "sample"
        } else {
            "none"
        };
        let held_clear = current_target.is_some_and(|(resource, ..)| {
            self.executor
                .as_ref()
                .is_some_and(|executor| executor.clear_held(resource))
        });
        let last_state_site = current_target
            .and_then(|(_, _, _, last)| last)
            .map(|state| {
                let callsite = self
                    .executor
                    .as_ref()
                    .and_then(|executor| executor.state_callsite(state));
                let constructed = self
                    .executor
                    .as_ref()
                    .is_some_and(|executor| executor.state_constructed(state));
                match callsite {
                    Some((door, rva)) => format!("0x{rva:x} door{door} constructed={constructed}"),
                    None => format!("unrecorded constructed={constructed}"),
                }
            })
            .unwrap_or_else(|| "none".to_owned());
        if let (true, Some((resource, painted_draws, tail, last_state))) = (stale, current_target) {
            self.census.shown_stale += 1;
            static SWAPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let seen = SWAPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if seen < 8 || seen % 300 == 0 {
                tracing::warn!(
                    present = format_args!("0x{presented:x}"),
                    target = format_args!("0x{resource:x}"),
                    stale = 1,
                    draws = painted_draws,
                    tail = tail.as_str(),
                    held_clear = if held_clear { "deferred" } else { "none" },
                    display_mode,
                    display_pick = picked,
                    last_state = format_args!("0x{:x}", last_state.unwrap_or(0)),
                    last_state_site = %last_state_site,
                    "present target: the present named one target and the last batch bound another; the window shows the presented one"
                );
            }
        } else if let Some((resource, painted_draws, tail, last_state)) = current_target {
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let seen = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if seen % 60 == 0 {
                tracing::info!(
                    present = format_args!("0x{presented:x}"),
                    target = format_args!("0x{resource:x}"),
                    display_pick = picked,
                    stale = 0,
                    draws = painted_draws,
                    tail = tail.as_str(),
                    held_clear = if held_clear { "deferred" } else { "none" },
                    display_mode,
                    last_state = format_args!("0x{:x}", last_state.unwrap_or(0)),
                    last_state_site = %last_state_site,
                    "present target"
                );
            }
        }
        // What the window is actually given: the current target's image, the image the present named, or the last target
        // this host drew into. They look identical on screen and mean opposite things.
        if stale {
            self.census.shown_fallback += 1;
        } else if named.is_some() {
            self.census.shown_presented += 1;
        } else if target.is_some() {
            self.census.shown_fallback += 1;
        } else {
            self.census.shown_none += 1;
            if presented == 0 {
                self.census.shown_nopresent += 1;
            } else {
                self.census.shown_noimage += 1;
            }
        }
        if let Some(view) = named.or(target)
            && self.title_view != Some(view)
        {
            tracing::info!(
                resource = format_args!("0x{presented:x}"),
                lists,
                draws,
                targets = filled,
                "the frame's drain filled a target; the window shows it"
            );
            self.show(view)?;
        }

        if draws > 0 {
            static READ: AtomicU64 = AtomicU64::new(0);
            let read_back = READ.fetch_add(1, Ordering::Relaxed);
            if read_back < 6 || read_back % 120 == 0 {
                let summary = unsafe {
                    self.executor
                        .as_mut()
                        .expect("just made")
                        .target_summary(&self.device, &self.memory)
                };
                // The top four colours of the target, for the first eight samples of each: a frame that is one colour
                // is either a clear nobody drew over or a shader writing a constant, and the counts say which.
                if let Ok(Some(summary)) = &summary {
                    let resource = summary.resource;
                    let colours = summary
                        .top
                        .iter()
                        .map(|(colour, count)| format!("#{:02x}{:02x}{:02x}{:02x}:{count}", colour[0], colour[1], colour[2], colour[3]))
                        .collect::<Vec<_>>()
                        .join(" ");
                    static SAID: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
                    let mut seen = SAID.lock().expect("the colour-census lock");
                    let sample = seen.iter().filter(|target| **target == resource).count();
                    if sample < 8 {
                        seen.push(resource);
                        drop(seen);
                        tracing::info!(
                            target = format_args!("0x{resource:x}"),
                            sample = sample + 1,
                            colours = summary.top.len(),
                            top = %colours,
                            black = summary.black,
                            total = summary.total,
                            "target-colours: the top four colours of this target"
                        );
                    }
                }
                match summary {
                    // The question nobody had asked: does the title ever present something that
                    // is not its own clear? `black == total` is exactly uniform, so anything
                    // else is content, and it gets its own line rather than being buried in
                    // the routine sample.
                    Ok(Some(summary)) if summary.black != summary.total => tracing::warn!(
                        resource = format_args!("0x{:x}", summary.resource),
                        extent = format_args!("{}x{}", summary.width, summary.height),
                        black = summary.black,
                        alpha = summary.alpha_written,
                        total = summary.total,
                        nonblack = format_args!(
                            "{:.2}%",
                            100.0 * (summary.total - summary.black) as f64 / summary.total.max(1) as f64
                        ),
                        dominant = format_args!(
                            "#{:02x}{:02x}{:02x}",
                            summary.dominant[0], summary.dominant[1], summary.dominant[2]
                        ),
                        sample = %summary.sample,
                        "the title's target is no longer uniform"
                    ),
                    Ok(Some(summary)) => tracing::info!(
                        resource = format_args!("0x{:x}", summary.resource),
                        extent = format_args!("{}x{}", summary.width, summary.height),
                        black = summary.black,
                        alpha = summary.alpha_written,
                        total = summary.total,
                        dominant = format_args!(
                            "#{:02x}{:02x}{:02x}",
                            summary.dominant[0], summary.dominant[1], summary.dominant[2]
                        ),
                        sample = %summary.sample,
                        "what the title's target actually holds"
                    ),
                    Ok(None) => {}
                    Err(error) => tracing::warn!(
                        error = format_args!("{error:#}"),
                        "the target could not be read back"
                    ),
                }
            }
        }
        Ok(())
    }

    /// The loader's resource and pipeline tables, taken as they arrive.
    ///
    /// Pipelines arrive one at a time and the table is append-only; copying the
    /// whole map every time its version moved was quadratic once the title's own
    /// stream path began registering tens of thousands of states in the first
    /// seconds of a run, and it showed up as a frame loop an order of magnitude
    /// slower. Resources are few and still copied when their version moves.
    fn refresh_tables(&mut self) {
        let mut took = 0usize;
        for (handle, state) in crate::bridge::take_pipelines() {
            // The description of every state, kept where the executor can read one by handle:
            // a compute state reaches this host through the pipeline record and is not a
            // committed resource, so the resource table can never find it.
            victory_gpu::vulkan::frame::note_state_bytes(handle, &state.bytes);
            self.tables.pipelines.insert(handle, state);
            took += 1;
        }
        let version = crate::bridge::table_version();
        let changed = version != self.tables.version;
        if changed {
            self.tables.resources = crate::bridge::resources().lock().unwrap().clone();
            self.tables.version = version;
        }
        if took == 0 && !changed {
            return;
        }
        // `VICTORY_CREATE_CENSUS=1`: the resource records this host holds, as a census with a true
        // total beside a capped table. `creation=` and `heap=` are `unknown` on purpose: the loader's
        // table carries the description, the address and the size, and **not** the call that made the
        // entry, so a word either of those fields does not have would be invented. `dimension=` is the
        // record's own first dword (1 BUFFER, 2 TEXTURE1D, 3 TEXTURE2D, 4 TEXTURE3D), which is what
        // decides whether a VA names a texture at all.
        if std::env::var_os("VICTORY_CREATE_CENSUS").is_some() && !self.tables.resources.is_empty() {
            static CENSUS: AtomicU64 = AtomicU64::new(0);
            // The first refresh that holds rows, not the first refresh: the loader's inserts land after the
            // first frame, and a census taken before them printed `total=0` and was read as a title's silence.
            if CENSUS.fetch_add(1, Ordering::Relaxed) == 0 {
                const ROWS: usize = 64;
                let total = self.tables.resources.len();
                let rows = total.min(ROWS);
                tracing::warn!(
                    rows,
                    total,
                    capped = if total > rows { "yes" } else { "no" },
                    version = self.tables.version,
                    at = "first-refresh-with-rows",
                    "create-census: the resource records this host holds; rows is the table, total is the true count"
                );
                let mut ordered: Vec<(u64, u64)> = self
                    .tables
                    .resources
                    .iter()
                    .map(|(handle, entry)| (entry.address, *handle))
                    .collect();
                ordered.sort();
                for (address, handle) in ordered.iter().take(ROWS) {
                    let Some(entry) = self.tables.resources.get(handle) else {
                        continue;
                    };
                    tracing::warn!(
                        resource = format_args!("0x{handle:x}"),
                        va = format_args!("0x{address:x}"),
                        size = format_args!("0x{:x}", entry.bytes),
                        heap = "unknown",
                        creation = "unknown",
                        dimension = match entry.dimension() {
                            1 => "BUFFER",
                            2 => "TEXTURE1D",
                            3 => "TEXTURE2D",
                            4 => "TEXTURE3D",
                            _ => "unknown",
                        },
                        dimension_number = entry.dimension(),
                        format = entry.format(),
                        width = entry.width(),
                        height = entry.height(),
                        depth = entry.depth_or_array(),
                        mips = entry.mips(),
                        array = entry.depth_or_array(),
                        "create: one resource record this host holds"
                    );
                }
            }
        }
        static COPIED: AtomicU64 = AtomicU64::new(0);
        if COPIED.fetch_add(1, Ordering::Relaxed) < 24 {
            tracing::info!(
                resources = self.tables.resources.len(),
                pipelines = self.tables.pipelines.len(),
                "the host copied the title's tables"
            );
            // Which handles the table actually holds, and what the title said each
            // one is: the size, the format and the address are the three numbers that
            // decide whether a target can be made from a resource at all.
            for (handle, entry) in self.tables.resources.iter() {
                let description = entry.description;
                let dimension = u32::from_le_bytes([description[0], description[1], description[2], description[3]]);
                let width = u64::from_le_bytes([description[16], description[17], description[18], description[19], description[20], description[21], description[22], description[23]]);
                let height = u32::from_le_bytes([description[24], description[25], description[26], description[27]]);
                let format = u32::from_le_bytes([description[32], description[33], description[34], description[35]]);
                tracing::info!(
                    handle = format_args!("0x{handle:x}"),
                    address = format_args!("0x{:x}", entry.address),
                    bytes = entry.bytes,
                    dimension, width, height, format,
                    "the title's table holds this resource"
                );
            }
        }
    }

    /// The format the swap chain's images have, as the fill pass declares it.
    fn built_format(&self) -> vk::Format {
        self.format
    }


    /// Draws `view` over the whole window.
    ///
    /// The picture is whatever the executor filled: the title's render target
    /// when its own list ran, and the self-check's target when that is armed.
    fn show(&mut self, view: vk::ImageView) -> Result<()> {
        let key = vk::Handle::as_raw(view);
        if self.titles.contains_key(&key) {
            self.title_view = Some(view);
            return Ok(());
        }
        // The title presents from a handful of planes; anything beyond that is
        // a target this host made and no longer shows, so it goes.
        while self.titles.len() >= TITLES {
            let Some(oldest) = self.titles.keys().copied().next() else {
                break;
            };
            if let Some(mut gone) = self.titles.remove(&oldest) {
                unsafe { gone.destroy(&self.device) };
            }
        }
        if let Some(executor) = self.executor.as_ref() {
            tracing::info!(
                view = format_args!("0x{:x}", vk::Handle::as_raw(view)),
                layouts = ?executor.layout_for(0x5e1f_c4ec_0003_0000),
                "the view the frame will sample"
            );
        }
        let asked = std::env::var("VICTORY_QUAD_PROBE").unwrap_or_default();
        let flat = asked.eq_ignore_ascii_case("1") || asked.eq_ignore_ascii_case("flat");
        let invert = asked.eq_ignore_ascii_case("invert");
        // `overlay` samples this host's own uploaded tiles instead of the target:
        // a picture of them says the descriptor path is sound and the target is
        // what cannot be read, and a black picture says the path is broken.
        let known = asked.eq_ignore_ascii_case("overlay");
        // `knownview` keeps this host's uploaded image but samples it with the
        // sampler `show` made: the tiles say the target is the thing that cannot
        // be read, and a black picture says the sampler is.
        let known_view_only = asked.eq_ignore_ascii_case("knownview");
        let known_source = self
            .overlay
            .as_ref()
            .and_then(|overlay| overlay.image.as_ref())
            .map(|image| (image.view, image.sampler));
        let modules = if flat {
            shader::flat_full()?
        } else if invert {
            shader::inverted_full()?
        } else {
            shader::textured_full()?
        };
        let reflections = modules.reflections();
        let borrowed: Vec<&vulkan::reflect::Module> = reflections.iter().collect();
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let layouts = unsafe { vulkan::descriptor::layouts(&self.device, &borrowed, stages) }?;
        let shaders = unsafe { create_shader_modules(&self.device, &modules) }?;
        let pool = unsafe { vulkan::descriptor::pool(&self.device, &layouts) }?;
        let set = if flat {
            vk::DescriptorSet::null()
        } else {
            unsafe { allocate_set(&self.device, pool, &layouts)? }
        };
        if !flat {
            // The sampler that was made with this image, when this host made it:
            // a picture mixes neither two images nor two samplers, so a target
            // is read by the sampler created beside it.
            let sampler = match self
                .executor
                .as_ref()
                .and_then(|executor| executor.sampler_for(view))
            {
                Some(own) => own,
                None => unsafe {
                    self.device.create_sampler(
                        &vk::SamplerCreateInfo::default()
                            .mag_filter(vk::Filter::LINEAR)
                            .min_filter(vk::Filter::LINEAR)
                            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                        None,
                    )?
                },
            };
            let (bound_view, bound_sampler) = match (known, known_source) {
                (true, Some((known_view, known_sampler))) => (known_view, known_sampler),
                (false, Some((known_view, _))) if known_view_only => (known_view, sampler),
                _ => (view, sampler),
            };
            unsafe {
                vulkan::descriptor::bind_image(
                    &self.device,
                    set,
                    layouts.set(0),
                    bound_view,
                    bound_sampler,
                )?;
            }
            tracing::info!(
                bindings = ?layouts.set(0).iter().map(|binding| (binding.binding, binding.kind)).collect::<Vec<_>>(),
                set = format_args!("0x{:x}", vk::Handle::as_raw(set)),
                "the title's view is drawn by a sampler"
            );
        } else {
            tracing::warn!("the title's view is drawn flat: VICTORY_QUAD_PROBE");
        }
        let format = self.built_format();
        let state =
            described_state(format, D3d12Blend::OFF).unwrap_or_else(|_| State::screen(format));
        let pipeline = unsafe {
            create_pipeline(
                &self.device,
                self.render_pass,
                layouts.pipeline,
                &shaders,
                self.pipeline_cache,
                &state,
            )?
        };
        self.titles.insert(
            key,
            Overlay {
                image: None,
                layouts,
                pool,
                set,
                shaders,
                pipeline,
            },
        );
        self.title_view = Some(view);
        Ok(())
    }

    /// Reads the swap chain image `index` back into host memory.
    ///
    /// Called after that image was presented, from `VICTORY_SURFACE_DUMP`: it
    /// says what the surface was handed, which is the difference between a host
    /// that draws nothing and a compositor that shows nothing.
    unsafe fn read_surface(&mut self, index: usize) -> Result<Vec<u8>> {
        let image = *self.images.get(index).context("no such swap chain image")?;
        let extent = self.extent;
        let bytes = extent.width as u64 * extent.height as u64 * 4;
        let create = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&create, None) }
            .context("creating the surface readback buffer")?;
        let needs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let memory_type = self
            .memory
            .memory_types
            .iter()
            .enumerate()
            .find(|(index, kind)| {
                needs.memory_type_bits & (1 << index) != 0
                    && kind.property_flags.contains(
                        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
            })
            .map(|(index, _)| index as u32)
            .context("no host-visible memory for the surface readback")?;
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(memory_type);
        let memory = unsafe { self.device.allocate_memory(&allocate, None) }
            .context("allocating the surface readback memory")?;
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }
            .context("binding the surface readback memory")?;
        let result = (|| -> Result<Vec<u8>> {
            unsafe { self.device.device_wait_idle() }?;
            unsafe {
                self.device.reset_command_buffer(
                    self.commands[index],
                    vk::CommandBufferResetFlags::empty(),
                )
            }?;
            let begin = vk::CommandBufferBeginInfo::default();
            unsafe { self.device.begin_command_buffer(self.commands[index], &begin) }?;
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            let to_source = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(image)
                .subresource_range(range)
                .src_access_mask(vk::AccessFlags::MEMORY_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            unsafe {
                self.device.cmd_pipeline_barrier(
                    self.commands[index],
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_source],
                )
            };
            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                });
            unsafe {
                self.device.cmd_copy_image_to_buffer(
                    self.commands[index],
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer,
                    &[region],
                )
            };
            let back = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(image)
                .subresource_range(range)
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ);
            unsafe {
                self.device.cmd_pipeline_barrier(
                    self.commands[index],
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[back],
                )
            };
            unsafe { self.device.end_command_buffer(self.commands[index]) }?;
            let commands = [self.commands[index]];
            let submit = vk::SubmitInfo::default().command_buffers(&commands);
            unsafe { self.device.queue_submit(self.queue, &[submit], vk::Fence::null()) }
                .context("submitting the surface readback")?;
            unsafe { self.device.queue_wait_idle(self.queue) }
                .context("waiting for the surface readback")?;
            let pointer =
                unsafe { self.device.map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty()) }
                    .context("mapping the surface readback")?;
            let pixels =
                unsafe { std::slice::from_raw_parts(pointer as *const u8, bytes as usize) }.to_vec();
            unsafe { self.device.unmap_memory(memory) };
            Ok(pixels)
        })();
        unsafe {
            self.device.destroy_buffer(buffer, None);
            self.device.free_memory(memory, None);
        }
        result
    }

    /// Runs one synthetic command list through the executor.
    ///
    /// Armed only by `VICTORY_SELFCHECK=1`. Its pipeline description and its
    /// programs are the crate's own DXIL pair, not the title's, so a failure
    /// here is this host's and never the title's.
    fn self_check(&mut self) -> Result<()> {
        use victory_gpu::vulkan::frame::{List, Resource};

        let (vertex, pixel) = (victory_dxil::TRIANGLE_VS, victory_dxil::TRIANGLE_PS);
        let handle: u64 = 0x5e1f_c4ec_0000_0000;

        // The title's own description of a 256 by 256 RGBA8 render target.
        let mut description = [0u8; 56];
        description[0..4].copy_from_slice(&3u32.to_le_bytes());
        description[16..24].copy_from_slice(&256u64.to_le_bytes());
        description[24..28].copy_from_slice(&256u32.to_le_bytes());
        description[28..30].copy_from_slice(&1u16.to_le_bytes());
        description[30..32].copy_from_slice(&1u16.to_le_bytes());
        description[32..36].copy_from_slice(&28u32.to_le_bytes());
        let mut resource = Resource::default();
        resource.description = description;

        // A descriptor as the heap holds it: kind 4 is a render target view, and
        // +0x10 is the resource it names.
        let mut view = vec![0u8; 32];
        view[0..4].copy_from_slice(&4u32.to_le_bytes());
        view[16..24].copy_from_slice(&handle.to_le_bytes());

        // The table OMSetRenderTargets points at holds view handles, and a view
        // handle is the address of the descriptor, not of its resource.
        let mut table = vec![0u8; 8];
        table[0..8].copy_from_slice(&(view.as_ptr() as u64).to_le_bytes());
        let colour: [f32; 4] = [0.1, 0.6, 0.9, 1.0];
        let tint: [f32; 4] = [1.0, 0.55, 0.2, 1.0];

        // `D3D12_GRAPHICS_PIPELINE_STATE_DESC`: the two programs, no vertex
        // input, a triangle list, one RGBA8 target.
        let mut state = vec![0u8; 0x248];
        let put = |state: &mut Vec<u8>, at: usize, bytes: &[u8]| {
            state[at..at + bytes.len()].copy_from_slice(bytes);
        };
        put(&mut state, 0x08, &(vertex.as_ptr() as u64).to_le_bytes());
        put(&mut state, 0x10, &(vertex.len() as u64).to_le_bytes());
        put(&mut state, 0x18, &(pixel.as_ptr() as u64).to_le_bytes());
        put(&mut state, 0x20, &(pixel.len() as u64).to_le_bytes());
        put(&mut state, 0x1E4, &0u64.to_le_bytes());
        put(&mut state, 0x1EC, &0u32.to_le_bytes());
        put(&mut state, 0x1F8, &3u32.to_le_bytes());
        put(&mut state, 0x1FC, &1u32.to_le_bytes());
        put(&mut state, 0x200, &28u32.to_le_bytes());

        let list = List {
            slots: vec![50, 52, 42, 25, 12],
            args: vec![
                [1, table.as_ptr() as u64, 0, 0, 0, 0],
                [view.as_ptr() as u64, colour.as_ptr() as u64, 0, 0, 0, 0],
                [0, 0, tint.as_ptr() as u64, 0, 0, 0],
                [state.as_ptr() as u64, 0, 0, 0, 0, 0],
                [0, 3, 1, 0, 0, 0],
            ],
            from: vec![0; 5],
            present: 0,
        };

        let mut resources = std::collections::HashMap::new();
        resources.insert(handle, resource);
        // The constant buffer the pixel stage reads, as a buffer resource of its
        // own: a root view is an address inside a resource this host recorded.
        let constant: u64 = 0x5e1f_c4ec_0001_0000;
        let mut buffer = Resource::default();
        buffer.description[0..4].copy_from_slice(&1u32.to_le_bytes());
        buffer.description[16..24].copy_from_slice(&(tint.len() as u64).to_le_bytes());
        buffer.address = tint.as_ptr() as u64;
        buffer.bytes = tint.len() as u64;
        resources.insert(constant, buffer);
        let mut states = std::collections::HashMap::new();
        // A synthetic canonical description: the self-check is this host's own
        // shape, so the form is not a question a loader answers here.
        states.insert(
            state.as_ptr() as u64,
            vulkan::frame::PipelineState {
                bytes: state.clone(),
                kind: vulkan::frame::PipelineKind::Description,
                layout: Vec::new(),
                containers: Vec::new(),
            },
        );
        let translate = |bytes: &[u8]| -> Result<(Vec<u32>, String, bool)> {
            // The title's containers carry console machine code and no bitcode,
            // so a program the bake already translated is the only way this state
            // draws with its own shader; a miss falls through to DXIL and then to
            // the stand-in, which is what an unbaked host does.
            translate_console_or_dxil(bytes)
        };
        let stand_in = |vertex: bool, colour: [f32; 3]| -> Result<(Vec<u32>, String)> {
            let stage = if vertex {
                victory_dxil::Stage::Vertex
            } else {
                victory_dxil::Stage::Pixel
            };
            victory_dxil::stand_in(stage, colour).map(|made| (made.words, made.entry))
        };
        if self.executor.is_none() {
            vulkan::frame::set_srv_format_lookup(crate::bridge::srv_format_raw);
            vulkan::frame::set_srv_first_lookup(crate::bridge::srv_first_element_raw);
            self.executor = Some(unsafe {
                vulkan::frame::Executor::new(&self.device, self.queue, self.queue_family)?
            });
        }
        let executor = self.executor.as_mut().expect("just made");
        let identify = |block: &[u8]| {
            crate::baked::identity(block).map(|(stage, words, entry)| (program_stage(stage), words, entry))
        };
        let read = |at: u64, out: &mut [u8]| crate::bridge::read_guest(at, out);
        let report = unsafe {
            executor.run(
                &self.device,
                &self.memory,
                &list,
                &resources,
                &states,
                &translate,
                &stand_in,
                &identify,
                &read,
                &|handle| crate::bridge::resource_site(handle),
            )
        };
        let report = report?;
        tracing::info!(
            commands = report.commands,
            clears = report.clears,
            draws = report.draws,
            skipped = ?report.skipped,
            "the executor's self-check ran a synthetic list"
        );
        if let Some(view) = report.target {
            tracing::info!(?view, "the self-check has a target to show");
            self.show(view)?;
        }
        Ok(())
    }

    /// The memory-model spike, armed only by `VICTORY_SHADER_SPIKE=1`.
    ///
    /// This is the smallest thing that can fail if the window memory model is
    /// wrong: the title's own vertex container, translated by the bake so that
    /// `host_addr` returns an offset into a storage-buffer binding, three
    /// vertices that live in that buffer, and a pixel stage this host assembles.
    /// The shader reads its vertex positions through a V# whose base address is
    /// a push constant, so the triangle's shape comes from the window and from
    /// nowhere else. The title's frame is this same path with more of
    /// everything; if this is a triangle, the rest is quantity.
    ///
    /// The container is `vs_boot.dxbc` in the title's shader folder, or
    /// `VICTORY_SPIKE_VS` when that names one. It is the title's own vertex
    /// program, so the module that arrives here is the one the frame needs.
    fn shader_spike(&mut self) -> Result<()> {
        use victory_gpu::vulkan::frame::{Console, List, PipelineKind, PipelineState, Resource};

        let path = std::env::var_os("VICTORY_SPIKE_VS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| crate::boot::shader_dir().join("vs_boot.dxbc"));
        let container = std::fs::read(&path)
            .map_err(|error| anyhow!("reading {}: {error}", path.display()))?;
        tracing::info!(
            path = %path.display(),
            bytes = container.len(),
            "the shader spike is translating the title's vertex container"
        );

        // The window: console VA 0x100 holds the vertex buffer this shader reads.
        // Its first dword selects the stream (3 = position, 4 = colour), and the
        // rest of it says how far into the buffer each stream starts and how far
        // apart its elements are, which is the layout the console's own shader
        // decodes at run time.
        const VA: usize = 0x100;
        const POS_AT: usize = VA + 24;
        const COLOUR_AT: usize = VA + 72;
        let mut window = vec![0u8; 0x1000];
        let put = |window: &mut [u8], at: usize, bytes: &[u8]| window[at..at + bytes.len()].copy_from_slice(bytes);
        let stream = |kind: u32, stride: u32, start: u32| kind | (stride << 3) | (start << 7);
        put(&mut window, VA, &stream(3, 12, POS_AT as u32 - VA as u32).to_le_bytes());
        put(&mut window, VA + 12, &stream(4, 16, COLOUR_AT as u32 - VA as u32).to_le_bytes());
        let corners: [[f32; 4]; 3] = [
            [-0.85, -0.8, 0.0, 1.0],
            [0.85, -0.8, 0.0, 1.0],
            [0.0, 0.8, 0.0, 1.0],
        ];
        for (index, corner) in corners.iter().enumerate() {
            for (channel, value) in corner.iter().take(3).enumerate() {
                put(&mut window, POS_AT + index * 12 + channel * 4, &value.to_le_bytes());
            }
            let colour = [[1.0f32, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]][index];
            for (channel, value) in colour.iter().enumerate() {
                put(&mut window, COLOUR_AT + index * 16 + channel * 4, &value.to_le_bytes());
            }
        }
        let hex = |bytes: &[u8]| -> String {
            bytes.iter().map(|byte| format!("{byte:02x}")).collect()
        };
        tracing::info!(
            window = %hex(&window[..0x60]),
            "the window's first 0x60 bytes"
        );
        let mut console = Console::default();
        // The shader builds its V# from user data dwords 8 and 9: the console's
        // own root constants put a buffer's address there, and this test puts the
        // vertex buffer's window address there instead.
        console.user_data[8] = VA as u32;

        // The pixel stage is the crate's own DXIL program, so a failure here is
        // never the title's: the vertex stage is the thing under test.
        let pixel = victory_dxil::TRIANGLE_PS;
        let tint = TINT.get_or_init(|| &*Box::leak(Box::new([1.0f32, 0.55, 0.2, 1.0])));
        let pixel_resource = {
            let mut buffer = Resource::default();
            buffer.description[0..4].copy_from_slice(&1u32.to_le_bytes());
            buffer.description[16..24].copy_from_slice(&(16u64).to_le_bytes());
            buffer.address = tint.as_ptr() as u64;
            buffer.bytes = 16;
            buffer
        };
        let constant: u64 = 0x5e1f_c4ec_0002_0000;

        // A 256x256 RGBA8 target, the shape the self-check uses: big enough to
        // read a triangle back from, small enough that the readback is one page.
        let handle: u64 = 0x5e1f_c4ec_0003_0000;
        let mut description = [0u8; 56];
        description[0..4].copy_from_slice(&3u32.to_le_bytes());
        description[16..24].copy_from_slice(&256u64.to_le_bytes());
        description[24..28].copy_from_slice(&256u32.to_le_bytes());
        description[28..30].copy_from_slice(&1u16.to_le_bytes());
        description[30..32].copy_from_slice(&1u16.to_le_bytes());
        description[32..36].copy_from_slice(&28u32.to_le_bytes());
        let mut target = Resource::default();
        target.description = description;

        // A descriptor as the heap holds it: kind 4 is a render target view and
        // `Resource` is at +8, which is where the host and the loader both read
        // it from.
        let mut view = vec![0u8; 32];
        view[0..4].copy_from_slice(&4u32.to_le_bytes());
        view[8..16].copy_from_slice(&handle.to_le_bytes());
        let mut table = vec![0u8; 8];
        table[0..8].copy_from_slice(&(view.as_ptr() as u64).to_le_bytes());
        let colour: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

        // `D3D12_GRAPHICS_PIPELINE_STATE_DESC`: the title's vertex container, the
        // crate's pixel container, no vertex input (the shader reads its vertices
        // from the window), a triangle list, one RGBA8 target.
        let mut state = vec![0u8; 0x248];
        let at = |state: &mut Vec<u8>, at: usize, bytes: &[u8]| {
            state[at..at + bytes.len()].copy_from_slice(bytes)
        };
        at(&mut state, 0x08, &(container.as_ptr() as u64).to_le_bytes());
        at(&mut state, 0x10, &(container.len() as u64).to_le_bytes());
        at(&mut state, 0x18, &(pixel.as_ptr() as u64).to_le_bytes());
        at(&mut state, 0x20, &(pixel.len() as u64).to_le_bytes());
        at(&mut state, 0x1E4, &0u64.to_le_bytes());
        at(&mut state, 0x1EC, &0u32.to_le_bytes());
        at(&mut state, 0x1F8, &3u32.to_le_bytes());
        at(&mut state, 0x1FC, &1u32.to_le_bytes());
        at(&mut state, 0x200, &28u32.to_le_bytes());

        // Three attempts, into one target, in one run. The first draws with the
        // title's own vertex program, the second with one this host assembles
        // that reads nothing from the window, the third with one this host
        // assembles that reads the window exactly as the translator's modules
        // do. So a black first attempt beside a painted second one is the
        // title's translated module; a black third one beside a painted second
        // is the window, the push constants or the binding, which the title's
        // module and the third share.
        let key = state.as_ptr() as u64;
        let mut copies: Vec<Vec<u8>> = (0..3).map(|_| state.clone()).collect();
        let keys: Vec<u64> = copies.iter().map(|bytes| bytes.as_ptr() as u64).collect();

        let mut resources = std::collections::HashMap::new();
        resources.insert(handle, target);
        resources.insert(constant, pixel_resource);
        let mut states = std::collections::HashMap::new();
        states.insert(
            key,
            PipelineState {
                bytes: state.clone(),
                kind: PipelineKind::Description,
                layout: Vec::new(),
                containers: Vec::new(),
            },
        );
        for (at, bytes) in copies.drain(..).enumerate() {
            states.insert(
                keys[at],
                PipelineState {
                    bytes,
                    kind: PipelineKind::Description,
                    layout: Vec::new(),
                    containers: Vec::new(),
                },
            );
        }

        let stand_in = |vertex: bool, colour: [f32; 3]| -> Result<(Vec<u32>, String)> {
            let stage = if vertex {
                victory_dxil::Stage::Vertex
            } else {
                victory_dxil::Stage::Pixel
            };
            victory_dxil::stand_in(stage, colour).map(|made| (made.words, made.entry))
        };

        // The pixel stage is this host's own in both attempts, and its colour is
        // the one each attempt's readback names, so a picture says which attempt
        // painted it.
        let pixel_colour = |mode: u8| -> [f32; 3] {
            match mode {
                1 => [0.95, 0.35, 0.1],
                _ => [0.25, 0.85, 0.45],
            }
        };
        let make_translate = |mode: u8| {
            move |bytes: &[u8]| -> Result<(Vec<u32>, String, bool)> {
                // A fragment program with no inputs links against whatever the
                // vertex stage exports. The crate's triangle pixel shader
                // declares an input at location 1, which the title's vertex
                // program does not produce - the driver says so by name ("input
                // TEXCOORD_v_loc1 not declared in output from previous stage") -
                // so the interface has to be empty.
                if bytes.as_ptr() == pixel.as_ptr() && bytes.len() == pixel.len() {
                    let made = victory_dxil::stand_in(victory_dxil::Stage::Pixel, pixel_colour(mode))?;
                    return Ok((made.words, made.entry, false));
                }
                if mode == 1 {
                    let made =
                        victory_dxil::stand_in(victory_dxil::Stage::Vertex, [0.1, 0.6, 0.95])?;
                    return Ok((made.words, made.entry, false));
                }
                if mode == 2 {
                    let made = victory_dxil::window_probe([0.98, 0.95, 0.9])?;
                    return Ok((made.words, made.entry, false));
                }
                translate_console_or_dxil(bytes)
            }
        };

        let identify = |block: &[u8]| {
            crate::baked::identity(block).map(|(stage, words, entry)| (program_stage(stage), words, entry))
        };
        let read = |at: u64, out: &mut [u8]| crate::bridge::read_guest(at, out);
        let mut target_view = None;
        // The same two programs twice, in alternating order: if an attempt's
        // picture depends on the program it names, the difference is the
        // program; if it depends on where in the run the attempt sits, the
        // difference is the executor's state and not the shader at all.
        let attempts = [
            ("the window probe, first", 2u8, keys[0]),
            ("the title's own vertex program, first", 0u8, key),
            ("the window probe, second", 2u8, keys[1]),
            ("the title's own vertex program, second", 0u8, keys[2]),
        ];
        for (index, (label, mode, state_at)) in attempts.iter().enumerate() {
            let (label, mode, state_at) = (*label, *mode, *state_at);
            let translate = make_translate(mode);
            let list = List {
                slots: vec![50, 52, 42, 25, 12],
                args: vec![
                    [0, 1, table.as_ptr() as u64, 0, 0, 0],
                    [0, view.as_ptr() as u64, colour.as_ptr() as u64, 0, 0, 0],
                    [0, 0, tint.as_ptr() as u64, 0, 0, 0],
                    [0, state_at, 0, 0, 0, 0],
                    [0, 3, 1, 0, 0, 0],
                ],
                from: vec![0; 5],
                present: 0,
            };
            let drawn = {
                let executor = self.executor.as_mut().expect("just made");
                unsafe {
                    executor.set_window(&self.device, &self.memory, &read, "window-probe", &window, console)?
                };
                let report = unsafe {
                    executor.run(
                        &self.device,
                        &self.memory,
                        &list,
                        &resources,
                        &states,
                        &translate,
                        &stand_in,
                        &identify,
                        &read,
                        &|handle| crate::bridge::resource_site(handle),
                    )
                };
                match report {
                    Ok(report) => {
                        tracing::info!(
                            attempt = label,
                            commands = report.commands,
                            clears = report.clears,
                            draws = report.draws,
                            skipped = ?report.skipped,
                            "the shader spike ran a list"
                        );
                        let summary =
                            unsafe { executor.target_summary(&self.device, &self.memory) };
                        if let Ok(Some(summary)) = summary {
                            tracing::info!(
                                attempt = label,
                                black = summary.black,
                                alpha = summary.alpha_written,
                                total = summary.total,
                                dominant = format_args!(
                                    "#{:02x}{:02x}{:02x}",
                                    summary.dominant[0], summary.dominant[1], summary.dominant[2]
                                ),
                                sample = %summary.sample,
                                "what the shader spike's target holds"
                            );
                            if let Some(base) = std::env::var_os("VICTORY_SPIKE_DUMP") {
                                let path = format!("{}.{index}", std::path::PathBuf::from(base).display());
                                match std::fs::write(&path, &summary.pixels) {
                                    Ok(()) => tracing::info!(
                                        path = %path,
                                        bytes = summary.pixels.len(),
                                        "the shader spike wrote its target's pixels"
                                    ),
                                    Err(error) => tracing::warn!(
                                        path = %path,
                                        error = %error,
                                        "the shader spike cannot write its target's pixels"
                                    ),
                                }
                            }
                        }
                        report.target
                    }
                    Err(error) => {
                        tracing::warn!(
                            attempt = label,
                            error = format_args!("{error:#}"),
                            "the shader spike's attempt did not run"
                        );
                        None
                    }
                }
            };
            if drawn.is_some() {
                target_view = drawn;
            }
        }
        match target_view {
            Some(view) => {
                self.show(view)?;
                self.spike_view = Some(view);
                tracing::info!("the shader spike's triangle is on screen");
            }
            None => anyhow::bail!("the shader spike drew nothing in either attempt"),
        }
        Ok(())
    }

    /// The size of the swap chain's images, in pixels.
    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// Rebuilds the swap chain for a new window size. Android does not always
    /// report the surface as out of date when the window changes, so the host
    /// says so explicitly when its window size changes.
    pub fn resize(&mut self, size: (u32, u32)) -> Result<()> {
        if size.0 == 0 || size.1 == 0 {
            return Ok(());
        }
        if size == (self.extent.width, self.extent.height) {
            return Ok(());
        }
        self.rebuild(size, "window resized")
    }

    /// Acquires, draws and presents one frame.
/// The compile HUD's numbers, published where the launcher can read them: a small file under the app's
/// own `files/victory/`, rewritten at most twice a second, plus one log line whenever the count moves.
/// `done / (done + in flight)` is the only honest fraction while the host compiles serially inside the
/// draw path; `state=idle` with `done=0` is a real reading, not a placeholder.
fn publish_compile_progress(title_total: u64) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static LAST_DONE: AtomicU64 = AtomicU64::new(u64::MAX);
    let (done, failed, in_flight) = victory_gpu::vulkan::pipeline::compile_progress();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    if now.saturating_sub(LAST_MS.load(Ordering::Relaxed)) < 500 {
        return;
    }
    LAST_MS.store(now, Ordering::Relaxed);
    // The title's own table is the denominator: `done + in_flight` is only what this host has
    // compiled so far, and a compile that runs synchronously inside the draw leaves in_flight at
    // zero when this is published. The table count is the number the title actually has to get
    // through, and the state is compiling while it still has entries this host has not built.
    let total = if title_total > 0 { title_total } else { done + in_flight };
    let state = if in_flight > 0 || (title_total > 0 && done < title_total) {
        "compiling"
    } else if done > 0 {
        "done"
    } else {
        "idle"
    };
    let body = format!("done={done} total={total} state={state} failed={failed}\n");
    let path = "/data/user/0/com.victory.android/files/victory/compile-progress";
    // The launcher is a different process and cannot read this app's private directory, so the same string
    // also goes to the app's external files directory, which another app with storage access can read.
    let _ = std::fs::write(
        "/sdcard/Android/data/com.victory.android/files/compile-progress",
        body.as_bytes(),
    );
    if let Err(error) = std::fs::write(path, body.as_bytes()) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(path = %path, %error, "compile-progress: the file could not be written");
        }
    }
    if LAST_DONE.swap(done, Ordering::Relaxed) != done {
        tracing::warn!(
            done,
            total,
            state,
            failed,
            "compile: the host's pipeline count, as the HUD publishes it"
        );
    }
}

    pub fn draw(&mut self, size: (u32, u32)) -> Result<Frame> {
        FRAME_ID.fetch_add(1, Ordering::Relaxed);
        Self::publish_compile_progress(self.tables.pipelines.len() as u64);
        if size.0 == 0 || size.1 == 0 {
            return Ok(Frame::Presented);
        }
        unsafe {
            self.device.wait_for_fences(&[self.in_flight], true, u64::MAX)?;
            let (index, suboptimal) = match self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.image_available,
                vk::Fence::null(),
            ) {
                Ok(pair) => pair,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.rebuild(size, "acquire out of date")?;
                    return Ok(Frame::Rebuilt);
                }
                Err(e) => return Err(e.into()),
            };
            let index = index as usize;

            self.device.reset_fences(&[self.in_flight])?;
            self.device.reset_command_buffer(
                self.commands[index],
                vk::CommandBufferResetFlags::empty(),
            )?;
            self.write_uniform();
            if std::env::var_os("VICTORY_SELFCHECK").is_some() && self.frames == 2 {
                if let Err(error) = self.self_check() {
                    tracing::warn!(%error, "the executor's self-check failed");
                }
            }
            if self.spike && self.frames >= 2 {
                if self.spike_view.is_none() {
                    if let Err(error) = self.shader_spike() {
                        tracing::warn!(error = format_args!("{error:#}"), "the shader spike failed");
                    }
                }
                // The title keeps presenting its own planes; the triangle stays
                // in front of them until the run ends. Under the surface probe
                // the spike's target is not shown at all, so a probe run says
                // whether the offscreen work broke the display or only the quad
                // that samples it did.
                if let Some(view) = self.spike_view
                    && std::env::var_os("VICTORY_SURFACE_PROBE").is_none()
                {
                    self.show(view)?;
                }
            }
            // A failure to run the title's lists must not take the display down
            // with it: an error here used to propagate out of `present`, the
            // frame loop stopped, and the title kept running with no window.
            if let Err(error) = self.run_title() {
                static FAILED: AtomicU64 = AtomicU64::new(0);
                if FAILED.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(error = format_args!("{error:#}"), "the title's lists did not run");
                }
            }
            record(
                &self.device,
                self.commands[index],
                self.render_pass,
                self.framebuffers[index],
                self.extent,
                self.frames,
                self.pipeline,
                self.layouts.pipeline,
                self.descriptor_set,
                self.overlay.as_ref(),
                self.offscreen.as_mut(),
                self.title_view
                    .map(vk::Handle::as_raw)
                    .and_then(|key| self.titles.get(&key)),
            )?;

            let wait = [self.image_available];
            let stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let commands = [self.commands[index]];
            let signal = [self.render_finished[index]];
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&wait)
                .wait_dst_stage_mask(&stages)
                .command_buffers(&commands)
                .signal_semaphores(&signal);
            self.device
                .queue_submit(self.queue, &[submit], self.in_flight)?;

            let swapchains = [self.swapchain];
            let indices = [index as u32];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&signal)
                .swapchains(&swapchains)
                .image_indices(&indices);
            let presented = self.swapchain_loader.queue_present(self.queue, &present);
            self.frames += 1;
            self.report();
            {
                static EXTRA: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(0);
                if EXTRA.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    self.census_extra("frame");
                }
            }
            let out_of_date = matches!(presented, Err(vk::Result::ERROR_OUT_OF_DATE_KHR));
            let suboptimal_present = matches!(presented, Ok(false));
            let resized = size != (self.extent.width, self.extent.height);
            // `VK_SUBOPTIMAL_KHR` is advice, and Adreno gives it every frame
            // while the window's own geometry settles; rebuilding for it, or
            // for a resize that does not change the pixels, is a loop that
            // never draws a frame.
            if out_of_date || resized {
                let why = if out_of_date {
                    "present out of date"
                } else {
                    "window resized"
                };
                self.rebuild(size, why)?;
                return Ok(Frame::Rebuilt);
            }
            if suboptimal_present || suboptimal {
                tracing::debug!(present = suboptimal_present, acquire = suboptimal, "suboptimal");
            }
            presented.map_err(|e| anyhow!("presenting: {e}"))?;
            crate::bridge::frame_shown();
            if let Some(path) = std::env::var_os("VICTORY_SURFACE_DUMP")
                && self.frames == 120
            {
                // What the surface holds, read out of the image this frame
                // presented: the only way to tell a host that draws from a
                // compositor that does not show what it is handed.
                let described = unsafe { self.read_surface(index) };
                match described {
                    Ok(pixels) => {
                        let path = std::path::PathBuf::from(path);
                        let counts = pixels
                            .chunks_exact(4)
                            .fold((0u64, std::collections::HashMap::<[u8; 3], u64>::new()), |(black, mut seen), pixel| {
                                if pixel[0] == 0 && pixel[1] == 0 && pixel[2] == 0 {
                                    (black + 1, seen)
                                } else {
                                    *seen.entry([pixel[0], pixel[1], pixel[2]]).or_default() += 1;
                                    (black, seen)
                                }
                            });
                        let dominant = counts
                            .1
                            .iter()
                            .max_by_key(|(_, count)| *count)
                            .map(|(colour, _)| format!("#{:02x}{:02x}{:02x}", colour[0], colour[1], colour[2]))
                            .unwrap_or_else(|| "none".to_string());
                        tracing::info!(
                            black = counts.0,
                            total = pixels.len() / 4,
                            dominant = %dominant,
                            "what the surface holds before it is shown"
                        );
                        if let Err(error) = std::fs::write(&path, &pixels) {
                            tracing::warn!(path = %path.display(), error = %error, "cannot write the surface");
                        } else {
                            tracing::info!(path = %path.display(), bytes = pixels.len(), "the surface's pixels");
                        }
                    }
                    Err(error) => tracing::warn!(
                        error = format_args!("{error:#}"),
                        "cannot read the surface back"
                    ),
                }
            }
            if self.frames % 60 == 0
                && let Some(executor) = self.executor.as_mut()
            {
                // `VICTORY_RT_CHECK=<resource hex>`: what this frame's target image
                // holds against what title memory holds at the same resource, one
                // line, once a second at most, and nothing when the switch is unset.
                let read = crate::bridge::read_guest as fn(u64, &mut [u8]) -> bool;
                let write = |at: u64, bytes: &[u8]| crate::bridge::write_guest_reason(at, bytes);
                // `VICTORY_RT_CHECK=all`: the run's own census, not a batch's leftovers.
                let all = std::env::var("VICTORY_RT_CHECK")
                    .is_ok_and(|asked| asked.trim().eq_ignore_ascii_case("all"));
                let mut census: Vec<(u64, u64)> = Vec::new();
                if all {
                    census = self
                        .census
                        .draws_by_resource
                        .iter()
                        .filter(|(_, draws)| **draws > 0)
                        .map(|(resource, draws)| (*resource, *draws))
                        .collect();
                    census.sort_by(|left, right| right.1.cmp(&left.1));
                    census.truncate(8);
                }
                let checked = if all {
                    unsafe {
                        executor.rt_check_all(&self.device, &self.memory, &read, &write, &census)
                    }
                } else {
                    unsafe { executor.rt_check(&self.device, &self.memory, &read, &write) }
                };
                if let Err(error) = checked {
                    static SAID: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                        tracing::warn!(error = format_args!("{error:#}"), "rt-check did not read");
                    }
                }
            }
        }
        Ok(Frame::Presented)
    }

    /// Rebuilds the swap chain and the render pass for a new window size, or
    /// for a surface that went out of date. Called from `draw`, never
    /// recursively.
    fn rebuild(&mut self, size: (u32, u32), why: &'static str) -> Result<()> {
        unsafe { self.device.device_wait_idle()? };
        if self.pipeline != vk::Pipeline::null() {
            unsafe { self.device.destroy_pipeline(self.pipeline, None) };
            self.pipeline = vk::Pipeline::null();
        }
        self.destroy_swapchain();
        unsafe { self.device.destroy_render_pass(self.render_pass, None) };
        self.render_pass = vk::RenderPass::null();

        let built = unsafe {
            build_swapchain(
                &self.device,
                &self.swapchain_loader,
                &self.surface_loader,
                self.physical,
                self.surface,
                size,
            )
        }?;

        // The command buffers are one per image and indexed by the acquired
        // image, so a swap chain of a different length needs a new set.
        unsafe {
            self.device
                .reset_command_pool(self.command_pool, vk::CommandPoolResetFlags::empty())?;
        }
        self.commands = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(built.framebuffers.len() as u32),
            )
        }?;
        while self.render_finished.len() < built.views.len() {
            self.render_finished.push(unsafe {
                self.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?
            });
        }

        let state = State::screen(built.format);
        self.pipeline = unsafe {
            create_pipeline(
                &self.device,
                built.render_pass,
                self.layouts.pipeline,
                &self.shaders,
                self.pipeline_cache,
                &state,
            )?
        };
        // The offscreen pass and the textured draw are a function of the
        // window's size, so a rebuilt swap chain gets both again rather than
        // a stale framebuffer.
        if let Some(mut offscreen) = self.offscreen.take() {
            unsafe { offscreen.destroy(&self.device) };
        }
        if let Some(mut overlay) = self.overlay.take() {
            unsafe { overlay.destroy(&self.device) };
        }
        self.destroy_titles();
        let (offscreen, overlay) = unsafe {
            build_extras(
                &self.device,
                &self.memory,
                self.queue_family,
                self.queue,
                &built,
                self.pipeline_cache,
                &self.plan,
                self.uniform,
            )
        };
        self.offscreen = offscreen;
        self.overlay = overlay;
        self.swapchain = built.swapchain;
        self.render_pass = built.render_pass;
        self.extent = built.extent;
        self.format = built.format;
        self.views = built.views;
        self.framebuffers = built.framebuffers;
        self.images = built.images;
        tracing::info!(
            why,
            extent = format_args!("{}x{}", self.extent.width, self.extent.height),
            "swap chain rebuilt"
        );
        Ok(())
    }

    /// Writes this frame's tint. The buffer is host-visible and coherent, so
    /// a copy is the whole upload; the fence above has already waited for the
    /// frame that read it last.
    fn write_uniform(&mut self) {
        let t = self.frames as f32 * 0.02;
        let tint = [
            0.55 + 0.45 * t.sin(),
            0.35 + 0.25 * (t * 1.3).cos(),
            0.85,
            1.0,
        ];
        let bits = [
            tint[0].to_bits(),
            tint[1].to_bits(),
            tint[2].to_bits(),
            tint[3].to_bits(),
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(bits.as_ptr().cast::<u8>(), self.uniform_mapped, 16);
        }
    }

    fn report(&mut self) {
        let now = Instant::now();
        if now.duration_since(self.last_report).as_secs_f64() < 5.0 {
            return;
        }
        let fps = self.frames as f64 / now.duration_since(self.started).as_secs_f64();
        let (offered, taken, waiting) = crate::bridge::frame_counts();
        tracing::info!(
            frames = self.frames,
            fps = format_args!("{fps:.1}"),
            extent = format_args!("{}x{}", self.extent.width, self.extent.height),
            queue = self.queue_family,
            lists = offered,
            ran = taken,
            waiting,
            takes = crate::bridge::TAKES.load(std::sync::atomic::Ordering::Relaxed),
            got = crate::bridge::GOT.load(std::sync::atomic::Ordering::Relaxed),
            "presenting"
        );
        // The chain-region probe: a module built by `probe.py` leaves the eight
        // chain addresses of a draw in the window's first words. One line per
        // distinct set, eight at most, so what a draw's chains span is a
        // measurement instead of an assumption about the region.
        // Phase 0 of the console-memory plan: is our reader's contract broken in
        // general, or only for the addresses a shader computes? Every address
        // this asks for is one the commit table already names -- memory we know
        // is real -- so a reader that fails here fails on the easy case, and one
        // that succeeds here puts the computed addresses outside the mapping.
        // Two paths: the host's own dereference (only where the process's maps
        // say the page is there, so a wrong assumption is a `no` and not a
        // fault) and the loader's `read_guest`.
        if std::env::var_os("VICTORY_READ_PROBE").is_some() {
            static DONE: AtomicU64 = AtomicU64::new(0);
            // Fired once, and only once there is something to read: the first
            // report lands before the title has committed a resource, and a
            // summary over an empty table says nothing about the reader.
            if !self.tables.resources.is_empty() && DONE.fetch_add(1, Ordering::Relaxed) == 0 {
                let mapped = process_mappings(false);
                let in_map = |at: u64| {
                    mapped.iter().any(|(low, high)| at >= *low && at < *high)
                };
                let mut commit_ok = 0u32;
                let mut commit_fail = 0u32;
                let mut said = 0u32;
                let mut entries: Vec<(u64, u64)> = self
                    .tables
                    .resources
                    .values()
                    .map(|entry| (entry.address, entry.bytes))
                    .filter(|(address, _)| *address != 0)
                    .collect();
                entries.sort_unstable();
                entries.dedup();
                let mut check = |address: u64, bytes: u64, said: &mut u32| -> bool {
                    let expected = bytes.clamp(1, 16) as usize;
                    let mut buf = [0u8; 16];
                    let loader = crate::bridge::read_guest(address, &mut buf[..expected]);
                    let present = in_map(address);
                    let mut direct = [0u8; 16];
                    if present {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                address as *const u8,
                                direct.as_mut_ptr(),
                                expected,
                            )
                        };
                    }
                    if *said < 8 {
                        *said += 1;
                        tracing::warn!(
                            addr = format_args!("0x{address:x}"),
                            via = "host",
                            got = if present { expected } else { 0 },
                            expected,
                            ok = present,
                            "read-guest"
                        );
                        tracing::warn!(
                            addr = format_args!("0x{address:x}"),
                            via = "loader",
                            got = if loader { expected } else { 0 },
                            expected,
                            ok = loader,
                            "read-guest"
                        );
                    }
                    loader
                };
                for (address, bytes) in entries.iter().take(64) {
                    if check(*address, *bytes, &mut said) {
                        commit_ok += 1;
                    } else {
                        commit_fail += 1;
                    }
                }
                let slot72 = self
                    .census
                    .slots
                    .get(&72)
                    .map(|(_, argument)| *argument)
                    .unwrap_or(0);
                let mut slot_ok = false;
                if slot72 != 0 {
                    slot_ok = check(slot72, 16, &mut said);
                }
                tracing::warn!(
                    commit = %format!("ok:{commit_ok}/fail:{commit_fail}"),
                    slot72 = if slot72 == 0 { "absent".to_string() } else if slot_ok { "ok".to_string() } else { "fail".to_string() },
                    slot72_arg = format_args!("0x{slot72:x}"),
                    mapped = mapped.len(),
                    "read-guest commit summary"
                );
            }
        }
        if std::env::var_os("VICTORY_CHAIN_PROBE").is_some()
            && let Some(executor) = self.executor.as_mut()
            && let Some(addresses) = unsafe { executor.chain_probe(&self.device) }
        {
            static SAID: AtomicU64 = AtomicU64::new(0);
            static LAST: AtomicU64 = AtomicU64::new(0);
            let mut key = 0u64;
            for address in addresses {
                key = key.rotate_left(7) ^ address;
            }
            if LAST.swap(key, Ordering::Relaxed) != key
                && SAID.fetch_add(1, Ordering::Relaxed) < 8
            {
                let (mut low, mut high) = (u64::MAX, 0u64);
                let mut list = String::new();
                for address in addresses.iter().filter(|address| **address != 0) {
                    low = low.min(*address);
                    high = high.max(*address);
                    if !list.is_empty() {
                        list.push(',');
                    }
                    list.push_str(&format!("0x{address:x}"));
                }
                let span = high.wrapping_sub(low);
                let region = if low != u64::MAX && (low & !0xFFFF) == (high & !0xFFFF) {
                    format!("0x{:x}", low & !0xFFFFu64)
                } else {
                    "split".to_string()
                };
                tracing::warn!(
                    addrs = %list,
                    span = format_args!("0x{span:x}"),
                    region = %region,
                    "chain-region"
                );
            }
        }
        // The candidate slots, resolved once against the commit table: the
        // argument a call carried, and the resource it lands inside. A pointer
        // the table cannot name may still be a structure whose first qword
        // names a buffer, so the hot one is read from guest memory and printed.
        {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.load(Ordering::Relaxed) < 3 {
                SAID.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    seen = self.census.slots.len(),
                    candidates = self.census.slots.iter()
                        .filter(|(slot, (count, _))| **slot >= 64 || **slot == 44)
                        .count(),
                    "slot-census-seen"
                );
                let named: [u32; 7] = [44, 71, 72, 74, 75, 126, 139];
                let mut candidates: Vec<(u32, u64, u64)> = self
                    .census
                    .slots
                    .iter()
                    .filter(|(slot, (count, _))| named.contains(*slot) || (**slot >= 64 && *count >= 3000))
                    .map(|(slot, (count, argument))| (*slot, *count, *argument))
                    .collect();
                candidates.sort_by(|a, b| a.0.cmp(&b.0));
                let resources = crate::bridge::resources().lock().unwrap();
                for (slot, count, argument) in candidates {
                    let found = if argument == 0 {
                        None
                    } else {
                        victory_gpu::vulkan::frame::containing(&resources, argument)
                    };
                    let (start, size, kind) = match found {
                        Some(resource) => (
                            format_args!("0x{:x}", resource.address),
                            resource.bytes,
                            u32::from_le_bytes([
                                resource.description[0],
                                resource.description[1],
                                resource.description[2],
                                resource.description[3],
                            ]),
                        ),
                        None => (format_args!("-"), 0, 0),
                    };
                    let mut bytes = [0u8; 32];
                    let readable = slot == 72
                        && found.is_none()
                        && crate::bridge::read_guest(argument, &mut bytes);
                    tracing::warn!(
                        slot,
                        count,
                        argument = format_args!("0x{argument:x}"),
                        resource = %if found.is_some() { format!("0x{start}") } else { "none".to_string() },
                        start = %start,
                        size,
                        kind,
                        bytes = %if readable {
                            bytes.iter().map(|byte| format!("{byte:02x}")).collect::<String>()
                        } else {
                            String::new()
                        },
                        "slot-candidate"
                    );
                }
                drop(resources);
            }
        }
        // The whole run, exactly, once every five seconds: lists by shape, the
        // draws they recorded, the draws this host issued, and one counter for
        // every guard that stopped a draw. The per-frame line above samples one
        // frame in sixty; these close against `got`.
        let uav = victory_gpu::vulkan::frame::uav_census();
        let writers = victory_gpu::vulkan::frame::writer_census();
        victory_gpu::vulkan::frame::report_writer_pages();
        victory_gpu::vulkan::frame::report_heap_pages();
        victory_gpu::vulkan::frame::report_console_pages();
        victory_gpu::vulkan::frame::dump_console_pages(&|at, out| crate::bridge::read_guest(at, out));
        victory_gpu::vulkan::frame::report_console_page_words(&|at, out| crate::bridge::read_guest(at, out));
        tracing::info!(
            lists = self.census.lists,
            empty = self.census.lists_empty,
            targetless = self.census.lists_targetless,
            with_draws = self.census.lists_with_draws,
            errored = self.census.lists_errored,
            commands = self.census.commands,
            recorded = self.census.draws_recorded,
            issued = self.census.draws_issued,
            // The frame's two draws told apart by their own data: the vertex-fed
            // draw whose first vertex carries 0xFFFFFFFF, and everything else. A
            // frame with tens of thousands of issued draws and no white half is a
            // contradiction the two lines above it cannot see.
            bound_differs = self.census.bound_differs,
            white = %self.census.white.text(),
            other = %self.census.other.text(),
            no_state = self.census.no_state,
            no_pipeline = self.census.no_pipeline,
            // A replaced refusal is never again a healthy zero: the states standing in for a refused program, and the
            // draws they painted, print beside `no_pipeline=`.
            stand_in_states = victory_gpu::vulkan::frame::stand_in_census().0,
            stand_in_draws = victory_gpu::vulkan::frame::stand_in_census().1,
            writers_measured = writers.0,
            writers_in_range = writers.1,
            writers_in_range_bytes = writers.2,
            writers_in_range_replayed = writers.3,
            writers_in_range_first = format_args!("0x{:x}", writers.4),
            states_with_uav = uav.0,
            draws_with_uav = uav.1,
            uav_unreadable = uav.2,
            no_target = self.census.no_target,
            zero = self.census.zero_count,
            // A draw skipped because a vertex buffer would not upload: counted apart from `zero` so a list that ran
            // and a draw that could not are never the same number.
            upload_failed = self.census.upload_failed,
            cleared = self.census.cleared_by_host,
            title_clears = self.census.cleared_by_title,
            target_snapshot = self.census.targets_snapshotted,
            target_unsnapped = self.census.targets_unsnapped,
            target_pointer_differs = self.census.targets_pointer_differs,
            depth_classes = format_args!(
                "bindable:{} wrong_kind:{} unrecorded:{} unreadable:{}",
                self.census.depth_bindable,
                self.census.depth_wrong_kind,
                self.census.depth_unrecorded,
                self.census.depth_unreadable
            ),
            skips = %self.census.skips_text(),
            states = %self.census.states_text(),
            failed = %self.census.failed_text(),
            cmd_shape = format_args!("{:?}", self.census.by_commands),
            slots = %self.census.slots_text(),
            // The three slots that write the console's user data, counted for the whole run and for
            // every list: "the title writes them and we lose them" and "the title writes them nowhere"
            // are different findings, and only this number separates them without a cap.
            painter_indices = format_args!(
                "reads:{} index1:{} index2:{}",
                victory_gpu::vulkan::frame::painter_index_counts().0,
                victory_gpu::vulkan::frame::painter_index_counts().1,
                victory_gpu::vulkan::frame::painter_index_counts().2
            ),
            window_indices = format_args!(
                "computed:{} distinct:{}",
                victory_gpu::vulkan::frame::window_srv_indices().0,
                victory_gpu::vulkan::frame::window_srv_indices().1
            ),
            // The three root-descriptor setters, counted where every record passes: records, the ones
            // carrying an address, the distinct addresses, and the last one named.
            root_srvs = format_args!(
                "{}",
                ["cbv42", "srv44", "uav46"]
                    .iter()
                    .zip(victory_gpu::vulkan::frame::root_descriptor_counts().iter())
                    .map(|(name, (records, stored, distinct, last))| format!(
                        "{name}:records={records}:stored={stored}:distinct_addresses={distinct}:last=0x{last:x}"
                    ))
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
            root_descriptors_applied = "unknown",
            // Slots ranked by float-shaped argument words: the shape a name table cannot hide.
            arg_floats = format_args!(
                "{}",
                victory_gpu::vulkan::frame::arg_shape_rows(8)
                    .iter()
                    .map(|(slot, records, floats, small, sample)| format!(
                        "slot{slot}:rec{records}:floats{floats}:ints{small}:sample=0x{:x},0x{:x},0x{:x},0x{:x}",
                        sample[0], sample[1], sample[2], sample[3]
                    ))
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
            // Two instruments, compared rather than trusted: the census counts executed commands
            // carrying a slot, this counts the records the lists themselves carried.
            root_api_scan = format_args!(
                "rec=38:{} 40:{} 42:{} census=38:{} 40:{} 42:{} agree={}",
                victory_gpu::vulkan::frame::root_api_records().0,
                victory_gpu::vulkan::frame::root_api_records().1,
                victory_gpu::vulkan::frame::root_api_records().2,
                self.census.slots.get(&38).map(|(count, _)| *count).unwrap_or(0),
                self.census.slots.get(&40).map(|(count, _)| *count).unwrap_or(0),
                self.census.slots.get(&42).map(|(count, _)| *count).unwrap_or(0),
                if (victory_gpu::vulkan::frame::root_api_records().0 == u64::from(self.census.slots.get(&38).map(|(count, _)| *count).unwrap_or(0)))
                    && (victory_gpu::vulkan::frame::root_api_records().1 == u64::from(self.census.slots.get(&40).map(|(count, _)| *count).unwrap_or(0)))
                    && (victory_gpu::vulkan::frame::root_api_records().2 == u64::from(self.census.slots.get(&42).map(|(count, _)| *count).unwrap_or(0)))
                {
                    "yes"
                } else {
                    "no"
                }
            ),
            root_write_slots = format_args!(
                "38:{} 40:{} 42:{}",
                self.census.slots.get(&38).map(|(count, _)| *count).unwrap_or(0),
                self.census.slots.get(&40).map(|(count, _)| *count).unwrap_or(0),
                self.census.slots.get(&42).map(|(count, _)| *count).unwrap_or(0),
            ),
            // What the title was doing when it stopped: the last method it called, the highest method index it ever
            // reached, and where in the run each last moved.
            title_last_slot = self.census.last_slot,
            title_last_at_lists = self.census.last_slot_at_lists,
            title_highest_slot = self.census.highest_slot,
            title_highest_at_lists = self.census.highest_slot_at_lists,
            draw_shape = format_args!("{:?}", self.census.by_draws),
            presented_ends = format_args!(
                "draw:{} clear:{} absent:{}",
                self.census.presented_ends_in_draw,
                self.census.presented_ends_in_clear,
                self.census.presented_absent
            ),
            presented_draws = self.census.presented_draws,
            deferred_clears = self.census.deferred_clears,
            batches_cut = self.census.batches_cut,
            // The walk's own account: how many distinct regions the console's
            // window has stood in this run, and how many hops it took. One
            // region means the title reads a single window and the copy is
            // simple; dozens means the copy needs a cache.
            window_regions = self.window.visited.len(),
            window_hops = self.window.hops,
            window_pages = self.window.seen.len(),
            targets = %self.census.targets_text(),
            // Which table the command lists here were given: the marked edition
            // moves the bottom-of-pipe writes to 71/72 and ResetX to 139, and two
            // threads spent an evening reasoning from different editions because
            // the only line that said so was at a level this rig does not print.
            table_edition = if victory_gpu::device::newer() { "marked" } else { "unmarked" },
            slot71 = if victory_gpu::device::newer() { "write32" } else { "wait_value" },
            slot72 = if victory_gpu::device::newer() { "write64" } else { "wait_value64" },
            // The console's own writes, recorded and never performed: non-zero beside every candidate page reading
            // zero is the fault named, not inferred.
            write_drops = victory_gpu::vulkan::frame::writes_dropped(),
            write_replayed = victory_gpu::vulkan::frame::writes_replayed(),
            // The pages those writes landed on: the walk takes them as table candidates, and a page count of 0
            // beside a non-zero replay count would be the registry failing rather than the console writing nowhere.
            console_pages = victory_gpu::vulkan::frame::console_pages(),
            console_writes = victory_gpu::vulkan::frame::console_writes(),
            shown = format_args!(
                "presented:{} fallback:{} none:{} nopresent:{} noimage:{} stale:{}",
                self.census.shown_presented, self.census.shown_fallback, self.census.shown_none,
                self.census.shown_nopresent, self.census.shown_noimage, self.census.shown_stale
            ),
            "the draw census"
        );
        if let Some(executor) = self.executor.as_ref() {
            executor.report_draw_shapes();
            executor.report_stand_ins();
            victory_gpu::vulkan::frame::report_refused_states();
        }
        self.last_report = now;
    }

    /// `VICTORY_CREATE_CENSUS=1`: the three counts a window needs to say whether the title's whole work list ran —
    /// the lists, the states, and the bytes in the image allocations themselves. `at` names the moment, because the
    /// same print at `frame` and at `end` is two measurements.
    fn census_extra(&self, at: &'static str) {
        if !victory_gpu::vulkan::frame::create_census() {
            return;
        }
        tracing::warn!(at, counts = %lists_census(), "create-list-census: every list the drain was handed, and what became of it");
        tracing::warn!(
            at,
            cut = self.census.batches_cut,
            reasons = %cut_census(),
            "cut-reason: every batch this drain held for the next frame, by the reason it was cut"
        );
        tracing::warn!(
            at,
            cut = self.census.batches_cut,
            presented = LIST_PRESENT.load(std::sync::atomic::Ordering::Relaxed),
            executed = LIST_EXECUTED.load(std::sync::atomic::Ordering::Relaxed),
            "cut-total: batches held, lists presented, lists run — cut is a share, not a whole"
        );
        {
            // Every state this host built, with the draws it issued: a state that is present and never draws
            // has to appear here with a zero, because absence from a census is not a count.
            let drawn: std::collections::HashMap<u64, u32> = self
                .executor
                .as_ref()
                .map(|executor| {
                    let mut sums: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
                    for ((state, _), draws) in executor.draws_by_state_target() {
                        *sums.entry(*state).or_insert(0) += *draws;
                    }
                    sums
                })
                .unwrap_or_default();
            let mut rows: Vec<u64> = self.tables.pipelines.keys().copied().collect();
            rows.sort();
            for state in rows.iter().take(64) {
                let draws = drawn.get(state).copied().unwrap_or(0);
                let module = self
                    .tables
                    .pipelines
                    .get(state)
                    .and_then(|block| crate::baked::identity(&block.bytes))
                    .map(|(stage, words, entry)| format!("{:?}:{}:{}", stage, words.len(), entry))
                    .unwrap_or_else(|| "unknown".to_owned());
                let identity = self
                    .tables
                    .pipelines
                    .get(state)
                    .and_then(|block| crate::baked::identity(&block.bytes))
                    .map(|(_, words, _)| module_identity(&words))
                    .unwrap_or_else(|| "unknown".to_owned());
                tracing::warn!(
                    at,
                    identity = %identity,
                    address = format_args!("0x{state:x}"),
                    module = %module,
                    built = "yes",
                    draws,
                    never_started = if draws == 0 { "yes" } else { "no" },
                    "state-draws: one state this host built, and whether it ever drew"
                );
            }
        }
        let drawn: std::collections::HashSet<u64> = self
            .executor
            .as_ref()
            .map(|executor| {
                executor
                    .draws_by_state_target()
                    .keys()
                    .map(|(state, _)| *state)
                    .collect()
            })
            .unwrap_or_default();
        let never: Vec<u64> = self
            .tables
            .pipelines
            .keys()
            .filter(|state| !drawn.contains(state))
            .copied()
            .collect();
        tracing::warn!(
            at,
            built = self.tables.pipelines.len(),
            executed = drawn.len(),
            never_written = never.len(),
            "state-exec: the states this host built, the states that drew, and the states that never wrote a target"
        );
        for state in never.iter().take(16) {
            let block = self.tables.pipelines.get(state).map(|block| &block.bytes);
            let module = block.and_then(|bytes| crate::baked::identity(bytes));
            tracing::warn!(
                at,
                state = format_args!("0x{state:x}"),
                bytes = block.map(|bytes| bytes.len()).unwrap_or(0),
                module = %module
                    .map(|(stage, words, entry)| format!("{:?} words={} entry={}", stage, words.len(), entry))
                    .unwrap_or_else(|| "unknown".to_owned()),
                "state-exec: a state the title built that this host never saw write a target"
            );
        }
        let mut sampled = 0u64;
        for (handle, entry) in self.tables.resources.iter() {
            if entry.dimension() != 3 || entry.address == 0 {
                continue;
            }
            if sampled >= 8 {
                break;
            }
            sampled += 1;
            let span = entry.bytes.min(4096) as usize;
            let mut bytes = vec![0u8; span.max(4)];
            let readable = crate::bridge::read_guest(entry.address, &mut bytes);
            let nonzero = bytes
                .chunks_exact(4)
                .filter(|word| word.iter().any(|byte| *byte != 0))
                .count();
            let word = |at: usize| {
                if at + 4 <= bytes.len() {
                    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
                } else {
                    0
                }
            };
            tracing::warn!(
                at,
                resource = format_args!("0x{handle:x}"),
                va = format_args!("0x{:x}", entry.address),
                bytes = entry.bytes,
                extent = format!("{}x{}", entry.width(), entry.height()),
                format = entry.format(),
                span,
                readable,
                nonzero_dwords = nonzero,
                first4 = format_args!(
                    "0x{:08x},0x{:08x},0x{:08x},0x{:08x}",
                    word(0), word(4), word(8), word(0xc)
                ),
                "heap-sample: the bytes in an image allocation this host holds, bounded to its first page"
            );
        }
        if sampled == 0 {
            tracing::warn!(at, sampled, "heap-sample: no texture resource with an address is in the table");
        }
    }

    /// Destroys the swap chain and everything owned through it, leaving the
    /// device and the command pool alone.
    /// Destroys the overlays, which are built against the render pass.
    fn destroy_titles(&mut self) {
        for (_, mut overlay) in self.titles.drain() {
            unsafe { overlay.destroy(&self.device) };
        }
        self.title_view = None;
    }

    fn destroy_swapchain(&mut self) {
        unsafe {
            for framebuffer in self.framebuffers.drain(..) {
                self.device.destroy_framebuffer(framebuffer, None);
            }
            for view in self.views.drain(..) {
                self.device.destroy_image_view(view, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_loader.destroy_swapchain(self.swapchain, None);
                self.swapchain = vk::SwapchainKHR::null();
            }
        }
    }
}

/// Every list the drain was handed, and what became of it: run, refused, or skipped for a reason the executor
/// names. A frame that takes lists and runs none is a different defect from a frame the title never offered.
static LIST_PRESENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIST_EXECUTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIST_REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIST_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIST_HELD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SKIP_WHYS: std::sync::Mutex<Vec<(String, u64)>> = std::sync::Mutex::new(Vec::new());

fn note_skip_why(why: &str) {
    if let Ok(mut held) = SKIP_WHYS.lock() {
        match held.iter_mut().find(|(seen, _)| seen == why) {
            Some((_, count)) => *count += 1,
            None => {
                if held.len() < 32 {
                    held.push((why.to_owned(), 1));
                }
            }
        }
    }
}

fn lists_census() -> String {
    let reasons: String = SKIP_WHYS
        .lock()
        .map(|held| {
            held
                .iter()
                .map(|(why, count)| format!("{}:{}", why.replace(" ", "_"), count))
                .collect::<Vec<_>>()
                .join(",")
        })
        .unwrap_or_default();
    format!(
        "present={} executed={} refused={} skipped={} held={} reasons={}",
        LIST_PRESENT.load(std::sync::atomic::Ordering::Relaxed),
        LIST_EXECUTED.load(std::sync::atomic::Ordering::Relaxed),
        LIST_REFUSED.load(std::sync::atomic::Ordering::Relaxed),
        LIST_SKIPPED.load(std::sync::atomic::Ordering::Relaxed),
        LIST_HELD.load(std::sync::atomic::Ordering::Relaxed),
        if reasons.is_empty() { "none" } else { reasons.as_str() }
    )
}

/// Every batch this drain cut, by the reason it was cut: a cut list is held for the next drain, and 1 306 of
/// them in one window is a number that needs a cause beside it, not a total.
static CUT_WHYS: std::sync::Mutex<Vec<(String, u64)>> = std::sync::Mutex::new(Vec::new());

fn note_cut_why(why: &str) {
    if let Ok(mut held) = CUT_WHYS.lock() {
        match held.iter_mut().find(|(seen, _)| seen == why) {
            Some((_, count)) => *count += 1,
            None => {
                if held.len() < 32 {
                    held.push((why.to_owned(), 1));
                }
            }
        }
    }
}

/// A module's identity across windows: the fnv digest of its own words, written here as well as in the frame
/// crate so a census can key on it without an address.
fn module_identity(words: &[u32]) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for word in words {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    format!("fnv:{:016x}", hash)
}

fn cut_census() -> String {
    CUT_WHYS
        .lock()
        .ok()
        .map(|held| {
            let mut rows = held.clone();
            rows.sort_by(|a, b| b.1.cmp(&a.1));
            rows
                .iter()
                .map(|(why, count)| format!("{}:{}", why, count))
                .collect::<Vec<_>>()
                .join(",")
        })
        .map(|text| if text.is_empty() { "none".to_owned() } else { text })
        .unwrap_or_else(|| "none".to_owned())
}

impl Drop for Renderer {
    fn drop(&mut self) {
        // The record census at the only moment that is the whole run: every record replayed and every index
        // this host had no arm for, exact. Printed here so a window that ends early still has its last word.
        victory_gpu::vulkan::frame::print_record_census(frame_id(), "end");
        self.census_extra("end");
        if std::env::var_os("VICTORY_CREATE_CENSUS").is_some() {
            tracing::warn!(
                at = "end",
                total = self.tables.resources.len(),
                pipelines = self.tables.pipelines.len(),
                "create-census: the resource records this host holds at the end of the run; total is the true count"
            );
        }
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(cache) = self.pipeline_cache.take() {
                save_pipeline_cache(&self.device, cache, &self.cache_path);
                self.device.destroy_pipeline_cache(cache, None);
            }
            if self.pipeline != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.pipeline, None);
            }
            self.destroy_swapchain();
            self.device.destroy_fence(self.in_flight, None);
            for semaphore in self.render_finished.drain(..) {
                self.device.destroy_semaphore(semaphore, None);
            }
            self.device.destroy_semaphore(self.image_available, None);
            self.device.destroy_command_pool(self.command_pool, None);
            if let Some(mut offscreen) = self.offscreen.take() {
                offscreen.destroy(&self.device);
            }
            if let Some(mut overlay) = self.overlay.take() {
                overlay.destroy(&self.device);
            }
            self.layouts.destroy(&self.device);
            self.device.destroy_descriptor_pool(self.descriptor_pool, None);
            self.shaders.destroy(&self.device);
            self.device.unmap_memory(self.uniform_memory);
            self.device.destroy_buffer(self.uniform, None);
            self.device.free_memory(self.uniform_memory, None);
            if self.render_pass != vk::RenderPass::null() {
                self.device.destroy_render_pass(self.render_pass, None);
            }
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
        // The entry point keeps its handles alive; nothing to destroy for it,
        // but it must not drop before the instance does.
        let _ = &self.entry;
    }
}

/// A swap chain and the render pass that matches its format, which is why the
/// two are built together: a render pass whose attachment format does not
/// match the image is a validation error and an invisible frame on Adreno.
struct Built {
    swapchain: vk::SwapchainKHR,
    format: vk::Format,
    render_pass: vk::RenderPass,
    extent: vk::Extent2D,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
}

fn create_instance(entry: &ash::Entry) -> Result<ash::Instance> {
    let extensions = [
        khr::surface::NAME.as_ptr(),
        khr::android_surface::NAME.as_ptr(),
    ];
    let app = vk::ApplicationInfo::default()
        .application_name(c"victory")
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(c"victory-android")
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(API);
    let create = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .enabled_extension_names(&extensions);
    let instance =
        unsafe { entry.create_instance(&create, None) }.context("creating the Vulkan instance")?;
    tracing::info!(
        api = format_args!(
            "{}.{}.{}",
            vk::api_version_major(API),
            vk::api_version_minor(API),
            vk::api_version_patch(API)
        ),
        "Vulkan instance"
    );
    Ok(instance)
}

/// The surface wraps the activity's `ANativeWindow`. Vulkan keeps its own
/// reference, so the window need not outlive this call.
unsafe fn create_surface(
    entry: &ash::Entry,
    instance: &ash::Instance,
    window: &NativeWindow,
) -> Result<vk::SurfaceKHR> {
    let loader = khr::android_surface::Instance::new(entry, instance);
    let create =
        vk::AndroidSurfaceCreateInfoKHR::default().window(window.ptr().as_ptr().cast());
    unsafe { loader.create_android_surface(&create, None) }
        .context("creating the Android surface")
}

/// Picks the adapter. There is one interesting GPU on a phone, but which one
/// the driver hands out first differs between OEM builds, so the choice is
/// explicit and logged: a Snapdragon 8 Elite must land on its Adreno, not on a
/// software device.
fn pick_device(
    instance: &ash::Instance,
    surface_loader: &khr::surface::Instance,
    surface: vk::SurfaceKHR,
) -> Result<(vk::PhysicalDevice, u32)> {
    let devices =
        unsafe { instance.enumerate_physical_devices() }.context("enumerating physical devices")?;
    if devices.is_empty() {
        bail!("no Vulkan physical device: the driver or the APK's ABI is missing");
    }

    let mut best: Option<(vk::PhysicalDevice, u32, i32)> = None;
    for device in devices {
        let props = unsafe { instance.get_physical_device_properties(device) };
        let name = cstr_name(&props.device_name);
        let families = unsafe { instance.get_physical_device_queue_family_properties(device) };
        let queue = families.iter().enumerate().find_map(|(i, family)| {
            let i = i as u32;
            let graphics = family.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let present =
                unsafe { surface_loader.get_physical_device_surface_support(device, i, surface) }
                    .unwrap_or(false);
            (graphics && present).then_some(i)
        });
        let Some(queue) = queue else {
            tracing::info!(device = %name, "skipping: no graphics and present queue");
            continue;
        };

        // Discrete first, integrated next, and a bonus for the vendors whose
        // drivers actually ship in phones; that keeps lavapipe or a debug
        // driver from winning on a developer machine.
        let mut score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 300,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 200,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 100,
            _ => 0,
        };
        if matches!(props.vendor_id, 0x5143 | 0x13B5 | 0x1010) {
            score += 50;
        }
        tracing::info!(
            device = %name,
            vendor = vendor_name(props.vendor_id),
            vendor_id = format_args!("{:#06x}", props.vendor_id),
            device_id = format_args!("{:#06x}", props.device_id),
            kind = ?props.device_type,
            api = %api_version(props.api_version),
            driver = %driver_version(props.driver_version),
            "Vulkan device"
        );
        if best.is_none_or(|(_, _, s)| score > s) {
            best = Some((device, queue, score));
        }
    }

    let Some((device, family, _)) = best else {
        bail!("no Vulkan device can both draw and present");
    };
    log_limits(instance, device);
    Ok((device, family))
}

/// The numbers the shader translator has to respect. `victory-shader` lowers
/// console code with a host wave size baked in; the desktop default is 64, and
/// on Adreno it is whatever this reports.
fn log_limits(instance: &ash::Instance, device: vk::PhysicalDevice) {
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut size_control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    // `push_next` takes and returns the struct by value: dropping its result
    // (as `let _ =` does) throws the whole chain away.
    let mut props = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut subgroup)
        .push_next(&mut size_control);
    unsafe {
        instance.get_physical_device_properties2(device, &mut props);
    }
    // The chain borrows both structures mutably, and `props` is not touched
    // again, which is what makes their filled-in fields readable below.
    let limits = props.properties.limits;
    // Adreno leaves `subgroupSize` zero in the core struct and reports the
    // range through `VK_EXT_subgroup_size_control`; use whichever is filled.
    let lanes = if subgroup.subgroup_size > 0 {
        subgroup.subgroup_size
    } else {
        size_control.max_subgroup_size
    };
    tracing::info!(
        subgroup_size = subgroup.subgroup_size,
        max_subgroup_size = size_control.max_subgroup_size,
        lanes,
        max_push_constants = limits.max_push_constants_size,
        max_storage_buffer_range = limits.max_storage_buffer_range,
        max_compute_invocations = limits.max_compute_work_group_invocations,
        max_compute_size_x = limits.max_compute_work_group_size[0],
        max_descriptor_sets = limits.max_bound_descriptor_sets,
        max_per_stage_sampled_images = limits.max_per_stage_descriptor_sampled_images,
        max_per_stage_samplers = limits.max_per_stage_descriptor_samplers,
        max_per_stage_uniform_buffers = limits.max_per_stage_descriptor_uniform_buffers,
        max_per_stage_storage_buffers = limits.max_per_stage_descriptor_storage_buffers,
        max_set_sampled_images = limits.max_descriptor_set_sampled_images,
        max_set_samplers = limits.max_descriptor_set_samplers,
        // The bindless heap is one runtime array of constant buffers, and these
        // two are what a layout that names its length has to fit inside.
        max_set_uniform_buffers = limits.max_descriptor_set_uniform_buffers,
        "Vulkan limits"
    );
    if lanes > 0 {
        victory_shader::emit::set_host_max_wave(lanes);
    } else {
        tracing::warn!("no subgroup size reported: keeping the translator's default wave");
    }
}

unsafe fn create_device(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    family: u32,
) -> Result<(ash::Device, Features)> {
    // `dxil-spirv` gives a vertex shader `gl_VertexIndex` and, with it, the
    // `DrawParameters` capability, which Vulkan only allows when the device
    // says it supports it. It is optional in 1.1 and Adreno does support it,
    // so ask and enable rather than assume; a device without it falls back to
    // the WGSL transcription.
    let mut query = vk::PhysicalDeviceShaderDrawParametersFeatures::default();
    // The consoles' own shaders reach memory through physical storage buffers:
    // the SPIR-V the bake emits for them declares `PhysicalStorageBufferAddresses`
    // and an `OpMemoryModel` of `PhysicalStorageBuffer64`. A device without that
    // feature enabled does not report a missing capability at pipeline creation,
    // it fails the pipeline with "unknown error", so a host that never asks for it
    // reports every one of the title's shaders as unbuildable. Ask, enable, and
    // say so when the device does not offer it.
    let mut addresses = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
    // Some drivers fill only the core-1.2 form and leave the extension struct's
    // field false, so both are asked and either is believed.
    let mut core = vk::PhysicalDeviceVulkan12Features::default();
    // One chain per struct. `VkPhysicalDeviceBufferDeviceAddressFeatures` is the
    // promoted form of a Vulkan 1.2 feature, and a chain holding both it and
    // `VkPhysicalDeviceVulkan12Features` is invalid usage that this driver answers by
    // filling neither - which read as "the extension is advertised and the feature is
    // absent" on a device that has it. Asked separately, either answer is believed.
    unsafe {
        let mut queried = vk::PhysicalDeviceFeatures2::default().push_next(&mut query);
        instance.get_physical_device_features2(physical, &mut queried);
    }
    unsafe {
        let mut queried = vk::PhysicalDeviceFeatures2::default().push_next(&mut addresses);
        instance.get_physical_device_features2(physical, &mut queried);
    }
    unsafe {
        let mut queried = vk::PhysicalDeviceFeatures2::default().push_next(&mut core);
        instance.get_physical_device_features2(physical, &mut queried);
    }
    let supported = unsafe { instance.enumerate_device_extension_properties(physical) }
        .unwrap_or_default();
    let has_addresses_extension = supported.iter().any(|extension| {
        // SAFETY: the driver wrote a NUL-terminated name into every property.
        let name = unsafe { std::ffi::CStr::from_ptr(extension.extension_name.as_ptr()) };
        name == khr::buffer_device_address::NAME
    });
    tracing::info!(
        extension_struct = addresses.buffer_device_address == vk::TRUE,
        core_1_2_struct = core.buffer_device_address == vk::TRUE,
        extension = has_addresses_extension,
        "what this device says about buffer device address"
    );
    // What this device says about ray tracing, by name, once at startup. The title loads
    // acceleration-structure content (bringup-state 47r), so whether the driver exposes the
    // extension at all is the difference between a bounded implementation and a hardware answer.
    // The feature bits are asked only when the extension exists: chaining a struct the driver
    // never declared is how a console host mistakes its own omission for a device refusal.
    let has_acceleration_structure = supported.iter().any(|extension| {
        // SAFETY: the driver wrote a NUL-terminated name into every property.
        let name = unsafe { std::ffi::CStr::from_ptr(extension.extension_name.as_ptr()) };
        name == vk::KHR_ACCELERATION_STRUCTURE_NAME
    });
    let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
    if has_acceleration_structure {
        let mut accel_query = vk::PhysicalDeviceFeatures2::default().push_next(&mut accel);
        unsafe { instance.get_physical_device_features2(physical, &mut accel_query) };
    }
    let mut names = Vec::new();
    // Every name the device advertises, once, and the three that would let this
    // host bind the guest's own pages instead of copying a window: the filtered
    // list below answers a question about ray tracing, this one about whether a
    // storage buffer can be guest memory.
    let mut every: Vec<String> = Vec::new();
    let mut external: Vec<String> = Vec::new();
    let mut external_memory_host = false;
    for extension in &supported {
        // SAFETY: the driver wrote a NUL-terminated name into every property.
        let name = unsafe { std::ffi::CStr::from_ptr(extension.extension_name.as_ptr()) };
        let name = name.to_string_lossy();
        for wanted in [
            "VK_EXT_external_memory_host",
            "VK_EXT_external_memory_dma_buf",
            "VK_ANDROID_external_memory_android_hardware_buffer",
            "VK_KHR_external_memory_fd",
            "VK_EXT_memory_budget",
        ] {
            if name == wanted {
                external.push(name.to_string());
            }
        }
        if name == "VK_EXT_external_memory_host" {
            external_memory_host = true;
        }
        if name.contains("acceleration_structure") || name.contains("ray_tracing")
            || name.contains("ray_query") || name.contains("deferred_host_operations")
            || name.contains("buffer_device_address") {
            names.push(name.to_string());
        }
        every.push(name.to_string());
    }
    // The alignment the import needs, asked only when the extension is there: a
    // struct the driver never declared must not be chained.
    let mut host_pointer = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut alignment = 0u64;
    if external_memory_host {
        let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut host_pointer);
        unsafe { instance.get_physical_device_properties2(physical, &mut query) };
        alignment = host_pointer.min_imported_host_pointer_alignment;
    }
    tracing::warn!(
        external_memory_host,
        external = ?external,
        min_import_alignment = format_args!("0x{alignment:x}"),
        advertised = every.len(),
        extensions = ?every,
        "every extension this device advertises"
    );
    tracing::info!(
        acceleration_structure = has_acceleration_structure,
        acceleration_structure_feature = accel.acceleration_structure == vk::TRUE,
        update_after_bind = accel.descriptor_binding_acceleration_structure_update_after_bind == vk::TRUE,
        ray_query = names.iter().any(|name| name.contains("ray_query")),
        ray_tracing_pipeline = names.iter().any(|name| name.contains("ray_tracing_pipeline")),
        deferred_host_operations = names.iter().any(|name| name.contains("deferred_host_operations")),
        buffer_device_address_extension = names.iter().any(|name| name.contains("buffer_device_address")),
        extensions = ?names,
        "what this device says about ray tracing"
    );
    let offered = addresses.buffer_device_address == vk::TRUE || core.buffer_device_address == vk::TRUE;
    // `VK_EXT_descriptor_indexing` (promoted into core 1.2) is what the wider console
    // corpus leans on far more than physical storage buffers: 5,599 of 8,027 translated
    // modules declare `RuntimeDescriptorArray` and 5,490 declare
    // `SampledImageArrayDynamicIndexing`. It fails the same way BDA did -- a pipeline
    // created against a capability the device was never asked to enable dies with "An
    // unknown error has occurred" and no hint which feature is missing -- so the same
    // triple `buffer device address` reports is reported here, and nothing is enabled.
    // Queried in its own chain rather than beside `Vulkan12Features`: the two aliased
    // structures in one chain is a validation error, and this way a driver that fills
    // only one of the two forms is visible instead of silent.
    // The bake's pixel modules declare `StorageUniform16` (16-bit values in storage buffers) and
    // subgroup capabilities; a module that declares one against a device that was never asked
    // for it fails pipeline creation with "unknown error" and no hint (bringup-state 45). The
    // 16-bit bits are features and are enabled below; the subgroup ones are properties that say
    // what the device can do, and are logged so a refusal can be read against them.
    let mut storage16 = vk::PhysicalDevice16BitStorageFeatures::default();
    let mut storage16_query = vk::PhysicalDeviceFeatures2::default().push_next(&mut storage16);
    unsafe { instance.get_physical_device_features2(physical, &mut storage16_query) };
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut subgroup_query = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
    unsafe { instance.get_physical_device_properties2(physical, &mut subgroup_query) };
    let mut indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default();
    let mut indexing_query = vk::PhysicalDeviceFeatures2::default().push_next(&mut indexing);
    unsafe { instance.get_physical_device_features2(physical, &mut indexing_query) };
    let has_indexing_extension = supported.iter().any(|extension| {
        // SAFETY: the driver wrote a NUL-terminated name into every property.
        let name = unsafe { std::ffi::CStr::from_ptr(extension.extension_name.as_ptr()) };
        name.to_bytes() == b"VK_EXT_descriptor_indexing"
    });
    tracing::info!(
        extension_struct = indexing.runtime_descriptor_array == vk::TRUE,
        core_1_2_struct = core.runtime_descriptor_array == vk::TRUE,
        extension = has_indexing_extension,
        sampled_image_array_non_uniform = indexing.shader_sampled_image_array_non_uniform_indexing
            == vk::TRUE,
        partially_bound = indexing.descriptor_binding_partially_bound == vk::TRUE,
        runtime_descriptor_array = indexing.runtime_descriptor_array == vk::TRUE,
        sampled_image_update_after_bind =
            indexing.descriptor_binding_sampled_image_update_after_bind == vk::TRUE,
        "what this device says about descriptor indexing"
    );
    let features = Features {
        draw_parameters: query.shader_draw_parameters == vk::TRUE,
        buffer_device_address: offered && has_addresses_extension,
    };
    if !features.draw_parameters {
        tracing::warn!("the device has no shader draw parameters: DXIL cannot be translated");
    }
    if !features.buffer_device_address {
        // Not a verdict on any module: nothing this host stages declares physical
        // storage buffers, and the construction line prints `physical_storage` for the
        // module itself. A device that does not offer the feature is one where a module
        // that did declare it would fail creation with no hint which feature was missing.
        tracing::warn!(
            offered,
            extension = has_addresses_extension,
            "the device does not offer buffer device address; a module that reached memory through \
             physical storage buffers would not build"
        );
    }

    let mut enable = vk::PhysicalDeviceShaderDrawParametersFeatures::default()
        .shader_draw_parameters(features.draw_parameters);
    let mut enable_addresses = vk::PhysicalDeviceBufferDeviceAddressFeatures::default()
        .buffer_device_address(features.buffer_device_address);
    // The two capabilities the title's own programs declare beside `Int64`:
    // `SampledImageArrayDynamicIndexing` (SPIR-V 29) is a *core* feature bit and
    // `RuntimeDescriptorArray` (5,302) is a descriptor-indexing bit, and a module
    // that declares either against a device that was never asked to enable it
    // fails pipeline creation with "An unknown error has occurred" and no hint
    // which feature is missing. Both are queried above; enable what is offered.
    let core_features = unsafe { instance.get_physical_device_features(physical) };
    let dynamic_indexing =
        core_features.shader_sampled_image_array_dynamic_indexing == vk::TRUE;
    let mut enable_core = vk::PhysicalDeviceFeatures::default()
        .shader_sampled_image_array_dynamic_indexing(dynamic_indexing);
    if core_features.shader_int64 == vk::TRUE {
        enable_core = enable_core.shader_int64(true);
    }
    // The pipeline sets `depthClampEnable` from the title's raster state and stores through
    // descriptors from both stages; enabling the three bits the code already relies on keeps that
    // from being invalid usage when the device offers them.
    if core_features.depth_clamp == vk::TRUE {
        enable_core = enable_core.depth_clamp(true);
    }
    if core_features.vertex_pipeline_stores_and_atomics == vk::TRUE {
        enable_core = enable_core.vertex_pipeline_stores_and_atomics(true);
    }
    if core_features.fragment_stores_and_atomics == vk::TRUE {
        enable_core = enable_core.fragment_stores_and_atomics(true);
    }
    let mut enable_storage16 = vk::PhysicalDevice16BitStorageFeatures::default()
        .storage_buffer16_bit_access(storage16.storage_buffer16_bit_access == vk::TRUE)
        .uniform_and_storage_buffer16_bit_access(
            storage16.uniform_and_storage_buffer16_bit_access == vk::TRUE,
        );
    // Every descriptor-indexing bit the device offers, not the three the layout happens to need
    // today: a feature a module requires and the device was never asked for is refused with
    // "unknown error" and no hint which one, and support is not enablement. The line below prints
    // the two lists side by side so a refusal can be read against them instead of guessed at.
    let on = |flag: vk::Bool32| flag == vk::TRUE;
    // The three bits the layout needs today. Everything else the device offers is left unasked
    // for, and the line below prints that difference rather than hiding it: an offered feature
    // the port never enables is the one a module can require and be refused for.
    let mut enable_indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default()
        .descriptor_binding_partially_bound(on(indexing.descriptor_binding_partially_bound))
        .runtime_descriptor_array(on(indexing.runtime_descriptor_array))
        .shader_sampled_image_array_non_uniform_indexing(on(
            indexing.shader_sampled_image_array_non_uniform_indexing,
        ))
        // The bindless heap is a runtime array of constant buffers indexed by the
        // title's own heap index, and the index is read out of the title's root
        // constants: uniform across a draw, but not a constant the compiler can
        // see. A module that indexes a uniform-buffer array that way needs both
        // bits, and a device that was never asked for one refuses the pipeline
        // with "unknown error" and no hint which.
        .shader_uniform_buffer_array_non_uniform_indexing(on(
            indexing.shader_uniform_buffer_array_non_uniform_indexing,
        ))
        .descriptor_binding_uniform_buffer_update_after_bind(on(
            indexing.descriptor_binding_uniform_buffer_update_after_bind,
        ));
    {
        // Supported beside enabled, field by field. `missing` is the answer to "a module needs it
        // and the port never asked": it is empty when this port enables everything offered.
        let pairs: [(&str, bool, bool); 20] = [
            ("input_attachment_array_dynamic", on(indexing.shader_input_attachment_array_dynamic_indexing), on(enable_indexing.shader_input_attachment_array_dynamic_indexing)),
            ("uniform_texel_array_dynamic", on(indexing.shader_uniform_texel_buffer_array_dynamic_indexing), on(enable_indexing.shader_uniform_texel_buffer_array_dynamic_indexing)),
            ("storage_texel_array_dynamic", on(indexing.shader_storage_texel_buffer_array_dynamic_indexing), on(enable_indexing.shader_storage_texel_buffer_array_dynamic_indexing)),
            ("uniform_buffer_array_non_uniform", on(indexing.shader_uniform_buffer_array_non_uniform_indexing), on(enable_indexing.shader_uniform_buffer_array_non_uniform_indexing)),
            ("sampled_image_array_non_uniform", on(indexing.shader_sampled_image_array_non_uniform_indexing), on(enable_indexing.shader_sampled_image_array_non_uniform_indexing)),
            ("storage_buffer_array_non_uniform", on(indexing.shader_storage_buffer_array_non_uniform_indexing), on(enable_indexing.shader_storage_buffer_array_non_uniform_indexing)),
            ("storage_image_array_non_uniform", on(indexing.shader_storage_image_array_non_uniform_indexing), on(enable_indexing.shader_storage_image_array_non_uniform_indexing)),
            ("input_attachment_array_non_uniform", on(indexing.shader_input_attachment_array_non_uniform_indexing), on(enable_indexing.shader_input_attachment_array_non_uniform_indexing)),
            ("uniform_texel_array_non_uniform", on(indexing.shader_uniform_texel_buffer_array_non_uniform_indexing), on(enable_indexing.shader_uniform_texel_buffer_array_non_uniform_indexing)),
            ("storage_texel_array_non_uniform", on(indexing.shader_storage_texel_buffer_array_non_uniform_indexing), on(enable_indexing.shader_storage_texel_buffer_array_non_uniform_indexing)),
            ("variable_descriptor_count", on(indexing.descriptor_binding_variable_descriptor_count), on(enable_indexing.descriptor_binding_variable_descriptor_count)),
            ("partially_bound", on(indexing.descriptor_binding_partially_bound), on(enable_indexing.descriptor_binding_partially_bound)),
            ("runtime_descriptor_array", on(indexing.runtime_descriptor_array), on(enable_indexing.runtime_descriptor_array)),
            ("sampled_image_update_after_bind", on(indexing.descriptor_binding_sampled_image_update_after_bind), on(enable_indexing.descriptor_binding_sampled_image_update_after_bind)),
            ("uniform_buffer_update_after_bind", on(indexing.descriptor_binding_uniform_buffer_update_after_bind), on(enable_indexing.descriptor_binding_uniform_buffer_update_after_bind)),
            ("storage_buffer_update_after_bind", on(indexing.descriptor_binding_storage_buffer_update_after_bind), on(enable_indexing.descriptor_binding_storage_buffer_update_after_bind)),
            ("storage_image_update_after_bind", on(indexing.descriptor_binding_storage_image_update_after_bind), on(enable_indexing.descriptor_binding_storage_image_update_after_bind)),
            ("uniform_texel_update_after_bind", on(indexing.descriptor_binding_uniform_texel_buffer_update_after_bind), on(enable_indexing.descriptor_binding_uniform_texel_buffer_update_after_bind)),
            ("storage_texel_update_after_bind", on(indexing.descriptor_binding_storage_texel_buffer_update_after_bind), on(enable_indexing.descriptor_binding_storage_texel_buffer_update_after_bind)),
            ("update_unused_while_pending", on(indexing.descriptor_binding_update_unused_while_pending), on(enable_indexing.descriptor_binding_update_unused_while_pending)),
        ];
        let names = |pick: &dyn Fn(&(&str, bool, bool)) -> bool| -> String {
            pairs
                .iter()
                .filter(|pair| pick(pair))
                .map(|(name, _, _)| *name)
                .collect::<Vec<_>>()
                .join(",")
        };
        let supported = names(&|(_, supported, _)| *supported);
        let enabled = names(&|(_, _, enabled)| *enabled);
        let missing = names(&|(_, supported, enabled)| *supported && !*enabled);
        let extra = names(&|(_, supported, enabled)| !*supported && *enabled);
        tracing::info!(
            supported = %supported,
            enabled = %enabled,
            missing = %missing,
            extra = %extra,
            extension_enabled = has_indexing_extension,
            "descriptor indexing, supported beside enabled: an empty `missing` means this port asks for everything the device offers"
        );
    }
    if core_features.shader_storage_buffer_array_dynamic_indexing == vk::TRUE {
        enable_core = enable_core.shader_storage_buffer_array_dynamic_indexing(true);
    }
    // The bindless heap's runtime array is a uniform-buffer array indexed at a
    // value the shader computes, which is this core bit; the descriptor-indexing
    // bit above covers the non-uniform form. Both are asked for when offered.
    if core_features.shader_uniform_buffer_array_dynamic_indexing == vk::TRUE {
        enable_core = enable_core.shader_uniform_buffer_array_dynamic_indexing(true);
    }
    // A storage image written from a shader with no format, and a storage image array indexed
    // dynamically: both are core features this port never asked for, and a compute module that
    // declares either is refused at pipeline creation without the driver naming which bit was
    // missing -- the same shape as a VkResult nobody can read. Asked for when offered, and
    // printed supported beside enabled, so the window says which it was.
    if core_features.shader_storage_image_write_without_format == vk::TRUE {
        enable_core = enable_core.shader_storage_image_write_without_format(true);
    }
    if core_features.shader_storage_image_array_dynamic_indexing == vk::TRUE {
        enable_core = enable_core.shader_storage_image_array_dynamic_indexing(true);
    }
    let mut enabled = vk::PhysicalDeviceFeatures2::default().features(enable_core);
    {
        let mut chain = enabled.push_next(&mut enable);
        chain = chain.push_next(&mut enable_addresses);
        chain = chain.push_next(&mut enable_indexing);
        let _ = chain.push_next(&mut enable_storage16);
    }
    // The second feature line: what the record states' modules declare, against what this phone
    // offers, so the next refusal can be read against numbers instead of guessed.
    tracing::info!(
        storage_buffer16 = storage16.storage_buffer16_bit_access == vk::TRUE,
        uniform_and_storage_buffer16 = storage16.uniform_and_storage_buffer16_bit_access == vk::TRUE,
        storage_buffer_array_dynamic_indexing =
            core_features.shader_storage_buffer_array_dynamic_indexing == vk::TRUE,
        subgroup_ballot = subgroup.supported_operations.contains(vk::SubgroupFeatureFlags::BALLOT),
        subgroup_shuffle = subgroup.supported_operations.contains(vk::SubgroupFeatureFlags::SHUFFLE),
        subgroup_quad =
            subgroup.supported_operations.contains(vk::SubgroupFeatureFlags::QUAD),
        subgroup_quad_all_stages = subgroup.quad_operations_in_all_stages == vk::TRUE,
        "the second set of features the title's programs need, as this device offers them"
    );
    tracing::info!(
        dynamic_indexing,
        runtime_descriptor_array = indexing.runtime_descriptor_array == vk::TRUE,
        // The two a baked compute module declares, supported beside enabled: a feature the
        // device offers and the port never asks for is the one a module can require and be
        // refused for, and the refusal names nothing.
        storage_image_write_without_format =
            core_features.shader_storage_image_write_without_format == vk::TRUE,
        storage_image_write_without_format_enabled = enable_core.shader_storage_image_write_without_format
            == vk::TRUE,
        storage_image_array_dynamic_indexing =
            core_features.shader_storage_image_array_dynamic_indexing == vk::TRUE,
        storage_image_array_dynamic_indexing_enabled =
            enable_core.shader_storage_image_array_dynamic_indexing == vk::TRUE,
        int64 = core_features.shader_int64 == vk::TRUE,
        // A baked module that declares `Float64` needs this bit, and a driver that
        // was never asked for it answers a pipeline with "unknown error".
        float64 = core_features.shader_float64 == vk::TRUE,
        depth_clamp = core_features.depth_clamp == vk::TRUE,
        vertex_stores_and_atomics = core_features.vertex_pipeline_stores_and_atomics == vk::TRUE,
        fragment_stores_and_atomics = core_features.fragment_stores_and_atomics == vk::TRUE,
        partially_bound_enabled = indexing.descriptor_binding_partially_bound == vk::TRUE,
        draw_parameters = features.draw_parameters,
        "the features the title's own programs need, as this device offers them"
    );
    let priorities = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&priorities)];
    let mut extensions: Vec<*const std::os::raw::c_char> = vec![khr::swapchain::NAME.as_ptr()];
    // `VK_ANDROID_external_memory_android_hardware_buffer` is enabled only for the
    // import test build: an extension nothing else uses is a variable in every
    // later run, and the test is a compile-time choice (47bs).
    #[cfg(feature = "import-test")]
    {
        let advertised = supported.iter().any(|extension| {
            // SAFETY: the driver wrote a NUL-terminated name into every property.
            let name = unsafe { std::ffi::CStr::from_ptr(extension.extension_name.as_ptr()) };
            name.to_bytes() == b"VK_ANDROID_external_memory_android_hardware_buffer"
        });
        if advertised {
            extensions
                .push(vk::ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_NAME.as_ptr().cast());
        }
        // The dma-buf import needs its own extension in the creation info.
        for wanted in ["VK_KHR_external_memory_fd", "VK_KHR_external_memory"] {
            let offered = supported.iter().any(|extension| {
                // SAFETY: the driver wrote a NUL-terminated name into every property.
                let name = unsafe { std::ffi::CStr::from_ptr(extension.extension_name.as_ptr()) };
                name.to_bytes() == wanted.as_bytes()
            });
            if offered {
                let name: &'static std::ffi::CStr = match wanted {
                    "VK_KHR_external_memory_fd" => c"VK_KHR_external_memory_fd",
                    _ => c"VK_KHR_external_memory",
                };
                extensions.push(name.as_ptr());
            }
        }
    }
    if features.buffer_device_address {
        extensions.push(khr::buffer_device_address::NAME.as_ptr());
    }
    if has_indexing_extension {
        // `ash` carries no loader for this one (nothing in it is called through
        // the extension), so the name is the literal the loader knows.
        static INDEXING_NAME: &[u8] = b"VK_EXT_descriptor_indexing\0";
        extensions.push(INDEXING_NAME.as_ptr().cast());
    }
    let create = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .enabled_extension_names(&extensions)
        .push_next(&mut enabled);
    // What every stage may do with subgroups, in full: the stage mask and the whole operation
    // set, decoded rather than left as four booleans. A module that declares a subgroup
    // capability its stage does not support is invalid usage, and the driver answers it with the
    // same generic error as everything else -- so the answer the pipeline needs is kept where the
    // pipeline can read it, and printed here beside the numbers it was decided from.
    victory_gpu::vulkan::reflect::set_subgroup(
        subgroup.supported_stages.as_raw(),
        subgroup.supported_operations.as_raw(),
    );
    // The translator needs the same mask: it decides whether a vertex stage's `WaveGetLaneIndex` is
    // defined, and the answer is part of the translation and of every cache key that files one.
    victory_shader::emit::set_host_subgroup_stages(subgroup.supported_stages.as_raw());
    tracing::info!(
        subgroup_size = subgroup.subgroup_size,
        supported_stages = %victory_gpu::vulkan::reflect::stage_names(subgroup.supported_stages.as_raw()),
        supported_stages_bits = format_args!("0x{:08x}", subgroup.supported_stages.as_raw()),
        supported_operations = %victory_gpu::vulkan::reflect::operation_names(subgroup.supported_operations.as_raw()),
        supported_operations_bits = format_args!("0x{:08x}", subgroup.supported_operations.as_raw()),
        quad_in_all_stages = subgroup.quad_operations_in_all_stages == vk::TRUE,
        "what every stage may do with subgroups"
    );
    // What the device was actually created with, read back from the list that went
    // into `VkDeviceCreateInfo`: the one measurement that says a name reached creation.
    tracing::info!(
        count = extensions.len(),
        enabled = ?extension_names(&extensions),
        "extension names this device was created with"
    );
    let device = unsafe { instance.create_device(physical, &create, None) }
        .context("creating the Vulkan device")?;
    Ok((device, features))
}

/// The extension names a device creation info carried, by name.
fn extension_names(names: &[*const std::ffi::c_char]) -> Vec<String> {
    names
        .iter()
        .map(|name| {
            // SAFETY: every entry came from a `CStr` literal or a driver property.
            unsafe { std::ffi::CStr::from_ptr(*name) }
                .to_string_lossy()
                .into_owned()
        })
        .collect()
}

/// The optional device features this host switches on, and what the shaders
/// have to stay inside.
#[derive(Clone, Copy, Debug)]
struct Features {
    /// `shaderDrawParameters`: what `dxil-spirv`'s vertex prologue needs.
    draw_parameters: bool,
    /// `bufferDeviceAddress`: what the baked console shaders' physical storage
    /// buffers need. Off when the device does not offer it, and then the modules
    /// that declare it cannot be built and the log says so.
    buffer_device_address: bool,
}

/// Creates the render pass, the swap chain, its views and its framebuffers.
/// `size` is the window in pixels; the surface's own `current_extent` wins
/// when the driver reports one, which on Android it usually does.
unsafe fn build_swapchain(
    device: &ash::Device,
    loader: &khr::swapchain::Device,
    surface_loader: &khr::surface::Instance,
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    size: (u32, u32),
) -> Result<Built> {
    let caps = unsafe {
        surface_loader.get_physical_device_surface_capabilities(physical, surface)
    }
    .context("surface capabilities")?;
    let formats =
        unsafe { surface_loader.get_physical_device_surface_formats(physical, surface) }
            .context("surface formats")?;
    let modes =
        unsafe { surface_loader.get_physical_device_surface_present_modes(physical, surface) }
            .context("surface present modes")?;

    let format = formats
        .iter()
        .find(|f| {
            PREFERRED_FORMATS.contains(&f.format)
                && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .or_else(|| formats.first())
        .copied()
        .ok_or_else(|| anyhow!("the surface reports no formats"))?;

    // FIFO is the one mode guaranteed everywhere and the one that keeps a
    // phone at its panel rate without drawing frames nobody sees. MAILBOX is
    // tempting for latency and costs a frame of bandwidth we would rather
    // spend on the title.
    let present_mode = if modes.contains(&vk::PresentModeKHR::FIFO) {
        vk::PresentModeKHR::FIFO
    } else {
        vk::PresentModeKHR::FIFO_RELAXED
    };

    // The display is turned a quarter (the driver offers ROTATE_90), and the
    // pre-transform decides who turns the pixels round: with ROTATE_90 the
    // compositor does, from a buffer in the rotated orientation, and this host's
    // frames arrived at the display composed as black. Identity keeps the images
    // the shape of the window this host draws, which is the one thing the frame
    // can be checked against.
    let asked = std::env::var("VICTORY_SURFACE_TRANSFORM").unwrap_or_default();
    let identity = !asked.eq_ignore_ascii_case("current")
        && caps
            .supported_transforms
            .contains(vk::SurfaceTransformFlagsKHR::IDENTITY);
    let transform = if identity {
        vk::SurfaceTransformFlagsKHR::IDENTITY
    } else {
        caps.current_transform
    };
    let mut extent = if !identity && caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: size.0.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: size.1.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    };
    if asked.eq_ignore_ascii_case("swap") {
        extent = vk::Extent2D {
            width: extent.height,
            height: extent.width,
        };
    }
    if extent.width == 0 || extent.height == 0 {
        bail!("the window has no pixels yet");
    }

    let mut images = (caps.min_image_count + 1).max(2).min(MAX_IMAGES);
    images = images.max(caps.min_image_count);
    if caps.max_image_count > 0 {
        images = images.min(caps.max_image_count);
    }

    // `OPAQUE` is what a full-screen game wants, but it has to be one of the
    // modes the surface lists: Adreno lists only `INHERIT`, and accepts
    // `OPAQUE` anyway, which is not something to rely on.
    let supported = caps.supported_composite_alpha;
    let composite_alpha = [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::INHERIT,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
    ]
    .into_iter()
    .find(|mode| supported.contains(*mode))
    .ok_or_else(|| anyhow!("the surface supports no composite alpha mode"))?;

    let render_pass = unsafe { create_render_pass(device, format.format)? };
    let create = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(images)
        .image_format(format.format)
        .image_color_space(format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(transform)
        .composite_alpha(composite_alpha)
        .present_mode(present_mode)
        .clipped(true);
    let swapchain = unsafe { loader.create_swapchain(&create, None) }
        .context("creating the swap chain")?;
    let swapchain_images =
        unsafe { loader.get_swapchain_images(swapchain) }.context("swap chain images")?;

    let mut views = Vec::with_capacity(swapchain_images.len());
    let mut framebuffers = Vec::with_capacity(swapchain_images.len());
    for image in &swapchain_images {
        let view_create = vk::ImageViewCreateInfo::default()
            .image(*image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format.format)
            .components(vk::ComponentMapping::default())
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        let view = unsafe { device.create_image_view(&view_create, None) }
            .context("swap chain image view")?;
        let attachments = [view];
        let framebuffer = unsafe {
            device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&attachments)
                    .width(extent.width)
                    .height(extent.height)
                    .layers(1),
                None,
            )
        }
        .context("swap chain framebuffer")?;
        views.push(view);
        framebuffers.push(framebuffer);
    }

    tracing::info!(
        format = ?format.format,
        present_mode = ?present_mode,
        images = views.len(),
        extent = format_args!("{}x{}", extent.width, extent.height),
        transform = ?transform,
        asked = %asked,
        supported = ?caps.supported_transforms,
        composite_alpha = ?composite_alpha,
        min_images = caps.min_image_count,
        max_images = caps.max_image_count,
        "swap chain"
    );

    Ok(Built {
        swapchain,
        format: format.format,
        render_pass,
        extent,
        images: swapchain_images,
        views,
        framebuffers,
    })
}

unsafe fn create_render_pass(device: &ash::Device, format: vk::Format) -> Result<vk::RenderPass> {
    let attachment = vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::PRESENT_SRC_KHR);
    let reference = vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
    let color = [reference];
    let subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color);
    let dependency = vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
    let attachments = [attachment];
    let subpasses = [subpass];
    let dependencies = [dependency];
    let create = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses)
        .dependencies(&dependencies);
    unsafe { device.create_render_pass(&create, None) }.context("creating the render pass")
}

unsafe fn create_commands(
    device: &ash::Device,
    family: u32,
    framebuffers: usize,
) -> Result<(vk::CommandPool, Vec<vk::CommandBuffer>)> {
    let pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )
    }
    .context("creating the command pool")?;
    let buffers = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(framebuffers as u32),
        )
    }
    .context("allocating command buffers")?;
    Ok((pool, buffers))
}

/// Records the whole frame: a clear, the pipeline's triangle, then present.
///
/// The clear alone cannot tell a working pipeline from a working surface; the
/// triangle is what puts the shader compiler, the descriptor set and the
/// uniform buffer on the clock, and it is the shape the console's first draw
/// will arrive in when the D3D12 translation is wired up.
#[allow(clippy::too_many_arguments)]
unsafe fn record(
    device: &ash::Device,
    command: vk::CommandBuffer,
    render_pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    extent: vk::Extent2D,
    frame: u64,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    descriptor_set: vk::DescriptorSet,
    overlay: Option<&Overlay>,
    offscreen: Option<&mut Offscreen>,
    title: Option<&Overlay>,
) -> Result<()> {
    let begin = vk::CommandBufferBeginInfo::default();
    unsafe { device.begin_command_buffer(command, &begin)? };
    // Once the title has named a clear colour, that colour is what the frame
    // shows: it is the first thing in this picture that comes from the title
    // rather than from the host's stand-ins, and executing it is one command of
    // the title's frame doing what the title asked. Until then the host's own
    // pass runs, so a screenshot still tells a working surface from a frozen one.
    let mut title_clear = crate::bridge::clear_colour();
    // The title clears its own targets to black on the first frames, and that
    // colour is what the frame shows. A surface probe ignores it, so a working
    // surface is visibly not black and a black screen means the path to the
    // display rather than the colour the title asked for.
    let surface_probe = std::env::var("VICTORY_SURFACE_PROBE").is_ok_and(|value| value == "1");
    if surface_probe {
        title_clear = None;
    }
    if frame % 60 == 0 {
        tracing::info!(
            frame,
            title = title.is_some(),
            overlay = overlay.is_some(),
            title_clear = title_clear.is_some(),
            surface_probe,
            width = extent.width,
            height = extent.height,
            "the frame's display pass"
        );
    }
    // The title's own multi-target pass fills its attachments first, and this
    // frame's fill samples what it wrote.
    if title.is_none()
        && title_clear.is_none()
        && let Some(offscreen) = offscreen
    {
        unsafe { offscreen.record(device, command)? };
    }

    // A slow pulse, so a screenshot or a recording shows frames arriving
    // rather than a frozen first frame that looks the same either way.
    let t = frame as f32 * 0.02;
    let clear = title_clear.unwrap_or([0.05 + 0.05 * t.sin(), 0.09, 0.12 + 0.05 * t.cos(), 1.0]);
    let clears = [vk::ClearValue {
        color: vk::ClearColorValue { float32: clear },
    }];
    let area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent,
    };
    // Dynamic state: the viewport is the window's, not the pipeline's, so a
    // resize does not need a new pipeline.
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: extent.width as f32,
        height: extent.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let pass = vk::RenderPassBeginInfo::default()
        .render_pass(render_pass)
        .framebuffer(framebuffer)
        .render_area(area)
        .clear_values(&clears);
    unsafe {
        device.cmd_begin_render_pass(command, &pass, vk::SubpassContents::INLINE);
        device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.cmd_set_viewport(command, 0, &[viewport]);
        device.cmd_set_scissor(command, 0, &[area]);
        device.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::GRAPHICS,
            pipeline_layout,
            0,
            &[descriptor_set],
            &[],
        );
        // The title's own render target, when one of its lists filled one: the
        // frame is the picture its own draw produced, sampled whole.
        if let Some(title) = title {
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, title.pipeline);
            if title.set != vk::DescriptorSet::null() {
                device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    title.layouts.pipeline,
                    0,
                    &[title.set],
                    &[],
                );
            }
            device.cmd_draw(command, 3, 1, 0, 0);
        } else if title_clear.is_none() {
            device.cmd_draw(command, 3, 1, 0, 0);
            if let Some(overlay) = overlay {
                device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, overlay.pipeline);
                device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    overlay.layouts.pipeline,
                    0,
                    &[overlay.set],
                    &[],
                );
                device.cmd_draw(command, 3, 1, 0, 0);
            }
        }
        device.cmd_end_render_pass(command);
        device.end_command_buffer(command)?;
    }
    Ok(())
}

/// Reads a pipeline cache from a previous run. A corrupt or stale file is not
/// an error: Vulkan validates it, and a driver update invalidates it anyway.
unsafe fn load_pipeline_cache(device: &ash::Device, path: &Path) -> Option<vk::PipelineCache> {
    let data = std::fs::read(path).ok();
    let mut create = vk::PipelineCacheCreateInfo::default();
    if let Some(data) = &data {
        create = create.initial_data(data);
    }
    match unsafe { device.create_pipeline_cache(&create, None) } {
        Ok(cache) => {
            if let Some(data) = &data {
                tracing::info!(bytes = data.len(), "loaded the Vulkan pipeline cache");
            }
            Some(cache)
        }
        Err(e) => {
            tracing::warn!(error = %e, "no Vulkan pipeline cache");
            None
        }
    }
}

unsafe fn save_pipeline_cache(device: &ash::Device, cache: vk::PipelineCache, path: &Path) {
    let data = match unsafe { device.get_pipeline_cache_data(cache) } {
        Ok(data) if !data.is_empty() => data,
        Ok(_) => return,
        Err(e) => {
            tracing::warn!(error = %e, "not saving the Vulkan pipeline cache");
            return;
        }
    };
    if let Some(dir) = path.parent()
        && let Err(e) = std::fs::create_dir_all(dir)
    {
        tracing::warn!(error = %e, dir = %dir.display(), "not saving the Vulkan pipeline cache");
        return;
    }
    match std::fs::write(path, &data) {
        Ok(()) => tracing::info!(bytes = data.len(), "saved the Vulkan pipeline cache"),
        Err(e) => tracing::warn!(error = %e, "not saving the Vulkan pipeline cache"),
    }
}

fn cstr_name(name: &[c_char]) -> String {
    let bytes: Vec<u8> = name
        .iter()
        .map(|c| *c as u8)
        .take_while(|b| *b != 0)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn vendor_name(id: u32) -> &'static str {
    match id {
        0x5143 => "Qualcomm",
        0x13B5 => "Arm",
        0x1010 => "Imagination",
        0x10005 => "Samsung",
        0x10DE => "NVIDIA",
        0x1002 => "AMD",
        0x8086 => "Intel",
        _ => "unknown",
    }
}

fn api_version(version: u32) -> String {
    format!(
        "{}.{}.{}",
        vk::api_version_major(version),
        vk::api_version_minor(version),
        vk::api_version_patch(version)
    )
}

/// `driver_version` is the major/minor/patch packing Vulkan defines, which is
/// what a bug report needs; the Adreno blob reports no vendor string instead.
fn driver_version(version: u32) -> String {
    format!(
        "{}.{}.{}",
        (version >> 22) & 0x3ff,
        (version >> 12) & 0x3ff,
        version & 0xfff
    )
}

/// The two stages the pipeline runs. DXIL carries one stage per container, so
/// the halves arrive as separate modules with their own entry points, which is
/// the shape `victory_gpu::vulkan` builds pipelines from.
struct Shaders {
    vertex: Stage,
    fragment: Stage,
}

impl Shaders {
    unsafe fn destroy(&self, device: &ash::Device) {
        unsafe {
            self.vertex.destroy(device);
            self.fragment.destroy(device);
        }
    }
}


/// The format of every attachment the title's multi-target clear fills.
const TARGET_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// The title's own multi-target clear, drawn into attachments of its own
/// before the fill.
///
/// This is what the backend's [`State`] was built to describe and what the
/// host's fixed one-target pipeline could not: a pass with four colour
/// attachments and a shader from the title's image that writes all four. The
/// frame samples the first attachment afterwards, so what the screen shows is
/// that shader's output rather than a copy of the clear colour.
struct Offscreen {
    targets: Vec<vulkan::Image>,
    render_pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    layouts: Layouts,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    shaders: Shaders,
    pipeline: vk::Pipeline,
    extent: vk::Extent2D,
    /// Whether the attachments have been rendered into yet: before the first
    /// pass they are in no layout at all.
    first: bool,
}

impl Offscreen {
    unsafe fn new(
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        extent: vk::Extent2D,
        colours: u32,
        modules: &shader::Modules,
        uniform: vk::Buffer,
        cache: Option<vk::PipelineCache>,
    ) -> Result<Self> {
        if !(1..=4).contains(&colours) {
            anyhow::bail!("a pass with {colours} colour attachments is not one this host builds");
        }
        let mut targets = Vec::with_capacity(colours as usize);
        for _ in 0..colours {
            targets.push(unsafe {
                vulkan::Image::target(
                    device,
                    memory,
                    TARGET_FORMAT,
                    extent,
                    vk::SampleCountFlags::TYPE_1,
                )?
            });
        }
        let views: Vec<vk::ImageView> = targets.iter().map(|image| image.view).collect();
        let render_pass = unsafe { create_multi_pass(device, views.len(), TARGET_FORMAT) }?;
        let framebuffer = unsafe {
            let create = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&views)
                .width(extent.width.max(1))
                .height(extent.height.max(1))
                .layers(1);
            device.create_framebuffer(&create, None)
        }
        .context("creating the multi-target framebuffer")?;

        let reflections = modules.reflections();
        let borrowed: Vec<&vulkan::reflect::Module> = reflections.iter().collect();
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let layouts = vulkan::descriptor::layouts(device, &borrowed, stages)?;
        let shaders = unsafe { create_shader_modules(device, modules) }?;
        let pool = vulkan::descriptor::pool(device, &layouts)?;
        let set = unsafe { allocate_set(device, pool, &layouts)? };
        unsafe { write_uniform_buffer(device, set, &layouts, uniform)? };

        // One target per attachment, each taking the shader's colour as it
        // writes it: a clear does not blend.
        let mut state = State::screen(TARGET_FORMAT);
        state.targets = vec![vulkan::pipeline::Output::opaque(TARGET_FORMAT); colours as usize];
        tracing::info!(
            colours,
            format = ?TARGET_FORMAT,
            extent = format_args!("{}x{}", extent.width, extent.height),
            "the title's multi-target clear has a pass"
        );
        let pipeline = unsafe {
            create_pipeline(device, render_pass, layouts.pipeline, &shaders, cache, &state)
        }?;

        Ok(Offscreen {
            targets,
            render_pass,
            framebuffer,
            layouts,
            pool,
            set,
            shaders,
            pipeline,
            extent,
            first: true,
        })
    }

    /// Records the pass: the barriers into the pass's layout, the clear of
    /// every attachment, the draw, and the barriers that make the result
    /// samplable.
    ///
    /// # Safety
    ///
    /// `command` must be recording.
    unsafe fn record(&mut self, device: &ash::Device, command: vk::CommandBuffer) -> Result<()> {
        for target in &self.targets {
            let from = if self.first {
                vk::ImageLayout::UNDEFINED
            } else {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            };
            unsafe {
                target.transition(
                    device,
                    command,
                    from,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                )
            };
        }

        let clears = vec![
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.02, 0.02, 0.04, 1.0],
                },
            };
            self.targets.len()
        ];
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.extent,
        };
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.extent.width as f32,
            height: self.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let pass = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(self.framebuffer)
            .render_area(area)
            .clear_values(&clears);
        unsafe {
            device.cmd_begin_render_pass(command, &pass, vk::SubpassContents::INLINE);
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_set_viewport(command, 0, &[viewport]);
            device.cmd_set_scissor(command, 0, &[area]);
            device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                self.layouts.pipeline,
                0,
                &[self.set],
                &[],
            );
            device.cmd_draw(command, 3, 1, 0, 0);
            device.cmd_end_render_pass(command);
        }

        // The pass left the attachments in the sampling layout; this makes what
        // it wrote visible to the fragment stage that reads them next.
        for target in &self.targets {
            unsafe {
                target.transition(
                    device,
                    command,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )
            };
        }
        self.first = false;
        Ok(())
    }

    /// The view the fill samples: the first attachment.
    fn texture(&self) -> (vk::ImageView, vk::Sampler) {
        (self.targets[0].view, self.targets[0].sampler)
    }

    /// # Safety
    ///
    /// No submitted command buffer may still use any of it.
    unsafe fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.pipeline, None);
                self.pipeline = vk::Pipeline::null();
            }
            self.shaders.destroy(device);
            self.layouts.destroy(device);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_framebuffer(self.framebuffer, None);
            device.destroy_render_pass(self.render_pass, None);
            for target in &self.targets {
                target.destroy(device);
            }
        }
    }
}

/// A render pass with `colours` attachments, each cleared, stored and left in
/// the sampling layout so the pass that follows can read them.
unsafe fn create_multi_pass(
    device: &ash::Device,
    colours: usize,
    format: vk::Format,
) -> Result<vk::RenderPass> {
    let attachments: Vec<vk::AttachmentDescription> = (0..colours)
        .map(|_| {
            vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        })
        .collect();
    let references: Vec<vk::AttachmentReference> = (0..colours)
        .map(|at| {
            vk::AttachmentReference::default()
                .attachment(at as u32)
                .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        })
        .collect();
    let subpasses = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&references)];
    let dependencies = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];
    let create = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses)
        .dependencies(&dependencies);
    unsafe { device.create_render_pass(&create, None) }.context("creating the multi-target pass")
}

/// Everything that hangs off a swap chain rather than off the device: the
/// title's multi-target pass when its image has a shader for one, and the
/// textured draw that goes over the fill. Both are a function of the window's
/// size, so a rebuilt swap chain asks for both again.
unsafe fn build_extras(
    device: &ash::Device,
    memory: &vk::PhysicalDeviceMemoryProperties,
    family: u32,
    queue: vk::Queue,
    built: &Built,
    cache: Option<vk::PipelineCache>,
    plan: &shader::Plan,
    uniform: vk::Buffer,
) -> (Option<Offscreen>, Option<Overlay>) {
    let offscreen = match &plan.multi {
        Some((colours, modules)) => {
            match unsafe {
                Offscreen::new(
                    device,
                    memory,
                    built.extent,
                    *colours,
                    modules,
                    uniform,
                    cache,
                )
            } {
                Ok(pass) => Some(pass),
                Err(error) => {
                    tracing::warn!(%error, "the title's multi-target pass is off");
                    None
                }
            }
        }
        None => None,
    };
    let texture = offscreen.as_ref().map(Offscreen::texture);
    let overlay = match unsafe {
        Overlay::new(
            device,
            memory,
            family,
            queue,
            built.render_pass,
            built.format,
            cache,
            texture,
        )
    } {
        Ok(overlay) => Some(overlay),
        Err(error) => {
            tracing::warn!(%error, "the textured draw is off");
            None
        }
    };
    (offscreen, overlay)
}

/// The size of the image the textured draw samples, in texels.
const TILES: u32 = 256;

/// The blend state the textured draw asks for, as a title's PSO would write it:
/// `SrcBlend = SRC_ALPHA`, `DestBlend = INV_SRC_ALPHA`, `ADD`, alpha `ONE` over
/// `ZERO`. The translation from these numbers is what draws the tiles, so the
/// frame proves the description reached the driver.
const OVER_IT: D3d12Blend = D3d12Blend {
    enable: true,
    source_colour: 5,
    destination_colour: 6,
    operation_colour: 1,
    source_alpha: 2,
    destination_alpha: 1,
    operation_alpha: 1,
};

/// The state a description describes: one target in the pass's own format, and
/// the blend the numbers ask for.
fn described_state(format: vk::Format, blend: D3d12Blend) -> Result<State> {
    let mut state = State::screen(format);
    state.targets[0].blend = Blend::d3d12(blend).context("translating a blend description")?;
    Ok(state)
}

/// The textured draw that goes over the title's clear.
///
/// Every piece of the backend's texture path runs through it: the upload and
/// its barrier happen once in [`Overlay::new`], the set comes from the
/// reflection, and the draw samples the image every frame. A phone that shows
/// the tiles is a phone whose driver took the image, the sampler and the
/// transition between two layouts.
struct Overlay {
    /// The tiles this host generates, when there is no offscreen pass to sample
    /// instead: a title's own render output always wins over them.
    image: Option<vulkan::Image>,
    layouts: Layouts,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    shaders: Shaders,
    pipeline: vk::Pipeline,
}

impl Overlay {
    unsafe fn new(
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        family: u32,
        queue: vk::Queue,
        render_pass: vk::RenderPass,
        colour_format: vk::Format,
        cache: Option<vk::PipelineCache>,
        texture: Option<(vk::ImageView, vk::Sampler)>,
    ) -> Result<Self> {
        // A title's own render output, or the tiles this host generates.
        let generated = match texture {
            Some(_) => None,
            None => {
                let pixels = tiles(TILES);
                let copy = unsafe { vulkan::Copy::new(device, family)? };
                let uploaded = unsafe {
                    vulkan::Image::upload(device, memory, &copy, queue, &pixels, TILES, TILES)
                };
                unsafe { copy.destroy(device) };
                let image = uploaded?;
                let (format, extent) = image.shape();
                tracing::info!(
                    format = ?format,
                    extent = format_args!("{}x{}", extent.width, extent.height),
                    texels = pixels.len() / 4,
                    "uploaded a sampleable image"
                );
                Some(image)
            }
        };
        let (view, sampler) = match (&generated, texture) {
            (_, Some(texture)) => texture,
            (Some(image), None) => (image.view, image.sampler),
            (None, None) => unreachable!("the tiles are made when nothing else is sampled"),
        };

        let modules = shader::textured()?;
        let reflections = modules.reflections();
        let borrowed: Vec<&vulkan::reflect::Module> = reflections.iter().collect();
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let layouts = vulkan::descriptor::layouts(device, &borrowed, stages)?;
        let shaders = unsafe { create_shader_modules(device, &modules) }?;
        let pool = vulkan::descriptor::pool(device, &layouts)?;
        let set = unsafe { allocate_set(device, pool, &layouts)? };
        unsafe { vulkan::descriptor::bind_image(device, set, layouts.set(0), view, sampler)? };
        let blend = OVER_IT;
        let state = described_state(colour_format, blend)?;
        tracing::info!(
            format = ?state.targets[0].format,
            source = ?state.targets[0].blend.source_colour,
            destination = ?state.targets[0].blend.destination_colour,
            cull = ?state.raster.cull,
            topology = ?state.topology,
            samples = ?state.samples,
            "the textured draw's state comes from a description"
        );
        let pipeline = unsafe {
            create_pipeline(device, render_pass, layouts.pipeline, &shaders, cache, &state)
        }?;
        Ok(Overlay {
            image: generated,
            layouts,
            pool,
            set,
            shaders,
            pipeline,
        })
    }

    unsafe fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.pipeline, None);
                self.pipeline = vk::Pipeline::null();
            }
            self.shaders.destroy(device);
            self.layouts.destroy(device);
            device.destroy_descriptor_pool(self.pool, None);
            if let Some(image) = &self.image {
                image.destroy(device);
            }
        }
    }
}

/// The image the textured draw samples: tiles lit at their middle and dark at
/// their edge, warm against blue.
///
/// Every texel is a function of its own coordinates, so the pattern comes from
/// this file rather than from the title's data, and a screenshot shows both
/// that the upload arrived intact and that the sampler filtered it.
fn tiles(size: u32) -> Vec<u8> {
    const CELL: u32 = 32;
    let mut pixels = Vec::with_capacity(size as usize * size as usize * 4);
    for y in 0..size {
        for x in 0..size {
            let lit = (x / CELL + y / CELL) % 2 == 0;
            let across = (x % CELL) as f32 / CELL as f32;
            let down = (y % CELL) as f32 / CELL as f32;
            let edge = across.min(1.0 - across).min(down).min(1.0 - down) * 4.0;
            let base = if lit { 0.95 } else { 0.2 };
            let level = base * (0.3 + 0.7 * edge.min(1.0));
            pixels.extend_from_slice(&[
                (255.0 * level).round() as u8,
                (255.0 * level * 0.72).round() as u8,
                (255.0 * (1.0 - level) * 0.85).round() as u8,
                255,
            ]);
        }
    }
    pixels
}

unsafe fn create_shader_modules(
    device: &ash::Device,
    modules: &shader::Modules,
) -> Result<Shaders> {
    let stage = |stage: &shader::Stage, what: &str| {
        unsafe { Stage::new(device, &stage.words, stage.entry.clone()) }
            .with_context(|| format!("creating the {what} shader module"))
    };
    Ok(Shaders {
        vertex: stage(&modules.vertex, "vertex")?,
        fragment: stage(&modules.fragment, "fragment")?,
    })
}

/// Allocates the single set the host's draw uses.
unsafe fn allocate_set(
    device: &ash::Device,
    pool: vk::DescriptorPool,
    layouts: &Layouts,
) -> Result<vk::DescriptorSet> {
    let handles = layouts.handles();
    let create = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&handles);
    let mut sets = unsafe { device.allocate_descriptor_sets(&create) }
        .context("allocating the descriptor set")?;
    match sets.len() {
        1 => sets
            .pop()
            .ok_or_else(|| anyhow!("the driver allocated no descriptor set")),
        count => Err(anyhow!(
            "the shaders bind {count} descriptor sets, and this host feeds one"
        )),
    }
}

/// The tint buffer: sixteen bytes, host-visible, mapped for the renderer's
/// life. Small and permanent on purpose, because it is the one thing the draw
/// needs that is not a function of the swap chain.
unsafe fn create_uniform_buffer(
    device: &ash::Device,
    memory: &vk::PhysicalDeviceMemoryProperties,
) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8)> {
    const SIZE: u64 = 16;
    let create = vk::BufferCreateInfo::default()
        .size(SIZE)
        .usage(vk::BufferUsageFlags::UNIFORM_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.create_buffer(&create, None) }
        .context("creating the uniform buffer")?;
    let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let index = memory_type_index(
        memory,
        needs.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .ok_or_else(|| anyhow!("no host-visible memory type for the uniform buffer"))?;
    let allocate = vk::MemoryAllocateInfo::default()
        .allocation_size(needs.size)
        .memory_type_index(index);
    let allocated = unsafe { device.allocate_memory(&allocate, None) }
        .context("allocating the uniform buffer's memory")?;
    unsafe { device.bind_buffer_memory(buffer, allocated, 0) }
        .context("binding the uniform buffer's memory")?;
    let mapped = unsafe { device.map_memory(allocated, 0, SIZE, vk::MemoryMapFlags::empty()) }
        .context("mapping the uniform buffer")?;
    Ok((buffer, allocated, mapped.cast::<u8>()))
}

/// Points the set's constant-buffer binding at `buffer`.
///
/// The slot comes from the reflection, not from a constant: a module that puts
/// its constant buffer somewhere else says so in its own SPIR-V.
unsafe fn write_uniform_buffer(
    device: &ash::Device,
    set: vk::DescriptorSet,
    layouts: &Layouts,
    buffer: vk::Buffer,
) -> Result<()> {
    let binding = layouts
        .set(0)
        .iter()
        .find(|binding| binding.kind == vulkan::reflect::Kind::UniformBuffer)
        .copied()
        .ok_or_else(|| anyhow!("the shaders bind no constant buffer"))?;
    let info = [vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let writes = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding.binding)
        .descriptor_type(binding.kind.descriptor_type())
        .buffer_info(&info)];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
    Ok(())
}

/// The one pipeline, built by the backend that every Android frame runs
/// through: `victory-gpu`'s Vulkan executor, which is where the title's own
/// pipeline state will arrive.
unsafe fn create_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    layout: vk::PipelineLayout,
    shaders: &Shaders,
    cache: Option<vk::PipelineCache>,
    state: &State,
) -> Result<vk::Pipeline> {
    let mut target = Target::pass(render_pass, layout);
    target.cache = cache.unwrap_or(vk::PipelineCache::null());
    unsafe {
        victory_gpu::vulkan::pipeline::create(
            device,
            &Graphics {
                target: &target,
                state,
                vertex: &shaders.vertex,
                fragment: &shaders.fragment,
                input: None,
            },
        )
    }
}

fn memory_type_index(
    memory: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..memory.memory_type_count).find(|index| {
        bits & (1 << index) != 0
            && memory.memory_types[*index as usize]
                .property_flags
                .contains(flags)
    })
}
