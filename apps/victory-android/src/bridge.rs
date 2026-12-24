//! The loader, and the moment a frame reaches the phone.
//!
//! The title runs inside `libvictoryloader.so`, a library this repository does not
//! build: it is the bring-up loader, a C++ program that carries its own x86-64 to
//! ARM64 translator and its own Direct3D. It is packaged beside this library and
//! started from here, because the surface the phone shows belongs to this process
//! and not to it.
//!
//! The boundary is plain C — a table of function pointers in, nothing but the
//! present signal out — so nothing of the loader's C++ crosses into this crate.
//!
//! What is honest about this step: the loader's own device is a null device. Its
//! `Present` says a frame went out, and the frame the phone shows is this host's
//! clear. That is the point of the bridge — it proves the two halves are one
//! process and that the title's presentation reaches the surface — and it is not
//! the title's picture, which needs the Direct3D-to-Vulkan backend behind it.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use victory_gpu::vulkan::frame::{PipelineKind, PipelineState, Sniff};

/// How many times the title has said it presented a frame.
pub static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// The process-lifetime clock the present timings are measured on. `Instant` is
/// monotonic, which is the only clock a frame gap may be measured with.
static PRESENT_CLOCK: OnceLock<std::time::Instant> = OnceLock::new();

/// When the last present happened, on [`PRESENT_CLOCK`]'s scale. `u64::MAX`
/// until the first one.
static LAST_PRESENT_NANOS: AtomicU64 = AtomicU64::new(u64::MAX);

/// The longest gap between two presents so far. This is the closest thing to a
/// stutter measurement the host can make: every present is the title saying a
/// frame went out, so a long gap is a frame that took a long time.
static MAX_PRESENT_GAP_NANOS: AtomicU64 = AtomicU64::new(0);

/// The extent of the frame the title last presented, in pixels. The loader passes
/// the swap chain the title created when its description named one, so this is the
/// title's own extent rather than the phone's window. Zero until the first present.
pub static PRESENT_WIDTH: AtomicU64 = AtomicU64::new(0);
pub static PRESENT_HEIGHT: AtomicU64 = AtomicU64::new(0);

fn present_clock_nanos() -> u64 {
    PRESENT_CLOCK.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

/// Where a title is expected to be. The app's own files directory, so the title is
/// pushed once with `adb push` and stays across runs.
pub const TITLE_DIR: &str = "title";

#[repr(C)]
struct VictoryLoaderHost {
    user: *mut c_void,
    present: Option<unsafe extern "C" fn(*mut c_void, u32, u32)>,
    log_line: Option<unsafe extern "C" fn(*mut c_void, *const c_char)>,
    /// The colour the title asked its first render target to be cleared to, in
    /// the frame it last recorded. This is the first thing about the picture that
    /// comes from the title rather than from this host.
    clear: Option<unsafe extern "C" fn(*mut c_void, f32, f32, f32, f32)>,
    /// A resource the title committed: its description, the memory this process
    /// owns for it, and how much of it there is.
    resource: Option<unsafe extern "C" fn(*mut c_void, u64, *const u8, u64, u64)>,
    /// A pipeline state: the description the title created it from.
    pipeline: Option<unsafe extern "C" fn(*mut c_void, u64, *const u8, u32)>,
    /// The same pipeline, plus the form the loader knows it arrived in: 1 for a
    /// graphics description, 2 for a `{size, pointer}` subobject stream, 0 for a
    /// loader that did not say. A stream of exactly the canonical description's
    /// size is otherwise indistinguishable from a description, which is why the
    /// form crosses the boundary instead of being guessed from the length.
    /// The same call, answering what this host's own walk of the description found:
    /// 1 both program pairs name a `DXBC` envelope, 2 exactly one does, 3 neither
    /// does, 0 nothing was checked. The loader refuses a description no walk can
    /// turn into a program, so the title learns at the call what D3D12 tells it at
    /// the call instead of at its first draw.
    pipeline_kind: Option<unsafe extern "C" fn(*mut c_void, u64, *const u8, u32, u32) -> u32>,
    /// A shader-visible descriptor heap: its span of placed memory and how many descriptors it holds. Last in the C
    /// structure as well, because the two layouts are one ABI.
    descriptor_heap: Option<unsafe extern "C" fn(*mut c_void, u64, u64, u64, u32)>,
}

/// The marker in the high word of [`CLEAR_RGBA`] that says the low word holds a
/// colour the title named. Without it, a title that clears to black would be
/// indistinguishable from a title that has not cleared yet.
const CLEAR_SEEN: u64 = 0x434c_5200_0000_0000;

/// The title's clear colour, packed as four 8-bit channels with [`CLEAR_SEEN`]
/// above them. Zero means the loader has not seen a clear.
pub static CLEAR_RGBA: AtomicU64 = AtomicU64::new(0);

/// The title's clear colour in the form the renderer takes, when there is one.
pub fn clear_colour() -> Option<[f32; 4]> {
    let packed = CLEAR_RGBA.load(Ordering::Relaxed);
    if packed & !0xffff_ffff != CLEAR_SEEN {
        return None;
    }
    let channel = |shift: u32| ((packed >> shift) & 0xff) as f32 / 255.0;
    Some([channel(0), channel(8), channel(16), channel(24)])
}

unsafe extern "C" fn on_clear(_user: *mut c_void, red: f32, green: f32, blue: f32, alpha: f32) {
    let channel = |value: f32| ((value.clamp(0.0, 1.0) * 255.0).round() as u64) & 0xff;
    let packed = CLEAR_SEEN
        | channel(red)
        | channel(green) << 8
        | channel(blue) << 16
        | channel(alpha) << 24;
    if CLEAR_RGBA.swap(packed, Ordering::Relaxed) == 0 {
        tracing::info!(
            red,
            green,
            blue,
            alpha,
            "the title named a clear colour; the frame now shows it"
        );
    }
}

// Declared so the loader library is a recorded dependency of this one: Android
// loads what an ELF asks for, and nothing else from the APK.
#[link(name = "victoryloader")]
unsafe extern "C" {
    fn victory_loader_start(
        game: *const c_char,
        argc: c_int,
        argv: *const *const c_char,
        host: *const VictoryLoaderHost,
    ) -> c_int;
    /// The newest closed command list the title left behind, copied into the
    /// caller's arrays and cleared. See `docs/bringup-state.md`: the title never
    /// submits a list, so this is where its frame work is taken from.
    fn victory_loader_take_frame(
        slots: *mut u32,
        args: *mut u64,
        from: *mut u64,
        capacity: u32,
        present: *mut u64,
    ) -> u32;
    /// What the handoff has done: how many lists the title closed with work in
    /// them, how many the host has taken and run, and how many are waiting now.
    fn victory_loader_frame_counts(offered: *mut u64, taken: *mut u64, waiting: *mut u64);
    /// GDK_FRAME_SHOWN=1: a frame reached the screen. The loader releases the
    /// semaphore the title's submit loop polls; it ignores the call unless the
    /// flag is set.
    fn victory_loader_frame_shown();
    /// Reads the guest's memory from the process that owns it. A bad address is
    /// a miss: taking a signal here would land in the loader's fault handler,
    /// which is written for the guest and retries the same instruction.
    fn victory_loader_read_guest(at: u64, out: *mut u8, size: u64) -> u32;
    /// What a console VA resolves to in this process: the host address of the range that answers, its size
    /// in bytes, and which kind answered (1 the title's own mapped range, 2 a placed resource, 0 nothing).
    fn victory_loader_translate(address: u64, host: *mut u64, bytes: *mut u64, kind: *mut u64) -> u32;
    /// Writes the guest's memory from the process that owns it. The loader checks the destination against the
    /// mappings and refuses one it may not write, so a bad destination is a miss here too, never a fault.
    fn victory_loader_write_guest(at: u64, from: *const u8, size: u64) -> u32;
    fn victory_loader_write_guest_reason(at: u64, from: *const u8, size: u64) -> u32;
    /// Which door created a resource and where the title called from: 0 when the loader recorded no site.
    fn victory_loader_resource_site(handle: u64, door: *mut u32, rva: *mut u64) -> u32;
    /// The `Format` and `ViewDimension` the title declared for the view it wrote at this slot,
    /// packed as `format | dimension << 32`, or ~0 when the loader never wrote that slot.
    fn victory_loader_srv_format(handle: u64) -> u64;
    /// The `FirstElement` and `NumElements` of a buffer SRV the title created at this slot,
    /// packed as `first | num << 32`, or ~0 when the slot was never written or is not a buffer view.
    fn victory_loader_srv_first_element(handle: u64) -> u64;
    /// The resource the last present named: the image the display gets.
    fn victory_loader_presented() -> u64;
}

/// What the title said a view at this slot is: `(format, dimension)`, or `None` when this loader
/// never wrote the slot. The title's own word beats any inference from the shader, and `None` is a
/// different answer from a format of zero.
pub fn srv_format_raw(handle: u64) -> u64 {
    unsafe { victory_loader_srv_format(handle) }
}

pub fn srv_format(handle: u64) -> Option<(u32, u32)> {
    let packed = unsafe { victory_loader_srv_format(handle) };
    if packed == u64::MAX {
        return None;
    }
    Some((packed as u32, (packed >> 32) as u32))
}

/// The `FirstElement` and `NumElements` of a buffer SRV the title created at this slot, or `None`
/// when the loader never wrote the slot or it is not a buffer view.
pub fn srv_first_element_raw(handle: u64) -> u64 {
    unsafe { victory_loader_srv_first_element(handle) }
}

/// The resource the display is showing, or zero when no present has landed.
pub fn presented() -> u64 {
    unsafe { victory_loader_presented() }
}

/// Reads guest memory without faulting; false when the bytes are not there.
/// A console VA translated through the loader's own tables: `(host, bytes, kind)` or `None` when nothing
/// backs it. The shader reads its arena through console addresses; nothing in the guest is mapped at those
/// addresses, so a host read of them is a read of nothing and says zero.
pub fn translate_guest(address: u64) -> Option<(u64, u64, u64)> {
    let (mut host, mut bytes, mut kind) = (0u64, 0u64, 0u64);
    let answered = unsafe { victory_loader_translate(address, &mut host, &mut bytes, &mut kind) } != 0;
    if answered { Some((host, bytes, kind)) } else { None }
}

pub fn read_guest(at: u64, out: &mut [u8]) -> bool {
    if at == 0 || out.is_empty() {
        return false;
    }
    unsafe { victory_loader_read_guest(at, out.as_mut_ptr(), out.len() as u64) != 0 }
}

/// Writes guest memory without faulting; false when the destination is not a page this process may write. This is the
/// console's own writer path: the title's `Write32BitValueBottomOfPipeX` and its 64-bit sibling land here when the
/// executor replays them.
/// A write into guest memory that says why it failed: `Ok(())`, or the loader's own code (`1` outside, `2` not
/// writable, `3` too large, `4` null). The console's writers keep `write_guest`; this is for a port instrument that has
/// to report a refusal instead of a bare false.
pub fn write_guest_reason(at: u64, bytes: &[u8]) -> Result<(), u32> {
    if at == 0 {
        return Err(1);
    }
    let outcome = unsafe { victory_loader_write_guest_reason(at, bytes.as_ptr(), bytes.len() as u64) };
    if outcome == 0 { Ok(()) } else { Err(outcome) }
}

pub fn write_guest(at: u64, bytes: &[u8]) -> bool {
    if at == 0 || bytes.is_empty() || bytes.len() > 8 {
        return false;
    }
    unsafe { victory_loader_write_guest(at, bytes.as_ptr(), bytes.len() as u64) != 0 }
}

/// Which door created a resource, and the image-relative address the title called from, when the loader recorded
/// one. A description says what a resource is; this says how it got here, and the two answer different questions
/// about a page that reads zero.
pub fn resource_site(handle: u64) -> Option<(u32, u64)> {
    let (mut door, mut rva) = (0u32, 0u64);
    let found = unsafe { victory_loader_resource_site(handle, &mut door, &mut rva) } != 0;
    found.then_some((door, rva))
}

/// The handoff's counters, so a status line says whether the title has closed a
/// list at all rather than leaving "no frame arrived" as a guess.
pub fn frame_counts() -> (u64, u64, u64) {
    let (mut offered, mut taken, mut waiting) = (0u64, 0u64, 0u64);
    unsafe { victory_loader_frame_counts(&mut offered, &mut taken, &mut waiting) };
    (offered, taken, waiting)
}

/// The commands one list can carry. A closed list is a whole frame's worth of
/// recording and the title's larger ones run past a thousand, so the cap is well
/// above what one frame has needed; the loader refuses the rest by name.
const FRAME_CAPACITY: usize = 16_384;

/// How many times the host asked the loader for a list, and how many of those
/// found one. A present that arrives without its list is invisible in the frame
/// counters, and these two numbers are what tell the two halves apart.
pub static TAKES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Takes the newest closed list, if there is one since the last call.
///
/// The arrays are reused between calls: at a few hundred takes a second, an
/// allocation per take is megabytes of churn on a phone.
pub fn take_frame() -> Option<victory_gpu::vulkan::frame::List> {
    thread_local! {
        static BUFFERS: std::cell::RefCell<(Vec<u32>, Vec<u64>, Vec<u64>)> =
            std::cell::RefCell::new((
                vec![0u32; FRAME_CAPACITY],
                vec![0u64; FRAME_CAPACITY * 6],
                vec![0u64; FRAME_CAPACITY],
            ));
    }
    BUFFERS.with(|buffers| {
        let mut buffers = buffers.borrow_mut();
        let (slots, args, from) = &mut *buffers;
        let mut present = 0u64;
        let count = unsafe {
            victory_loader_take_frame(
                slots.as_mut_ptr(),
                args.as_mut_ptr(),
                from.as_mut_ptr(),
                FRAME_CAPACITY as u32,
                &mut present,
            )
        };
        TAKES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if count == 0 {
            return None;
        }
        GOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let count = count as usize;
        let mut pairs = Vec::with_capacity(count);
        for at in 0..count {
            let mut six = [0u64; 6];
            six.copy_from_slice(&args[at * 6..at * 6 + 6]);
            pairs.push(six);
        }
        Some(victory_gpu::vulkan::frame::List {
            present,
            slots: slots[..count].to_vec(),
            args: pairs,
            from: from[..count].to_vec(),
        })
    })
}

/// Bumped whenever either table below gains an entry.
///
/// The host used to copy both tables inside its per-list path, which made a
/// five-command barrier cost the same twelve milliseconds as a frame list:
/// the copy, not the list, was the throttle. The renderer now keeps a snapshot
/// and refreshes it only when this number moves.
pub static TABLE_VERSION: AtomicU64 = AtomicU64::new(1);

pub fn table_version() -> u64 {
    TABLE_VERSION.load(Ordering::Acquire)
}

/// Every resource the title committed, by the handle the loader gave it.
pub fn resources() -> &'static Mutex<HashMap<u64, victory_gpu::vulkan::frame::Resource>> {
    static TABLE: OnceLock<Mutex<HashMap<u64, victory_gpu::vulkan::frame::Resource>>> =
        OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The pipeline states the title created since the render thread last took them,
/// each with its blob byte for byte and the form the loader said that blob is.
///
/// A queue rather than the map itself, because the render thread used to copy the
/// whole table every time its version moved: correct while the title registered
/// three states a run, quadratic once its own stream path started registering tens
/// of thousands in the first seconds -- 40,000 registrations against a growing map
/// is most of a gigabyte of copying and it showed up as a frame loop 30x slower.
/// The table is append-only, so the host can take what is new and keep the rest.
static PENDING: OnceLock<Mutex<Vec<(u64, PipelineState)>>> = OnceLock::new();

fn pending_pipelines() -> &'static Mutex<Vec<(u64, PipelineState)>> {
    PENDING.get_or_init(|| Mutex::new(Vec::new()))
}

pub fn take_pipelines() -> Vec<(u64, PipelineState)> {
    let mut queue = pending_pipelines().lock().unwrap();
    if queue.is_empty() {
        return Vec::new();
    }
    queue.drain(..).collect()
}

unsafe extern "C" fn on_descriptor_heap(_user: *mut c_void, handle: u64, base: u64, descriptors: u64, flags: u32) {
    victory_gpu::vulkan::frame::note_descriptor_heap(handle, base, descriptors, flags);
}

unsafe extern "C" fn on_resource(
    _user: *mut c_void,
    handle: u64,
    description: *const u8,
    address: u64,
    bytes: u64,
) {
    if description.is_null() {
        return;
    }
    let mut entry = victory_gpu::vulkan::frame::Resource::default();
    // SAFETY: the loader passes the 56 bytes of the title's own description.
    entry
        .description
        .copy_from_slice(unsafe { std::slice::from_raw_parts(description, 56) });
    entry.address = address;
    entry.bytes = bytes;
    // Every call the loader makes lands here, counted: the host's table is only
    // as complete as these calls, and a resource the title binds but the loader
    // never reports is indistinguishable from one it never made.
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seen = SEEN.fetch_add(1, Ordering::Relaxed);
    if seen < 64 {
        let dimension = u32::from_le_bytes([
            entry.description[0],
            entry.description[1],
            entry.description[2],
            entry.description[3],
        ]);
        tracing::info!(
            handle = format_args!("0x{handle:x}"),
            address = format_args!("0x{address:x}"),
            bytes, dimension,
            "the loader reported a resource"
        );
    }
    resources().lock().unwrap().insert(handle, entry);
    TABLE_VERSION.fetch_add(1, Ordering::Release);
}

/// The numbers the loader's kind byte uses. Anything else is a value this host
/// does not know, and behaves exactly as it did before the byte existed.
fn pipeline_kind(kind: u32) -> PipelineKind {
    match kind {
        1 => PipelineKind::Description,
        2 => PipelineKind::Stream,
        3 => PipelineKind::Record,
        _ => PipelineKind::Unknown,
    }
}

fn record_pipeline(handle: u64, description: *const u8, bytes: u32, kind: PipelineKind) {
    if description.is_null() || bytes == 0 || bytes > 4096 {
        return;
    }
    let text = unsafe { std::slice::from_raw_parts(description, bytes as usize) }.to_vec();
    // The layout is copied here, inside the title's own create call, because the array it points at is only promised
    // for the duration of that call. This is the one place in the port where "read it now or lose it" is literal.
    let reader = read_guest as fn(u64, &mut [u8]) -> bool;
    let layout = victory_gpu::vulkan::frame::snapshot_layout(&text, kind, &reader).unwrap_or_default();
    // The shader containers the state names are copied here for the same reason the layout is: the title frees or
    // reuses them after the create call, and a rebuild that re-reads them from guest memory reads whatever is there
    // now. One window showed a state's own 1100-byte vertex container turn into UTF-16 text on the rebuild.
    let containers = victory_gpu::vulkan::frame::snapshot_containers(&text, kind, &reader);
    // The semantic names, read here because here is the only place they are valid. The title's
    // `SemanticName` is an `LPCSTR` it owns and only promises for the duration of this call, and
    // the port binds the layout's element **index** to the shader's location because it never read
    // the name -- so on a title whose layout order differs from its shader's declaration order,
    // every element lands one place off. One line per element with the string, so the next window
    // can say whether the two orders agree instead of inferring it from a format.
    if !layout.is_empty() {
        // 64, not 8: the first eight layouts a window builds are the two-element ones from
        // startup, and the state whose names decide the mapping is built later. A cap that
        // hides the subject is a cap that answers a different question.
        static NAMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if NAMED.fetch_add(1, Ordering::Relaxed) < 64 {
            for (index, row) in layout.chunks_exact(64).enumerate() {
                let pointer = u64::from_le_bytes(row[0..8].try_into().expect("eight bytes"));
                let semantic_index = u32::from_le_bytes(row[8..12].try_into().expect("four bytes"));
                let format = u32::from_le_bytes(row[12..16].try_into().expect("four bytes"));
                let offset = u32::from_le_bytes(row[20..24].try_into().expect("four bytes"));
                // The name was copied by `snapshot_layout` while the title's call was still on the
                // stack. Reading it here would be reading it after the title freed it, which is the
                // defect the snapshot exists to avoid.
                let end = row[32..].iter().position(|byte| *byte == 0).unwrap_or(32);
                let name = if end == 0 {
                    "unreadable".to_owned()
                } else {
                    String::from_utf8_lossy(&row[32..32 + end]).into_owned()
                };
                // The raw bytes beside the string, because a garbage read and a null read both
                // come back as something that is not `POSITION`: a null is `unreadable` with no
                // bytes, a stale pointer is `unreadable` or mojibake with bytes behind it, and a
                // good read is ASCII ending in a zero. Without the bytes the three look alike.
                let raw = row[32..48]
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<Vec<_>>()
                    .join("");
                tracing::info!(
                    state = format_args!("0x{handle:x}"),
                    element = index,
                    name = %name,
                    raw = %raw,
                    pointer = format_args!("0x{pointer:x}"),
                    semantic_index,
                    format,
                    offset,
                    "element-name: the semantic this element carries, read while the title's call is still on the stack"
                );
            }
        }
    }
    if !layout.is_empty() {
        static SNAPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        const CAP: u64 = 8;
        let seen = SNAPPED.fetch_add(1, Ordering::Relaxed);
        if seen < CAP {
            tracing::info!(
                state = format_args!("0x{handle:x}"),
                elements = layout.len() / 32,
                bytes = layout.len(),
                kind = ?kind,
                "layout-snapshot: the input layout copied while the title's call was still on the stack"
            );
        } else if seen == CAP {
            tracing::info!(cap = CAP, "layout-snapshot: further lines capped");
        }
    }
    pending_pipelines()
        .lock()
        .unwrap()
        .push((handle, PipelineState { bytes: text, kind, layout, containers }));
    TABLE_VERSION.fetch_add(1, Ordering::Release);
}

unsafe extern "C" fn on_pipeline(_user: *mut c_void, handle: u64, description: *const u8, bytes: u32) {
    record_pipeline(handle, description, bytes, PipelineKind::Unknown);
}

unsafe extern "C" fn on_pipeline_kind(
    _user: *mut c_void,
    handle: u64,
    description: *const u8,
    bytes: u32,
    kind: u32,
) -> u32 {
    record_pipeline(handle, description, bytes, pipeline_kind(kind));
    // Answer what the host's own walk found, using the same `sniff` the draw path
    // uses rather than a second opinion: a host that refuses a description here and
    // accepts it there would be two hosts.
    let verdict = if description.is_null() || bytes == 0 || bytes > 4096 {
        Sniff::Unnamed
    } else {
        let text = unsafe { std::slice::from_raw_parts(description, bytes as usize) };
        let reader = read_guest as fn(u64, &mut [u8]) -> bool;
        victory_gpu::vulkan::frame::sniff(text, &reader)
    };
    match verdict {
        Sniff::Containers => 1,
        Sniff::Half => 2,
        Sniff::Unnamed => 3,
    }
}

unsafe extern "C" fn on_present(_user: *mut c_void, width: u32, height: u32) {
    let count = PRESENTS.fetch_add(1, Ordering::Relaxed) + 1;
    PRESENT_WIDTH.store(u64::from(width), Ordering::Relaxed);
    PRESENT_HEIGHT.store(u64::from(height), Ordering::Relaxed);
    let now = present_clock_nanos();
    let previous = LAST_PRESENT_NANOS.swap(now, Ordering::Relaxed);
    if previous != u64::MAX {
        MAX_PRESENT_GAP_NANOS.fetch_max(now.saturating_sub(previous), Ordering::Relaxed);
    }
    // One line every sixty frames: the first few are worth naming, and then this
    // is a heartbeat rather than a log.
    if count <= 4 || count % 60 == 0 {
        tracing::info!(
            presents = count,
            width,
            height,
            "the title presented; this host draws the frame"
        );
    }
}

unsafe extern "C" fn on_log(_user: *mut c_void, text: *const c_char) {
    if text.is_null() {
        return;
    }
    let line = unsafe { std::ffi::CStr::from_ptr(text) };
    tracing::info!("{}", line.to_string_lossy());
}

/// The host table is plain data with two function pointers in it; it carries no
/// state of its own, which is what makes it safe to move to the loader's thread.
unsafe impl Send for VictoryLoaderHost {}

/// Starts the title on its own thread and returns at once.
///
/// `dir` is where the app keeps its files; the title is looked for under
/// `dir/title`. A missing title is reported rather than starting a thread that can
/// only fail.
pub fn start(dir: &Path) {
    let game = dir.join(TITLE_DIR).join("game_scarlett_master.exe");
    if !game.is_file() {
        tracing::warn!(
            path = %game.display(),
            "no title pushed to the app's files directory; the bridge has nothing to run"
        );
        return;
    }
    let Ok(path) = CString::new(game.to_string_lossy().as_bytes()) else {
        tracing::error!("the title path is not representable as a C string");
        return;
    };
    let arguments = loader_arguments(dir);
    let host = VictoryLoaderHost {
        user: std::ptr::null_mut(),
        present: Some(on_present),
        log_line: Some(on_log),
        clear: Some(on_clear),
        resource: Some(on_resource),
        descriptor_heap: Some(on_descriptor_heap),
        pipeline: Some(on_pipeline),
        pipeline_kind: Some(on_pipeline_kind),
    };
    tracing::info!(
        path = %game.display(),
        arguments = arguments.len(),
        "starting the title through the loader library"
    );
    std::thread::Builder::new()
        .name("victory-loader".into())
        .spawn(move || {
            let mut argv: Vec<*const c_char> = arguments.iter().map(|a| a.as_ptr()).collect();
            let code = unsafe {
                victory_loader_start(
                    path.as_ptr(),
                    argv.len() as c_int,
                    argv.as_mut_ptr(),
                    &host,
                )
            };
            tracing::info!(code, "the loader returned");
        })
        .ok();
}

/// The arguments after the title, and where they come from.
///
/// The loader has a command line, and the app has no way to give it one: the
/// activity is started by a launcher, not a shell. So the app reads it from a
/// file beside the title, one argument per line, which is where the content
/// source goes: `files:7002` says the title's data comes over the reverse
/// tunnel's file service rather than from the phone.
const ARGUMENTS: &str = "loader.args";

fn loader_arguments(dir: &Path) -> Vec<CString> {
    let file = dir.join(ARGUMENTS);
    let Ok(text) = std::fs::read_to_string(&file) else {
        return Vec::new();
    };
    let mut arguments = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match CString::new(line) {
            Ok(argument) => arguments.push(argument),
            Err(_) => tracing::warn!(line, "an argument in {} is not a C string", file.display()),
        }
    }
    tracing::info!(path = %file.display(), count = arguments.len(), "the loader's command line");
    arguments
}

/// The present numbers the launcher's overlay asks for, exported to Java as
/// `com.victory.android.Native`. Each returns a `jlong`, so the JNI signature is
/// `()J` and the symbol names follow the class exactly.
///
/// This is the one hook the launcher needs into the frame path, and it only
/// reads: the title presents through this host's Vulkan swap chain, so a window
/// the launcher draws of its own can never see a frame. The values are the
/// atomics the present callback already wrote, so asking for them changes
/// nothing about what the frame path does.
///
/// The two pointer arguments are the JNI environment and the class; neither is
/// dereferenced, and the ABI passes them as two registers whatever they point at.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_victory_android_Native_presents(
    _env: *mut c_void,
    _class: *mut c_void,
) -> i64 {
    PRESENTS.load(Ordering::Relaxed) as i64
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_victory_android_Native_maxPresentGapNanos(
    _env: *mut c_void,
    _class: *mut c_void,
) -> i64 {
    MAX_PRESENT_GAP_NANOS.load(Ordering::Relaxed) as i64
}

/// How long ago the last present was, in milliseconds, or -1 before the first
/// one. The overlay uses it to tell a title that is drawing slowly from one that
/// has stopped presenting altogether.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_victory_android_Native_lastPresentAgeMillis(
    _env: *mut c_void,
    _class: *mut c_void,
) -> i64 {
    let last = LAST_PRESENT_NANOS.load(Ordering::Relaxed);
    if last == u64::MAX {
        return -1;
    }
    let now = present_clock_nanos();
    now.saturating_sub(last) as i64 / 1_000_000
}

/// The extent of the frame the title last presented, in pixels, or zero before the
/// first one. The launcher shows it beside the resolution it reports, so the
/// difference between what the setting asks for and what the title made is visible
/// rather than implied.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_victory_android_Native_presentWidth(
    _env: *mut c_void,
    _class: *mut c_void,
) -> i64 {
    PRESENT_WIDTH.load(Ordering::Relaxed) as i64
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_victory_android_Native_presentHeight(
    _env: *mut c_void,
    _class: *mut c_void,
) -> i64 {
    PRESENT_HEIGHT.load(Ordering::Relaxed) as i64
}

/// GDK_FRAME_SHOWN=1: a frame reached the screen. The loader releases the semaphore
/// the title's submit loop polls; it ignores the call unless the flag is set. Called
/// once per present, after `queue_present` returns `Ok`.
pub fn frame_shown() {
    unsafe { victory_loader_frame_shown() }
}
