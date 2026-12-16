//! One of the title's closed command lists, run on the host's Vulkan device.
//!
//! The loader records every call the title makes on a command list and hands a
//! closed list over whole: the slot, the six arguments, and the instruction the
//! call came from. The title never calls `ExecuteCommandLists`, so a closed list
//! is the only place its frame work exists, and what runs it is here.
//!
//! What this is not: a D3D12 implementation. It runs the commands whose meaning
//! is proven by the call site and whose effect can be produced on Vulkan — a
//! render target bind, a clear, a pipeline state with a vertex and a pixel
//! stage, a root constant buffer, a root shader resource view, and a draw.
//! Everything else is counted and named, once, and never invented: a command
//! this file cannot run is a line in the log, not a pixel nobody can account
//! for.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Reads the title's memory without faulting: `(address, out)` returns whether
/// the bytes were there. The loader answers it from the process that owns the
/// guest's pages, so a bad pointer is a miss and not a signal -- a fault here
/// lands in the loader's handler, which is written for the guest and loops.
pub type Reader<'a> = &'a dyn Fn(u64, &mut [u8]) -> bool;

/// The resource-creating door and call site the loader recorded for a handle, when it has one: `(door, rva)`, with
/// 1 for a committed resource and 2 for one the title placed itself.
pub type Sites<'a> = &'a dyn Fn(u64) -> Option<(u32, u64)>;

/// The host's way into guest memory for a write: a plain function pointer, so the executor carries no lifetime for
/// it, exactly as the loader's own export is declared.
pub type Writer = fn(u64, &[u8]) -> bool;

/// A write into guest memory that reports why it failed, for instruments that must say instead of a bare false.
pub type BackWriter<'a> = &'a dyn Fn(u64, &[u8]) -> Result<(), u32>;

/// Whether the console's own writes are replayed. `VICTORY_WRITE_REPLAY` is the one switch: off, `write-drop` reads
/// as it did in every window before this, and the two logs compare line for line.
fn write_replay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default: the console's own writes are the title's data, and an arm that drops them
    // while reporting a frame has measured our abstention rather than the title. `=0` turns it
    // off for a comparison arm.
    *ON.get_or_init(|| {
        std::env::var("VICTORY_WRITE_REPLAY").ok().as_deref() != Some("0")
    })
}

/// `GDK_PC_FROM_PAGE=1`: take the push block's 32 user dwords from the console page the writers fill,
/// at the same bias, instead of from the zeroed user-data array. The block is the console object's first
/// 128 bytes, and the writers' own destinations (+0x08, +0x0c, +0x50, +0x54) are dwords 2, 3, 20 and 21
/// of it, so the page is the object and no separate constant buffer is involved.
/// `GDK_WINDOW_ARENA=1`: bind the console window at the base the push constants name — `(pc[2] << 32) | pc[1]` —
/// and fill its sixteen pages from guest memory there, instead of at the fixed console page. The module indexes an
/// arena by absolute byte address, so a window biased at any other base reads three gigabytes out of its own binding.
pub fn window_arena() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GDK_WINDOW_ARENA").ok().as_deref() == Some("1"))
}

/// `GDK_PC_PATTERN=1`: fill all forty dwords of the push block with `0xD0000000 | i`, so a frame that
/// changes at all proves the module reads these dwords and a frame that does not proves it does not.
pub fn pc_pattern() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GDK_PC_PATTERN").ok().as_deref() == Some("1"))
}

/// `GDK_PC_FULL_PAGE=1`: take dwords 32..39 from the console page as well, instead of the window offset
/// and the base this host synthesises.
pub fn pc_full_page() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GDK_PC_FULL_PAGE").ok().as_deref() == Some("1"))
}

/// The block this draw actually pushed, for the prints that describe it. A print that reads
/// `self.console.block()` describes the block before `pc-from-page` substituted anything, which is how a
/// window was spent on a term read from the wrong buffer.
static PUSHED_BLOCK: std::sync::Mutex<[u8; 160]> = std::sync::Mutex::new([0u8; 160]);
static PUSHED_TAG: AtomicU64 = AtomicU64::new(0);

fn record_pushed_block(block: &[u8; 160]) {
    if let Ok(mut held) = PUSHED_BLOCK.lock() {
        *held = *block;
    }
    PUSHED_TAG.fetch_add(1, Ordering::Relaxed);
}

/// The two dwords the module forms its arena base from, taken from the block this host last pushed: the
/// seed for `GDK_WINDOW_ARENA`, read where the push happened rather than guessed at the seed.
pub fn pushed_pc1_pc2() -> Option<(u32, u32)> {
    let (block, tag) = pushed_block();
    if tag == 0 {
        return None;
    }
    let word = |at: usize| u32::from_le_bytes([block[at * 4], block[at * 4 + 1], block[at * 4 + 2], block[at * 4 + 3]]);
    Some((word(1), word(2)))
}

fn pushed_block() -> ([u8; 160], u64) {
    let block = PUSHED_BLOCK
        .lock()
        .map(|held| *held)
        .unwrap_or([0u8; 160]);
    (block, PUSHED_TAG.load(Ordering::Relaxed))
}

pub fn pc_from_page() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GDK_PC_FROM_PAGE").ok().as_deref() == Some("1"))
}

/// `GDK_WINDOW_FROM_PAGES=1`: fill the console window from a page the console's own writers wrote,
/// instead of from the page the walk named. The two agree only if the walk read the console's block.
pub fn window_from_pages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GDK_WINDOW_FROM_PAGES").ok().as_deref() == Some("1"))
}

/// `GDK_WINDOW_SENTINEL=1`: stamp the first 64 dwords of the data window with distinct sentinels
/// (`dword i = 0xFF000000 | i`) instead of the page's own bytes, so the colour the fragment writes
/// names the dword the sample read. Guest memory is untouched: this is the buffer we hand the shader.
pub fn window_sentinel() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GDK_WINDOW_SENTINEL").ok().as_deref() == Some("1"))
}

/// What the title said the view at a descriptor slot is: `format | dimension << 32`, or ~0 when
/// no view was written there. The app installs this from the loader's own record of the create call,
/// because a sampled buffer's view must be made at exactly the format the title declared.
static SRV_FORMAT_LOOKUP: std::sync::OnceLock<fn(u64) -> u64> = std::sync::OnceLock::new();

pub fn set_srv_format_lookup(lookup: fn(u64) -> u64) {
    let _ = SRV_FORMAT_LOOKUP.set(lookup);
}

fn srv_format_of(handle: u64) -> Option<(u32, u32)> {
    let lookup = SRV_FORMAT_LOOKUP.get()?;
    let packed = lookup(handle);
    if packed == u64::MAX {
        return None;
    }
    Some((packed as u32, (packed >> 32) as u32))
}

/// `GDK_TEXEL_FORMAT=<name>`: the format a sampled texel buffer is bound with when the title's own
/// declaration cannot be read. A labelled guess, printed with the format it used, is a search; a
/// silent one is a lie, and the difference is the `texel-format:` line.
pub fn texel_format_override() -> Option<(&'static str, vk::Format)> {
    static ON: std::sync::OnceLock<Option<(&'static str, vk::Format)>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let name = std::env::var("GDK_TEXEL_FORMAT").ok()?;
        let named = match name.as_str() {
            "r32_uint" => ("r32_uint", vk::Format::R32_UINT),
            "rgba32_float" => ("rgba32_float", vk::Format::R32G32B32A32_SFLOAT),
            "rgba16_float" => ("rgba16_float", vk::Format::R16G16B16A16_SFLOAT),
            "rgba8_unorm" => ("rgba8_unorm", vk::Format::R8G8B8A8_UNORM),
            _ => return None,
        };
        Some(named)
    })
}

/// Every list slot number this host has seen, counted: the ops we do not intercept become a number
/// instead of an absence, and a slot we never implemented shows up in it.
fn list_slot_counts() -> &'static std::sync::Mutex<std::collections::HashMap<u32, u64>> {
    static SLOTS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<u32, u64>>> =
        std::sync::OnceLock::new();
    SLOTS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Prints that histogram once, descending, bounded at 64 rows.
pub fn print_list_slots(frame: u64) {
    let counts = list_slot_counts().lock().expect("the list-slot census lock");
    let mut ranked: Vec<(u32, u64)> = counts.iter().map(|(slot, count)| (*slot, *count)).collect();
    ranked.sort_by(|left, right| right.1.cmp(&left.1));
    let text = ranked
        .iter()
        .take(64)
        .map(|(slot, count)| format!("{slot}:{count}"))
        .collect::<Vec<_>>()
        .join(" ");
    tracing::warn!(
        frame,
        slots = ranked.len(),
        "list-slots: the list slots this host does not handle, descending — {text}"
    );
}

/// Every op this host has seen name a resource, counted per kind. The question this answers is the
/// one no per-draw instrument could: who writes a resource the frame reads, and do we run that op?
#[derive(Clone, Copy, Default)]
pub struct ResourceOps {
    pub dispatch: u64,
    pub draw_into: u64,
    pub draw_uav: u64,
    pub copy: u64,
    pub reads: u64,
    pub first_frame: u64,
    pub last_frame: u64,
}

fn resource_ops() -> &'static std::sync::Mutex<std::collections::HashMap<u64, ResourceOps>> {
    static OPS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<u64, ResourceOps>>> =
        std::sync::OnceLock::new();
    OPS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Notes one op naming `resource`. `kind` is `dispatch`, `draw_into`, `copy` or `reads`.
pub fn note_resource_op(resource: u64, kind: &str, frame: u64) {
    if resource == 0 {
        return;
    }
    let mut ops = resource_ops().lock().expect("the resource-op census lock");
    if ops.len() >= 16384 && !ops.contains_key(&resource) {
        return;
    }
    let entry = ops.entry(resource).or_default();
    match kind {
        "dispatch" => entry.dispatch += 1,
        "draw_into" => entry.draw_into += 1,
        "draw_uav" => entry.draw_uav += 1,
        "copy" => entry.copy += 1,
        "reads" => entry.reads += 1,
        _ => {}
    }
    if entry.first_frame == 0 {
        entry.first_frame = frame;
    }
    entry.last_frame = frame;
}

/// Prints the four busiest resources with every op kind, `never` where a kind has no op. Called at a
/// bounded pair of frames so the line arrives early and once.
pub fn print_resource_ops(frame: u64, compute_ran: bool) {
    let ops = resource_ops().lock().expect("the resource-op census lock");
    let mut rows: Vec<(u64, ResourceOps)> = ops.iter().map(|(key, value)| (*key, *value)).collect();
    rows.sort_by_key(|(_, value)| {
        std::cmp::Reverse(value.dispatch + value.draw_into + value.copy + value.reads)
    });
    tracing::warn!(
        frame,
        resources = rows.len(),
        "resource-ops: every op that names a resource, counted per kind, for the busiest four"
    );
    for (resource, row) in rows.iter().take(4) {
        tracing::warn!(
            frame,
            resource = format_args!("0x{resource:x}"),
            dispatch = if row.dispatch == 0 { "never".to_owned() } else { format!("{}", row.dispatch) },
            draw_into = if row.draw_into == 0 { "never".to_owned() } else { format!("{}", row.draw_into) },
            draw_uav = if row.draw_uav == 0 { "never".to_owned() } else { format!("{}", row.draw_uav) },
            copy = if row.copy == 0 { "never".to_owned() } else { format!("{}", row.copy) },
            reads = if row.reads == 0 { "never".to_owned() } else { format!("{}", row.reads) },
            first_frame = row.first_frame,
            last_frame = row.last_frame,
            compute = if row.dispatch == 0 {
                "n/a"
            } else if compute_ran {
                "ran=yes"
            } else {
                "ran=no reason=no-compute-pipeline-was-ever-built"
            },
            "resource-op: one resource, and every op kind this host saw name it"
        );
    }
    print_copy_census();
}

/// `VICTORY_DRAW_MAP=1`: every resource the frame's draws name, with what is inside each. A map, not a
/// verdict: a row whose scan finds nothing is a finding, and a row that could not be scanned says so.
pub fn draw_map() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DRAW_MAP").is_some())
}

/// How many draws the map covers: the frame's own draws come first, and the painter's state is the third
/// pipeline this host builds rather than one of the first three draws, so three was a bound that hid it.
const MAP_DRAWS_CAP: u64 = 12;

/// How many 4 KiB pages of one resource the map looks at: a 174 MB buffer is 44,544 of them, and the line
/// prints how many it read, so an empty verdict cannot stand for a scan that stopped early.
const MAP_PAGES: u64 = 8192;

/// The first dword of every scanned page that holds anything, and where the first of them is.
///
/// The sample is four bytes at each page boundary, not the whole page: a 174 MB buffer is
/// 44,544 pages, and reading all of it on every draw costs more than the frame does. The
/// returned count is pages sampled and the note says so in words, so an empty answer is a
/// statement about the head dword of each sampled page and never a claim about the range.
/// A page this host cannot read is counted as unreadable rather than as empty.
fn map_scan(read: Reader<'_>, address: u64, bytes: u64) -> (u64, u64, u64, String) {
    let pages = bytes / 4096;
    if address == 0 || pages == 0 {
        return (pages, 0, 0, "cannot compute reason=no-page-to-read".to_owned());
    }
    let limit = pages.min(MAP_PAGES);
    let mut nonzero = 0u64;
    let mut unreadable = 0u64;
    let mut first = String::new();
    let mut word = [0u8; 4];
    for page in 0..limit {
        let at = address + page * 4096;
        if read(at, &mut word) {
            if word != [0u8; 4] {
                nonzero += 1;
                if first.is_empty() {
                    first = format!(
                        "off=0x{:x} dword=0x{:08x}",
                        page * 4096,
                        u32::from_le_bytes(word)
                    );
                }
            }
        } else {
            unreadable += 1;
        }
    }
    if first.is_empty() {
        first = format!(
            "none: no sampled page's first four bytes are nonzero (head sample, unreadable={unreadable})"
        );
    }
    (pages, limit, nonzero, first)
}

/// One row per thing a frame draw names: its targets, the slots its own set filled, the texel buffers it
/// reads, its root descriptors and its table entries. `id` is the resource the loader recorded; `at` is the
/// address a descriptor names, resolved back to a resource by the range it lands in.
#[allow(clippy::too_many_arguments)]
fn enumerate_draw(
    draw: u64,
    key: u64,
    target: u64,
    depth: Option<u64>,
    root_cbv: Option<u64>,
    root_srv: Option<u64>,
    root_uav: Option<u64>,
    table: Option<u64>,
    windows: &[(u32, u64, u64)],
    built: Option<&Built>,
    resources: &HashMap<u64, Resource>,
    read: Reader<'_>,
) {
    struct Row {
        kind: &'static str,
        binding: String,
        id: Option<u64>,
        at: u64,
        bytes: u64,
        note: String,
    }
    let mut rows: Vec<Row> = Vec::new();
    rows.push(Row {
        kind: "target",
        binding: "pass".to_owned(),
        id: Some(target),
        at: 0,
        bytes: 0,
        note: String::new(),
    });
    if let Some(depth) = depth {
        rows.push(Row {
            kind: "target",
            binding: "depth".to_owned(),
            id: Some(depth),
            at: 0,
            bytes: 0,
            note: String::new(),
        });
    }
    for (set, binding, resource, kind) in built.map(|built| built.sampled.as_slice()).unwrap_or(&[]) {
        let what = match *kind {
            vk::DescriptorType::SAMPLED_IMAGE => "srv-image",
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => "texel",
            vk::DescriptorType::STORAGE_BUFFER => "storage-buffer",
            vk::DescriptorType::UNIFORM_BUFFER => "cbv",
            _ => "other-slot",
        };
        rows.push(Row {
            kind: what,
            binding: format!("s{set}/b{binding}"),
            id: Some(*resource),
            at: 0,
            bytes: 0,
            note: String::new(),
        });
    }
    let texel_resources = built.map(|built| built.texel_sampled.as_slice()).unwrap_or(&[]);
    for (at, resource) in texel_resources.iter().enumerate() {
        rows.push(Row {
            kind: "texel-buffer",
            binding: format!("texel[{at}]"),
            id: Some(*resource),
            at: 0,
            bytes: 0,
            note: String::new(),
        });
    }
    for (set, binding) in built.map(|built| built.storage.as_slice()).unwrap_or(&[]) {
        rows.push(Row {
            kind: "storage-window",
            binding: format!("s{set}/b{binding}"),
            id: None,
            at: windows
                .iter()
                .find(|(other, _, _)| other == binding)
                .map(|(_, page, _)| *page)
                .unwrap_or(0),
            bytes: WINDOW_BYTES,
            note: match windows.iter().find(|(other, _, _)| other == binding) {
                Some((_, page, bias)) => {
                    format!("host-window-refilled-from-guest-page=0x{page:x} bias=0x{bias:x}")
                }
                None => "host-window-refilled-from-guest-pages".to_owned(),
            },
        });
    }
    for (kind, at) in [("root-cbv", root_cbv), ("root-srv", root_srv), ("root-uav", root_uav)] {
        if let Some(at) = at {
            rows.push(Row {
                kind,
                binding: "root".to_owned(),
                id: None,
                at,
                bytes: 0,
                note: String::new(),
            });
        }
    }
    if let Some(table) = table {
        for slot in 0..64u64 {
            let at = read_u64(read, table.wrapping_add(slot * 32).wrapping_add(8)).unwrap_or(0);
            if at == 0 {
                continue;
            }
            rows.push(Row {
                kind: "table",
                binding: format!("table[{slot}]"),
                id: None,
                at,
                bytes: 0,
                note: String::new(),
            });
        }
    }
    const ROW_CAP: usize = 96;
    tracing::warn!(
        draw,
        state = format_args!("0x{key:x}"),
        rows = rows.len(),
        "draw-map: begin: every resource this draw names, one row each"
    );
    let mut scanned: HashMap<(u64, u64), (u64, u64, u64, String)> = HashMap::new();
    let mut holds = 0u64;
    for row in rows.iter().take(ROW_CAP) {
        let window_row = row.kind == "storage-window";
        let (id, address, bytes, offset, how) = if window_row {
            let held = containing_id(resources, row.at);
            let left = held
                .map(|(_, entry)| entry.bytes.saturating_sub(row.at - entry.address))
                .unwrap_or(0);
            (
                held.map(|(id, _)| id),
                row.at,
                left.min(WINDOW_BYTES),
                0,
                "window-guest-range",
            )
        } else {
            match row.id {
                Some(id) => match resources.get(&id) {
                Some(entry) => (Some(id), entry.address, entry.bytes, 0u64, "recorded-by-id"),
                None => (Some(id), 0, 0, 0, "cannot compute reason=no-such-resource-id"),
            },
                None if row.at != 0 => match containing_id(resources, row.at) {
                Some((id, entry)) => (
                    Some(id),
                    entry.address,
                    entry.bytes,
                    row.at - entry.address,
                    "recorded-by-address",
                ),
                None => (None, row.at, row.bytes, 0, "cannot compute reason=address-is-in-no-resource"),
            },
            None => (None, 0, row.bytes, 0, "names-no-title-resource"),
            }
        };
        let (pages, read_pages, nonzero, first) = if how.starts_with("recorded")
            || (window_row && bytes >= 4096)
        {
            scanned
                .entry((address, bytes))
                .or_insert_with(|| map_scan(read, address, bytes))
                .clone()
        } else {
            (bytes / 4096, 0, 0, "not scanned".to_owned())
        };
        if nonzero > 0 {
            holds += 1;
        }
        tracing::warn!(
            draw,
            state = format_args!("0x{key:x}"),
            kind = row.kind,
            binding = %row.binding,
            resource = format_args!("0x{address:x}"),
            id = %id.map(|id| format!("0x{id:x}")).unwrap_or_else(|| "none".to_owned()),
            offset = format_args!("0x{offset:x}"),
            bytes,
            pages,
            sampled_pages = read_pages,
            sample = "head 4 bytes of each page",
            nonzero_sampled_pages = %if read_pages == 0 {
                "cannot compute".to_owned()
            } else {
                format!("{nonzero}")
            },
            first_nonzero = %first,
            how,
            note = %row.note,
            "draw-map: one thing this draw binds or samples, and what the guest bytes behind it hold"
        );
    }
    tracing::warn!(
        draw,
        state = format_args!("0x{key:x}"),
        rows = rows.len(),
        printed = rows.len().min(ROW_CAP),
        with_data = holds,
        dropped = rows.len().saturating_sub(ROW_CAP),
        "draw-map: end"
    );
}

/// `VICTORY_ARENA_ZERO=1`: the title's contract is that the platform places its arena at window offset 0, and
/// the kernel's descriptor carries base 0 / bias 0 as a constant on every draw. A 64 KiB window over a page this
/// host chose is not that placement, so this binds the console buffer itself, at offset 0, for `b31` and `b2`.
pub fn arena_zero() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ARENA_ZERO").is_some())
}

static ARENA_ID: AtomicU64 = AtomicU64::new(0);
static ARENA_BUFFER: AtomicU64 = AtomicU64::new(0);
static ARENA_BYTES: AtomicU64 = AtomicU64::new(0);
static ARENA_MAPPED: AtomicU64 = AtomicU64::new(0);
static ARENA_LAST_PAGE: AtomicU64 = AtomicU64::new(u64::MAX);

/// The buffer a shader's own addresses are resolved against: the largest buffer resource this host recorded, and
/// only one big enough to be an arena rather than a constant block.
fn arena_resource(resources: &HashMap<u64, Resource>) -> Option<(u64, &Resource)> {
    resources
        .iter()
        .filter(|(_, entry)| entry.is_buffer() && entry.address != 0 && entry.bytes >= 64 << 20)
        .max_by_key(|(_, entry)| entry.bytes)
        .map(|(id, entry)| (*id, entry))
}

fn arena_note(id: u64, buffer: u64, bytes: u64, mapped: bool) {
    ARENA_ID.store(id, Ordering::Relaxed);
    ARENA_BUFFER.store(buffer, Ordering::Relaxed);
    ARENA_BYTES.store(bytes, Ordering::Relaxed);
    ARENA_MAPPED.store(if mapped { 1 } else { 0 }, Ordering::Relaxed);
}

/// Once a frame, beside the loop line: whether the arena is placed at offset 0 of the console buffer, and whether
/// the ring page the frame reads is advancing. An index that advances over empty pages says the producer is missing.
fn print_arena_line() {
    let bytes = ARENA_BYTES.load(Ordering::Relaxed);
    let offset = LOOP_RING_OFFSET.load(Ordering::Relaxed);
    let page = offset / RING_STRIDE;
    let was = ARENA_LAST_PAGE.swap(page, Ordering::Relaxed);
    let advance = if was == u64::MAX || was > page {
        "cannot compute"
    } else {
        ""
    };
    let moved = if advance.is_empty() { format!("{}", page - was) } else { advance.to_owned() };
    tracing::warn!(
        arena_zero = if arena_zero() { "yes" } else { "no" },
        id = format_args!("0x{:x}", ARENA_ID.load(Ordering::Relaxed)),
        buffer = format_args!("0x{:x}", ARENA_BUFFER.load(Ordering::Relaxed)),
        bytes,
        window_offset = 0,
        mapped = if ARENA_MAPPED.load(Ordering::Relaxed) == 1 { "yes" } else { "no" },
        content = "guest-copy-not-taken: the object holds no upload",
        ring_page_index = page,
        ring_page_advance = %moved,
        "arena: the buffer the data window names, placed at window offset 0, and which ring page the frame reads"
    );
}

/// The ring the frame's root SRVs read: one page per frame, rotating by this stride. Named here because the
/// frame-loop line and the copy census both have to say whether a page is inside it, and two constants that
/// disagree would be two answers.
pub const RING_STRIDE: u64 = 1 << 17;

static LOOP_PRESENTS: AtomicU64 = AtomicU64::new(0);
static LOOP_DRAWS: AtomicU64 = AtomicU64::new(0);
static LOOP_LAST_PRESENT: AtomicU64 = AtomicU64::new(u64::MAX);
static LOOP_RING_BASE: AtomicU64 = AtomicU64::new(0);
static LOOP_RING_OFFSET: AtomicU64 = AtomicU64::new(0);
/// `[15, 16, 17, sources-that-are-not-readable, copies-into-the-ring, sources-at-or-above-4 GiB]`.
static COPY_TOTALS: std::sync::Mutex<[u64; 6]> = std::sync::Mutex::new([0; 6]);

/// The ring page this draw's root SRV named, recorded for the frame-loop line.
fn note_ring_page(base: u64, offset: u64) {
    LOOP_RING_BASE.store(base, Ordering::Relaxed);
    LOOP_RING_OFFSET.store(offset, Ordering::Relaxed);
}

/// One issued draw, for the frame-loop line.
fn note_issued_draw() {
    LOOP_DRAWS.fetch_add(1, Ordering::Relaxed);
}

/// The frame loop's own numbers, at most once a second: presents (the loader's own stamp changing), draws, the
/// ring page the frame reads, and whether that page holds a dword. A page index that advances over empty pages
/// says the ring's producer is missing; an index that never advances says the title is not cycling at all.
fn note_frame_loop(read: Reader<'_>, present: u64) {
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    if present != u64::MAX {
        let was = LOOP_LAST_PRESENT.swap(present, Ordering::Relaxed);
        if was != present {
            LOOP_PRESENTS.fetch_add(1, Ordering::Relaxed);
        }
    }
    let now = std::time::Instant::now();
    let due = {
        let mut held = LAST.lock().unwrap_or_else(|error| error.into_inner());
        match *held {
            Some(last) if now.duration_since(last).as_millis() < 1000 => false,
            _ => {
                *held = Some(now);
                true
            }
        }
    };
    if !due {
        return;
    }
    let base = LOOP_RING_BASE.load(Ordering::Relaxed);
    let offset = LOOP_RING_OFFSET.load(Ordering::Relaxed);
    let page = base + (offset / RING_STRIDE) * RING_STRIDE;
    let (written, nonzero, first) = if base == 0 {
        ("cannot compute", 0u64, "no-ring-page-yet".to_owned())
    } else {
        let mut words = [0u32; 32];
        let mut bytes = [0u8; 128];
        if read(page, &mut bytes) {
            for (index, word) in words.iter_mut().enumerate() {
                *word = u32::from_le_bytes([
                    bytes[index * 4],
                    bytes[index * 4 + 1],
                    bytes[index * 4 + 2],
                    bytes[index * 4 + 3],
                ]);
            }
            let held = words.iter().filter(|word| **word != 0).count();
            (
                if held > 0 { "yes" } else { "no" },
                held as u64,
                format!("first_dword=0x{:08x}", words[0]),
            )
        } else {
            ("cannot compute reason=page-not-readable", 0, "unreadable".to_owned())
        }
    };
    tracing::warn!(
        presents = LOOP_PRESENTS.load(Ordering::Relaxed),
        draws = LOOP_DRAWS.load(Ordering::Relaxed),
        ring_base = format_args!("0x{base:x}"),
        ring_page = format_args!("0x{page:x}"),
        page_index = offset / RING_STRIDE,
        ring_written = written,
        nonzero_dwords = nonzero,
        first = %first,
        "frame-loop: presents, draws, the ring page the frame's root SRV names, and whether it holds anything"
    );
    print_arena_line();
}

/// What a copy named, with the argument semantics read off the loader's own slot table rather than assumed:
/// every argument that lands in a recorded resource with its offset, whether that resource is the ring, whether
/// the source's own range is readable end to end, and whether the source sits at or above 4 GiB. A copy from an
/// unmapped console range moves zeroes and reports success, which is why the counters matter more than the page.
fn note_copy_slot(slot: u32, args: [u64; 6], resources: &HashMap<u64, Resource>, read: Reader<'_>) {
    static PRINTED: AtomicU64 = AtomicU64::new(0);
    let name = match slot {
        15 => "CopyBufferRegion",
        16 => "CopyTextureRegion",
        17 => "CopyResource",
        _ => "copy",
    };
    let mut seen_unreadable = 0u64;
    let mut seen_in_ring = 0u64;
    let mut seen_high = 0u64;
    let mut resolved = 0u64;
    let mut detail: Vec<String> = Vec::new();
    // The two arguments a PC copy names a resource in are the front of the recorded set; every one of them is
    // described rather than assigned a role, because the role differs per entry point and a guess would print
    // a source where the destination is.
    for at in 1..5usize {
        let argument = args[at];
        if argument == 0 {
            continue;
        }
        let Some((id, entry)) = containing_id(resources, argument) else {
            detail.push(format!("a{at}=0x{argument:x}:in-no-resource"));
            continue;
        };
        resolved += 1;
        let offset = argument - entry.address;
        let in_ring = entry.bytes >= 64 << 20;
        let mut word = [0u8; 4];
        let head = read(argument, &mut word);
        let tail_at = entry.address + entry.bytes.saturating_sub(4);
        let tail = read(tail_at, &mut word);
        if !head || !tail {
            seen_unreadable += 1;
        }
        if in_ring {
            seen_in_ring += 1;
        }
        if argument >= 0x1_0000_0000 {
            seen_high += 1;
        }
        detail.push(format!(
            "a{at}=0x{argument:x}:id=0x{id:x}:off=0x{offset:x}:bytes={}:head={}:tail={}:ring={}",
            entry.bytes,
            if head { "readable" } else { "unreadable" },
            if tail { "readable" } else { "unreadable" },
            if in_ring { "yes" } else { "no" }
        ));
    }
    {
        let mut totals = COPY_TOTALS.lock().unwrap_or_else(|error| error.into_inner());
        match slot {
            15 => totals[0] += 1,
            16 => totals[1] += 1,
            17 => totals[2] += 1,
            _ => {}
        }
        totals[3] += seen_unreadable;
        totals[4] += seen_in_ring;
        totals[5] += seen_high;
    }
    let which = PRINTED.fetch_add(1, Ordering::Relaxed);
    if which < 8 {
        tracing::warn!(
            slot,
            copy = name,
            resolved,
            args = %detail.join(" "),
            "copy-verify: a copy's arguments, each described by what it resolves to"
        );
    }
}

/// The copy counters, once per window: a zero here is the measurement that no copy happened, which a missing
/// `copy-named:` line only implies.
pub fn print_copy_census() {
    let totals = *COPY_TOTALS.lock().unwrap_or_else(|error| error.into_inner());
    tracing::warn!(
        copy_buffer_region = totals[0],
        copy_texture_region = totals[1],
        copy_resource = totals[2],
        sources_unreadable = totals[3],
        args_inside_ring = totals[4],
        args_at_or_above_4gib = totals[5],
        classification = "by-name: a copy that never reaches a copy slot is invisible here, and the three per-name zeros are that classification rather than a count of nothing",
        "copy-verify: every copy this host saw, and how many named a range it cannot read or the ring itself"
    );
}

/// `GDK_SAMPLE_REFRESH=1`: copy the title's bytes into a sampled texel buffer again at the draw
/// that reads it, instead of leaving the snapshot taken when the pipeline was built.
pub fn sample_refresh() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GDK_SAMPLE_REFRESH").ok().as_deref() == Some("1"))
}

/// The page the console's own 32-bit writers wrote most, with how many writes and the object they
/// were made on. `None` until one write has been replayed and filed.
pub fn console_window_page() -> Option<ConsolePage> {
    let mut best: Option<ConsolePage> = None;
    for entry in console_write_pages() {
        if entry.slot != 71 {
            continue;
        }
        match best {
            Some(current) if current.writes >= entry.writes => {}
            _ => best = Some(entry),
        }
    }
    best
}

/// Whether the painting stage's windows are filled from the Vulkan object behind a resource rather than from the
/// guest bytes the title's shadow holds. `VICTORY_GPU_WINDOW` is the one switch.
pub fn gpu_window() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_WINDOW").is_some())
}

/// How much of a resource this host is willing to put in device memory for that fill: a page is all a window reads,
/// and a 182 MiB title buffer is not worth the phone's memory to answer the question.
const GPU_RESOURCE_CAP: u64 = 256 << 20;

/// What every resource object together may take: two hundred of them at the per-resource cap would be the whole of
/// the phone's memory, and a refusal that says so is better than a title that cannot allocate.
const GPU_RESOURCE_TOTAL: u64 = 1 << 30;

/// Whether a storage binding is pointed at the resource's own Vulkan object instead of the 64 KiB window this host
/// refills from guest memory. `VICTORY_RESOURCE_BUFFERS` is the one switch, and [`storage_range`] is the arithmetic
/// that puts the page inside the object without moving the address model the modules were translated for.
pub fn resource_buffers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESOURCE_BUFFERS").is_some())
}

/// Where a 64 KiB window's page sits inside a resource's own buffer, as `(offset, range)`: `None` when the page is not
/// this resource's, when the offset is past it, or when nothing of the page is left.
///
/// The offset keeps the address model: a storage binding always sees exactly what the window showed it at offset 0, so
/// `b2`'s plain dword offsets and `b31`'s biased ones read the same addresses in the object as they did in the window.
/// The only difference is that a write lands in the object rather than in a buffer this host refills.
pub fn storage_range(page: u64, base: u64, bytes: u64, window: u64) -> Option<(u64, u64)> {
    if bytes == 0 || page < base {
        return None;
    }
    let offset = page - base;
    if offset >= bytes {
        return None;
    }
    let left = bytes - offset;
    Some((offset, left.min(window)))
}

/// How many of the console's own writes this process has performed, beside [`writes_dropped`].
pub fn writes_replayed() -> u64 {
    WRITES_REPLAYED.load(Ordering::Relaxed)
}

static WRITES_REPLAYED: AtomicU64 = AtomicU64::new(0);
static WRITE_REPLAY_LINES: AtomicU64 = AtomicU64::new(0);
use std::ffi::CString;

use anyhow::{Context, Result, anyhow, bail};
use ash::vk;

use super::pipeline::{self, D3d12Blend, D3d12Depth, D3d12Raster, Graphics, Output, Stage, State, Target as Pass};
use super::{Image, descriptor};

/// The slots this executor acts on, by the Xbox list's numbering (the table the
/// Windows host installs, `crate::list`): the console's own methods start at
/// 0x198 for the clears, which is why the clear is 52 and not 46.
pub mod slot {
    pub const DRAW: u32 = 12;
    pub const DRAW_INDEXED: u32 = 13;
    pub const TOPOLOGY: u32 = 20;
    pub const VIEWPORT: u32 = 21;
    pub const SCISSOR: u32 = 22;
    pub const PIPELINE: u32 = 25;
    pub const ROOT_TABLE: u32 = 36;
    pub const ROOT_32: u32 = 38;
    pub const ROOT_32S: u32 = 40;
    pub const ROOT_CBV: u32 = 42;
    pub const ROOT_SRV: u32 = 44;
    /// `CreateCommittedResource`: the title making a resource, which this executor drains.
    pub const CREATE_RESOURCE: u32 = 127;
    /// `SetGraphicsRootUnorderedAccessView`: a UAV bound as a root descriptor instead of in a table. The loader names
    /// it and this host has never acted on it, which is why it has to be counted: a UAV census that scanned tables only
    /// would call a title's writes impossible while this slot carried one.
    pub const ROOT_UAV: u32 = 46;
    pub const INDEX_BUFFER: u32 = 47;
    pub const VERTEX_BUFFERS: u32 = 48;
    pub const TARGETS: u32 = 50;
    pub const CLEAR_TARGET: u32 = 52;
    /// The console's own writers -- `Write32BitValueBottomOfPipeX` and its 64-bit sibling. The loader records them
    /// and this executor has no arm for them, which is why a table page reads zero.
    pub const WRITE32: u32 = 71;
    pub const WRITE64: u32 = 72;
}

/// How many of the console's own writes this process has recorded and never performed.
///
/// A non-zero count beside every candidate page reading zero is the pair of facts that names the fault: the table is
/// empty because nothing wrote it, not because a walk chose the wrong page.
pub fn writes_dropped() -> u64 {
    WRITES_DROPPED.load(Ordering::Relaxed)
}

static WRITES_DROPPED: AtomicU64 = AtomicU64::new(0);
static WRITE_LINES: AtomicU64 = AtomicU64::new(0);

/// One page the console's own writes have landed on: how many, the slot that wrote it, and where the first one
/// went.
///
/// The seeding write is kept because a count alone cannot say *where* in the page the writes land: a page with two
/// hundred thousand stores and three nonzero dwords in its first 256 bytes is either a page written far from its
/// base or a page barely written at all, and the destination is what tells the two apart.
#[derive(Clone, Copy, Debug)]
pub struct ConsolePage {
    pub page: u64,
    pub writes: u64,
    pub slot: u32,
    /// The first destination this page was written at, verbatim.
    pub first: u64,
    /// The guest return address of that first write: the title's own call site.
    pub from: u64,
    /// That write's first argument, which is the object the call was made on.
    pub object: u64,
}

/// Every page the console's own writes have landed on, in the order each first appeared.
///
/// Four hundred thousand writes could be two pages or two hundred, and a walk can only read the pages it is told
/// about, so the destination of every replayed write is filed here. The registry is the whole set, so
/// [`console_pages`] is exact; only the print and the walk over it are capped.
static CONSOLE_WRITES: std::sync::Mutex<Vec<ConsolePage>> = std::sync::Mutex::new(Vec::new());

/// Files one performed write against the page it landed on.
fn file_console_write(pages: &mut Vec<ConsolePage>, page: u64, at: u64, slot: u32, from: u64, object: u64) {
    match pages.iter_mut().find(|entry| entry.page == page) {
        Some(entry) => entry.writes += 1,
        None => pages.push(ConsolePage {
            page,
            writes: 1,
            slot,
            first: at,
            from,
            object,
        }),
    }
}

fn record_console_write(page: u64, at: u64, slot: u32, from: u64, object: u64) {
    let mut pages = CONSOLE_WRITES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    file_console_write(&mut pages, page, at, slot, from, object);
}

fn console_registry() -> std::sync::MutexGuard<'static, Vec<ConsolePage>> {
    CONSOLE_WRITES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Every page the console's own writes have landed on, with its write count, in first-appearance order.
pub fn console_write_pages() -> Vec<ConsolePage> {
    console_registry().clone()
}

/// How many distinct pages the console's own writes have landed on. Exact: the registry is not capped.
pub fn console_pages() -> u64 {
    console_registry().len() as u64
}

/// How many performed writes the registry holds: the same total as [`writes_replayed`] when every one landed.
pub fn console_writes() -> u64 {
    console_registry().iter().map(|entry| entry.writes).sum()
}

/// Prints the pages the console's own writes landed on, and the writes counted per page, at every census.
///
/// Every census, not once: a page's line printed only when it first appears says `writes=1` while the census beside
/// it says the run made four hundred thousand, and a per-page count that cannot agree with the total is a print
/// that cannot be trusted for anything. The count here is the run's, as of this census.
pub fn report_console_pages() {
    const CAP: usize = 8;
    let pages = console_write_pages();
    for entry in pages.iter().take(CAP) {
        tracing::warn!(
            page = format_args!("0x{:x}", entry.page),
            writes = entry.writes,
            slot = entry.slot,
            first = format_args!("0x{:x}", entry.first),
            "console-page: a page the console's own writes landed on"
        );
    }
    if pages.len() > CAP {
        let more = pages.len() - CAP;
        tracing::warn!(cap = CAP, more, "console-page: further pages capped");
    }
}

/// The words of a dump, each one rendered as the number it is in memory: little-endian dwords, eight hex digits,
/// no separators. A dump whose byte order is read the wrong way is a dump that lies quietly, so it is one function
/// with its own test rather than two format strings built in place.
fn hex_dwords(bytes: &[u8]) -> String {
    bytes
        .chunks_exact(4)
        .map(|word| format!("{:08x}", u32::from_le_bytes([word[0], word[1], word[2], word[3]])))
        .collect::<Vec<_>>()
        .join("")
}

/// Dumps the words of each console page, once per page, bounded: the page's first 64 dwords and the 16 dwords at
/// the first destination it was written at.
///
/// No interpretation: the words, the slot, the destination that seeded the page and the title's own return address,
/// so the reading is made from the bytes rather than from the name this host gives the slot.
pub fn dump_console_pages(read: &dyn Fn(u64, &mut [u8]) -> bool) {
    const PAGE_CAP: usize = 4;
    const BASE: usize = 256;
    const REGION: usize = 64;
    static DUMPED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    let pages = console_write_pages();
    let mut dumped = DUMPED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for entry in pages.iter().take(PAGE_CAP) {
        if dumped.contains(&entry.page) {
            continue;
        }
        dumped.push(entry.page);
        let mut head = [0u8; BASE];
        let head_readable = read(entry.page, &mut head);
        let mut region = [0u8; REGION];
        let at = entry.first & !0xF;
        let region_readable = read(at, &mut region);
        tracing::warn!(
            page = format_args!("0x{:x}", entry.page),
            writes = entry.writes,
            slot = entry.slot,
            first = format_args!("0x{:x}", entry.first),
            from = format_args!("0x{:x}", entry.from),
            object = format_args!("0x{:x}", entry.object),
            base = %if head_readable {
                hex_dwords(&head)
            } else {
                "unreadable".to_string()
            },
            "console-dump: a console page, its first 64 dwords and the write that seeded it"
        );
        tracing::warn!(
            page = format_args!("0x{:x}", entry.page),
            at = format_args!("0x{at:x}"),
            slot = entry.slot,
            region = %if region_readable {
                hex_dwords(&region)
            } else {
                "unreadable".to_string()
            },
            "console-dump: the 16 dwords at the first destination this page was written at"
        );
    }
}


/// The description bytes of every pipeline state this host has been handed, by handle. The
/// executor's `resources` table holds committed resources, not states: a compute state reaches the
/// host through the bridge's pipeline record and lives here, which is why a description read
/// against `resources` finds nothing.
static STATE_BYTES: std::sync::OnceLock<std::sync::Mutex<HashMap<u64, Vec<u8>>>> =
    std::sync::OnceLock::new();

fn state_bytes_table() -> &'static std::sync::Mutex<HashMap<u64, Vec<u8>>> {
    STATE_BYTES.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Keeps one state's description, bounded: a state description is a few hundred bytes, and a
/// description larger than a page is not one this host reads.
pub fn note_state_bytes(handle: u64, bytes: &[u8]) {
    if bytes.is_empty() || bytes.len() > 4096 {
        return;
    }
    let mut table = state_bytes_table().lock().expect("the state table lock");
    table.insert(handle, bytes.to_vec());
}

/// One state's description, if this host was handed it.
pub fn state_description(handle: u64) -> Option<Vec<u8>> {
    let table = state_bytes_table().lock().ok()?;
    table.get(&handle).cloned()
}

/// A resource the title committed, as the loader reported it.
#[derive(Clone, Copy, Debug)]
pub struct Resource {
    /// `D3D12_RESOURCE_DESC`, the 56 bytes the title wrote.
    pub description: [u8; 56],
    /// The memory this process owns for it. The guest's addresses are the
    /// host's: one address space, so a shader's texels are at this pointer.
    pub address: u64,
    pub bytes: u64,
}

impl Default for Resource {
    fn default() -> Self {
        Resource {
            description: [0u8; 56],
            address: 0,
            bytes: 0,
        }
    }
}

impl Resource {
    fn word(&self, at: usize) -> u32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&self.description[at..at + 4]);
        u32::from_le_bytes(b)
    }

    fn quad(&self, at: usize) -> u64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&self.description[at..at + 8]);
        u64::from_le_bytes(b)
    }

    /// 1 is a buffer, 2 a 1D texture, 3 a 2D texture.
    pub fn dimension(&self) -> u32 {
        self.word(0)
    }

    pub fn width(&self) -> u64 {
        self.quad(16)
    }

    pub fn height(&self) -> u32 {
        self.word(24)
    }

    /// The Microsoft format number.
    pub fn format(&self) -> u32 {
        self.word(32)
    }

    pub fn is_buffer(&self) -> bool {
        self.dimension() == 1
    }

    /// `DepthOrArraySize` at +28: a 3D texture's depth, or a 2D array's slice count. One
    /// number for two meanings, which is how the description carries it.
    pub fn depth_or_array(&self) -> u32 {
        u32::from(u16::from_le_bytes([self.description[28], self.description[29]]))
    }

    /// `MipLevels` at +30.
    pub fn mips(&self) -> u32 {
        u32::from(u16::from_le_bytes([self.description[30], self.description[31]]))
    }
}

/// One of the title's closed lists.
#[derive(Clone, Debug, Default)]
pub struct List {
    pub slots: Vec<u32>,
    pub args: Vec<[u64; 6]>,
    pub from: Vec<u64>,
    /// The present that offered this list, stamped by the loader before its delta
    /// loop. A batch that stops at a stamp change is one present's work, which is
    /// what a display samples; a batch that does not is several frames in one pass.
    pub present: u64,
}

impl List {
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// The `{pointer, count}` pair a state's input layout lives at: the description's own `+0x1E4`/`+0x1EC` pair, or the
/// `INPUT_LAYOUT` subobject's body in a `{size, pointer}` stream. Found through the same walk `stream_description`
/// takes, so the snapshot and the description conversion cannot disagree about where the layout is.
pub fn layout_pair(bytes: &[u8], kind: PipelineKind) -> Option<(u64, u32)> {
    let streamed = !matches!(kind, PipelineKind::Description) && bytes.len() != 0x248;
    if !streamed {
        if bytes.len() < 0x1F0 {
            return None;
        }
        let at = u64::from_le_bytes(bytes[0x1E4..0x1EC].try_into().ok()?);
        let count = u32::from_le_bytes(bytes[0x1EC..0x1F0].try_into().ok()?);
        return Some((at, count));
    }
    let chosen = match greedy(bytes) {
        Some(walked) if walked.last().map(|entry| entry.2) != Some(0) => {
            walked.iter().map(|entry| (entry.0, entry.1)).collect::<Vec<_>>()
        }
        _ => segmentations(bytes).first().cloned()?,
    };
    for (tag, payload) in chosen {
        if tag != 12 {
            continue;
        }
        let (_, _, size, _) = *subobject(tag)?;
        if payload + size > bytes.len() || payload + 12 > bytes.len() {
            continue;
        }
        let at = u64::from_le_bytes(bytes[payload..payload + 8].try_into().ok()?);
        let count = u32::from_le_bytes(bytes[payload + 8..payload + 12].try_into().ok()?);
        return Some((at, count));
    }
    None
}

/// Copies the element array a state's description points at, and does it **now**.
///
/// `CreatePipelineState` promises the array is valid only for the duration of the call, and this host used to walk the
/// pointer at build time instead: by then the title had freed the array, so a freed one read as a plausible layout
/// with an impossible format (97 `BC7_TYPELESS`, 111 `AI44`) and a reused one read as nothing at all. One state, two
/// different element sets, 612 refusals in a single window.
pub fn snapshot_layout(bytes: &[u8], kind: PipelineKind, read: Reader<'_>) -> Option<Vec<u8>> {
    let (at, count) = layout_pair(bytes, kind)?;
    let count = count.min(32);
    if at <= 0x10000 || count == 0 {
        return None;
    }
    let mut out = vec![0u8; count as usize * 32];
    if !read(at, &mut out) {
        return None;
    }
    Some(out)
}

/// The elements in a snapshot, in the same four fields `Description::elements` reads: `(format, slot, offset, class)`.
pub fn snapshot_elements(snapshot: &[u8]) -> Vec<(u32, u32, u32, u32)> {
    snapshot
        .chunks_exact(32)
        .map(|element| {
            let word = |at: usize| {
                u32::from_le_bytes(element[at * 4..at * 4 + 4].try_into().expect("four bytes"))
            };
            (word(3), word(4), word(5), word(6))
        })
        .collect()
}

/// One of the title's pipeline states: the blob it was created from, and the form
/// the loader said that blob is.
#[derive(Clone, Debug, Default)]
pub struct PipelineState {
    pub bytes: Vec<u8>,
    pub kind: PipelineKind,
    /// The input-layout element array this state's description pointed at, copied while the title's create call was
    /// still on the stack. Empty when the state names no layout this host can find. See `snapshot_layout`.
    pub layout: Vec<u8>,
}

/// Which of the two forms a pipeline blob arrived in.
///
/// The loader knows this at the call it makes and used to throw it away, which left
/// the host deciding from the length: a subobject stream of exactly the canonical
/// description's size was then silently read as a description. `Unknown` is a
/// loader that did not say, and is decided by length alone — what this host did
/// before the kind crossed the boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PipelineKind {
    #[default]
    Unknown,
    /// `D3D12_GRAPHICS_PIPELINE_STATE_DESC`, through `CreatePipelineState`.
    Description,
    /// A `{size, pointer}` subobject stream, through the device extension.
    Stream,
    /// The title's own 72-byte cache record: a root signature pointer and four
    /// `{pointer, u32 length}` bytecode slices, which is what device slot 67 is
    /// handed. It carries no blend, rasterizer, depth-stencil, format, sample or
    /// topology state at all — the layout is complete, so those fields are absent
    /// rather than unfound (XBOX-15 read the insert path and the value).
    Record,
}

/// Why a recorded draw did not run, one counter per guard.
///
/// `draws` counts the draws that were *issued*, so a frame that records six and
/// issues two used to look like a frame with two draws in it. These are the
/// other four, by the guard that stopped each.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Refusals {
    /// The list had recorded no `SetPipelineState` before the draw.
    pub no_state: u32,
    /// A state was bound and this host holds no pipeline for it.
    pub no_pipeline: u32,
    /// The list bound no target this host could use, so none of its draws ran.
    pub no_target: u32,
    /// The draw asks for zero vertices or zero indices: a command a GPU accepts
    /// and draws nothing with, counted apart from a refusal.
    pub zero_count: u32,
    /// A vertex buffer the draw needed would not upload, so this draw was skipped. Counted apart from the others
    /// because the list itself still ran: one buffer that will not upload used to end the whole list.
    pub upload_failed: u32,
}

/// The frame's two draws, told apart by the title's own vertex data rather than
/// by a state handle, which changes every run: the vertex-fed draw whose first
/// vertex carries colour `0xFFFFFFFF` and every draw whose data does not carry
/// it. Recorded, issued, and the guard that stopped each, so a recorded draw
/// that did not run is always attributed to a reason in the same line.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DrawTally {
    pub recorded: u32,
    pub issued: u32,
    pub no_state: u32,
    pub no_pipeline: u32,
    pub zero_count: u32,
    pub upload_failed: u32,
    /// A draw this host recognised and turned into a clear or dropped by a
    /// switch: it was recorded and nothing was painted by it.
    pub dropped: u32,
}

impl DrawTally {
    pub fn add(&mut self, other: &DrawTally) {
        self.recorded += other.recorded;
        self.issued += other.issued;
        self.no_state += other.no_state;
        self.no_pipeline += other.no_pipeline;
        self.zero_count += other.zero_count;
        self.upload_failed += other.upload_failed;
        self.dropped += other.dropped;
    }

    /// One line, so the pair is always readable side by side.
    pub fn text(&self) -> String {
        format!(
            "rec:{} iss:{} nostate:{} nopipe:{} zero:{} upload:{} dropped:{}",
            self.recorded,
            self.issued,
            self.no_state,
            self.no_pipeline,
            self.zero_count,
            self.upload_failed,
            self.dropped
        )
    }
}

/// What running one list did, for the log and for the frame that shows it.
/// One counter per slot of the console list's table -- 140 is the whole of it --
/// and the first argument each slot was ever seen carrying, which is what names
/// the resource a binding call binds. `Default` by hand because a 140-element
/// array has none of its own here.
#[derive(Debug, Default)]
pub struct SlotCounts {
    pub counts: Vec<u32>,
    pub samples: Vec<u64>,
}

impl SlotCounts {
    /// The table's width: `list.rs` installs 160 slots, and a marked list
    /// has 150 methods — the console's own calls run past 139.
    pub const WIDTH: usize = 160;

    /// One command on `slot`, and the first argument it carried, kept once.
    pub fn count(&mut self, slot: u32, argument: u64) {
        let at = slot as usize;
        if self.counts.len() <= at {
            self.counts.resize(Self::WIDTH, 0);
            self.samples.resize(Self::WIDTH, 0);
        }
        self.counts[at] += 1;
        if self.samples[at] == 0 {
            self.samples[at] = argument;
        }
    }
}

#[derive(Debug, Default)]
pub struct Report {
    pub commands: usize,
    pub clears: u32,
    /// Every command the list recorded, by slot: which call a drawing list
    /// actually makes, for the slots below 64, and a count of the rest. A list
    /// that binds its buffers by a call this host does not act on shows up here
    /// as the slot it used instead.
    pub slots: SlotCounts,
    pub slots_other: u32,
    /// The draws this host issued.
    pub draws: u32,
    /// Every draw the list recorded, issued or refused.
    pub draws_recorded: u32,
    /// The guards that stopped the recorded draws.
    pub refusals: Refusals,
    /// The target the list drew into, as the resource handle the title bound.
    pub target_resource: Option<u64>,
    /// Targets resolved from the copy the loader took of the title's handle array
    /// at record time, unsnapped binds counted apart.
    pub targets_snapshotted: u32,
    pub targets_unsnapped: u32,
    /// The binds where the title's own array, read again at replay, no longer
    /// held the handle that was copied from it: the use-after-return, counted.
    /// This is the receipt, and it is expected to stay large; what goes to zero
    /// is `target_unrecorded`.
    pub targets_pointer_differs: u32,
    /// The lists that bound a depth view this host does not attach, by what the
    /// handle names: a depth view it could bind and does not (the policy), a view
    /// of another kind, a descriptor naming no resource this host recorded, or
    /// memory it cannot read. A label, not a refusal -- the draws into the colour
    /// target run either way -- and `target_depth` is one counter for all four.
    pub depth_bindable: u32,
    pub depth_wrong_kind: u32,
    pub depth_unrecorded: u32,
    pub depth_unreadable: u32,
    /// Whether this host cleared a target in this list, and whether the title
    /// asked for that clear: every list that reaches the draw loop clears its
    /// target, and the title's own clear is one command among hundreds.
    pub cleared: bool,
    pub clear_recorded: bool,
    /// The state handles whose draws did not run, with how many draws each.
    pub refused_states: Vec<(u64, u32)>,
    /// The states this list tried to build and could not.
    pub failed_states: Vec<u64>,
    /// What was recognised and deliberately not run: the site that decided it,
    /// the slot, and the reason. The site is the counter's name, so a census can
    /// be built without parsing the reason text.
    pub skipped: Vec<(&'static str, u32, String)>,
    pub clear_colour: Option<[f32; 4]>,
    pub extent: Option<vk::Extent2D>,
    /// The image the list filled, in the layout a sampler wants.
    pub target: Option<vk::ImageView>,
    /// One draw, described in the terms that decide whether a valid pipeline can
    /// still produce no pixels. Carried here because an event emitted at the draw
    /// itself does not reach the log, while events from the host do.
    pub draw_detail: Option<String>,
    /// The vertex-fed draw: its first vertex carries colour 0xFFFFFFFF.
    pub white: DrawTally,
    /// Every draw whose vertex data carries no white: the fill among them.
    pub other: DrawTally,
}

impl Report {
    /// The tally this draw belongs to, by its own data.
    fn drawn(&mut self, white: bool) -> &mut DrawTally {
        if white {
            &mut self.white
        } else {
            &mut self.other
        }
    }

    /// Records a command this host recognised and did not run, under the name of
    /// the site that decided it. One call per site keeps the census honest: the
    /// tag is the counter, and the reason is for a person reading the log.
    fn skip(&mut self, site: &'static str, slot: u32, why: impl Into<String>) {
        self.skipped.push((site, slot, why.into()));
    }

    /// Counts one declined depth bind by class and names the first eight handles
    /// once, with what each holds. Deduped and capped: this runs on the frame
    /// thread, and a print here must not become the stall it diagnoses.
    fn depth(&mut self, read: Reader<'_>, resources: &HashMap<u64, Resource>, handle: u64) -> Option<u64> {
        let (class, kind, resource) = depth_class(read, resources, handle);
        let answer = if class == "bindable" { Some(resource) } else { None };
        match class {
            "bindable" => self.depth_bindable += 1,
            "wrong_kind" => self.depth_wrong_kind += 1,
            "unrecorded" => self.depth_unrecorded += 1,
            _ => self.depth_unreadable += 1,
        }
        static NAMED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
        let Ok(mut named) = NAMED.lock() else {
            return answer;
        };
        if named.contains(&handle) || named.len() >= 8 {
            return answer;
        }
        named.push(handle);
        tracing::info!(
            depth = format_args!("0x{handle:x}"),
            class,
            kind,
            resource = format_args!("0x{resource:x}"),
            "a depth bind this host declined, and what its handle holds"
        );
        answer
    }
}

/// One state drawn with a stand-in: the colour it paints, why its own program could not be used, the first target its
/// draws reached, and how many draws it has run. A stand-in that replaced a refusal used to be invisible, so a frame
/// painted entirely by `state_colour(key)` -- a hue derived from the state's guest address -- read as `no_pipeline=0`
/// and a healthy frame.
pub struct StandInUse {
    pub state: u64,
    pub colour: [u8; 3],
    pub reason: String,
    pub target: u64,
    pub draws: u64,
}

fn stand_ins() -> &'static std::sync::Mutex<Vec<StandInUse>> {
    static USES: std::sync::OnceLock<std::sync::Mutex<Vec<StandInUse>>> = std::sync::OnceLock::new();
    USES.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

/// Recorded once per state: the first refusal is the one that says why, and a state's count is a count of states.
pub fn note_stand_in(state: u64, colour: [f32; 3], reason: &str) {
    let Ok(mut uses) = stand_ins().lock() else {
        return;
    };
    if uses.iter().any(|use_| use_.state == state) || uses.len() >= 64 {
        return;
    }
    uses.push(StandInUse {
        state,
        colour: [
            (colour[0].clamp(0.0, 1.0) * 255.0) as u8,
            (colour[1].clamp(0.0, 1.0) * 255.0) as u8,
            (colour[2].clamp(0.0, 1.0) * 255.0) as u8,
        ],
        reason: reason.chars().take(160).collect(),
        target: 0,
        draws: 0,
    });
}

/// One draw issued under a stand-in, against the state that built it and the target it went into.
pub fn note_stand_in_draw(state: u64, target: u64) {
    let Ok(mut uses) = stand_ins().lock() else {
        return;
    };
    if let Some(use_) = uses.iter_mut().find(|use_| use_.state == state) {
        use_.draws += 1;
        if use_.target == 0 {
            use_.target = target;
        }
    }
}

/// How many states stand in for a refused program, and how many draws they have run between them: the two numbers that
/// belong beside `no_pipeline=` in the census.
pub fn stand_in_census() -> (u64, u64) {
    let Ok(uses) = stand_ins().lock() else {
        return (0, 0);
    };
    (uses.len() as u64, uses.iter().map(|use_| use_.draws).sum())
}

/// A translator from the title's DXIL to a SPIR-V module and its entry point.
/// A stage's words and entry point, and whether the bake cache supplied them rather
/// than the translator: a state drawn from cached modules and one whose program the
/// translator made are the same pair of words, and a log that cannot tell the two
/// roads apart cannot say which one a black frame came by.
pub type Translator<'a> = dyn Fn(&[u8]) -> Result<(Vec<u32>, String, bool)> + 'a;

/// A program assembled in place of one whose container carries no code: the
/// stage (true for vertex) and the colour that state draws with.
pub type StandIn<'a> = &'a dyn Fn(bool, [f32; 3]) -> Result<(Vec<u32>, String)>;

/// `VICTORY_PIPELINE_VARIANTS=<dir>`: at the first record refusal, create one pipeline per module file
/// in that directory -- the pushed folded module as the baseline, then XBOX-23's `zb.A-no-nocontraction`,
/// `zb.B-fma-unfused` and `zb.C-both` -- each as the vertex stage beside this host's stand-in pixel
/// shader, with that module's own layout and the record's own state and render pass. Four creates in one
/// live window, each differing in one thing.
/// `VICTORY_PIPELINE_PIECES=1`: when the title's pipeline is refused, ask the driver the
/// same question four ways - the title's own two modules, its vertex beside this host's
/// pixel stand-in, its pixel beside the vertex stand-in, and both stand-ins - so a refusal

/// `VICTORY_PIPELINE_PIECES=1`: when the title's pipeline is refused, ask the driver the
/// same question four ways - the title's own two modules, its vertex beside this host's
/// pixel stand-in, its pixel beside the vertex stand-in, and both stand-ins - so a refusal
/// names the stage that carries it instead of the whole create. Each answer is its own line.
unsafe fn probe_pairings(
    device: &ash::Device,
    target: &crate::vulkan::pipeline::Target,
    state: &crate::vulkan::pipeline::State,
    input: Option<&crate::vulkan::pipeline::VertexInput<'_>>,
    key: u64,
    vertex: (&[u32], &str),
    pixel: (&[u32], &str),
    stand_in_vertex: (&[u32], &str),
    stand_in_pixel: (&[u32], &str),
) {
    let pairs = [
        ("title/title", vertex, pixel),
        ("standin-vertex/title-pixel", stand_in_vertex, pixel),
        ("title-vertex/standin-pixel", vertex, stand_in_pixel),
        ("standin-vertex/standin-pixel", stand_in_vertex, stand_in_pixel),
    ];
    for (name, (vertex_words, vertex_entry), (pixel_words, pixel_entry)) in pairs {
        let made = (|| -> Result<vk::Pipeline> {
            let vertex_stage = unsafe {
                pipeline::Stage::new(device, vertex_words, CString::new(vertex_entry).unwrap_or_default())?
            };
            let pixel_stage = unsafe {
                pipeline::Stage::new(device, pixel_words, CString::new(pixel_entry).unwrap_or_default())?
            };
            let built = unsafe {
                pipeline::create(
                    device,
                    &Graphics {
                        target,
                        state,
                        vertex: &vertex_stage,
                        fragment: &pixel_stage,
                        input: input.map(|input| crate::vulkan::pipeline::VertexInput {
                            bindings: input.bindings,
                            attributes: input.attributes,
                        }),
                    },
                )
            };
            unsafe {
                vertex_stage.destroy(device);
                pixel_stage.destroy(device);
            }
            built
        })();
        match made {
            Ok(pipeline) => {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    pairing = name,
                    "pipeline-pieces: this pairing creates"
                );
                unsafe { device.destroy_pipeline(pipeline, None) };
            }
            Err(error) => tracing::warn!(
                state = format_args!("0x{key:x}"),
                pairing = name,
                error = format_args!("{error:#}"),
                "pipeline-pieces: this pairing is refused"
            ),
        }
    }
}

/// `VICTORY_PIPELINE_LAYOUT=1`: on a refusal, create the same pipeline with the same two
/// modules and a *different vertex input layout* each time, so the half the pairing probe
/// never moved is the only thing that changes. Each attempt prints its own VkResult.
unsafe fn probe_layouts(
    device: &ash::Device,
    target: &crate::vulkan::pipeline::Target,
    state: &crate::vulkan::pipeline::State,
    input: Option<&crate::vulkan::pipeline::VertexInput<'_>>,
    key: u64,
    vertex: (&[u32], &str),
    pixel: (&[u32], &str),
) {
    let Some(input) = input else {
        tracing::warn!(state = format_args!("0x{key:x}"), "pipeline-layout: this state names no layout to vary");
        return;
    };
    let bindings = input.bindings.to_vec();
    let attributes = input.attributes.to_vec();
    let mut variants: Vec<(&str, Vec<vk::VertexInputBindingDescription>, Vec<vk::VertexInputAttributeDescription>)> =
        Vec::new();
    variants.push(("title", bindings.clone(), attributes.clone()));
    // 2: location 0 only, the position.
    if let Some(first) = attributes.first() {
        variants.push(("location-0-only", bindings.clone(), vec![*first]));
    }
    // 3: the binding kept, no attribute at all.
    variants.push(("no-attributes", bindings.clone(), Vec::new()));
    // 4: location 1 widening to four floats at the same offset.
    let widened: Vec<vk::VertexInputAttributeDescription> = attributes
        .iter()
        .map(|attribute| {
            if attribute.location == 1 {
                vk::VertexInputAttributeDescription::default()
                    .location(attribute.location)
                    .binding(attribute.binding)
                    .format(vk::Format::R32G32B32A32_SFLOAT)
                    .offset(attribute.offset)
            } else {
                *attribute
            }
        })
        .collect();
    variants.push(("location-1-widened", bindings.clone(), widened));
    for (name, layout_bindings, layout_attributes) in variants {
        let made = (|| -> Result<vk::Pipeline> {
            let vertex_stage = unsafe {
                pipeline::Stage::new(device, vertex.0, CString::new(vertex.1).unwrap_or_default())?
            };
            let pixel_stage = unsafe {
                pipeline::Stage::new(device, pixel.0, CString::new(pixel.1).unwrap_or_default())?
            };
            let built = unsafe {
                pipeline::create(
                    device,
                    &Graphics {
                        target,
                        state,
                        vertex: &vertex_stage,
                        fragment: &pixel_stage,
                        input: Some(crate::vulkan::pipeline::VertexInput {
                            bindings: &layout_bindings,
                            attributes: &layout_attributes,
                        }),
                    },
                )
            };
            unsafe {
                vertex_stage.destroy(device);
                pixel_stage.destroy(device);
            }
            built
        })();
        match made {
            Ok(pipeline) => {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    layout = name,
                    "pipeline-layout: this layout creates"
                );
                unsafe { device.destroy_pipeline(pipeline, None) };
            }
            Err(error) => tracing::warn!(
                state = format_args!("0x{key:x}"),
                layout = name,
                error = format_args!("{error:#}"),
                "pipeline-layout: this layout is refused"
            ),
        }
    }
}

fn try_variants(
    device: &ash::Device,
    pass: vk::RenderPass,
    state: &crate::vulkan::pipeline::State,
    input: Option<&crate::vulkan::pipeline::VertexInput<'_>>,
    stand_in: StandIn<'_>,
    colour: [f32; 3],
    key: u64,
) {
    static DONE: AtomicU64 = AtomicU64::new(0);
    if DONE.fetch_add(1, Ordering::Relaxed) >= 1 {
        return;
    }
    let Ok(dir) = std::env::var("VICTORY_PIPELINE_VARIANTS") else {
        return;
    };
    if dir.trim().is_empty() {
        return;
    }
    let dir = std::path::Path::new(&dir);
    let Ok(entries) = std::fs::read_dir(dir) else {
        tracing::warn!(dir = %dir.display(), "no variants directory; nothing to try");
        return;
    };
    let Ok((pixel_words, pixel_entry)) = stand_in(false, colour) else {
        tracing::warn!("no stand-in pixel shader to pair the variants with");
        return;
    };
    let pixel_reflection = super::reflect::module(&pixel_words).unwrap_or_default();
    let Ok(pixel_cstring) = CString::new(pixel_entry) else {
        return;
    };
    let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
    let mut paths: Vec<std::path::PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().map(|extension| extension == "spv").unwrap_or(false))
        .collect();
    paths.sort();
    for path in paths.iter().take(8) {
        unsafe {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("?")
            .to_owned();
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        if bytes.len() < 20 || bytes.len() % 4 != 0 {
            tracing::warn!(variant = %name, "not a SPIR-V module");
            continue;
        }
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|quad| u32::from_le_bytes(quad.try_into().expect("four bytes")))
            .collect();
        if input.is_some_and(|input| !input.attributes.is_empty())
            && super::interface::inputs(&words).is_empty()
        {
            tracing::warn!(
                variant = %name,
                "variant skipped: it declares no inputs and the state's layout declares attributes"
            );
            continue;
        }
        let vertex_reflection = super::reflect::module(&words).unwrap_or_default();
        let vertex = match Stage::new(device, &words, CString::new("main").unwrap()) {
            Ok(stage) => stage,
            Err(error) => {
                tracing::warn!(variant = %name, error = format_args!("{error:#}"), "variant module refused");
                continue;
            }
        };
        let pixel = match Stage::new(device, &pixel_words, pixel_cstring.clone()) {
            Ok(stage) => stage,
            Err(error) => {
                tracing::warn!(variant = %name, error = format_args!("{error:#}"), "stand-in pixel refused");
                vertex.destroy(device);
                continue;
            }
        };
        let outcome: Result<(), String> =
            match descriptor::layouts(device, &[&vertex_reflection, &pixel_reflection], stages) {
                Ok(layouts) => {
                    let target = Pass::pass(pass, layouts.pipeline);
                    let built = pipeline::create(
                        device,
                        &Graphics {
                            target: &target,
                            state,
                            vertex: &vertex,
                            fragment: &pixel,
                            input: input.map(|input| pipeline::VertexInput {
                                bindings: input.bindings,
                                attributes: input.attributes,
                            }),
                        },
                    );
                    let result = match built {
                        Ok(created) => {
                            device.destroy_pipeline(created, None);
                            Ok(())
                        }
                        Err(error) => Err(format!("{error:#}")),
                    };
                    device.destroy_pipeline_layout(layouts.pipeline, None);
                    result
                }
                Err(error) => Err(format!("{error:#}")),
            };
        vertex.destroy(device);
        pixel.destroy(device);
        match outcome {
            Ok(()) => tracing::warn!(
                state = format_args!("0x{key:x}"),
                variant = %name,
                "this variant builds"
            ),
            Err(error) => tracing::warn!(
                state = format_args!("0x{key:x}"),
                variant = %name,
                error = %error,
                "this variant is refused"
            ),
        }
        }
    }
}

/// `VICTORY_PIPELINE_CROSS=<dir>`: the crossing the module variants do not cover. Four files --
/// `record.v`, `record.p`, `work.v`, `work.p`, the record state's own two modules and a working
/// stream state's two -- and four creates against the record's state, render pass and input, each
/// pair with the layout its own reflections build. The record pair refusing while the working pair
/// builds is the control the crossing needs: then the two mixed pairs say whether the refusal
/// travels with one module or needs both.
fn try_cross(
    device: &ash::Device,
    pass: vk::RenderPass,
    state: &crate::vulkan::pipeline::State,
    input: Option<&crate::vulkan::pipeline::VertexInput<'_>>,
    key: u64,
) {
    static DONE: AtomicU64 = AtomicU64::new(0);
    if DONE.fetch_add(1, Ordering::Relaxed) >= 1 {
        return;
    }
    let Ok(dir) = std::env::var("VICTORY_PIPELINE_CROSS") else {
        return;
    };
    let dir = std::path::Path::new(&dir);
    let read = |name: &str| -> Option<Vec<u32>> {
        let bytes = std::fs::read(dir.join(name)).ok()?;
        if bytes.len() < 20 || bytes.len() % 4 != 0 {
            return None;
        }
        Some(
            bytes
                .chunks_exact(4)
                .map(|quad| u32::from_le_bytes(quad.try_into().expect("four bytes")))
                .collect(),
        )
    };
    let listed: Vec<String> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .filter_map(|entry| entry.file_name().into_string().ok())
                .collect()
        })
        .unwrap_or_default();
    tracing::warn!(
        dir = %dir.display(),
        files = ?listed,
        "the cross reads its directory"
    );
    let (Some(record_v), Some(record_p), Some(work_v), Some(work_p)) =
        (read("record.v"), read("record.p"), read("work.v"), read("work.p"))
    else {
        tracing::warn!(dir = %dir.display(), "the cross needs record.v, record.p, work.v and work.p");
        return;
    };
    let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
    // The record's vertex module crossed with the working pixel shader, then the same vertex module
    // with pieces of it removed: the built-in base-vertex loads, the storage-buffer reads, or both.
    // Each file is optional, so one directory can carry as much of the bisect as has been built.
    let mut cases: Vec<(String, Vec<u32>, &Vec<u32>)> = vec![
        ("record+record".to_owned(), record_v.clone(), &record_p),
        ("work+work".to_owned(), work_v.clone(), &work_p),
        ("record.vertex+work.pixel".to_owned(), record_v.clone(), &work_p),
        ("work.vertex+record.pixel".to_owned(), work_v.clone(), &record_p),
    ];
    if let Some(words) = read("record.k17.v") {
        cases.push(("record.k17.v+record.pixel".to_owned(), words, &record_p));
    }
    for name in ["record.ch18.v", "record.k17dup.v"] {
        if let Some(words) = read(name) {
            cases.push((format!("{name}+work.pixel"), words, &work_p));
        }
    }
    for name in ["record.skip18.v", "record.k17.v", "record.k18.v", "record.novload.v"] {
        match read(name) {
            Some(words) => cases.push((format!("{name}+work.pixel"), words, &work_p)),
            None => tracing::warn!(
                path = %dir.join(name).display(),
                "no variant module for the cross; carrying on without it"
            ),
        }
    }
    // VICTORY_PIPELINE_FILES=a.v,b.v: the caller's own list, each file a vertex module against the
    // working pixel shader. The matrix of synthetic modules changes with the question, and a fixed
    // list in this function meant a host build per question; the name is the file's, so a log line
    // says which module was judged without a lookup.
    if let Ok(list) = std::env::var("VICTORY_PIPELINE_FILES") {
        for name in list.split(',').map(str::trim).filter(|name| !name.is_empty()) {
            match read(name) {
                Some(words) => cases.push((format!("{name}+work.pixel"), words, &work_p)),
                None => tracing::warn!(
                    path = %dir.join(name).display(),
                    "no module for the file list; carrying on without it"
                ),
            }
        }
    }
    // VICTORY_CROSS_ONLY=<n>: run only the first n creates. The window that parks most often is
    // the one that creates a burst of pipelines at boot, and this is how many it takes.
    if let Ok(limit) = std::env::var("VICTORY_CROSS_ONLY") {
        if let Ok(count) = limit.parse::<usize>() {
            cases.truncate(count.max(1));
        }
    }
    tracing::warn!(count = cases.len(), names = ?cases.iter().map(|(a, _, _)| a.as_str()).collect::<Vec<_>>(), "the cross has its cases");
    for (name, vertex_words, pixel_words) in cases.iter().map(|(a, b, c)| (a.as_str(), b, *c)) {
        unsafe {
            let vertex = match Stage::new(device, vertex_words, CString::new("main").unwrap()) {
                Ok(stage) => stage,
                Err(error) => {
                    tracing::warn!(
                        cross = name,
                        error = format_args!("{error:#}"),
                        "this cross's vertex module is refused"
                    );
                    continue;
                }
            };
            let pixel = match Stage::new(device, pixel_words, CString::new("main").unwrap()) {
                Ok(stage) => stage,
                Err(error) => {
                    tracing::warn!(
                        cross = name,
                        error = format_args!("{error:#}"),
                        "this cross's pixel module is refused"
                    );
                    vertex.destroy(device);
                    continue;
                }
            };
            let vertex_reflection = super::reflect::module(vertex_words).unwrap_or_default();
            let pixel_reflection = super::reflect::module(pixel_words).unwrap_or_default();
            if name == "record.vertex+work.pixel" {
                tracing::warn!(
                    vertex = ?vertex_reflection.bindings.iter().map(|b| (b.set, b.binding, b.kind)).collect::<Vec<_>>(),
                    pixel = ?pixel_reflection.bindings.iter().map(|b| (b.set, b.binding, b.kind)).collect::<Vec<_>>(),
                    "the bindings these two modules declare"
                );
            }
            let outcome: Result<(), String> = match descriptor::layouts(
                device,
                &[&vertex_reflection, &pixel_reflection],
                stages,
            ) {
                Ok(layouts) => {
                    let target = Pass::pass(pass, layouts.pipeline);
                    let built = pipeline::create(
                        device,
                        &Graphics {
                            target: &target,
                            state,
                            vertex: &vertex,
                            fragment: &pixel,
                            input: input.map(|input| pipeline::VertexInput {
                                bindings: input.bindings,
                                attributes: input.attributes,
                            }),
                        },
                    );
                    let result = match built {
                        Ok(created) => {
                            device.destroy_pipeline(created, None);
                            Ok(())
                        }
                        Err(error) => Err(format!("{error:#}")),
                    };
                    device.destroy_pipeline_layout(layouts.pipeline, None);
                    result
                }
                Err(error) => Err(format!("{error:#}")),
            };
            vertex.destroy(device);
            pixel.destroy(device);
            match outcome {
                Ok(()) => tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    cross = name,
                    "this cross builds"
                ),
                Err(error) => tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    cross = name,
                    error = %error,
                    "this cross is refused"
                ),
            }
        }
    }
}

/// A module baked for one program slice of a cached pipeline record, looked up by
/// the slice's own 24-byte identity block: the stage it runs in (true for vertex),
/// its words and its entry point.
/// The guest address the console's own constants name: user data 8..9, which every translated
/// module of this title reads its window base from.
fn word_base(user_data: [u32; 32]) -> u64 {
    u64::from(user_data[8]) | (u64::from(user_data[9]) << 32)
}

/// Every resource a list has reached the draw path with. The sample census asks whether a sampled
/// resource was ever a target of a list at all, which is a different answer from whether an image
/// was made for it, and the difference is the whole question when a bind resolves and nothing else
/// happens.
fn note_carried_target(resource: u64) -> (bool, usize) {
    static CARRIED: std::sync::OnceLock<std::sync::Mutex<Vec<u64>>> = std::sync::OnceLock::new();
    let seen = CARRIED.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    let mut seen = seen.lock().unwrap_or_else(|error| error.into_inner());
    let fresh = !seen.contains(&resource);
    if fresh && seen.len() < 64 {
        seen.push(resource);
    }
    (fresh, seen.len())
}

fn carried_target(resource: u64) -> bool {
    static CARRIED: std::sync::OnceLock<std::sync::Mutex<Vec<u64>>> = std::sync::OnceLock::new();
    let seen = CARRIED.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    let seen = seen.lock().unwrap_or_else(|error| error.into_inner());
    seen.contains(&resource)
}

/// Whether a list's console base may be derived from its descriptor table. Off by default: a
/// switch, not a behaviour.
fn table_base_switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_BASE").is_some())
}

/// Whether this run runs the stand-in compute dispatch. Off by default: a switch, not a
/// behaviour, and the graphics path is untouched whether it is set or not.
fn compute_switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMPUTE_STAND_IN").is_some())
}

/// The stage a program belongs to, as the road that resolved it reported it.
///
/// This is the app's `victory_dxil::Stage` narrowed to what a pipeline build here has to
/// decide: a module for a stage the pass does not have must not be bound where the fragment
/// stage belongs, which is what flattening the stage to "is it the vertex stage" did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramStage {
    Vertex,
    Pixel,
    Compute,
    Other,
}

pub type Identify<'a> = &'a dyn Fn(&[u8]) -> Option<(ProgramStage, Vec<u32>, String)>;

/// The input elements a cached record's own declaration slice names.
///
/// A record's payload is not a `D3D12_GRAPHICS_PIPELINE_STATE_DESC`, so its
/// `+0x1E4`/`+0x1EC` input-layout fields are zero and the vertex stage of a
/// state created from it is fed nothing. The layout is in the payload beside the
/// programs: a slice with a `u32` count at `+0x4C`, then that many entries of
/// `{u32 nameLength; name; u32 semanticIndex; u32 format; u32 slot; u32 offset;
/// u32 instanceClass; u32 stepRate}`. For the presented state that slice is the
/// 188-byte one and it reads `POSITION` R32G32B32_FLOAT at 0, `COLOR`
/// R8G8B8A8_UNORM at 12, `TEXCOORD` R32G32_FLOAT at 16 -- a 24-byte vertex,
/// which is what a `pos_color_tex` stage needs.
fn declaration(blob: &[u8]) -> Option<Vec<(u32, u32, u32, u32)>> {
    let count = u32::from_le_bytes(blob.get(0x4C..0x50)?.try_into().ok()?) as usize;
    if count == 0 || count > 8 {
        return None;
    }
    let mut at = 0x50usize;
    let mut elements = Vec::with_capacity(count);
    for _ in 0..count {
        let name_len = u32::from_le_bytes(blob.get(at..at + 4)?.try_into().ok()?) as usize;
        if name_len == 0 || name_len > 33 {
            return None;
        }
        let name = blob.get(at + 4..at + 4 + name_len)?;
        if !name
            .iter()
            .all(|byte| *byte == 0 || (0x20..0x7f).contains(byte))
        {
            return None;
        }
        let fields = at + 4 + name_len;
        let field = |index: usize| -> Option<u32> {
            let head = fields + index * 4;
            Some(u32::from_le_bytes(blob.get(head..head + 4)?.try_into().ok()?))
        };
        elements.push((field(1)?, field(2)?, field(3)?, 0));
        at = fields + 24;
    }
    Some(elements)
}

/// Whether a container was stripped of its code: the `NOBC` marker with no
/// bitcode magic anywhere in the blob.
/// Whether a container begins as a form this host's translator reads at all: a
/// `DXBC` envelope (whose code may be DXIL or a console chunk) or a bare DXIL
/// bitcode module.
///
/// Some states are neither: their description's vertex and pixel pointers name
/// signature metadata, not programs — 388 bytes beginning `08 d8 05 40` and 188
/// beginning `ef fe 35 14`, the latter holding the ASCII semantics `POSITION`,
/// `COLOR`, `TEXCOORD` — so there is no code in what the title hands over. A
/// translator refusing a format it does not read is not a failure to retry: it
/// is the stand-in's case. A container that announces itself and still fails
/// stays loud.
fn translatable(container: &[u8]) -> bool {
    const BITCODE: [u8; 4] = [0x42, 0x43, 0xc0, 0xde];
    container.starts_with(b"DXBC") || container.starts_with(&BITCODE)
}

/// Writes a state's description and its two programs where they can be read by hand.
///
/// A program that will not parse is a question about bytes, and no amount of logging
/// answers it: the bytes have to be on a disk. Inert unless `GDK_DUMP_STAGE` names a
/// stage (`vertex`, `pixel`, `all`) or one state (`0x...`), and it writes nothing when
/// it is not named, so an ordinary run has no new behaviour and no new I/O.
fn dump_stages(key: u64, description: &[u8], read: Reader<'_>, stages: [(&str, u64, u64); 2]) {
    let Ok(wanted) = std::env::var("GDK_DUMP_STAGE") else {
        return;
    };
    let wanted = wanted.trim().to_ascii_lowercase();
    let keyed = format!("0x{key:x}");
    if wanted != "all" && wanted != keyed && !stages.iter().any(|(name, _, _)| *name == wanted) {
        return;
    }
    let root = std::env::var("VICTORY_DATA_DIR").unwrap_or_else(|_| "/data/local/tmp".to_owned());
    let dir = std::path::Path::new(&root).join("dxil");
    if let Err(error) = std::fs::create_dir_all(&dir) {
        tracing::warn!(error = %error, dir = %dir.display(), "GDK_DUMP_STAGE cannot make its directory");
        return;
    }
    let description_path = dir.join(format!("state-0x{key:x}-description.bin"));
    match std::fs::write(&description_path, description) {
        Ok(()) => tracing::info!(path = %description_path.display(), bytes = description.len(),
                                 "GDK_DUMP_STAGE wrote a description"),
        Err(error) => tracing::warn!(error = %error, path = %description_path.display(),
                                     "GDK_DUMP_STAGE could not write a description"),
    }
    // The program, exactly as the description declares it, and then a fixed
    // 512-byte window at the same pointer: the declared length says where the
    // container ends, and whether the bytes past it are part of the program is a
    // question only the bytes can answer. Both are written under the same name
    // the caller names, so one switch produces everything a reader needs.
    for (stage, at, len) in stages {
        if wanted != "all" && wanted != keyed && wanted != stage {
            continue;
        }
        let declared = (len as usize).min(64 << 10);
        let mut body = vec![0u8; declared];
        if declared > 0 && read(at, &mut body) {
            let path = dir.join(format!("state-0x{key:x}-{stage}.bin"));
            match std::fs::write(&path, &body) {
                Ok(()) => tracing::info!(stage, path = %path.display(), bytes = body.len(),
                                         "GDK_DUMP_STAGE wrote a program"),
                Err(error) => tracing::warn!(error = %error, stage, path = %path.display(),
                                             "GDK_DUMP_STAGE could not write a program"),
            }
        } else if declared > 0 {
            tracing::warn!(stage, at = format_args!("0x{at:x}"), len,
                           "GDK_DUMP_STAGE could not read the program it was asked for");
        }
        let mut window = [0u8; 512];
        if read(at, &mut window) {
            let path = dir.join(format!("state-0x{key:x}-{stage}-window.bin"));
            match std::fs::write(&path, window) {
                Ok(()) => tracing::info!(stage, at = format_args!("0x{at:x}"), path = %path.display(),
                                         bytes = window.len(), len,
                                         "GDK_DUMP_STAGE wrote a 512-byte program window"),
                Err(error) => tracing::warn!(error = %error, stage, path = %path.display(),
                                             "GDK_DUMP_STAGE could not write a program window"),
            }
        }
    }
}

/// The colour a state draws with when its own program is missing: the state's
/// address picks a hue, so two states in one frame never look alike.
fn state_colour(key: u64) -> [f32; 3] {
    let hue = ((key >> 4) % 360) as f32;
    let (saturation, value) = (0.75f32, 0.95f32);
    let sector = hue / 60.0;
    let fraction = sector - sector.floor();
    let (p, q, t) = (
        value * (1.0 - saturation),
        value * (1.0 - saturation * fraction),
        value * (1.0 - saturation * (1.0 - fraction)),
    );
    match sector as u32 % 6 {
        0 => [value, t, p],
        1 => [q, value, p],
        2 => [p, value, t],
        3 => [p, q, value],
        4 => [t, p, value],
        _ => [value, p, q],
    }
}

/// `VICTORY_DEPTH_ATTACH=1`: the pass declares a depth attachment and a state
/// that depth-tests runs with its own state. Off by default -- the colour-only
/// pass is what every window before this one measured -- and its own arm, its own
/// window.
/// `VICTORY_DRAW_SPLIT=1`: for four batches in a run, submit and read the bound
/// target back **after each of the first three draws**, so what each draw does to
/// the image is a sequence and not a comparison. Cover says whether samples were
/// written; this says what the image became.
/// `GDK_APPLY_ROOTCONST=1`: take the title's own `SetGraphicsRoot32BitConstant(s)`
/// from the list and write them into the push block the draw is given. The block
/// this host pushes is the console's user-data window; the title's recorded root
/// constants have never been applied to it, and a fragment of `C · I` with `I` read
/// from that window paints zero when the window holds zero.
fn apply_root_constants() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GDK_APPLY_ROOTCONST").ok().as_deref() == Some("1"))
}

/// The page the data binding's window was last filled from, so a console write can be compared with
/// the page the fragment actually reads rather than with the page the write aimed at.
static WINDOW_DATA_PAGE: AtomicU64 = AtomicU64::new(0);

/// The page and the push-constant pair the last window fill used, captured inside the fill itself.
/// `WINDOW_DATA_PAGE` above is written from the fill path and read by the arena gate, so a gate that
/// consults it is written by the code it gates and the arena branch is impossible by construction.
/// This copy is taken before any gate is evaluated, so the next frame's gate reads what the last fill
/// actually used instead of asking the fill to have happened.
static CAPTURED_WINDOW: std::sync::Mutex<(u64, Option<(u32, u32)>)> = std::sync::Mutex::new((0, None));

/// Records what a fill used, called from the fill path itself rather than from a consumer of it.
pub fn capture_window_fill(page: u64, pair: Option<(u32, u32)>) {
    if let Ok(mut held) = CAPTURED_WINDOW.lock() {
        *held = (page, pair);
    }
}

/// The resource the fragment's own texel binding names, captured where the descriptor is bound.
/// This is the page the frame selects, so it is what a window must hold; the walk's page is a guess
/// about where the title put its data and the arena base is a guess about how the module indexes it,
/// while this is the address the bound view actually covers.
static CAPTURED_TEXEL: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));
static TEXEL_CAPTURES: AtomicU64 = AtomicU64::new(0);

/// The constant buffer the root descriptor table names, recorded where the table is in hand so a fill
/// can supply the 144-byte block from the title's own memory instead of forty zeros.
static PC_CBV: AtomicU64 = AtomicU64::new(0);

pub fn note_pc_cbv(address: u64) {
    if address != 0 {
        PC_CBV.store(address, Ordering::Relaxed);
    }
}

pub fn pc_cbv_address() -> u64 {
    PC_CBV.load(Ordering::Relaxed)
}

/// `GDK_PC_FROM_CBV=1`: fill the console's user data from the constant buffer the table names, so the
/// block the module loads thirty-four times carries the title's bytes rather than zeros.
pub fn pc_from_cbv() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GDK_PC_FROM_CBV").ok().as_deref() == Some("1"))
}

/// How many times a sampled binding's address has been captured, so a window can say whether the
/// capture ever ran rather than leaving a zero to mean either "no binding" or "never reached".
pub fn texel_captures() -> u64 {
    TEXEL_CAPTURES.load(Ordering::Relaxed)
}

pub fn note_texel_resource(address: u64, bytes: u64) {
    if let Ok(mut held) = CAPTURED_TEXEL.lock() {
        *held = (address, bytes);
    }
    let seen = TEXEL_CAPTURES.fetch_add(1, Ordering::Relaxed);
    if seen < 3 {
        tracing::warn!(
            address = format_args!("0x{address:x}"),
            bytes,
            "window-capture: the sampled binding's address, recorded for the window to fill from"
        );
    }
}

/// The texel binding's address and covered size, or `(0, 0)` before a descriptor is bound.
pub fn captured_texel() -> (u64, u64) {
    CAPTURED_TEXEL.lock().map(|held| *held).unwrap_or((0, 0))
}

/// `GDK_WINDOW_RESOURCE=1`: fill the data window from the page the fragment's own texel binding names,
/// so the window holds the bytes the draw reads rather than the page a walk guessed.
pub fn window_resource() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GDK_WINDOW_RESOURCE").ok().as_deref() == Some("1"))
}

/// The page and pair the last fill used, or `(0, None)` before any fill has run.
pub fn captured_window() -> (u64, Option<(u32, u32)>) {
    CAPTURED_WINDOW.lock().map(|held| *held).unwrap_or((0, None))
}

/// Every replayed console write, classified against the window that existed at the time:
/// inside it, before there was one, and where its page fell. Uncapped, because a sample
/// of the first sixteen writes is a sample of the frames before the window is filled.
static WRITE_WINDOW_HITS: AtomicU64 = AtomicU64::new(0);
static WRITE_BEFORE_WINDOW: AtomicU64 = AtomicU64::new(0);
static WRITE_OUTSIDE_WINDOW: AtomicU64 = AtomicU64::new(0);
static WRITE_PAGE_COUNTS: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

fn write_page_top(n: usize) -> String {
    let Ok(counts) = WRITE_PAGE_COUNTS.lock() else {
        return "unreadable".to_string();
    };
    let mut rows = counts.clone();
    rows.sort_by(|a, b| b.1.cmp(&a.1));
    rows.into_iter()
        .take(n)
        .map(|(page, count)| format!("0x{page:x}:{count}"))
        .collect::<Vec<_>>()
        .join(",")
}

pub fn window_data_page() -> u64 {
    WINDOW_DATA_PAGE.load(Ordering::Relaxed)
}

fn split_reads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DRAW_SPLIT").is_some())
}

/// How many draws of the armed batch are still to be split, and whether the draw
/// just issued is waiting for its readback. Statics because the draw path holds
/// `self` immutably across the call.
static SPLIT_LEFT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static SPLIT_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SPLIT_BATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `GDK_FORCE_RT_LAYOUT=1`: put every target a batch draws into back into the
/// colour-attachment layout before the pass begins, and so close the gap between
/// the flush (which leaves every target in `SHADER_READ_ONLY_OPTIMAL`) and the draw
/// pass (which declares `COLOR_ATTACHMENT_OPTIMAL` as its initial layout and has no
/// transition of its own). Off by default: with it off the host does what it has
/// always done, and the `rt-bound` line says which layout the draw actually ran in.
fn force_rt_layout() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GDK_FORCE_RT_LAYOUT").ok().as_deref() == Some("1"))
}

fn depth_attach() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_ATTACH").is_some())
}

/// Every target this run has carried out of the colour-attachment layout at a
/// batch flush, cumulative. Printed on the frame line beside the identity pair: the
/// flush transitions what it filled and then waits for the fence, so a draw whose
/// pixels are missing from the presented image is not a missing barrier.
static TARGET_TRANSITIONS: AtomicU64 = AtomicU64::new(0);

struct Target {
    image: Image,
    extent: vk::Extent2D,
    layout: vk::ImageLayout,
    format: vk::Format,
    /// The guest address the title's resource starts at, kept for `rt_check`:
    /// the comparison is between this image and the bytes there.
    base: u64,
}

/// A texel buffer this host made for a buffer SRV, with what a refresh needs: the memory
/// is host-visible, so the title's bytes can be copied into the very buffer the descriptor
/// already points at and no descriptor is rebuilt.
#[derive(Clone, Copy)]
struct TexelSource {
    memory: vk::DeviceMemory,
    bound: u64,
    address: u64,
    resource_bytes: u64,
    last_frame: u64,
    refreshed: u64,
}

/// A pipeline built from one of the title's descriptions, and what it keeps
/// alive: the pass, its framebuffers, the descriptor sets, and the memory those
/// sets point at.
struct Built {
    /// `element -> location`, as the pipeline was built: the state's declaration on the left and
    /// what this host handed the driver on the right.
    input_map: Vec<String>,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    /// The storage slots this set filled, by `(set, binding)`: what a later `VICTORY_RESOURCE_BUFFERS` bind re-points
    /// at the resource's own object.
    storage: Vec<(usize, u32)>,
    /// The sampled slots this set filled, by `(set, binding, resource, type)`.
    /// The set is built once and kept, and the first build of the frame-painting
    /// state happens before the surface it samples has ever been drawn into, so
    /// the slot has to be re-pointed when that resource becomes a target.
    sampled: Vec<(u32, u32, u64, vk::DescriptorType)>,
    /// The push-constant block this pipeline's layout declares, in bytes: a
    /// console module's block carries the window base at dwords 32..33, so a
    /// draw that never pushes it reads whatever was there.
    push_constants: u32,
    sets: Vec<vk::DescriptorSet>,
    pass: vk::RenderPass,
    framebuffers: HashMap<u64, vk::Framebuffer>,
    buffers: Vec<(vk::Buffer, vk::DeviceMemory)>,
    /// The views a texel-buffer binding needs, held the way `buffers` is: a pipeline
    /// lives as long as the device here, and nothing destroys a built state.
    texel_views: Vec<vk::BufferView>,
    images: Vec<Image>,
    /// The buffer resources this state's texel-buffer bindings read, so a refresh at the draw
    /// can reach them: `sampled` holds image slots only.
    texel_sampled: Vec<u64>,
    /// The sampler this pipeline's set holds when a module declares one apart from its texture. Owned the way `images`
    /// is: a pipeline lives as long as the device here, and nothing in this host destroys a built state.
    samplers: Vec<vk::Sampler>,
    formats: Vec<vk::Format>,
    /// Whether the pixel stage is a stand-in that samples the frame instead of painting a
    /// flat colour: the draw pass must not treat it as a constant fill.
    blit: bool,
    /// Which kind of stage this state draws with: `blit`, `flat` or `own`.
    kind: &'static str,
    blend: bool,
    write_mask: String,
    cull_mode: String,
    fill_mode: String,
    front_face: String,
    /// The sample count the pipeline was created with, and the format and count
    /// of its colour targets: a pipeline built for one sample over a
    /// multisampled attachment, or for a format the attachment does not have, is
    /// a pipeline that writes nothing while every counter stays healthy.
    samples: String,
    target_format: String,
    target_count: usize,
    /// The depth compare the pipeline was created with, and the factors and
    /// operations of its blend: the remainder of the state a draw that writes
    /// nothing can be decided by.
    depth_compare: String,
    blend_src: String,
    blend_dst: String,
    blend_op: String,
    blend_src_alpha: String,
    blend_dst_alpha: String,
    depth_test: bool,
    depth_write: bool,
    /// Whether the pass this state was built with carries a depth attachment at all: a depth
    /// test with none of it is a test that answers "fail" to every fragment.
    depth_attachment: bool,
    /// Whether either stage of this pipeline is a stand-in this host assembled in place of the title's program, and
    /// the state it stands in for, so a draw under it is counted as a stand-in draw and not as a healthy one.
    stand_in: bool,
    /// The vertex input this state's module declares, as one short string: stride, element
    /// count and the element formats, so a draw that writes nothing names the layout too.
    input_shape: String,
    /// Which road produced each stage: `emit/emit`, `cache/emit`, and so on.
    module_source: String,
    /// The state's own depth-clip flag, from its rasteriser description.
    depth_clip: bool,
    /// The colour this pipeline paints when its fragment stage is a fill: the
    /// title's clear, decoded once at build time so a draw can become the clear.
    fill: Option<[f32; 4]>,
    /// The colour a wrapper-shaped state paints in its own module - decoded when its
    /// module says it, and the stand-in's own hue when its module is a stand-in - so a
    /// wrapper's triangle can become a clear even when it is not literally a fill.
    wrapper_fill: Option<[f32; 4]>,
    /// Whether this state is shaped like the title's wrapper: no descriptor set at all,
    /// no depth test or write, blending off. Its triangle is the frame's last paint.
    wrapper_shaped: bool,
    /// Whether the fragment module reads console memory at all.
    no_storage: bool,
    /// Whether this pipeline was built with a vertex input layout. A state built
    /// with none can still draw -- and draws nothing, because it has nowhere to
    /// take a vertex from. The draw-shape census counts it as `input_none`.
    input: bool,
    /// The vertex input this pipeline declares, in the order the title wrote it:
    /// `(binding, location, format, offset)`. `VICTORY_DRAW_TRACE` decodes a vertex
    /// position out of the bound buffer by this, so the decode is the pipeline's own
    /// layout and not a guess about the title's vertex format.
    inputs: Vec<(u32, u32, vk::Format, u32)>,
    /// The primitive topology this pipeline's own description asked for. The list's
    /// `IASetPrimitiveTopology` call is recorded and has no arm in the executor, so
    /// this class is what a draw actually runs under; the trace prints both.
    topology: vk::PrimitiveTopology,
}

/// What the last command a batch left on a target was, and where it came from.
///
/// `tail=clear` alone cannot say whether the clear was the title's own list, this
/// host's first-touch clear, or a forced one, and three windows were spent reading
/// the same word for three different events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tail {
    /// The last command on the target drew into it.
    Draw,
    /// A list the title recorded asked for a clear, and it ran in that list.
    Title,
    /// This host cleared an image nothing had written yet: Vulkan's undefined
    /// contents are not a picture the title made.
    FirstTouch,
    /// `VICTORY_TEST_CLEAR` asked for it.
    Forced,
}

impl Tail {
    pub fn as_str(self) -> &'static str {
        match self {
            Tail::Draw => "draw",
            Tail::Title => "title-clear",
            Tail::FirstTouch => "first-touch-clear",
            Tail::Forced => "forced-clear",
        }
    }
}

/// Whether the resolution prints are asked for: `VICTORY_RESOLVE` is the switch the
/// window's set already carries, so a run that resolves says who writes what.
fn resolve_prints() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| std::env::var_os("VICTORY_RESOLVE").is_some())
}

/// Whether the per-draw trace is asked for: `VICTORY_DRAW_TRACE=1`. Read once, off
/// unless set, and the sample it prints is bounded, so a run without the switch pays
/// one branch and a run with it cannot flood the log.
fn draw_trace() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| std::env::var_os("VICTORY_DRAW_TRACE").is_some())
}

/// The draws the trace prints per frame, the frames it prints at all, and the hard cap on
/// blocks in a run: three frames of eight draws is the whole instrument. The sample is one
/// draw per distinct pipeline state rather than the frame's first eight draws, because a
/// frame here carries about one draw per recorded list -- "the first eight draws" would be
/// the frame's first eight lists and nothing else, and a title's geometry arrives under
/// states that are not the first one bound.
const DRAW_TRACE_DRAWS: u32 = 8;
const DRAW_TRACE_FRAMES: u64 = 3;
const DRAW_TRACE_BLOCKS: u64 = 24;

/// The first three values of a vertex element as floats, by the pipeline's own input
/// format: what the draw trace prints beside the bytes it read. `None` is "a format
/// this decoder does not read", and the bytes are still on the line, so an unsupported
/// format costs the decode and not the evidence.
fn trace_position(format: vk::Format, bytes: &[u8]) -> Option<String> {
    let float = |at: usize| -> Option<f32> {
        let raw = bytes.get(at..at + 4)?;
        Some(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    };
    let width = match format {
        vk::Format::R32G32B32A32_SFLOAT => 4,
        vk::Format::R32G32B32_SFLOAT => 3,
        vk::Format::R32G32_SFLOAT => 2,
        _ => return None,
    };
    let mut text = String::new();
    for at in 0..width {
        let value = float(at * 4)?;
        if at > 0 {
            text.push(',');
        }
        text.push_str(&format!("{value:.3}"));
    }
    Some(format!("({text})"))
}

/// Whether the coverage probe is asked for: `VICTORY_DRAW_COVER=1`. Off unless set, and it
/// changes nothing it does not print: the query is opened and closed around a draw the host
/// was going to issue anyway.
fn draw_cover() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| std::env::var_os("VICTORY_DRAW_COVER").is_some())
}

/// The probe's bounded sample: eight draws in each of the first three frames that draw, one
/// query per draw, twenty-four queries in the pool and no more.
const COVER_QUERIES: u32 = 24;
const COVER_DRAWS: usize = 12;
const COVER_FRAMES: u64 = 3;

/// One sampled draw waiting for its query's answer. It is printed at the next frame's begin,
/// when the frame that wrote the query has been waited on.
struct CoverPending {
    draw: u32,
    query: u32,
    state: u64,
    target: u64,
    presented: bool,
    topology: vk::PrimitiveTopology,
    write_mask: String,
    title: Option<TitleViewport>,
    extent: vk::Extent2D,
}

/// Whether a covering draw under this viewport would void the instrument: a viewport that
/// encloses no pixels is empty space, and fragments counted under it mean the query is not
/// measuring what it claims. `n-a` is "the title set no viewport, so there is no rectangle to
/// judge", which is an unsupported answer and never a pass.
fn cover_voids(title: Option<TitleViewport>, extent: vk::Extent2D) -> &'static str {
    let Some(viewport) = title else {
        return "n-a";
    };
    let empty = !(viewport.width.abs() > 0.0) || !(viewport.height.abs() > 0.0);
    let outside = viewport.x >= extent.width as f32
        || viewport.y >= extent.height as f32
        || viewport.x + viewport.width <= 0.0
        || viewport.y + viewport.height <= 0.0;
    if empty || outside {
        "yes"
    } else {
        "no"
    }
}

/// Whether the recorded draw state is applied: `VICTORY_DRAW_STATE=1`. Off means every
/// draw runs exactly as it did before this switch existed -- this host's full-target
/// viewport, its full-extent scissor, and the topology the title's pipeline description
/// declared -- so a window with the switch and one without are a real A/B.
fn draw_state() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| std::env::var_os("VICTORY_DRAW_STATE").is_some())
}

/// One `D3D12_VIEWPORT` as the title wrote it: `TopLeftX, TopLeftY, Width, Height,
/// MinDepth, MaxDepth`, six floats, and nothing clamped: a negative width or height is a
/// value the console means something by.
#[derive(Debug, Clone, Copy, PartialEq)]
struct TitleViewport {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    min_depth: f32,
    max_depth: f32,
}

impl TitleViewport {
    /// The Vulkan viewport that means the same rectangle. D3D's viewport is top-left with y
    /// down and maps its clip's +1 to the top edge; this host draws into a Vulkan
    /// attachment that is y down too, so the origin moves to the rect's bottom edge and the
    /// height is negated -- the same shape the full-extent viewport takes today. For a
    /// negative height the same formula reproduces D3D's own flip, which is why it is not
    /// special-cased.
    fn vulkan(self) -> vk::Viewport {
        vk::Viewport {
            x: self.x,
            y: self.y + self.height,
            width: self.width,
            height: -self.height,
            min_depth: self.min_depth,
            max_depth: self.max_depth,
        }
    }
}

/// A `D3D12_RECT` as the title wrote it: `left, top, right, bottom`.
type TitleRect = (i32, i32, i32, i32);

/// The console's `IASetPrimitiveTopology` value as a Vulkan topology, or `None` for a value
/// this host cannot draw. The D3D12 numbering is the table: 1..5 are the lists and strips,
/// 10..13 the adjacency forms, and 33..64 the patch lists, which need tessellation stages
/// this host does not build and are refused here rather than drawn as something else.
fn console_topology(value: u32) -> Option<vk::PrimitiveTopology> {
    Some(match value {
        1 => vk::PrimitiveTopology::POINT_LIST,
        2 => vk::PrimitiveTopology::LINE_LIST,
        3 => vk::PrimitiveTopology::LINE_STRIP,
        4 => vk::PrimitiveTopology::TRIANGLE_LIST,
        5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
        10 => vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY,
        11 => vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY,
        12 => vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY,
        13 => vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY,
        _ => return None,
    })
}

/// What class a topology belongs to: a pipeline is built for a class, and a draw's own
/// topology may only replace the class the pipeline declared, never change it.
fn topology_class(topology: vk::PrimitiveTopology) -> u8 {
    match topology {
        vk::PrimitiveTopology::POINT_LIST => 0,
        vk::PrimitiveTopology::LINE_LIST
        | vk::PrimitiveTopology::LINE_STRIP
        | vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY
        | vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY => 1,
        _ => 2,
    }
}

/// The topology a draw is built with: the recorded one when the switch is on, it maps, and
/// it stays inside the class the pipeline declared; the declared one otherwise. Called once
/// per pipeline build, because Vulkan bakes topology into the pipeline object.
fn topology_used(
    declared: vk::PrimitiveTopology,
    recorded: Option<u32>,
    on: bool,
) -> vk::PrimitiveTopology {
    if !on {
        return declared;
    }
    match recorded.and_then(console_topology) {
        Some(mapped) if topology_class(mapped) == topology_class(declared) => mapped,
        _ => declared,
    }
}

/// A `D3D12_RECT` as a Vulkan scissor, clamped to the target: Vulkan rejects an inverted
/// rectangle outright and an empty one is a draw that paints nothing, so the clamp is what
/// keeps a garbage rect from becoming either.
fn vulkan_scissor(rect: TitleRect, extent: vk::Extent2D) -> vk::Rect2D {
    let (mut left, mut top, mut right, mut bottom) = rect;
    let width = extent.width as i32;
    let height = extent.height as i32;
    left = left.clamp(0, width);
    top = top.clamp(0, height);
    right = right.clamp(left, width);
    bottom = bottom.clamp(top, height);
    vk::Rect2D {
        offset: vk::Offset2D { x: left, y: top },
        extent: vk::Extent2D {
            width: (right - left) as u32,
            height: (bottom - top) as u32,
        },
    }
}

/// What the list recorded for the draws that follow: the primitive topology, the viewports
/// and the scissor rects, as the title set them.
#[derive(Clone, Default)]
struct RecordedState {
    topology: Option<u32>,
    viewports: Vec<TitleViewport>,
    scissors: Vec<TitleRect>,
}

impl RecordedState {
    /// `RSSetViewports(NumViewports, pViewports)`: six floats per viewport, at most sixteen,
/// read from the copy the loader kept at the call.
    fn viewports_from(read: Reader<'_>, count: u64, array: u64) -> Vec<TitleViewport> {
        let take = count.min(16) as usize;
        let mut out = Vec::with_capacity(take);
        for index in 0..take {
            let mut raw = [0u8; 24];
            if !read(array + index as u64 * 24, &mut raw) {
                break;
            }
            let value = |at: usize| {
                f32::from_le_bytes([raw[at * 4], raw[at * 4 + 1], raw[at * 4 + 2], raw[at * 4 + 3]])
            };
            out.push(TitleViewport {
                x: value(0),
                y: value(1),
                width: value(2),
                height: value(3),
                min_depth: value(4),
                max_depth: value(5),
            });
        }
        out
    }

    /// `RSSetScissorRects(NumRects, pRects)`: four 32-bit values per rect, at most sixteen.
    fn scissors_from(read: Reader<'_>, count: u64, array: u64) -> Vec<TitleRect> {
        let take = count.min(16) as usize;
        let mut out = Vec::with_capacity(take);
        for index in 0..take {
            let mut raw = [0u8; 16];
            if !read(array + index as u64 * 16, &mut raw) {
                break;
            }
            let value = |at: usize| {
                i32::from_le_bytes([raw[at * 4], raw[at * 4 + 1], raw[at * 4 + 2], raw[at * 4 + 3]])
            };
            out.push((value(0), value(1), value(2), value(3)));
        }
        out
    }

    /// The viewport and scissor this draw runs under. `off`, or a list that set neither,
    /// gives exactly the pair this host has always used: the target's full extent, with the
    /// single Y flip, and the scissor over the whole attachment.
    fn applied(&self, extent: vk::Extent2D, on: bool) -> (vk::Viewport, vk::Rect2D) {
        let full = vk::Viewport {
            x: 0.0,
            y: extent.height as f32,
            width: extent.width as f32,
            height: -(extent.height as f32),
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let whole = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        };
        if !on {
            return (full, whole);
        }
        let viewport = self.viewports.first().map(|v| v.vulkan()).unwrap_or(full);
        let scissor = self
            .scissors
            .first()
            .map(|rect| vulkan_scissor(*rect, extent))
            .unwrap_or(whole);
        (viewport, scissor)
    }
}

/// The D3D12 resource description in the words a log reads: dimension, format, size.
/// Whether a vertex stream's first elements are all zero, all one value, or vary: the
/// difference between "the title uploaded nothing", "it uploaded one point eight times"
/// and "the geometry is there and the draw still wrote nothing".
fn vertex_census(bytes: &[u8], readable: bool) -> String {
    if !readable {
        return "unreadable".to_owned();
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|four| u32::from_le_bytes(four.try_into().expect("four bytes")))
        .collect();
    if words.is_empty() {
        return "empty".to_owned();
    }
    let zero = words.iter().all(|word| *word == 0);
    let same = words.windows(2).all(|pair| pair[0] == pair[1]);
    let head: Vec<String> = words.iter().take(8).map(|word| format!("{word:08x}")).collect();
    let verdict = if zero {
        "zero"
    } else if same {
        "identical"
    } else {
        "varies"
    };
    format!("{verdict}[{}]", head.join(","))
}

/// The first `bytes` (capped at 32) of a guest buffer, as zero / identical / varies
/// beside the dwords themselves: the same reading the vertex census makes, for a buffer
/// a vertex-pull shader indexes.
fn buffer_head(read: Reader<'_>, address: u64, bytes: usize) -> String {
    let want = bytes.min(32) & !3;
    if address == 0 || want == 0 {
        return "no address".to_owned();
    }
    let mut head = [0u8; 32];
    if !read(address, &mut head[..want]) {
        return "unreadable".to_owned();
    }
    let words: Vec<u32> = head[..want]
        .chunks_exact(4)
        .map(|four| u32::from_le_bytes(four.try_into().expect("four bytes")))
        .collect();
    let zero = words.iter().all(|word| *word == 0);
    let same = words.windows(2).all(|pair| pair[0] == pair[1]);
    let verdict = if zero {
        "zero"
    } else if same {
        "identical"
    } else {
        "varies"
    };
    format!(
        "{verdict}[{}]",
        words
            .iter()
            .map(|word| format!("{word:08x}"))
            .collect::<Vec<_>>()
            .join(",")
    )
}

fn describe_resource(resource: &Resource) -> String {
    let bytes = &resource.description;
    let u32_at = |at: usize| {
        bytes
            .get(at..at + 4)
            .map(|four| u32::from_le_bytes(four.try_into().expect("four bytes")))
            .unwrap_or(0)
    };
    let u64_at = |at: usize| {
        bytes
            .get(at..at + 8)
            .map(|eight| u64::from_le_bytes(eight.try_into().expect("eight bytes")))
            .unwrap_or(0)
    };
    let dimension = u32_at(0);
    let width = u64_at(0x10);
    let height = u32_at(0x18);
    let array = bytes
        .get(0x1C..0x1E)
        .map(|two| u16::from_le_bytes(two.try_into().expect("two bytes")))
        .unwrap_or(1);
    let mips = bytes
        .get(0x1E..0x20)
        .map(|two| u16::from_le_bytes(two.try_into().expect("two bytes")))
        .unwrap_or(1);
    let format = u32_at(0x20);
    format!(
        "kind={dimension} dim={width}x{height} array={array} mips={mips} format={format} address=0x{:x} bytes={}",
        resource.address, resource.bytes
    )
}

/// The state and target of a list that does nothing but run a fullscreen triangle,
/// when that is all it carries: the title's clear wrapper, recognised before it runs.
///
/// Every read here is a checked one. A list with fewer arguments than slots, a draw
/// that is not three vertices, an indexed draw, or any other command answers `Err`
/// with the reason, and the caller runs the list exactly as it would have — this
/// function can only ever refuse to hold a list, never stop one.
pub fn wrapper_target(list: &List) -> Result<(u64, u64), &'static str> {
    let mut state: Option<u64> = None;
    let mut target: Option<u64> = None;
    let mut draws = 0usize;
    for (at, slot) in list.slots.iter().enumerate() {
        let Some(args) = list.args.get(at) else {
            return Err("the list has fewer arguments than slots");
        };
        match *slot {
            25 => state = Some(args[0]),
            50 => target = Some(args[0]),
            12 => {
                if args[0] != 3 {
                    return Err("the draw is not a three-vertex triangle");
                }
                draws += 1;
            }
            13 => return Err("the list draws indexed"),
            _ => return Err("the list carries more than a state, a target and a triangle"),
        }
    }
    if draws == 0 {
        return Err("the list draws nothing");
    }
    match (state, target) {
        (Some(state), Some(target)) => Ok((state, target)),
        (None, _) => Err("the list binds no state"),
        (_, None) => Err("the list binds no target"),
    }
}

/// Whether a module reads console memory: any variable in storage class 12, which is
/// how every console memory access reaches this port. A module with none paints from
/// its own constants and its pushed state, never from the window.
pub fn reads_console_memory(words: &[u32]) -> bool {
    const OP_VARIABLE: u32 = 59;
    const STORAGE_BUFFER: u32 = 12;
    const HEADER: usize = 5;
    let mut at = HEADER;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            return false;
        }
        if opcode == OP_VARIABLE && length >= 4 && words[at + 3] == STORAGE_BUFFER {
            return true;
        }
        at += length;
    }
    false
}

/// The colour a fragment module paints when it is a fill: a constant four-float
/// composite stored to its colour output, and no variable in a memory class it could
/// have read a colour from.
///
/// The title's clear is not a `ClearRenderTargetView` on this port. It is a fullscreen
/// triangle whose fragment stage writes a literal, and no host uniform can carry that
/// literal out, so reading it out of the module is what lets the triangle become the
/// clear it stands for. Returns `None` for anything that is not certainly a fill: a
/// module with one memory-class variable is left alone and draws.
pub fn fill_colour(words: &[u32]) -> Option<[f32; 4]> {
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_COMPOSITE: u32 = 44;
    const OP_VARIABLE: u32 = 59;
    const OP_STORE: u32 = 62;
    const OP_TYPE_FLOAT: u32 = 22;
    const HEADER: usize = 5;
    // UniformConstant, Uniform, PushConstant, StorageBuffer, PhysicalStorageBuffer.
    const MEMORY_CLASSES: [u32; 5] = [0, 2, 9, 12, 5349];

    let mut variables: HashMap<u32, u32> = HashMap::new();
    let mut composites: HashMap<u32, &[u32]> = HashMap::new();
    let mut constant_type: HashMap<u32, u32> = HashMap::new();
    let mut constant_value: HashMap<u32, u32> = HashMap::new();
    let mut float_types: HashMap<u32, u32> = HashMap::new();
    let mut stores: Vec<(u32, u32)> = Vec::new();

    let mut at = HEADER;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            return None;
        }
        match opcode {
            OP_VARIABLE if length >= 4 => {
                variables.insert(words[at + 2], words[at + 3]);
            }
            OP_CONSTANT if length >= 4 => {
                constant_type.insert(words[at + 2], words[at + 1]);
                constant_value.insert(words[at + 2], words[at + 3]);
            }
            OP_CONSTANT_COMPOSITE if length >= 3 => {
                composites.insert(words[at + 2], &words[at + 3..at + length]);
            }
            OP_TYPE_FLOAT if length >= 3 => {
                float_types.insert(words[at + 1], words[at + 2]);
            }
            OP_STORE if length >= 3 => stores.push((words[at + 1], words[at + 2])),
            _ => {}
        }
        at += length;
    }
    if variables
        .values()
        .any(|storage| MEMORY_CLASSES.contains(storage))
    {
        return None;
    }
    for (pointer, object) in stores {
        if variables.get(&pointer) != Some(&3) {
            continue;
        }
        let Some(operands) = composites.get(&object) else {
            continue;
        };
        if operands.len() != 4 {
            continue;
        }
        let mut colour = [0.0f32; 4];
        let mut certain = true;
        for (slot, id) in operands.iter().enumerate() {
            let Some(type_id) = constant_type.get(id) else {
                certain = false;
                break;
            };
            if float_types.get(type_id) != Some(&32) {
                certain = false;
                break;
            }
            let Some(bits) = constant_value.get(id) else {
                certain = false;
                break;
            };
            colour[slot] = f32::from_bits(*bits);
        }
        if certain {
            return Some(colour);
        }
    }
    None
}

/// The last list that touched a target in this batch: which clear it ran or held,
/// with what colour, and how many draws it left. `tail=clear` names an event; this
/// names the event, its list, its colour and whether the target had been drawn
/// into before it.
#[derive(Debug, Clone, Copy)]
pub struct Touch {
    pub at_list: u32,
    pub of_lists: u32,
    /// `title`, `first-touch`, `forced`, or `none` when the list cleared nothing.
    pub branch: &'static str,
    pub colour: [f32; 4],
    /// The clear this list asked for is held for the next batch.
    pub deferred: bool,
    pub draws_in_list: u32,
    pub draws_before: u32,
    /// The commands the list carried, and which refusal (if any) ate its draws: an
    /// empty list and a list whose draws were all refused print the same no-draw line.
    pub commands: u32,
    pub refused: &'static str,
}

/// What the draws into one target look like this run: how many bound a vertex
/// buffer, and how many ran a pipeline built without an input layout. A target
/// that is black with `with_buffers=0` and `input_none` equal to `draws` is
/// degenerate geometry, named rather than inferred.
#[derive(Default, Clone, Copy)]
pub struct DrawShape {
    pub draws: u64,
    pub with_buffers: u64,
    pub without_buffers: u64,
    pub input_none: u64,
    pub input_some: u64,
}

/// How big the console's window is. One binding covers every address a shader
/// reads; 64 KiB is enough for a stripped-down test's vertices and small enough
/// that an address outside it lands on a zero rather than on another object.
/// `D3D12_VERTEX_BUFFER_VIEW` and `D3D12_INDEX_BUFFER_VIEW` are both sixteen bytes; the whole input-assembler mystery
/// came from reading them as twenty-four with a qword at +8.
pub const VERTEX_VIEW_BYTES: u64 = 16;
/// The record's own input declaration, as the payload named it: `(format, slot, offset, class)`
/// per element, beside the state key it was read for. The parse is capped at four prints in the
/// ordinary path, and the state that is refused is thousands of builds in, so the failure arm
/// needs its own copy rather than a print that never fires for it.
static RECORD_INPUT: std::sync::Mutex<Option<(u64, Vec<(u32, u32, u32, u32)>)>> =
    std::sync::Mutex::new(None);

/// How many components a vertex attribute format carries, which is the number Vulkan compares the
/// shader input against. Formats this does not name return zero and are left alone.
fn components_of(format: vk::Format) -> u32 {
    use vk::Format as F;
    match format {
        F::R32_UINT | F::R32_SINT | F::R32_SFLOAT => 1,
        F::R32G32_UINT | F::R32G32_SINT | F::R32G32_SFLOAT => 2,
        F::R32G32B32_UINT | F::R32G32B32_SINT | F::R32G32B32_SFLOAT => 3,
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT => 4,
        F::R16_UINT | F::R16_SINT | F::R16_SFLOAT => 1,
        F::R16G16_UINT | F::R16G16_SINT | F::R16G16_SFLOAT => 2,
        F::R16G16B16_UINT | F::R16G16B16_SINT | F::R16G16B16_SFLOAT => 3,
        F::R16G16B16A16_UINT | F::R16G16B16A16_SINT | F::R16G16B16A16_SFLOAT => 4,
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SNORM | F::R8G8B8A8_USCALED | F::R8G8B8A8_SSCALED
        | F::R8G8B8A8_UINT | F::R8G8B8A8_SINT | F::R8G8B8A8_SRGB => 4,
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SNORM | F::B8G8R8A8_SRGB => 4,
        F::R8G8_UNORM | F::R8G8_SNORM | F::R8G8_UINT | F::R8G8_SINT => 2,
        F::R8_UNORM | F::R8_UINT | F::R8_SINT => 1,
        _ => 0,
    }
}

/// The number of descriptors the layout reserves for a runtime array, named once so the layout
/// info line and the layout builder cannot drift apart.
fn reflect_reserve() -> u32 {
    super::reflect::UNBOUNDED_CAP
}

/// The kernel's id for the calling thread, so a fault reported on a thread can be matched to the
/// thread that builds a pipeline without inferring it from log order. Zero off Linux and Android,
/// which is every host the tests build on.
fn thread_id() -> u64 {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        unsafe { libc::gettid() as u64 }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        0
    }
}

/// The bytes one element of a DXGI format occupies, for the vertex formats the console's input layouts name: the same
/// class table the loader uses, read as bytes rather than bits. Zero for a format that is no vertex format here, which
/// the attribute loop has already refused.
pub fn dxgi_element_bytes(format: u32) -> u64 {
    let bits: u64 = match format {
        1..=4 => 128,
        5..=8 => 96,
        9..=22 => 64,
        23..=47 => 32,
        48..=59 => 16,
        60..=65 => 8,
        66 => 1,
        _ => 0,
    };
    bits / 8
}

/// `DXGI_FORMAT_R32_UINT`: the only format whose index stream is four bytes wide. Everything else in the console's index
/// views is R16_UINT.
pub const INDEX_UINT32: u32 = 42;

/// The bytes a window holds: one 64 KiB page, the size the console's own bias arithmetic was built for.
pub const WINDOW_BYTES: u64 = 1 << 16;

/// The console's GPU address window as one storage buffer: what every
/// translated console shader indexes into instead of a device address.
///
/// One per binding. The painting stage's pixel module binds two -- `b2` (the table it probes) and `b31` (the data it
/// reads) -- and they hold different pages: `b31` carries the push-constant bias, `b2` carries none, because its
/// indices are plain dword offsets into the table page. Sharing one buffer between them is what made a filled window
/// read as a black frame, so the page and the bias are fields of each window rather than of the frame.
struct Window {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bytes: u64,
    /// The binding this window is bound at.
    binding: u32,
    /// The guest page at offset 0 of this window, and the bias that puts it there (`0` for an unbiased window).
    page: u64,
    bias: u64,
}

/// The data binding the console's modules read through, and the table binding the painting stage probes.
pub const DATA_BINDING: u32 = 31;
pub const TABLE_BINDING: u32 = 2;

/// What the resolver settled on for one drawing state: the page the table lives on, the page the record it named
/// points into, and the walk's own numbers.
#[derive(Clone, Copy, Debug)]
struct Resolved {
    table_page: u64,
    data_page: u64,
    address: u64,
    slot: u32,
    field: u32,
    probes: u32,
}

/// What a console shader's push constants carry: the 32 user-data dwords, and
/// the tail that places the window in its binding.
#[derive(Clone, Copy)]
pub struct Console {
    /// Dwords 0..31 of the push-constant block, which the console's shader
    /// reads as s0..s31. A title fills these per draw from its root constants.
    pub user_data: [u32; 32],
    /// The base at dwords 38..39, when a list established one from its descriptor table instead of
    /// from its root constants: a title that sets a table and no `ROOT_32` has no other source for
    /// it, and the number the pass needs sits in the table's CBV extra word.
    pub table_base: Option<u64>,
    /// Dwords 32..33: the byte offset in the window at which console VA 0 lands.
    pub window_offset: u64,
}

impl Default for Console {
    fn default() -> Self {
        Console {
            user_data: [0; 32],
            table_base: None,
            window_offset: 0,
        }
    }
}

impl Console {
    /// The push-constant block: 32 user-data dwords, the window base (32..33),
    /// the code base (34..35, which nothing here reads yet), and the index base
    /// (38..39, byte offset 152) that a base-relative module subtracts before its shift. 160 bytes
    /// is the whole of what any module of ours declares, and a module that
    /// declares less is pushed only as far as it declares.
    fn block(&self) -> [u8; 160] {
        let mut words = [0u32; 40];
        words[..32].copy_from_slice(&self.user_data);
        words[32] = self.window_offset as u32;
        words[33] = (self.window_offset >> 32) as u32;
        // The base a base-relative module subtracts: the console address the
        // window's region starts at, biased like every other address the module
        // computes. The buffer's address is the one the console's root constants
        // put in user data 8..9 (the same slot the self-check path fills), and a
        // 64 KiB window covers one region of it, so the region base is what
        // makes (heap_base + VA) - base land inside the window.
        let va = (self.user_data[8] as u64) | ((self.user_data[9] as u64) << 32);
        let base = match self.table_base {
            Some(base) => base,
            None => self.window_offset.wrapping_add(va & !0xFFFFu64),
        };
        words[38] = base as u32;
        words[39] = (base >> 32) as u32;
        let mut bytes = [0u8; 160];
        for (at, word) in words.iter().enumerate() {
            bytes[at * 4..at * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}

/// The executor: one command buffer, and what it has made so far.
/// One resource's own Vulkan buffer, made for the `VICTORY_GPU_WINDOW` fill and never written by this host.
struct GpuResource {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bytes: u64,
    uploads: u64,
}

/// Which resource object the storage bindings point at, and the `(binding, offset, range)` each of them uses inside
/// it: kept on the executor because a pipeline state built after the bind has to be pointed at the same object.
#[derive(Clone, Debug)]
struct ResourceBinding {
    buffer: vk::Buffer,
    base: u64,
    bytes: u64,
    slots: Vec<(u32, u64, u64)>,
    /// The bytes each slot's range held when the object was bound, read from the guest shadow at `base + offset`: the
    /// comparison has to be made where the shader reads and writes, not at offset 0 of a buffer whose page sits an
    /// arbitrary distance in.
    baseline: Vec<(u32, u64, u64, Vec<u8>)>,
}

/// Re-points one built pipeline's storage slots at a resource object. The binding numbers are the module's own, and
/// they are the two this host has always filled from windows.
unsafe fn apply_resource_binding(device: &ash::Device, built: &Built, binding: &ResourceBinding) {
    if built.storage.is_empty() {
        return;
    }
    // The infos first, then the writes that point at them: a write holds its info by reference for as long as the
    // slice it was built from lives, so nothing may be pushed after the first write exists.
    let mut infos: Vec<vk::DescriptorBufferInfo> = Vec::new();
    let mut places: Vec<(usize, u32)> = Vec::new();
    for (set, slot) in &built.storage {
        // A binding this set has no slot for keeps its window: only the slots the object took are re-pointed, so a
        // slot left on a window is visible in which bindings the line names.
        let Some((_, offset, range)) = binding.slots.iter().find(|(binding, _, _)| binding == slot) else {
            continue;
        };
        infos.push(
            vk::DescriptorBufferInfo::default()
                .buffer(binding.buffer)
                .offset(*offset)
                .range(*range),
        );
        places.push((*set, *slot));
    }
    if infos.is_empty() {
        return;
    }
    let mut writes: Vec<vk::WriteDescriptorSet> = Vec::new();
    for (index, (set, slot)) in places.iter().enumerate() {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(built.sets[*set])
                .dst_binding(*slot)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&infos[index])),
        );
    }
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

pub struct Executor {
    queue: vk::Queue,
    family: u32,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    targets: HashMap<u64, Target>,
    /// The depth images the title's own views named (`VICTORY_DEPTH_ATTACH=1`),
    /// and the frame's own ones for lists that name none: the pass declares the
    /// attachment, so every framebuffer must have one.
    depth_images: HashMap<u64, Target>,
    depth_scratch: HashMap<(u32, u32), Target>,
    pipelines: HashMap<u64, Built>,
    /// The target the last run drew into. A close hands over only what was added
    /// to the list since the previous close, so a run that binds no target is
    /// still drawing into the one an earlier run bound: a GPU would keep the
    /// state, and so does this.
    current: Option<(u64, vk::Extent2D)>,
    /// What one display frame's lists borrowed from the title's memory, freed
    /// when the frame is submitted rather than per list.
    held: Vec<(vk::Buffer, vk::DeviceMemory)>,
    /// The targets this frame drew into, transitioned once at submission.
    batched: Vec<(u64, vk::Image)>,
    /// How many draws the open batch has recorded, so a frame that submits an
    /// empty buffer says so instead of looking like a target that stayed black.
    batch_draws: u32,
    /// How many lists the open batch has taken, and how many times `run_into`
    /// was entered at all: a zero from a loop that never ran and a zero from a
    /// loop that ran on empty lists look identical without both.
    batch_lists: u32,
    batch_entries: u32,
    /// How many distinct targets the last submitted frame filled.
    batch_targets: u32,
    /// For each target this frame recorded into, whether the last command it
    /// left there was a draw (`true`) or the clear (`false`). This describes the
    /// batch that is open: it is empty until the batch runs, so a reader that asks
    /// before then is told "clear" about a target whose clear never happened.
    tail: HashMap<u64, Tail>,
    /// Targets whose clear the title asked for and this host held for the next batch:
    /// the target still shows its draws, and a clear it asked for has not run yet.
    held_clears: std::collections::HashSet<u64>,
    /// The callsite that built each state that drew, and which states built a
    /// pipeline at all: a state named by address in a log is a state nobody can
    /// look up.
    touch: HashMap<u64, Touch>,
    /// Per state, whether its fragment module reads console memory: the list-holding
    /// predicate needs it before a list runs, not after.
    state_no_storage: HashMap<u64, bool>,
    /// Which pairs of (resource, state) have already been named as writer or reader,
    /// so the first sixteen of each are printed once and the rest are counted.
    rtv_named: HashMap<(u64, u64), bool>,
    srv_named: HashMap<(u64, u64), bool>,
    described: std::collections::HashSet<u64>,
    /// Per target: the first and last state that drew into it this batch, how many
    /// draws it took, and whether the last of them was a three-vertex triangle.
    order: HashMap<u64, (u64, u64, u64, bool)>,
    /// Per painting target, the resource its fullscreen triangle samples: the texture
    /// the compositor reads, which `rt-check` is then asked about directly.
    composite_source: HashMap<u64, u64>,
    /// Every resource a state's descriptor set samples, as it was when the image was made from
    /// it: the address and length the snapshot read, and the hash of its first page. A sampled
    /// image that was made from zeros and never refreshed is black for the rest of the run, and
    /// the question "did the title ever write these bytes" is answered here rather than assumed.
    sample_memory: HashMap<u64, Resource>,
    /// The hash of page 0 of each sampled resource at the time its image was made.
    sample_pages: HashMap<u64, u64>,
    /// The frame a sampled resource's page 0 first differed from that hash, and the hashes.
    sample_changes: HashMap<u64, (u64, u64, u64)>,
    /// The last pipeline state this executor was told to use, across lists: a list that only
    /// dispatches sets none of its own.
    last_state: Option<u64>,
    /// Frames begun, for saying when a change was seen.
    frames: u64,
    /// The compute pipeline this host created for a dispatch, once: built on the first
    /// dispatch a run issues when `VICTORY_COMPUTE_STAND_IN` is set, and never rebuilt.
    compute: Option<crate::vulkan::compute::Probe>,
    /// The pipeline made from the title's own compute module, when the bake resolved one.
    title_compute: Option<crate::vulkan::compute::Module>,
    /// The driver refused the title's module once; the stand-in is not tried in its place in
    /// the same run, because a refusal here is the answer the window was asking for.
    title_compute_refused: bool,
    /// How many times the dispatch's table has been printed, so one window carries two lists
    /// rather than one per frame.
    compute_bindings_named: u32,
    /// A dispatch has been recorded and its writes have not been read back yet. The read
    /// happens at the next `begin`, which is the first point the submission is known done.
    compute_pending: bool,
    /// Dispatches issued and read-backs done, so a run says which of the two it reached.
    compute_dispatches: u64,
    compute_readbacks: u64,
    /// Every resource of a megabyte or more this executor has been shown, so a new one appearing
    /// is a phase boundary and gets said out loud.
    large_seen: Vec<u64>,
    /// Where each sampled texture's uploaded image lives: the state that made it and
    /// its place in that state's images, so a bind's texture can be read back.
    probe_uploads: HashMap<u64, (u64, usize)>,
    /// `GDK_SAMPLE_REFRESH=1`: every texel buffer this host made for a sampled buffer SRV, so
    /// the title's bytes can be copied into it again at the draw that reads it. A sample taken
    /// once, at build, is a snapshot of whatever the title had written by then.
    texel_sources: HashMap<u64, TexelSource>,
    /// Views this host already made for a sampled texel buffer, keyed by address, size and format:
    /// two states that read the same resource share one view instead of one 174 MB buffer each.
    texel_cache: HashMap<(u64, u64, vk::Format), (vk::Buffer, vk::DeviceMemory, vk::BufferView)>,
    /// The clear pass, one per attachment format, and the framebuffer it is begun with: a
    /// pass is per format, a framebuffer is per image, and neither is ever destroyed here --
    /// the same lifetime every other object this host builds has.
    /// `VICTORY_PRESENT_DRAW=1`: the target the display samples, whose draws are named.
    present_watch: Option<u64>,
    /// `VICTORY_DRAW_COVER=1`: the occlusion query pool, the sampled draws whose answers are
    /// still in the GPU, and the resources the presented target sampled this frame.
    cover_pool: Option<vk::QueryPool>,
    cover_pending: Vec<CoverPending>,
    cover_sampled: Vec<u64>,
    /// `VICTORY_PROBE_QUAD=1`: the host's own pass and pipeline for one fullscreen triangle.
    probe: Option<Probe>,
    /// The colour each target was last cleared with, by whichever road: the clear a cut-down
    /// pass asked for, the clear a list carried, or the first-touch clear. `covered` measures
    /// the draws against this, not against the colour the present asked for.
    last_clear: HashMap<u64, [f32; 4]>,
    clear_passes: HashMap<vk::Format, vk::RenderPass>,
    clear_framebuffers: HashMap<(u64, vk::Format), vk::Framebuffer>,
    /// The last few operations this host performed on each presented target, in order:
    /// the one print that says whether a frame's clear lands before its draws or after
    /// them, instead of another reading of the same counters.
    ops: HashMap<u64, Vec<FrameOp>>,
    ops_tick: u64,
    /// Uploads made while a state is being built: moved onto `probe_uploads` once the
    /// state has the key the frame knows it by.
    probe_pending: Vec<(u64, usize)>,
    /// Sampled textures whose extent is one of the frame's targets'.
    sampled_full: Vec<u64>,
    /// The last three draws into each target of this batch, by state, oldest first:
    /// whether the fullscreen quad comes last every frame is a question about order,
    /// and the tail alone cannot answer it.
    recent: HashMap<u64, std::collections::VecDeque<u64>>,
    state_callsite: HashMap<u64, (u32, u64)>,
    /// The states that drew in this batch, with how many draws each: the frame's
    /// three states, named for the census without a second pass over the lists.
    batch_states: Vec<(u64, u32)>,

    constructed: std::collections::HashSet<u64>,
    /// The same two maps as of the last batch that was submitted -- what a present
    /// actually sampled, and what the display should be read against.
    submitted_tail: HashMap<u64, Tail>,
    submitted_draws: HashMap<u64, u32>,
    /// The title's clears that arrived after draws into the same target, waiting for
    /// the next batch to run them: the display has to sample the drawn image first.
    deferred: Vec<(u64, [f32; 4])>,
    /// How many clears this run has held past the display.
    deferred_total: u64,
    /// The draws this frame issued into each target.
    draws_by_target: HashMap<u64, u32>,
    /// What the draws into each target looked like: the vertex-buffer question and
    /// the input-layout question, per target, for the whole run.
    shapes: HashMap<u64, DrawShape>,
    /// Draws each state has issued this run, for the line that names a state once.
    state_draws: HashMap<u64, u64>,
    /// States whose pipeline creation failed, with the reason it gave: a failed state
    /// costs one attempt, not one per draw, and the reason is what the draw census shows.
    failed_states: HashMap<u64, String>,
    /// States whose pipeline was refused once, with the reason: built again on their next
    /// draw, because a driver refusal that came once is not a verdict.
    failure_once: HashMap<u64, String>,
    /// The draws every target has taken this process. `VICTORY_RT_CHECK=auto` falls
    /// back to this when no present named a target this host holds an image for.
    draws_run: HashMap<u64, u64>,
    /// The vertex buffers the console has bound, carried across lists: a GPU keeps the
    /// binding, so a list that binds in one list and draws in the next still has it.
    /// Per-list state here was the reason 85 462 `IASetVertexBuffers` calls reached
    /// draws with an empty prefix and every triangle was zero-area.
    bindings_vertex: Vec<(u32, u64, u64, u64)>,
    /// The index buffer the console has bound, carried across lists for the same reason.
    bindings_index: Option<(u64, u64, u32)>,
    /// The resource the frame's own present named last, which is the resource `auto`
    /// picks first. Kept here because the choice is made at the end of a frame, and
    /// the present itself is the app's to see.
    presented_last: Option<u64>,

    /// The draws each pipeline state issued into each target, this frame. What a
    /// state paints and which state paints the presented image is the difference
    /// between a title that can show a frame with the resources we hold and one
    /// that cannot show anything without console memory.
    draws_by_state_target: HashMap<(u64, u64), u32>,
    /// The state whose draw was the last one into each target this frame: whose
    /// output is what the display actually shows.
    last_state_by_target: HashMap<u64, u64>,
    /// The targets this process has written at least once. A Vulkan image that
    /// has never held anything has undefined contents, so the first use of each
    /// target is cleared; after that only a clear the title recorded clears it.
    cleared: std::collections::HashSet<u64>,
    /// Whether anything at all was recorded into the open command buffer. An
    /// empty buffer is ended and never submitted: a frame with no work should
    /// not cost a queue submission and a fence wait.
    recorded: bool,
    /// The title's memory this frame has already copied into a buffer, by
    /// `(address, size)`. A frame's lists share their vertex buffers, and one
    /// copy per buffer per frame is the difference between a list costing
    /// microseconds and a list costing a megabyte copy.
    uploaded: HashMap<(u64, u64), vk::Buffer>,
    /// The image view and sampler of each resource sampled from its own render
    /// target: made once per resource and kept, because the descriptor set that
    /// names them outlives one draw.
    sampled_targets: HashMap<u64, (vk::ImageView, vk::Sampler)>,
    /// How many times each of those was bound, so the log says the path is live
    /// rather than leaving that to be inferred from a texel.
    sampled_target_binds: HashMap<u64, u32>,
    /// The guest address of the last texture a painting stage named, so the
    /// window can be filled from the page that stage actually reads instead of
    /// from a region a walk guessed at.
    sampled_address: Option<u64>,
    /// The windows the console's memory bindings point at, one per binding, made
    /// the first time a module asks for one. `b2` and `b31` are separate buffers
    /// with separate pages: the pixel module reads the table through one and the
    /// data through the other, and one shared buffer made both read the table's
    /// page.
    windows: HashMap<u32, Window>,
    /// The Vulkan object behind each resource a window has been filled from, by the handle the loader gave it.
    resources_gpu: HashMap<u64, GpuResource>,
    /// The resource object the storage bindings point at, once `VICTORY_RESOURCE_BUFFERS` has bound one.
    resource_binding: Option<ResourceBinding>,
    /// Which resource that object belongs to, for the readback that says whether anything wrote it.
    resource_binding_id: Option<u64>,
    /// The page each storage binding was last paired with, whatever the walk made of it: the membership decision
    /// below asks only whether a page belongs to a resource, and that question does not depend on the walk's verdict.
    binding_pages: Vec<(u32, u64)>,
    /// What the resolver settled on for the last drawing state that needed it:
    /// the table's page, the data page its record named, and the walk's numbers.
    resolved: Option<Resolved>,
    /// Whether the resolver runs. Off by default, so a window without it measures
    /// the fill that came before.
    resolver: bool,
    /// The host's writer for the console's own writes, when one has been given: `None` leaves every replayed write a
    /// refusal rather than a guess.
    writer: Option<Writer>,
    /// What the push constants say about the window and the title's user data.
    console: Console,
    /// The block every list's own console is built from, when the host filled
    /// the window at the frame boundary. A list's scan sets its own user data
    /// and bias, and without a seed it starts from zeros -- which is what wiped
    /// every fill before this field existed.
    seed: Option<Console>,
}

impl Executor {
    /// # Safety
    ///
    /// `queue` must belong to `family`, and the device must be alive.
    pub unsafe fn new(device: &ash::Device, queue: vk::Queue, family: u32) -> Result<Self> {
        let create = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&create, None) }
            .context("creating the frame command pool")?;
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command = unsafe { device.allocate_command_buffers(&allocate) }
            .context("allocating the frame command buffer")?[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .context("creating the frame fence")?;
        Ok(Executor {
            queue,
            family,
            pool,
            command,
            fence,
            targets: HashMap::new(),
            depth_images: HashMap::new(),
            depth_scratch: HashMap::new(),
            pipelines: HashMap::new(),
            current: None,
            held: Vec::new(),
            batched: Vec::new(),
            batch_draws: 0,
            batch_lists: 0,
            batch_entries: 0,
            batch_targets: 0,
            tail: HashMap::new(),
            held_clears: std::collections::HashSet::new(),
            touch: HashMap::new(),
            state_no_storage: HashMap::new(),
            rtv_named: HashMap::new(),
            srv_named: HashMap::new(),
            described: std::collections::HashSet::new(),
            order: HashMap::new(),
            composite_source: HashMap::new(),
            probe_uploads: HashMap::new(),
            texel_sources: HashMap::new(),
            texel_cache: HashMap::new(),
            present_watch: None,
            cover_pool: None,
            cover_pending: Vec::new(),
            cover_sampled: Vec::new(),
            sample_memory: HashMap::new(),
            sample_pages: HashMap::new(),
            sample_changes: HashMap::new(),
            last_state: None,
            frames: 0,
            compute: None,
            title_compute: None,
            title_compute_refused: false,
            compute_bindings_named: 0,
            compute_pending: false,
            compute_dispatches: 0,
            compute_readbacks: 0,
            large_seen: Vec::new(),
            probe: None,
            last_clear: HashMap::new(),
            clear_passes: HashMap::new(),
            clear_framebuffers: HashMap::new(),
            ops: HashMap::new(),
            ops_tick: 0,
            probe_pending: Vec::new(),
            sampled_full: Vec::new(),
            recent: HashMap::new(),
            state_callsite: HashMap::new(),
            batch_states: Vec::new(),
            constructed: std::collections::HashSet::new(),
            submitted_tail: HashMap::new(),
            submitted_draws: HashMap::new(),
            deferred: Vec::new(),
            deferred_total: 0,
            state_draws: HashMap::new(),
            failed_states: HashMap::new(),
            failure_once: HashMap::new(),
            draws_by_target: HashMap::new(),
            draws_run: HashMap::new(),
            shapes: HashMap::new(),
            presented_last: None,
            bindings_vertex: Vec::new(),
            bindings_index: None,
            draws_by_state_target: HashMap::new(),
            last_state_by_target: HashMap::new(),
            cleared: std::collections::HashSet::new(),
            recorded: false,
            uploaded: HashMap::new(),
            sampled_targets: HashMap::new(),
            sampled_target_binds: HashMap::new(),
            sampled_address: None,
            windows: HashMap::new(),
            resources_gpu: HashMap::new(),
            resource_binding: None,
            resource_binding_id: None,
            binding_pages: Vec::new(),
            resolved: None,
            resolver: std::env::var_os("VICTORY_RESOLVE").is_some(),
            writer: None,
            console: Console::default(),
            seed: None,
        })
    }

    /// Runs one list. The target it filled is `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`
    /// when this returns, ready for the host's own pass to sample.
    ///
    /// # Safety
    ///
    /// `resources` and `states` are what the loader reported, every address in
    /// the list is memory this process owns, and the device is alive.
    #[allow(clippy::too_many_arguments)]
    /// Runs one list on its own: a begin, the list, a submit.
    ///
    /// A frame of the title is several hundred lists, and a submit and a fence
    /// wait per list throttles the title to ten lists a second while it records
    /// three hundred. `begin`, `run_into` and `flush` are the same thing without
    /// that throttle: one command buffer for the whole frame, one submission.
    pub unsafe fn run(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        list: &List,
        resources: &HashMap<u64, Resource>,
        states: &HashMap<u64, PipelineState>,
        translate: &Translator<'_>,
        stand_in: StandIn<'_>,
        identify: Identify<'_>,
        read: Reader<'_>,
        sites: Sites<'_>,
    ) -> Result<Report> {
        unsafe { self.begin(device)? };
        let report = unsafe {
            self.run_into(device, memory, list, resources, states, translate, stand_in, identify, read, sites)?
        };
        unsafe { self.flush(device)? };
        Ok(report)
    }

    /// `VICTORY_DRAW_COVER=1`: the occlusion query pool, created on first use. Core Vulkan,
    /// no device feature: an occlusion query counts the samples a draw wrote.
    fn cover_pool(&mut self, device: &ash::Device) -> Option<vk::QueryPool> {
        if let Some(pool) = self.cover_pool {
            return Some(pool);
        }
        let create = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::OCCLUSION)
            .query_count(COVER_QUERIES);
        let pool = unsafe { device.create_query_pool(&create, None) }.ok()?;
        self.cover_pool = Some(pool);
        Some(pool)
    }

    /// Which query, if any, this draw gets: the same bounded sample the trace uses -- eight
    /// draws per frame, one per distinct state, three frames, twenty-four queries. `None`
    /// means this draw is outside the sample and nothing is asked about it.
    fn cover_take(frame: u64, key: u64) -> Option<u32> {
        // The frame is the batch's own counter, not a guess from the list index: a draw that
        // advanced it per draw cleared the per-frame states each time and handed every draw in
        // the first list index 0, which the results fetch then read as one query written twice.
        static SAMPLED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
        static STATES: std::sync::Mutex<(u64, Vec<u64>)> = std::sync::Mutex::new((0, Vec::new()));
        {
            let mut chosen = SAMPLED.lock().ok()?;
            if !chosen.contains(&frame) {
                if chosen.len() >= COVER_FRAMES as usize {
                    return None;
                }
                chosen.push(frame);
            }
        }
            let mut seen = STATES.lock().ok()?;
            if seen.0 != frame {
                seen.0 = frame;
                seen.1.clear();
            }
        // Every draw gets its own query, not one per state: the question is what
        // each of the frame's three draws writes, and a state-keyed dedupe answered
        // it for the first draw of each state and silently dropped the rest.
            let _ = key;
            if seen.1.len() >= COVER_DRAWS as usize {
                return None;
            }
            seen.1.push(key);
            Some(seen.1.len() as u32 - 1)
    }

    /// The answers of the previous frame's queries, printed where the fence has been waited:
    /// `covered` is a sample count from the GPU, not an inference from a picture. The one
    /// outcome that voids the reading -- fragments counted under a viewport that encloses no
    /// pixels -- is printed as `voids=yes` and says so in the message.
    fn cover_report(&mut self, device: &ash::Device) {
        if self.cover_pending.is_empty() {
            return;
        }
        let pending: Vec<CoverPending> = std::mem::take(&mut self.cover_pending);
        let Some(pool) = self.cover_pool else {
            return;
        };
        let count = pending.len() as u32;
        let mut answers = [0u64; COVER_QUERIES as usize];
        let read = unsafe {
            device.get_query_pool_results(
                pool,
                0,
                &mut answers[..count as usize],
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .is_ok();
        for (at, entry) in pending.iter().enumerate() {
            let covered = if read { answers[at] } else { u64::MAX };
            let sampled_by_present = self.cover_sampled.contains(&entry.target);
            let voids = if covered > 0 {
                cover_voids(entry.title, entry.extent)
            } else {
                "n-a"
            };
            tracing::warn!(
                draw = entry.draw,
                query = entry.query,
                state = format_args!("0x{:x}", entry.state),
                target = format_args!("0x{:x}", entry.target),
                presented = if entry.presented { "yes" } else { "no" },
                covered = if covered == u64::MAX {
                    "unreadable".to_owned()
                } else {
                    covered.to_string()
                },
                topology = ?entry.topology,
                write_mask = %entry.write_mask,
                title_viewport = %entry
                    .title
                    .map(|v| format!(
                        "{:.1},{:.1} {:.1}x{:.1}",
                        v.x, v.y, v.width, v.height
                    ))
                    .unwrap_or_else(|| "-".to_owned()),
                sampled_by_present = if sampled_by_present { "yes" } else { "no" },
                voids,
                "cover: the fragments this draw wrote, and whether its target reaches the screen"
            );
        }
    }

    /// Opens the command buffer one display frame's lists are recorded into.

    /// The hash of the first page at an address, or `None` when the address or length cannot hold
    /// a page. One 4 KiB read, no allocation.
    fn page_hash(address: u64, bytes: u64) -> Option<u64> {
        if address == 0 || bytes < 4096 {
            return None;
        }
        let mut page = [0u8; 4096];
        unsafe {
            std::ptr::copy_nonoverlapping(address as *const u8, page.as_mut_ptr(), 4096);
        }
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for byte in page {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Some(hash)
    }

    /// The resource a sampled slot reads, as it was when the image was made, and the hash of its
    /// first page at that instant.
    fn remember_sample(&mut self, resource: u64, entry: &Resource) {
        // Every sampled binding passes through here whichever arm bound it, so this is the one place the
        // window can learn the address the fragment will read without depending on a format being mapped.
        if entry.address != 0 {
            note_texel_resource(entry.address, entry.bytes.max(4));
        }
        if self.sample_memory.contains_key(&resource) {
            return;
        }
        self.sample_memory.insert(resource, *entry);
        if let Some(hash) = Self::page_hash(entry.address, entry.bytes) {
            self.sample_pages.insert(resource, hash);
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 32 {
            // The id beside the address, and beside the ids this host has made images for: two
            // ids over one address is the alias that makes a repair miss, and it is visible in
            // one glance here rather than after another window.
            let same_address: Vec<String> = self
                .sample_memory
                .iter()
                .filter(|(other, row)| **other != resource && row.address == entry.address)
                .map(|(other, _)| format!("0x{other:x}"))
                .collect();
            let made_alias = self
                .targets
                .keys()
                .chain(self.sample_memory.keys())
                .filter(|other| **other != resource)
                .filter(|other| {
                    self.targets
                        .get(other)
                        .map(|target| target.base == entry.address)
                        .unwrap_or(false)
                })
                .map(|other| format!("0x{other:x}"))
                .collect::<Vec<_>>();
            tracing::info!(
                resource = format!("0x{resource:x}"),
                address = format!("0x{:x}", entry.address),
                bytes = entry.bytes,
                hash = format!(
                    "0x{:016x}",
                    self.sample_pages.get(&resource).copied().unwrap_or(0)
                ),
                sampled_ids_at_this_address = %same_address.join(","),
                target_ids_at_this_address = %made_alias.join(","),
                "sample-page: the first page of a sampled resource, hashed when its image was made"
            );
        }
    }

    /// Whether any sampled resource's first page has changed since its image was made, and when it
    /// first did. Cheap on purpose: a 4 KiB read per sampled resource every 30 frames, no upload,
    /// no descriptor write, no image. If nothing here ever changes, the title never writes the
    /// buffer and a refresh would upload the same zeros again.
    pub unsafe fn watch_sampled_pages(&mut self) {
        self.frames += 1;
        if self.frames % 30 != 0 || self.sample_pages.is_empty() {
            return;
        }
        let mut watched = 0u64;
        let mut changed = 0u64;
        let entries: Vec<(u64, Resource)> = self
            .sample_memory
            .iter()
            .map(|(resource, entry)| (*resource, *entry))
            .collect();
        for (resource, entry) in entries {
            let Some(before) = self.sample_pages.get(&resource).copied() else {
                continue;
            };
            watched += 1;
            let Some(now) = Self::page_hash(entry.address, entry.bytes) else {
                continue;
            };
            if now == before {
                continue;
            }
            changed += 1;
            if !self.sample_changes.contains_key(&resource) {
                self.sample_changes.insert(resource, (self.frames, before, now));
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 32 {
                    tracing::warn!(
                        resource = format!("0x{resource:x}"),
                        frame = self.frames,
                        before = format!("0x{before:016x}"),
                        now = format!("0x{now:016x}"),
                        "sample-change: a sampled resource's first page changed after its image was made"
                    );
                }
            }
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 32 || self.frames % 1800 == 0 {
            tracing::info!(
                frame = self.frames,
                watched,
                changed,
                distinct_changed = self.sample_changes.len(),
                "sample-watch: sampled pages hashed this frame, and how many differ from their snapshot"
            );
        }
    }

    pub unsafe fn begin(&mut self, device: &ash::Device) -> Result<()> {
        unsafe { device.reset_command_buffer(self.command, vk::CommandBufferResetFlags::empty()) }
            .context("resetting the frame command buffer")?;
        // The previous frame's queries are complete here -- the command buffer could not be
        // reset otherwise -- so this is where they are read and printed.
        if draw_cover() {
            self.cover_report(device);
        }
        // Between the previous frame's fences and this frame's recording: the safe point, and the
        // only place a sampled page can be read while nothing is pending.
        // The frame that dispatched has been submitted and waited for, so this is the first
        // point at which what the dispatch wrote can be read.
        if self.compute_pending {
            self.compute_pending = false;
            unsafe { self.read_compute_probe(device) };
        }
        unsafe { self.watch_sampled_pages() };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { device.begin_command_buffer(self.command, &begin) }
            .context("beginning the frame's command buffer")?;
        if draw_cover()
            && let Some(pool) = self.cover_pool(device)
        {
            // A query must be reset before it is written again, and the reset may not be
            // recorded inside a render pass; this is the one place in the frame that is
            // always outside one.
            unsafe {
                device.cmd_reset_query_pool(self.command, pool, 0, COVER_QUERIES);
            }
            self.cover_sampled.clear();
        }
        self.batched.clear();
        self.batch_draws = 0;
        self.batch_lists = 0;
        self.batch_entries = 0;
        self.batch_targets = 0;
        self.tail.clear();
        self.held_clears.clear();
        self.touch.clear();
        self.recent.clear();
        self.order.clear();
        self.composite_source.clear();
        self.draws_by_target.clear();
        // The title records the clear of an image it is about to present *after* the
        // draws into that image, and recording it in arrival order wipes the target
        // before the display samples it. Those clears were held; they run here, at the
        // start of the next batch -- after the present that sampled the drawn image and
        // before this frame's draws, which is where the title meant them to land.
        for (resource, colour) in std::mem::take(&mut self.deferred) {
            let Some(target) = self.targets.get(&resource) else {
                continue;
            };
            let (image, from) = (target.image.image, target.layout);
            unsafe {
                self.transition(
                    device,
                    image,
                    from,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                );
                device.cmd_clear_color_image(
                    self.command,
                    image,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    &vk::ClearColorValue { float32: colour },
                    &[vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1)],
                );
            }
            if let Some(target) = self.targets.get_mut(&resource) {
                target.layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
            }
            self.last_clear.insert(resource, colour);
            self.note_op(resource, "clear(held)", 0, Some(colour));
            self.recorded = true;
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    resource = format_args!("0x{resource:x}"),
                    f32 = %format!(
                        "{:.6} {:.6} {:.6} {:.6}",
                        colour[0], colour[1], colour[2], colour[3]
                    ),
                    "deferred clear executed: the title's clear lands after the display sampled the frame"
                );
            }
        }
        self.draws_by_state_target.clear();
        self.last_state_by_target.clear();
        self.recorded = false;
        self.uploaded.clear();
        Ok(())
    }

    /// The guest page the last painting stage named, for the window's fill.
    pub fn sampled_page(&self) -> Option<u64> {
        self.sampled_address.map(|address| address & !0xFFFFu64)
    }

    /// Puts `contents` at the front of the window a console module's memory
    /// binding points at, and says where in it console VA 0 lands.
    ///
    /// The translated modules reach the console's GPU address window through
    /// this one storage buffer, so what a shader reads at VA `v` is
    /// `window[window_offset + v]`. The buffer is made once and filled in
    /// place: a pipeline this host already built holds a descriptor set that
    /// names it, and replacing the buffer under that set would leave every
    /// built pipeline pointing at freed memory.
    ///
    /// # Safety
    ///
    /// The device is alive, and nothing that reads the window is in flight.
    pub unsafe fn set_window(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        contents: &[u8],
        console: Console,
    ) -> Result<()> {
        let page = 0u64.wrapping_sub(console.window_offset) & !0xFFFFu64;
        unsafe { self.set_window_for(device, memory, DATA_BINDING, page, console.window_offset, contents) }?;
        self.console = console;
        Ok(())
    }

    /// Fills one binding's window with `contents`, and records the page it holds and the bias that puts it at
    /// offset 0. The data binding's bias is what the module adds to every address it forms; the table binding's is
    /// zero, because the module indexes the table with plain dword offsets.
    ///
    /// # Safety
    ///
    /// The device is alive, and nothing that reads this window is in flight.
    pub unsafe fn set_window_for(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        binding: u32,
        page: u64,
        bias: u64,
        contents: &[u8],
    ) -> Result<()> {
        let (_, bytes) = unsafe { self.ensure_window(device, memory, binding)? };
        let length = (contents.len() as u64).min(bytes);
        let allocated = self.windows.get(&binding).expect("just made").memory;
        unsafe {
            let mapped = device.map_memory(allocated, 0, length, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(contents.as_ptr(), mapped.cast::<u8>(), length as usize);
            if binding == DATA_BINDING && window_sentinel() {
                let stamped = 64u64.min(length / 4);
                for index in 0..stamped {
                    let word = 0xFF00_0000u32 | index as u32;
                    std::ptr::write_unaligned((mapped as *mut u32).add(index as usize), word.to_le());
                }
                static SENTINEL_LINES: AtomicU64 = AtomicU64::new(0);
                if SENTINEL_LINES.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::warn!(
                        words = stamped,
                        first = format_args!("0x{:08x}", 0xFF00_0000u32),
                        last = format_args!("0x{:08x}", 0xFF00_0000u32 | (stamped as u32).saturating_sub(1)),
                        page = format_args!("0x{page:x}"),
                        "window-sentinel: the first dwords of the data window are sentinels, not the page's bytes, so the colour the fragment writes names the dword it read"
                    );
                }
            }
            device.unmap_memory(allocated);
        }
        if let Some(window) = self.windows.get_mut(&binding) {
            window.page = page;
            window.bias = bias;
        }
        if binding == DATA_BINDING {
            WINDOW_DATA_PAGE.store(page, Ordering::Relaxed);
        }
        capture_window_fill(page, pushed_pc1_pc2());
        {
            static PAGE_LINES: AtomicU64 = AtomicU64::new(0);
            let seen = PAGE_LINES.fetch_add(1, Ordering::Relaxed);
            if seen < 16 {
                tracing::warn!(
                    binding,
                    page = format_args!("0x{page:x}"),
                    bias = format_args!("0x{bias:016x}"),
                    bytes = contents.len(),
                    "window-page: the page this binding's window was just filled from, and the bias that puts it at 0"
                );
            } else if seen == 16 {
                tracing::warn!(cap = 16, "window-page: further lines capped");
            }
        }
        // The block is pushed once per bound pipeline, so its bias is the data window's own: no binding can
        // silently borrow another's page.
        if binding == DATA_BINDING {
            self.console.window_offset = bias;
        }
        Ok(())
    }

    /// The Vulkan buffer behind a resource, made the first time a window asks for one.
    ///
    /// Nothing in this port uploads into it. The guest page is the shadow; this is the object a GPU write would land
    /// in, and the two are the same bytes only if something copies between them -- which is exactly the question
    /// `VICTORY_GPU_WINDOW` is asked to answer. False when the device will not give the memory.
    pub unsafe fn gpu_resource(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        id: u64,
        bytes: u64,
    ) -> bool {
        static MADE_LINES: AtomicU64 = AtomicU64::new(0);
        const MADE_CAP: u64 = 4;
        if self.resources_gpu.contains_key(&id) {
            return true;
        }
        let held: u64 = self.resources_gpu.values().map(|entry| entry.bytes).sum();
        if held >= GPU_RESOURCE_TOTAL {
            static OVER: AtomicU64 = AtomicU64::new(0);
            const OVER_CAP: u64 = 4;
            let seen = OVER.fetch_add(1, Ordering::Relaxed);
            if seen < OVER_CAP {
                tracing::warn!(
                    resource = format_args!("0x{id:x}"),
                    held,
                    total_cap = GPU_RESOURCE_TOTAL,
                    "gpu-buffer: refused, the resource objects already hold the whole allowance"
                );
            } else if seen == OVER_CAP {
                tracing::warn!(cap = OVER_CAP, "gpu-buffer: further refusals capped");
            }
            return false;
        }
        let wanted = bytes.min(GPU_RESOURCE_CAP).max(1);
        let made = (|| -> Result<()> {
            let create = vk::BufferCreateInfo::default()
                .size(wanted)
                // The fill below copies into this buffer, so a copy's destination has to be
                // created with TRANSFER_DST: without it the upload is invalid and the data
                // is undefined.
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::TRANSFER_SRC,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = unsafe { device.create_buffer(&create, None) }.context("a resource buffer")?;
            let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
            let allocated = unsafe {
                super::image::allocate(device, memory, needs, vk::MemoryPropertyFlags::DEVICE_LOCAL, "a resource buffer")?
            };
            unsafe { device.bind_buffer_memory(buffer, allocated, 0) }?;
            self.resources_gpu.insert(
                id,
                GpuResource {
                    buffer,
                    memory: allocated,
                    bytes: wanted,
                    uploads: 0,
                },
            );
            Ok(())
        })();
        let seen = MADE_LINES.fetch_add(1, Ordering::Relaxed);
        if seen < MADE_CAP || made.is_err() {
            tracing::warn!(
                resource = format_args!("0x{id:x}"),
                wanted,
                capped = bytes > GPU_RESOURCE_CAP,
                created = if made.is_ok() { "yes" } else { "no" },
                uploaded = "no",
                error = made.as_ref().err().map(|error| format!("{error:#}")),
                "gpu-buffer: the Vulkan object behind a resource, made for the window fill"
            );
        } else if seen == MADE_CAP {
            tracing::warn!(cap = MADE_CAP, "gpu-buffer: further lines capped");
        }
        made.is_ok()
    }

    /// Makes a resource's object and fills it **once** from the guest bytes the title left there, so a buffer this
    /// host never wrote starts life equal to its shadow and then diverges if anything on the GPU writes it.
    ///
    /// There is no dirtiness signal to do better with: the guest page is written by the title's own CPU code and by
    /// this host's console write replay, and neither marks the resource. One upload at creation, said in the line.
    pub unsafe fn gpu_resource_filled(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        id: u64,
        base: u64,
        bytes: u64,
    ) -> bool {
        if !unsafe { self.gpu_resource(device, memory, id, bytes) } {
            return false;
        }
        if self.resources_gpu.get(&id).is_some_and(|entry| entry.uploads > 0) {
            return true;
        }
        let Some(entry) = self.resources_gpu.get(&id) else { return false };
        let covered = entry.bytes;
        if self.resources_gpu.get(&id).is_some_and(|entry| entry.uploads > 0) {
            return true;
        }
        // The upload goes through a host-visible staging buffer: the object is device-local, which is where a GPU
        // write lands, and device-local memory cannot be mapped on this device.
        let filled = (|| -> Result<()> {
            let staging = vk::BufferCreateInfo::default()
                .size(covered)
                .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let source = unsafe { device.create_buffer(&staging, None) }.context("a resource upload buffer")?;
            let needs = unsafe { device.get_buffer_memory_requirements(source) };
            let allocated = unsafe {
                super::image::allocate(
                    device,
                    memory,
                    needs,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    "a resource upload",
                )?
            };
            unsafe { device.bind_buffer_memory(source, allocated, 0) }?;
            let mapped = unsafe { device.map_memory(allocated, 0, covered, vk::MemoryMapFlags::empty()) }?;
            unsafe {
                std::ptr::copy_nonoverlapping(base as *const u8, mapped.cast::<u8>(), covered as usize);
                device.unmap_memory(allocated);
                device.reset_command_buffer(self.command, vk::CommandBufferResetFlags::empty())?;
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                device.begin_command_buffer(self.command, &begin)?;
                let region = vk::BufferCopy::default().src_offset(0).dst_offset(0).size(covered);
                device.cmd_copy_buffer(self.command, source, entry.buffer, &[region]);
                device.end_command_buffer(self.command)?;
                let commands = [self.command];
                let submit = vk::SubmitInfo::default().command_buffers(&commands);
                device.queue_submit(self.queue, &[submit], self.fence)?;
                match device.wait_for_fences(&[self.fence], true, 3_000_000_000) {
                    Ok(()) => {}
                    Err(vk::Result::TIMEOUT) => bail!("a resource upload did not finish within three seconds"),
                    Err(error) => return Err(error).context("waiting for a resource upload"),
                }
                device.reset_fences(&[self.fence])?;
                device.destroy_buffer(source, None);
                device.free_memory(allocated, None);
            }
            Ok(())
        })();
        if let Some(entry) = self.resources_gpu.get_mut(&id) {
            if filled.is_ok() {
                entry.uploads += 1;
            }
        }
        static UPLOAD_LINES: AtomicU64 = AtomicU64::new(0);
        const UPLOAD_CAP: u64 = 4;
        let seen = UPLOAD_LINES.fetch_add(1, Ordering::Relaxed);
        if seen < UPLOAD_CAP || filled.is_err() {
            tracing::warn!(
                resource = format_args!("0x{id:x}"),
                bytes = covered,
                uploads = self.resources_gpu.get(&id).map(|entry| entry.uploads).unwrap_or(0),
                error = filled.as_ref().err().map(|error| format!("{error:#}")),
                "resource-buffer: the object behind a resource, and the one upload it got"
            );
        } else if seen == UPLOAD_CAP {
            tracing::warn!(cap = UPLOAD_CAP, "resource-buffer: further lines capped");
        }
        filled.is_ok()
    }

    /// The membership decision, made without the resolver's verdict: for every storage binding the last painting
    /// state paired with a page, is that page inside a resource this host holds?
    ///
    /// Said either way and counted either way -- a binding this host cannot place is as informative as one it can, and
    /// a silent negative reads as an absent feature. When both of the console's bindings land in the same resource the
    /// object is made, filled once and bound; when they do not, nothing is bound and the windows stay as they were.
    pub unsafe fn bind_storage_from_membership(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        resources: &HashMap<u64, Resource>,
    ) -> Vec<(u32, u64, u64, u64, u64)> {
        let mut bound: Vec<(u32, u64, u64, u64, u64)> = Vec::new();
        if !resource_buffers() || self.binding_pages.is_empty() {
            return bound;
        }
        static MEMBER_LINES: AtomicU64 = AtomicU64::new(0);
        const MEMBER_CAP: u64 = 8;
        // One group per resource: every binding whose page falls inside it, and nothing that requires the bindings to
        // agree with each other. A page placed is a page placed.
        let mut groups: Vec<(u64, u64, u64, Vec<(u32, u64)>)> = Vec::new();
        let pages = self.binding_pages.clone();
        for (binding, page) in &pages {
            let found = containing_id(resources, *page);
            let seen = MEMBER_LINES.fetch_add(1, Ordering::Relaxed);
            if seen < MEMBER_CAP {
                tracing::warn!(
                    binding,
                    page = format_args!("0x{page:x}"),
                    resource = found.map(|(id, _)| format!("0x{id:x}")).unwrap_or_else(|| "none".to_string()),
                    inside = if found.is_some() { "yes" } else { "no" },
                    offset = found
                        .map(|(_, entry)| format!("0x{:x}", page.wrapping_sub(entry.address)))
                        .unwrap_or_else(|| "0x0".to_string()),
                    "resource-member: whether a storage binding's page belongs to a resource this host holds"
                );
            } else if seen == MEMBER_CAP {
                tracing::warn!(cap = MEMBER_CAP, "resource-member: further lines capped");
            }
            let Some((id, entry)) = found else { continue };
            match groups.iter_mut().find(|(group, _, _, _)| *group == id) {
                Some((_, _, _, slots)) => slots.push((*binding, *page)),
                None => groups.push((id, entry.address, entry.bytes, vec![(*binding, *page)])),
            }
        }
        if groups.is_empty() {
            static NONE: AtomicU64 = AtomicU64::new(0);
            const NONE_CAP: u64 = 4;
            let seen = NONE.fetch_add(1, Ordering::Relaxed);
            if seen < NONE_CAP {
                tracing::warn!(
                    pages = pages.len(),
                    "resource-member: no storage binding's page is inside a resource this host holds, so there is no object to bind"
                );
            } else if seen == NONE_CAP {
                tracing::warn!(cap = NONE_CAP, "resource-member: further no-object lines capped");
            }
            return bound;
        }
        for (id, base, bytes, slots) in &groups {
            if !unsafe { self.gpu_resource_filled(device, memory, *id, *base, *bytes) } {
                continue;
            }
            let Some((buffer, covered)) = self.gpu_resource_object(*id) else { continue };
            let mut places: Vec<(u32, u64, u64)> = Vec::new();
            for (binding, page) in slots {
                if let Some((offset, range)) = storage_range(*page, *base, covered, WINDOW_BYTES) {
                    places.push((*binding, offset, range));
                    bound.push((*binding, *page, *id, offset, range));
                }
            }
            if places.is_empty() {
                continue;
            }
            if unsafe { self.bind_resource_storage(device, buffer, *base, covered, places) } {
                self.resource_binding_id = Some(*id);
            }
        }
        bound
    }

    /// Whether the bound resource's object has changed since it was uploaded, read back and compared: the one line
    /// that answers "did any draw write it" rather than "was it bound".
    ///
    /// Four kilobytes, once every `every` calls, against the bytes the upload put there. A readback costs a copy and a
    /// fence wait, so it is sampled rather than measured every frame.
    pub unsafe fn resource_dirty(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        every: u64,
    ) -> Option<(u64, bool)> {
        let id = self.resource_binding_id?;
        static SAMPLES: AtomicU64 = AtomicU64::new(0);
        let sample = SAMPLES.fetch_add(1, Ordering::Relaxed) + 1;
        if every == 0 || sample % every != 0 {
            return None;
        }
        let Some(binding) = self.resource_binding.clone() else { return None };
        let buffer = binding.buffer;
        // Per slot, where the shader's page is: a sample at offset 0 of a 182 MiB object says nothing about a page
        // that sits 0x50000 in.
        let mut samples: Vec<(u32, u64, u64, Vec<u8>, Vec<u8>)> = Vec::new();
        let mut changed = false;
        for (slot, offset, range, was) in &binding.baseline {
            let bytes = (*range).min(4096).min(*range);
            if bytes == 0 {
                continue;
            }
            let mut now = vec![0u8; bytes as usize];
            let read = (|| -> Result<()> {
                let create = vk::BufferCreateInfo::default()
                    .size(bytes)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE);
                let target = unsafe { device.create_buffer(&create, None) }.context("a resource readback")?;
                let needs = unsafe { device.get_buffer_memory_requirements(target) };
                let allocated = unsafe {
                    super::image::allocate(
                        device,
                        memory,
                        needs,
                        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                        "a resource readback",
                    )?
                };
                unsafe { device.bind_buffer_memory(target, allocated, 0) }?;
                unsafe {
                    device.reset_command_buffer(self.command, vk::CommandBufferResetFlags::empty())?;
                    let begin = vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                    device.begin_command_buffer(self.command, &begin)?;
                    let region = vk::BufferCopy::default().src_offset(*offset).dst_offset(0).size(bytes);
                    device.cmd_copy_buffer(self.command, buffer, target, &[region]);
                    device.end_command_buffer(self.command)?;
                    let commands = [self.command];
                    let submit = vk::SubmitInfo::default().command_buffers(&commands);
                    device.queue_submit(self.queue, &[submit], self.fence)?;
                    match device.wait_for_fences(&[self.fence], true, 3_000_000_000) {
                        Ok(()) => {}
                        Err(vk::Result::TIMEOUT) => bail!("a resource readback did not finish within three seconds"),
                        Err(error) => return Err(error).context("waiting for a resource readback"),
                    }
                    device.reset_fences(&[self.fence])?;
                    let mapped = device.map_memory(allocated, 0, bytes, vk::MemoryMapFlags::empty())?;
                    std::ptr::copy_nonoverlapping(mapped.cast::<u8>(), now.as_mut_ptr(), bytes as usize);
                    device.unmap_memory(allocated);
                    device.destroy_buffer(target, None);
                    device.free_memory(allocated, None);
                }
                Ok(())
            })();
            if read.is_err() {
                return None;
            }
            if now != *was {
                changed = true;
            }
            samples.push((*slot, *offset, bytes, was.clone(), now));
        }
        static DIRTY_LINES: AtomicU64 = AtomicU64::new(0);
        const DIRTY_CAP: u64 = 8;
        let seen = DIRTY_LINES.fetch_add(1, Ordering::Relaxed);
        if seen < DIRTY_CAP {
            let word = |bytes: &[u8]| {
                bytes
                    .get(..4)
                    .map(|head| format!("0x{:08x}", u32::from_le_bytes([head[0], head[1], head[2], head[3]])))
                    .unwrap_or_else(|| "0x0".to_string())
            };
            for (slot, offset, bytes, was, now) in &samples {
                let nonzero = now.chunks_exact(4).filter(|word| word.iter().any(|byte| *byte != 0)).count();
                tracing::warn!(
                    resource = format_args!("0x{id:x}"),
                    binding = slot,
                    at = format_args!("0x{offset:x}"),
                    bytes,
                    changed = if was != now { "yes" } else { "no" },
                    was = %word(was),
                    now = %word(now),
                    nonzero,
                    sample,
                    "resource-buffer-dirty: whether the bound object has changed since its one upload"
                );
            }
        } else if seen == DIRTY_CAP {
            tracing::warn!(cap = DIRTY_CAP, "resource-buffer-dirty: further lines capped");
        }
        Some((id, changed))
    }

    /// Points every storage binding of every built pipeline at a resource's own object, so a write from a shader lands
    /// in the object rather than in a window this host refills from guest memory.
    ///
    /// The range is [`storage_range`]'s: the page's offset inside the resource and a 64 KiB window of it, which is the
    /// same number of bytes and the same base the shader saw before.
    pub unsafe fn bind_resource_storage(
        &mut self,
        device: &ash::Device,
        buffer: vk::Buffer,
        base: u64,
        bytes: u64,
        slots: Vec<(u32, u64, u64)>,
    ) -> bool {
        if slots.is_empty() {
            return false;
        }
        // What each slot's range holds now, read from the guest shadow where the shader's own page lives.
        let baseline = slots
            .iter()
            .map(|(binding, offset, range)| {
                let keep = (*range).min(4096) as usize;
                let mut bytes = vec![0u8; keep];
                let at = base.wrapping_add(*offset);
                if keep > 0 && at != 0 {
                    unsafe { std::ptr::copy_nonoverlapping(at as *const u8, bytes.as_mut_ptr(), keep) };
                }
                (*binding, *offset, *range, bytes)
            })
            .collect::<Vec<_>>();
        let binding = ResourceBinding {
            buffer,
            base,
            bytes,
            slots: slots.clone(),
            baseline,
        };
        let mut pipelines = 0u64;
        for built in self.pipelines.values() {
            unsafe { apply_resource_binding(device, built, &binding) };
            pipelines += 1;
        }
        self.resource_binding = Some(binding);
        static BOUND_LINES: AtomicU64 = AtomicU64::new(0);
        const BOUND_CAP: u64 = 4;
        let seen = BOUND_LINES.fetch_add(1, Ordering::Relaxed);
        let places = slots
            .iter()
            .map(|(binding, offset, range)| format!("{binding}:0x{offset:x}+0x{range:x}"))
            .collect::<Vec<_>>()
            .join(",");
        if seen < BOUND_CAP {
            tracing::warn!(
                base = format_args!("0x{base:x}"),
                bytes,
                slots = %places,
                pipelines,
                "resource-buffer-bind: the storage bindings now point at the resource's own object"
            );
        } else if seen == BOUND_CAP {
            tracing::warn!(cap = BOUND_CAP, "resource-buffer-bind: further lines capped");
        }
        true
    }

    /// What the storage bindings currently point at, as `(resource, base, bytes, table offset, table range, data
    /// offset, data range)`: the fill lines print where each page now lives, and the resource is what a readback asks
    /// about.

    /// The buffer this executor made for a resource, with the bytes it covers, when it has one.
    pub fn gpu_resource_object(&self, id: u64) -> Option<(vk::Buffer, u64)> {
        self.resources_gpu.get(&id).map(|entry| (entry.buffer, entry.bytes))
    }

    /// Fills one binding's window by copying out of the resource's own Vulkan buffer, and says how many bytes it
    /// copied. `None` is a page this resource does not cover, or a binding that has no window yet.
    ///
    /// The copy is its own submission: the fill happens at the frame boundary, before the frame's command buffer is
    /// opened, so the same buffer that records the frame records this and the frame's own begin resets it after.
    ///
    /// # Safety
    ///
    /// The device is alive, and `buffer` is a buffer this executor made for that resource.
    pub unsafe fn set_window_from_gpu(
        &mut self,
        device: &ash::Device,
        binding: u32,
        page: u64,
        bias: u64,
        buffer: vk::Buffer,
        base: u64,
        available: u64,
    ) -> Result<Option<u64>> {
        let Some(window) = self.windows.get(&binding) else { return Ok(None) };
        let window_buffer = window.buffer;
        let window_bytes = window.bytes;
        let offset = page.wrapping_sub(base);
        if page < base || offset >= available {
            return Ok(None);
        }
        let length = (available - offset).min(window_bytes);
        unsafe {
            device.reset_command_buffer(self.command, vk::CommandBufferResetFlags::empty())?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            device.begin_command_buffer(self.command, &begin)?;
            let region = vk::BufferCopy::default().src_offset(offset).dst_offset(0).size(length);
            device.cmd_copy_buffer(self.command, buffer, window_buffer, &[region]);
            let barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(window_buffer)
                .offset(0)
                .size(length);
            device.cmd_pipeline_barrier(
                self.command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                std::slice::from_ref(&barrier),
                &[],
            );
            device.end_command_buffer(self.command)?;
            let commands = [self.command];
            let submit = vk::SubmitInfo::default().command_buffers(&commands);
            device.queue_submit(self.queue, &[submit], self.fence)?;
            match device.wait_for_fences(&[self.fence], true, 3_000_000_000) {
                Ok(()) => {}
                Err(vk::Result::TIMEOUT) => {
                    return Err(anyhow!("a window fill from a resource's buffer did not finish within three seconds"));
                }
                Err(error) => return Err(error).context("waiting for a window fill"),
            }
            device.reset_fences(&[self.fence])?;
        }
        if let Some(window) = self.windows.get_mut(&binding) {
            window.page = page;
            window.bias = bias;
        }
        if binding == DATA_BINDING {
            self.console.window_offset = bias;
        }
        Ok(Some(length))
    }

    /// Gives the executor the host's way into guest memory for the console's own writes. Without one, a replay is
    /// counted as a refusal: the switch alone must not write through a pointer this host cannot vouch for.
    pub fn writer(&mut self, writer: Writer) {
        self.writer = Some(writer);
    }

    /// What the resolver settled on, as `(table page, data page)`, for the frame boundary to fill from.
    pub fn resolved_pages(&self) -> Option<(u64, u64)> {
        self.resolved.map(|resolved| (resolved.table_page, resolved.data_page))
    }

    /// The walk's own numbers -- the address it accepted, the slot and field it came from, and how many records it
    /// read to get there -- so the fill line says what the page is and not only where it went.
    pub fn resolved_detail(&self) -> Option<(u64, u64, u64, u32, u32, u32)> {
        self.resolved
            .map(|resolved| (resolved.table_page, resolved.data_page, resolved.address, resolved.slot, resolved.field, resolved.probes))
    }

    /// The page and bias each window currently holds, for the census line: a fill that landed on the wrong page is
    /// visible here rather than inferred from a black frame.
    pub fn windows(&self) -> impl Iterator<Item = (u32, u64, u64)> + '_ {
        self.windows.values().map(|window| (window.binding, window.page, window.bias))
    }

    /// Bytes of the window at `offset`, for an instrument a module wrote there
    /// rather than for anything the host put there. False when the window has
    /// not been made or the range does not fit.
    pub unsafe fn window_read(&mut self, device: &ash::Device, offset: u64, out: &mut [u8]) -> bool {
        unsafe { self.window_bytes(device, offset, out) }
    }

    /// The same read through an immutable borrow: the draw path holds the built pipeline open and
    /// still has to read what the shader will load from the window.
    pub unsafe fn window_bytes(&self, device: &ash::Device, offset: u64, out: &mut [u8]) -> bool {
        let Some(window) = self.windows.get(&DATA_BINDING) else {
            return false;
        };
        let length = out.len() as u64;
        if length == 0 || offset.saturating_add(length) > window.bytes {
            return false;
        }
        // Mapped whole rather than at `offset`: the offset would have to honour
        // the driver's non-coherent atom size, and the mapping is one call.
        let mapped = unsafe {
            device.map_memory(window.memory, 0, window.bytes, vk::MemoryMapFlags::empty())
        };
        let Ok(mapped) = mapped else {
            return false;
        };
        unsafe {
            std::ptr::copy_nonoverlapping(
                mapped.cast::<u8>().add(offset as usize),
                out.as_mut_ptr(),
                out.len(),
            );
            device.unmap_memory(window.memory);
        }
        true
    }

    /// Makes `console` the block every list's own console is built from, so a
    /// window filled at the frame boundary survives the per-list scan. `None`
    /// restores the old behaviour: every list starts from zeros.
    pub fn seed(&mut self, console: Option<Console>) {
        self.seed = console;
    }

    /// The chain-region probe: the eight addresses a probe module leaves in the
    /// window's first sixteen words, low and high halves, written by the first
    /// vertex of a draw. `None` until a probe module has written one.
    pub unsafe fn chain_probe(&mut self, device: &ash::Device) -> Option<[u64; 8]> {
        let window = self.windows.get(&DATA_BINDING)?;
        if window.bytes < 64 {
            return None;
        }
        let mapped = unsafe {
            device.map_memory(window.memory, 0, 64, vk::MemoryMapFlags::empty())
        }
        .ok()?;
        let mut bytes = [0u8; 64];
        unsafe {
            std::ptr::copy_nonoverlapping(mapped.cast::<u8>(), bytes.as_mut_ptr(), 64);
            device.unmap_memory(window.memory);
        }
        if bytes.iter().all(|byte| *byte == 0) {
            return None;
        }
        let mut addresses = [0u64; 8];
        for (at, slot) in addresses.iter_mut().enumerate() {
            let low = u32::from_le_bytes(bytes[at * 8..at * 8 + 4].try_into().ok()?);
            let high = u32::from_le_bytes(bytes[at * 8 + 4..at * 8 + 8].try_into().ok()?);
            *slot = low as u64 | (high as u64) << 32;
        }
        Some(addresses)
    }

    /// Runs the painting stage's own table lookup on the host, over every page the state can name.
    ///
    /// The host does not get to assume the root buffer is the module's `b2`. The module declares two storage buffers,
    /// the state's descriptor table can name several, and only the walk decides which page holds the table -- so every
    /// page the state names is printed with its address and whether its first 256 bytes are zero, and every page is
    /// walked. A state whose pages are all zero is a different finding from a walk that found nothing, and the
    /// `resolve-refuted` line says so in as many words, because the first window could not tell them apart.
    ///
    /// The key the module hashes is still undecoded -- its words come from push constants and, at one call site, from
    /// a load through a buffer -- so the walk reads every record and accepts the first whose dword pair names an
    /// address this host recorded. The slot-0 dump is what a keyed walk gets written from.
    ///
    /// # Safety
    ///
    /// `read` must read guest memory this process owns, and `resources` what the loader reported.
    unsafe fn resolve_state(
        &mut self,
        key: u64,
        storage_bindings: &[u32],
        resources: &HashMap<u64, Resource>,
        root_cbv: Option<u64>,
        root_srv: Option<u64>,
        table: Option<u64>,
        read: Reader<'_>,
        sites: Sites<'_>,
    ) {
        if !self.resolver {
            return;
        }
        // Every page this state can name: the root constant buffer, the root SRV, and the buffers its descriptor
        // table points at. Bounded, and a page two sources name is one page.
        const DESCRIPTOR_CAP: u64 = 8;
        const PAGE_CAP: usize = 16;
        // One page this state can name, where it was named from, and the resource handle behind the descriptor when
        // there is one: the handle is what lets the resource line below say whether anything ever fills it.
        fn push(candidates: &mut Vec<(String, u64, u64)>, source: String, address: u64, handle: u64) {
            if address == 0 {
                return;
            }
            let page = address & !0xFFFFu64;
            if candidates.iter().any(|(_, at, _)| (*at & !0xFFFFu64) == page) {
                return;
            }
            if candidates.len() < PAGE_CAP {
                candidates.push((source, address, handle));
            }
        }
        let mut candidates: Vec<(String, u64, u64)> = Vec::new();
        // The page of the first descriptor that names a buffer. A descriptor that names a buffer is a page whether or
        // not any walk ever accepts a record out of it, and the table binding is what it names.
        let mut descriptor_buffer_page: Option<u64> = None;
        if let Some(address) = root_cbv {
            push(&mut candidates, "root-cbv".to_string(), address, 0);
        }
        if let Some(address) = root_srv {
            push(&mut candidates, "root-srv".to_string(), address, 0);
        }
        if let Some(at) = table {
            // Where the table address the state names actually sits. A heap is a span of placed memory and a descriptor
            // is an offset into it, so the base and the offset are printed beside the decode: "mask=0x0 stop=empty" is
            // only evidence when the reader can see whether the address was in a heap at all.
            {
                static PLACED: AtomicU64 = AtomicU64::new(0);
                match heap_containing(at) {
                    Some((heap, offset, descriptor)) => {
                        if PLACED.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(
                                state = format_args!("0x{key:x}"),
                                table = format_args!("0x{at:x}"),
                                heap = format_args!("0x{:x}", heap.handle),
                                heap_base = format_args!("0x{:x}", heap.base),
                                heap_descriptors = heap.descriptors,
                                heap_flags = heap.flags,
                                offset = format_args!("0x{offset:x}"),
                                descriptor,
                                "resolve-walk: the table address sits inside a descriptor heap"
                            );
                        }
                    }
                    None => {
                        if PLACED.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(
                                state = format_args!("0x{key:x}"),
                                table = format_args!("0x{at:x}"),
                                heaps = descriptor_heap_table().lock().map_or(0, |table| table.len()),
                                "resolve-walk: the table address is inside no descriptor heap this loader reported"
                            );
                        }
                    }
                }
            }
            for index in 0..DESCRIPTOR_CAP {
                let base = at.wrapping_add(index * 32);
                let Some(kind) = read_u32(read, base) else { break };
                // 1 constant buffer, 2 shader resource, 3 unordered access. The rest are views, not bindings.
                if !(1..=3).contains(&kind) {
                    continue;
                }
                // The dimension is what says whether a descriptor names a buffer at all: 1 is a buffer, 3 is a
                // texture, and a texture's guest bytes read zero because its pixels live in a VkImage this host
                // made. Only a buffer can be one of the module's storage bindings, so only a buffer is a candidate.
                let dimension = read_u32(read, base + 24).unwrap_or(0);
                let buffer = kind == 3 || (kind == 2 && dimension == 1);
                let id = read_u64(read, base + 8).unwrap_or(0);
                let extra = read_u64(read, base + 16).unwrap_or(0);
                let address = resources
                    .get(&id)
                    .map(|entry| entry.address)
                    .filter(|address| *address != 0)
                    .or((extra > 0x1_0000).then_some(extra));
                static TABLE_LINES: AtomicU64 = AtomicU64::new(0);
                const TABLE_CAP: u64 = 8;
                static RAW_TABLE: AtomicU64 = AtomicU64::new(0);
                if kind == 0 && RAW_TABLE.fetch_add(1, Ordering::Relaxed) < 4 {
                    let mut raw = [0u8; 32];
                    let readable = read(base, &mut raw);
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        descriptor = format_args!("0x{base:x}"),
                        index,
                        readable,
                        dwords = %raw
                            .chunks_exact(4)
                            .map(|word| format!("{:08x}", u32::from_le_bytes([word[0], word[1], word[2], word[3]])))
                            .collect::<Vec<_>>()
                            .join(" "),
                        "resolve-walk: a descriptor whose first word names no kind this host writes"
                    );
                }
                let seen = TABLE_LINES.fetch_add(1, Ordering::Relaxed);
                if seen < TABLE_CAP {
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        index,
                        kind,
                        dimension,
                        buffer = if buffer { "yes" } else { "no" },
                        address = address.map(|address| format!("0x{address:x}")),
                        "resolve-table: one descriptor the state's root table names"
                    );
                } else if seen == TABLE_CAP {
                    tracing::warn!(cap = TABLE_CAP, "resolve-table: further lines capped");
                }
                if !buffer {
                    continue;
                }
                if let Some(address) = address {
                    if buffer && descriptor_buffer_page.is_none() {
                        descriptor_buffer_page = Some(address & !0xFFFFu64);
                    }
                    push(
                        &mut candidates,
                        format!("table[{index}] kind {kind} dim {dimension}"),
                        address,
                        resources
                            .get(&id)
                            .map(|entry| entry.address)
                            .filter(|address| *address != 0)
                            .map(|_| id)
                            .unwrap_or(0),
                    );
                }
            }
        }
        // The console's own writes: the pages they landed on. A page the console wrote is a candidate even
        // though no descriptor names it, because the console's own writers build its table word by word -- the
        // last window measured the writes landing in the console's pages while every page the state's
        // descriptors named read zero. Each console page is walked, and the accepted line says `source=console`.
        const CONSOLE_CANDIDATE_CAP: usize = 8;
        let console_pages = console_write_pages();
        for entry in console_pages.iter().take(CONSOLE_CANDIDATE_CAP) {
            let page = entry.page;
            let writes = entry.writes;
            push(&mut candidates, "console".to_string(), page, 0);
            static CONSOLE_PAGE_LINES: AtomicU64 = AtomicU64::new(0);
            const CONSOLE_PAGE_CAP: u64 = 8;
            let seen = CONSOLE_PAGE_LINES.fetch_add(1, Ordering::Relaxed);
            if seen < CONSOLE_PAGE_CAP {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    page = format_args!("0x{page:x}"),
                    writes,
                    "resolve-console: a page the console's own writes landed on, taken as a table candidate"
                );
            } else if seen == CONSOLE_PAGE_CAP {
                tracing::warn!(cap = CONSOLE_PAGE_CAP, "resolve-console: further lines capped");
            }
        }
        if console_pages.len() > CONSOLE_CANDIDATE_CAP {
            static CONSOLE_CAP_LINES: AtomicU64 = AtomicU64::new(0);
            const CONSOLE_CAP_CAP: u64 = 4;
            let seen = CONSOLE_CAP_LINES.fetch_add(1, Ordering::Relaxed);
            if seen < CONSOLE_CAP_CAP {
                tracing::warn!(
                    cap = CONSOLE_CANDIDATE_CAP,
                    pages = console_pages.len(),
                    "resolve-console: the console wrote more pages than the walk reads -- the rest are counted in the census and not walked"
                );
            } else if seen == CONSOLE_CAP_CAP {
                tracing::warn!(cap = CONSOLE_CAP_CAP, "resolve-console: further caps capped");
            }
        }
        if candidates.is_empty() {
            static NONE: AtomicU64 = AtomicU64::new(0);
            const NONE_CAP: u64 = 4;
            let seen = NONE.fetch_add(1, Ordering::Relaxed);
            if seen < NONE_CAP {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    bindings = storage_bindings.len(),
                    "resolve: the state declares a console window but names no page for it -- no root buffer and no descriptor naming one"
                );
            } else if seen == NONE_CAP {
                tracing::warn!(cap = NONE_CAP, "resolve: further no-page lines capped");
            }
            return;
        }
        // Each storage binding the module declares, paired positionally with a page the state names. The pairing is
        // by order, not by a decoded descriptor, and the line says so: the point is that both pages are named and
        // both are inspected, not that the pairing is proven.
        static DECODE_LINES: AtomicU64 = AtomicU64::new(0);
        const DECODE_CAP: u64 = 4;
        let decoded = DECODE_LINES.fetch_add(1, Ordering::Relaxed);
        if decoded < DECODE_CAP {
            tracing::warn!(
                state = format_args!("0x{key:x}"),
                bindings = storage_bindings.len(),
                pages = candidates.len(),
                declared = "StorageBuffer",
                "resolve-decode: the state carries no register-to-binding mapping -- what it has is a root table and the descriptors in it, and the module's own SPIR-V declares these bindings as storage buffers -- so a binding and a page are paired by order only"
            );
        } else if decoded == DECODE_CAP {
            tracing::warn!(cap = DECODE_CAP, "resolve-decode: further lines capped");
        }
        static BINDING_LINES: AtomicU64 = AtomicU64::new(0);
        const BINDING_CAP: u64 = 16;
        self.binding_pages.clear();
        if let Some(page) = descriptor_buffer_page {
            self.binding_pages.push((TABLE_BINDING, page));
        }
        for (slot, binding) in storage_bindings.iter().enumerate() {
            let Some((source, address, _)) = candidates.get(slot) else { continue };
            let page = address & !0xFFFFu64;
            self.binding_pages.push((*binding, page));
            let mut body = [0u8; 256];
            let readable = read(page, &mut body);
            let nonzero = body.chunks_exact(4).filter(|word| word.iter().any(|byte| *byte != 0)).count();
            let seen = BINDING_LINES.fetch_add(1, Ordering::Relaxed);
            if seen < BINDING_CAP {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    binding,
                    source = %source,
                    address = format_args!("0x{address:x}"),
                    page = format_args!("0x{page:x}"),
                    readable = if readable { "yes" } else { "no" },
                    zeros = if !readable { "unread" } else if nonzero == 0 { "yes" } else { "no" },
                    nonzero,
                    "resolve-binding: a storage binding the module declares, paired by order with a page the state names"
                );
            } else if seen == BINDING_CAP {
                tracing::warn!(cap = BINDING_CAP, "resolve-binding: further lines capped");
            }
        }
        // The resource behind each page: which door created it, where the title called from, and whether anything on
        // this side ever writes those guest bytes back from the GPU object. A page that is a buffer nothing fills and a
        // page that is an image the stage renders read the same in `resolve-binding` and are different faults.
        static RESOURCE_LINES: AtomicU64 = AtomicU64::new(0);
        const RESOURCE_CAP: u64 = 4;
        for (slot, binding) in storage_bindings.iter().enumerate() {
            let Some((source, address, handle)) = candidates.get(slot) else { continue };
            // A descriptor names its resource by handle; a root SRV or CBV names it by address alone, so the page is
            // matched against the resources this host holds. The line says which of the two found it.
            let found = if *handle != 0 {
                resources.get(handle).map(|entry| (*handle, entry, "descriptor"))
            } else {
                containing_id(resources, *address).map(|(id, entry)| (id, entry, "address"))
            };
            let Some((handle, resource, found)) = found else { continue };
            let handle = &handle;
            let seen = RESOURCE_LINES.fetch_add(1, Ordering::Relaxed);
            if seen >= RESOURCE_CAP {
                if seen == RESOURCE_CAP {
                    tracing::warn!(cap = RESOURCE_CAP, "resolve-resource: further lines capped");
                }
                break;
            }
            let (door, rva) = match sites(*handle) {
                Some((door, rva)) => (
                    match door {
                        1 => "committed",
                        2 => "placed",
                        _ => "other",
                    },
                    format!("0x{rva:x}"),
                ),
                None => ("unrecorded", "0x0".to_string()),
            };
            tracing::warn!(
                state = format_args!("0x{key:x}"),
                binding,
                source = %source,
                page = format_args!("0x{:x}", address & !0xFFFFu64),
                resource = format_args!("0x{handle:x}"),
                found,
                door,
                rva = %rva,
                kind = if resource.is_buffer() { "buffer" } else { "image" },
                dimension = resource.dimension(),
                format = resource.format(),
                bytes = resource.bytes,
                guest = format_args!("0x{:x}..0x{:x}", resource.address, resource.address.wrapping_add(resource.bytes)),
                writeback = "none",
                "resolve-resource: the resource a binding's page belongs to, how it was made, and whether anything here writes it back"
            );
        }
        // The walks: one per candidate page, and the first that finds a record this host can name is the table.
        // The table is one 64 KiB window: 16 384 dwords, and an index past it is a read that failed rather than a
        // neighbour's record.
        const TABLE_DWORDS: u32 = 0x4000;
        const WALK_CAP: u64 = 8;
        static WALK_LINES: AtomicU64 = AtomicU64::new(0);
        let plausible = |address: u64| containing(resources, address).is_some();
        let mut every_page_zero = true;
        let mut chosen: Option<(String, u64, crate::resolve::Walk)> = None;
        for (source, address, _) in candidates.iter() {
            let page = address & !0xFFFFu64;
            let mut body = [0u8; 256];
            let readable = read(page, &mut body);
            let nonzero = body.chunks_exact(4).filter(|word| word.iter().any(|byte| *byte != 0)).count();
            if !readable || nonzero != 0 {
                every_page_zero = false;
            }
            let dword = |index: u32| -> Option<u32> {
                if index >= TABLE_DWORDS {
                    return None;
                }
                let mut bytes = [0u8; 4];
                read(page + u64::from(index) * 4, &mut bytes).then(|| u32::from_le_bytes(bytes))
            };
            let walk = crate::resolve::scan(dword, plausible);
            let seen = WALK_LINES.fetch_add(1, Ordering::Relaxed);
            if seen < WALK_CAP {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    source = %source,
                    table = format_args!("0x{page:x}"),
                    mask = format_args!("0x{:x}", walk.mask),
                    stop = walk.stop.as_str(),
                    slots = walk.probes,
                    slot = walk.hit.map(|hit| hit.slot),
                    field = walk.hit.map(|hit| hit.field),
                    address = walk.hit.map(|hit| format!("0x{:x}", hit.address)),
                    "resolve-walk: the table walked from one page the state names"
                );
            } else if seen == WALK_CAP {
                tracing::warn!(cap = WALK_CAP, "resolve-walk: further lines capped");
            }
            if chosen.is_none() && walk.hit.is_some() {
                chosen = Some((source.clone(), page, walk));
            }
        }
        if every_page_zero {
            static REFUTED: AtomicU64 = AtomicU64::new(0);
            const REFUTED_CAP: u64 = 4;
            let seen = REFUTED.fetch_add(1, Ordering::Relaxed);
            if seen < REFUTED_CAP {
                let console_note = if console_pages.is_empty() {
                    "and the console's own writers filled no page in this process".to_string()
                } else if console_pages.len() <= CONSOLE_CANDIDATE_CAP {
                    format!(
                        "and the {} page(s) the console's own writes landed on read zero too",
                        console_pages.len()
                    )
                } else {
                    format!(
                        "and the first {CONSOLE_CANDIDATE_CAP} of the {} pages the console's own writes landed on read zero, the rest not walked",
                        console_pages.len()
                    )
                };
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    pages = candidates.len(),
                    console_pages = console_pages.len(),
                    sources = %candidates
                        .iter()
                        .map(|(source, _, _)| source.as_str())
                        .collect::<Vec<_>>()
                        .join(", "),
                    note = %console_note,
                    "resolve-refuted: every page this state can name for its storage bindings reads zero in its first 256 bytes -- the table is not built in guest memory, and this is not a walk that failed"
                );
            } else if seen == REFUTED_CAP {
                tracing::warn!(cap = REFUTED_CAP, "resolve-refuted: further lines capped");
            }
            return;
        }
        let Some((table_source, table_page, walk)) = chosen else {
            // Pages with data and no walk that finds a record is its own case, and the silent one: it says the table
            // is somewhere other than the pages this state can name, or that its entries are not addresses this host
            // recorded -- neither of which is "the page is zero".
            static NOHIT: AtomicU64 = AtomicU64::new(0);
            const NOHIT_CAP: u64 = 4;
            let seen = NOHIT.fetch_add(1, Ordering::Relaxed);
            if seen < NOHIT_CAP {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    pages = candidates.len(),
                    console_pages = console_pages.len(),
                    sources = %candidates
                        .iter()
                        .map(|(source, _, _)| source.as_str())
                        .collect::<Vec<_>>()
                        .join(", "),
                    "resolve-nohit: pages this state can name hold data, and no walk found a record naming an address this host recorded -- the table is somewhere other than these pages, or its entries are not addresses this host knows"
                );
            } else if seen == NOHIT_CAP {
                tracing::warn!(cap = NOHIT_CAP, "resolve-nohit: further lines capped");
            }
            return;
        };
        static RECORD_LINES: AtomicU64 = AtomicU64::new(0);
        const RECORD_CAP: u64 = 1;
        let dumped = RECORD_LINES.fetch_add(1, Ordering::Relaxed);
        if dumped < RECORD_CAP {
            match walk.first {
                Some(record) => tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    page = format_args!("0x{table_page:x}"),
                    dwords = %record
                        .iter()
                        .map(|word| format!("0x{word:08x}"))
                        .collect::<Vec<_>>()
                        .join(" "),
                    "resolve-record: slot 0 of the table, read from guest memory"
                ),
                None => tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    page = format_args!("0x{table_page:x}"),
                    "resolve-record: slot 0 of the table is unreadable"
                ),
            }
        } else if dumped == RECORD_CAP {
            tracing::warn!(cap = RECORD_CAP, "resolve-record: further dumps capped");
        }
        let hit = walk.hit;
        let page = hit.map(|hit| hit.address & !0xFFFFu64);
        let in_page = hit
            .zip(page)
            .and_then(|(hit, page)| crate::resolve::window_offset(hit.address, page).map(|at| (at, page)));
        if let (Some(hit), Some((offset, page))) = (hit, in_page) {
            self.resolved = Some(Resolved {
                table_page,
                data_page: page,
                address: hit.address,
                slot: hit.slot,
                field: hit.field,
                probes: walk.probes,
            });
            tracing::warn!(
                state = format_args!("0x{key:x}"),
                source = %table_source,
                table = format_args!("0x{table_page:x}"),
                data = format_args!("0x{page:x}"),
                bias = format_args!("0x{:x}", crate::resolve::bias(page)),
                offset = format_args!("0x{offset:x}"),
                "resolve: the window the painting stage reads is this page"
            );
        }
    }

    /// The window a module's memory binding points at, made once per binding: 64 KiB of zeros, so a shader that reads
    /// an address it has no business reading gets a zero rather than a fault.
    unsafe fn ensure_window(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        binding: u32,
    ) -> Result<(vk::Buffer, u64)> {
        if !self.windows.contains_key(&binding) {
            let bytes = WINDOW_BYTES;
            let create = vk::BufferCreateInfo::default()
                .size(bytes)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = unsafe { device.create_buffer(&create, None) }
                .context("creating a console window")?;
            let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
            let allocated = unsafe {
                super::image::allocate(
                    device,
                    memory,
                    needs,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    "a console window",
                )?
            };
            unsafe { device.bind_buffer_memory(buffer, allocated, 0) }?;
            self.windows.insert(
                binding,
                Window {
                    buffer,
                    memory: allocated,
                    bytes,
                    binding,
                    page: 0,
                    bias: 0,
                },
            );
        }
        let window = self.windows.get(&binding).expect("just made");
        Ok((window.buffer, window.bytes))
    }

    /// Submits everything recorded since `begin`, waits for it, and frees what it
    /// borrowed from the title's memory.
    pub unsafe fn flush(&mut self, device: &ash::Device) -> Result<()> {
        if std::env::var("VICTORY_PROBE_QUAD").ok().as_deref() == Some("1")
            && let Some(resource) = self.present_watch
        {
            let colour = std::env::var("VICTORY_PROBE_COLOUR")
                .ok()
                .and_then(|text| u32::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok())
                .map(|value| {
                    [
                        ((value >> 16) & 0xff) as f32 / 255.0,
                        ((value >> 8) & 0xff) as f32 / 255.0,
                        (value & 0xff) as f32 / 255.0,
                        1.0,
                    ]
                })
                .unwrap_or([1.0, 0.0, 1.0, 1.0]);
            if let Err(error) = unsafe { self.probe_quad(device, resource, colour) } {
                static FAILED: AtomicU64 = AtomicU64::new(0);
                if FAILED.fetch_add(1, Ordering::Relaxed) < 4 {
                    tracing::warn!(error = format_args!("{error:#}"), "probe-quad: it did not record");
                }
            }
        }
        // What this batch is about to leave each target holding, kept past the next
        // `begin`: the present that reads it happens after this flush and before the
        // next batch opens, and `tail` alone is empty by then.
        self.submitted_tail = self.tail.clone();
        self.submitted_draws = self.draws_by_target.clone();
        self.batch_targets = self.batched.len() as u32;
        let filled = self.batch_targets;
        TARGET_TRANSITIONS.fetch_add(u64::from(filled), Ordering::Relaxed);
        for (resource, image) in std::mem::take(&mut self.batched) {
            unsafe {
                self.transition(
                    device,
                    image,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )
            };
            if let Some(target) = self.targets.get_mut(&resource) {
                target.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            }
        }
        static FLUSHED: AtomicU64 = AtomicU64::new(0);
        let flushes = FLUSHED.fetch_add(1, Ordering::Relaxed);
        if flushes < 3 || flushes % 60 == 0 {
            tracing::info!(
                entries = self.batch_entries,
                lists = self.batch_lists,
                draws = self.batch_draws,
                targets = filled,
                recorded = self.recorded,
                "the frame's batch is submitting"
            );
        }
        unsafe { device.end_command_buffer(self.command) }
            .context("ending the frame's command buffer")?;
        // Nothing was recorded: the buffer is ended so the next `begin` can
        // reset it, and no submission is made. A frame that drew nothing should
        // not cost a round trip through the queue.
        if !self.recorded {
            for (buffer, allocated) in std::mem::take(&mut self.held) {
                unsafe {
                    device.destroy_buffer(buffer, None);
                    device.free_memory(allocated, None);
                }
            }
            self.uploaded.clear();
            return Ok(());
        }
        let commands = [self.command];
        let submit = vk::SubmitInfo::default().command_buffers(&commands);
        unsafe { device.queue_submit(self.queue, &[submit], self.fence) }
            .context("submitting the title's frame")?;
        match unsafe { device.wait_for_fences(&[self.fence], true, 3_000_000_000) } {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => return Err(anyhow!("the title's frame did not finish on the GPU within three seconds")),
            Err(error) => return Err(error).context("waiting for the title's frame"),
        }
        unsafe { device.reset_fences(&[self.fence]) }.context("resetting the frame fence")?;
        for (buffer, allocated) in std::mem::take(&mut self.held) {
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(allocated, None);
            }
        }
        self.uploaded.clear();
        Ok(())
    }

    /// Records one list into the command buffer `begin` opened.
    pub unsafe fn run_into(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        list: &List,
        resources: &HashMap<u64, Resource>,
        states: &HashMap<u64, PipelineState>,
        translate: &Translator<'_>,
        stand_in: StandIn<'_>,
        identify: Identify<'_>,
        read: Reader<'_>,
        sites: Sites<'_>,
    ) -> Result<Report> {
        self.batch_entries += 1;
        note_frame_loop(read, list.present);
        // Armed at most four times a run: twelve readbacks in all, so the frame rate
        // is not the thing being measured by accident.
        if split_reads() && SPLIT_BATCHES.fetch_add(1, Ordering::Relaxed) < 4 {
            SPLIT_LEFT.store(3, Ordering::Relaxed);
        }
        let mut report = Report {
            commands: list.len(),
            ..Report::default()
        };
        if list.is_empty() {
            return Ok(report);
        }

        // Plan first: the attachment is bound once and cleared later, and both
        // have to be known before the pass begins.
        let mut target: Option<(u64, vk::Extent2D)> = self.current;
        let mut clear: Option<[f32; 4]> = None;
        // The depth view this list named, when one resolved (`VICTORY_DEPTH_ATTACH`).
        let mut depth_target: Option<u64> = None;
        let mut state: Option<u64> = None;
        /// One recorded draw with what was bound when it was recorded. `views_at`
        /// is how far the view list had grown, which is the set that was bound:
        /// the list only ever grows, so a prefix of it is the snapshot.
        struct Pending {
            state: Option<u64>,
            views_at: usize,
            index: Option<(u64, u64, u32)>,
            parameters: [u64; 4],
            indexed: bool,
            /// The draw state the list had set when this draw arrived. `VICTORY_DRAW_STATE`
            /// is what applies it; `VICTORY_DRAW_TRACE` prints it either way.
            recorded: RecordedState,
        }
        let mut draws: Vec<Pending> = Vec::new();
        let mut root_cbv: Option<u64> = None;
        let mut user_data = [0u32; 32];
        // Every root write this list made that could establish the console's window: the slot, the
        // destination dword and the value, capped. "The base was never written" and "the base was
        // written and lost" are different bugs, and only this list separates them.
        let mut root_writes: Vec<(u32, u32, u32)> = Vec::new();
        let mut root_srv: Option<u64> = None;
        let mut root_uav: Option<u64> = None;
        // Carried in from the last list: the console's vertex state is the GPU's, and a
        // GPU does not forget a bind because a new list began.
        let mut vertex_views: Vec<(u32, u64, u64, u64)> = {
            // A GPU keeps one binding per slot, and the carried list is compacted to that before a list is recorded:
            // without it the history of every bind in the run would be walked by every draw. Draws are recorded inside
            // this list, so compacting here cannot change what a recorded draw saw.
            let mut seen: Vec<(u32, u64, u64, u64)> = Vec::with_capacity(self.bindings_vertex.len());
            for entry in self.bindings_vertex.iter().rev() {
                if !seen.iter().any(|(slot, _, _, _)| *slot == entry.0) {
                    seen.push(*entry);
                }
            }
            seen.reverse();
            seen
        };
        let mut bound_in_list = 0usize;
        let mut table: Option<u64> = None;
        let mut index_buffer: Option<(u64, u64, u32)> = self.bindings_index;
        let mut recorded = RecordedState::default();
        // `VICTORY_DRAW_TRACE` only: the draw state the list carries and the executor has
        // no arm for. `IASetPrimitiveTopology`, `RSSetViewports` and `RSSetScissorRects`
        // are recorded by the loader and matched by nothing below, so a draw runs under a
        // triangle list at this host's own full-target viewport whatever the title asked
        // for. These counters are what lets the trace say that with numbers instead of an
        // assertion; nothing reads them unless the switch is set.
        let mut title_topology: Option<u32> = None;
        let mut title_viewports = 0u32;
        let mut title_scissors = 0u32;

        for at in 0..list.len() {
            let slot = list.slots[at];
            let args = list.args[at];
            // Counted here, by slot number, before any arm names or classifies the op: the previous counter lived
            // inside the slot-14 arm, so it could only count what the host had already decided was a dispatch, which
            // is exactly the blindness it claimed to rule out.
            if slot == 14 {
                static DISPATCH_OPS_PRE: AtomicU64 = AtomicU64::new(0);
                let op = DISPATCH_OPS_PRE.fetch_add(1, Ordering::Relaxed) + 1;
                if op <= 4 || op % 1024 == 0 {
                    tracing::warn!(
                        frame = self.frames,
                        op,
                        slot,
                        present = format_args!("0x{:x}", list.present),
                        counted = "pre-classification: by slot number, before any arm names or classifies the op",
                        "dispatch-op: a list op with this slot number reached the replay"
                    );
                }
            }
            if (slot as usize) < SlotCounts::WIDTH {
                report.slots.count(slot, args[1]);
            } else {
                report.slots_other += 1;
            }
            // A resource of a megabyte or more appearing for the first time is a phase boundary
            // in a title that streams: it is the boot-to-frontend transition showing up in the
            // resource table before it shows on the screen.
            if self.frames % 256 == 0 {
                static LARGE: AtomicU64 = AtomicU64::new(0);
                for (handle, entry) in resources.iter() {
                    if entry.bytes < 1_048_576 || self.large_seen.contains(handle) {
                        continue;
                    }
                    self.large_seen.push(*handle);
                    if LARGE.fetch_add(1, Ordering::Relaxed) < 32 {
                        tracing::warn!(
                            frame = self.frames,
                            resource = format_args!("0x{handle:x}"),
                            bytes = entry.bytes,
                            address = format_args!("0x{:x}", entry.address),
                            "large-resource: a resource of a megabyte or more appeared"
                        );
                    }
                }
            }
            // Does the resource the presented target samples appear in the arguments of the
            // three slots that could bind it as an output: `OMSetRenderTargets` (50),
            // `CreateUnorderedAccessView` (19) and `WriteView` (70)? Three answers, three
            // different next steps, and none of them is a guess.
            if matches!(slot, 50 | 19 | 70) {
                static APPEARS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
                static SAID: AtomicU64 = AtomicU64::new(0);
                let watched: Vec<u64> = self.sample_memory.keys().copied().collect();
                if let Some(hit) = args.iter().skip(1).find(|arg| watched.contains(arg)) {
                    let index = match slot {
                        50 => 0,
                        19 => 1,
                        _ => 2,
                    };
                    let count = APPEARS[index].fetch_add(1, Ordering::Relaxed) + 1;
                    if SAID.fetch_add(1, Ordering::Relaxed) < 12 {
                        tracing::warn!(
                            slot,
                            resource = format_args!("0x{hit:x}"),
                            count,
                            "sampled-in-args: the sampled resource appears in this slot's arguments"
                        );
                    }
                }
            }
            match slot {
                slot::TARGETS => {
                    // `(NumRenderTargets, pRenderTargetDescriptors,
                    // RTsSingleHandleToDescriptorRange, pDepthStencil)` at index
                    // 1, because index 0 is the command list itself.
                    let count = (args[1] & 0xFFFF).min(8);
                    if args[4] != 0 {
                        // A label, not a refusal: this list still draws into its
                        // colour target below, and depth is simply not bound. The
                        // register is a handle by value now -- the loader reads it
                        // through the pointer the title passes at record time -- so
                        // a nonzero here is a real depth view, and the classes say
                        // which kind of view it was.
                        if let Some(resource) = report.depth(read, resources, args[4]) {
                            depth_target = Some(resource);
                        }
                        report.skip(
                            "target_depth",
                            slot::TARGETS,
                            "a depth attachment is bound; this host draws colour only",
                        );
                    }
                    // The loader copies this array while it is still the title's,
                    // at record time, and points argument 2 at the copy; the
                    // title's own pointer survives in argument 5. A frame later
                    // that memory holds other things -- in the window that found
                    // this, a code pointer and two addresses inside the very stack
                    // frame the array came from -- and reading it here is what
                    // left every target unrecorded. Both the copied handles and
                    // the `(kind, resource)` pairs resolved beside them live in
                    // the copy, so neither read below depends on the title's
                    // memory.
                    let provenance = args[5];
                    for index in 0..count {
                        let handle = read_u64(read, args[2] + index * 8);
                        // `rtv-census`: every distinct handle this title binds as a colour target,
                        // with what it resolved to and what it did not. An RTV handle the host
                        // cannot resolve keeps a resource out of the targets table while the draw
                        // still runs, which is a way for a texture to be drawn into and never
                        // appear -- so the unresolved count is the number that decides whether
                        // that is what is happening here.
                        if let Some(handle) = handle {
                            static RTVS: std::sync::Mutex<Vec<(u64, String)>> =
                                std::sync::Mutex::new(Vec::new());
                            static UNRESOLVED: AtomicU64 = AtomicU64::new(0);
                            static BINDS: AtomicU64 = AtomicU64::new(0);
                            BINDS.fetch_add(1, Ordering::Relaxed);
                            let view = view_resource(read, handle);
                            let resource = view.unwrap_or(0);
                            let class = if resources.contains_key(&resource) {
                                "table".to_owned()
                            } else if by_address(resources, resource).is_some() {
                                "address".to_owned()
                            } else {
                                UNRESOLVED.fetch_add(1, Ordering::Relaxed);
                                "unresolved".to_owned()
                            };
                            let mut seen = RTVS.lock().expect("the rtv-census lock");
                            let fresh = !seen.iter().any(|(at, _)| *at == handle);
                            if fresh && seen.len() < 8 {
                                let shape = resources
                                    .get(&resource)
                                    .or_else(|| by_address(resources, resource))
                                    .map(|entry| {
                                        format!(
                                            "dim={} extent={}x{}x{} mips={} format={}",
                                            entry.dimension(),
                                            entry.width(),
                                            entry.height(),
                                            entry.depth_or_array(),
                                            entry.mips(),
                                            entry.format()
                                        )
                                    })
                                    .unwrap_or_else(|| "no resource".to_owned());
                                seen.push((handle, class.clone()));
                                tracing::warn!(
                                    handle = format_args!("0x{handle:x}"),
                                    resource = format_args!("0x{resource:x}"),
                                    resolved = %class,
                                    shape = %shape,
                                    "rtv-census: a colour render target this title bound"
                                );
                            }
                            if fresh {
                                tracing::info!(
                                    binds = BINDS.load(Ordering::Relaxed),
                                    unresolved = UNRESOLVED.load(Ordering::Relaxed),
                                    distinct = seen.len(),
                                    "rtv-census: render-target binds so far, and how many named nothing this host holds"
                                );
                            }
                        }
                        let copied = match provenance {
                            0 => None,
                            _ => read_u32(read, args[2] + 64 + index * 16)
                                .zip(read_u64(read, args[2] + 72 + index * 16)),
                        };
                        let resource = match copied {
                            Some((4, resource)) if resource != 0 => {
                                report.targets_snapshotted += 1;
                                if let (Some(copied), Some(later)) = (handle, read_u64(read, provenance + index * 8))
                                    && copied != later
                                {
                                    report.targets_pointer_differs += 1;
                                }
                                resource
                            }
                            _ => {
                                report.targets_unsnapped += 1;
                                let Some(resource) = handle.and_then(|handle| view_resource(read, handle)) else {
                                    continue;
                                };
                                resource
                            }
                        };
                        let Some(entry) = resources.get(&resource).or_else(|| by_address(resources, resource)) else {
                            // The two numbers that name the gap: the view the title
                            // bound, and the resource that view's record pointed at.
                            // What the id looks like *as memory*: the loader's own record is
                            // a 56-byte description, then the state, then the address of the
                            // pixels. A texture description parses as dimension 3 with a
                            // width, a height and a format; the falsifying half is a
                            // deliberate garbage address read the same way, which must fail,
                            // and the byte-for-byte compare against a known entry.
                            // The view's own 32 bytes, before any decode: a
                            // D3DDescriptor is {kind, 0, resource, extra, 0, 0}, so a
                            // first dword of 4 says this loader wrote it and +8 is a
                            // resource handle; anything else was written by the title.
                            let mut view_bytes = [0u8; 32];
                            let view_readable = read(handle.unwrap_or(0), &mut view_bytes);
                            let view_dwords: Vec<String> = view_bytes
                                .chunks_exact(4)
                                .map(|at| {
                                    format!("{:08x}", u32::from_le_bytes([at[0], at[1], at[2], at[3]]))
                                })
                                .collect();
                            // The record's own first qword, read as a pointer: if the
                            // title keeps a description there, its first 56 bytes are the
                            // resource description and the host can resolve this bind
                            // without the loader. Held to the same standard as any other
                            // read: a garbage address must fail, and a known description
                            // must not be byte-identical by accident.
                            let described = u64::from_le_bytes([
                                view_bytes[0],
                                view_bytes[1],
                                view_bytes[2],
                                view_bytes[3],
                                view_bytes[4],
                                view_bytes[5],
                                view_bytes[6],
                                view_bytes[7],
                            ]);
                            let mut at_pointer = [0u8; 56];
                            let pointer_readable = read(described, &mut at_pointer);
                            let pointer_dwords: Vec<String> = at_pointer
                                .chunks_exact(4)
                                .map(|at| {
                                    format!("{:08x}", u32::from_le_bytes([at[0], at[1], at[2], at[3]]))
                                })
                                .collect();
                            let pointer_matches = resources
                                .values()
                                .filter(|entry| entry.description == at_pointer)
                                .count();
                            let mut record = [0u8; 72];
                            let readable = read(resource, &mut record);
                            let mut garbage = [0u8; 72];
                            let garbage_readable = read(0xdead_beef_0000, &mut garbage);
                            let dwords: Vec<String> = record
                                .chunks_exact(4)
                                .map(|at| {
                                    format!("{:08x}", u32::from_le_bytes([at[0], at[1], at[2], at[3]]))
                                })
                                .collect();
                            let mut same_as: Vec<String> = Vec::new();
                            for (other, entry) in resources.iter() {
                                if entry.description == record[..56] {
                                    same_as.push(format!("0x{other:x}"));
                                }
                            }
                            let known_handle = resources.keys().next().copied().unwrap_or(0);
                            let mut known_record = [0u8; 72];
                            let known_readable = read(known_handle, &mut known_record);
                            tracing::info!(
                                view = format_args!("0x{:x}", handle.unwrap_or(0)),
                                resource = format_args!("0x{resource:x}"),
                                known = resources.len(),
                                view_readable,
                                view_bytes = format_args!("{}", view_dwords.join(" ")),
                                described = format_args!("0x{described:x}"),
                                array = format_args!("0x{provenance:x}"),
                                pointer_readable,
                                pointer_matches,
                                pointer_bytes = format_args!("{}", pointer_dwords.join(" ")),
                                readable,
                                garbage_readable,
                                known_handle = format_args!("0x{known_handle:x}"),
                                known_readable,
                                same_as = format_args!("[{}]", same_as.join(",")),
                                record = format_args!("{}", dwords.join(" ")),
                                "a target the title bound is not in its own table"
                            );
                            report.skip(
                                "target_unrecorded",
                                slot,
                                format!("target 0x{resource:x} unrecorded"),
                            );
                            continue;
                        };
                        if entry.is_buffer() || entry.width() == 0 || entry.height() == 0 {
                            report.skip(
                                "target_not_texture",
                                slot,
                                format!("target 0x{resource:x} is not a texture"),
                            );
                            continue;
                        }
                        if count > 1 {
                            report.skip(
                                "target_multiple",
                                slot,
                                format!("{count} targets bound; this host draws into the first"),
                            );
                        }
                        target = Some((
                            resource,
                            vk::Extent2D {
                                width: entry.width() as u32,
                                height: entry.height(),
                            },
                        ));
                        {
                            // `rtv-target`: the resource this bind made the list's target, and
                            // whether the executor already holds an image for it. A bind that
                            // resolves and still never becomes a target has to show which of the
                            // two halves is missing, and the counter beside it says how often.
                            static SET: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
                            static BINDS: AtomicU64 = AtomicU64::new(0);
                            let binds = BINDS.fetch_add(1, Ordering::Relaxed) + 1;
                            let mut seen = SET.lock().expect("the rtv-target lock");
                            if !seen.contains(&resource) && seen.len() < 8 {
                                seen.push(resource);
                                tracing::warn!(
                                    resource = format_args!("0x{resource:x}"),
                                    extent = %format!("{}x{}", entry.width(), entry.height()),
                                    format = entry.format(),
                                    image_already = self.targets.contains_key(&resource),
                                    binds,
                                    "rtv-target: this bind made the resource the list's target"
                                );
                            }
                        }
                        break;
                    }
                }
                slot::CLEAR_TARGET => {
                    // `(View, ColorRGBA, NumRects, pRects)`: the canonical description has the colour as a pointer to four
                    // floats, and the console's edition may pass those four floats by value in the argument words instead.
                    // Both readings print beside the bits and the target's Vulkan format, once per target: a float clear
                    // landing in an integer-class target and a by-value colour read as a pointer are the two candidates
                    // for a uniform colour this port cannot explain, and neither is visible from one reading alone.
                    let by_pointer = read_f32x4(read, args[2]);
                    let by_value = [
                        f32::from_bits((args[2] & 0xffff_ffff) as u32),
                        f32::from_bits((args[2] >> 32) as u32),
                        f32::from_bits((args[3] & 0xffff_ffff) as u32),
                        f32::from_bits((args[3] >> 32) as u32),
                    ];
                    let clear_resource = view_resource(read, args[1]).unwrap_or(0);
                    {
                        static SEEN: AtomicU64 = AtomicU64::new(0);
                        static TARGETS: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
                        let mut seen = TARGETS.lock().expect("the clear-census lock");
                        let fresh = !seen.contains(&clear_resource);
                        if fresh && seen.len() < 8 {
                            seen.push(clear_resource);
                            drop(seen);
                            SEEN.fetch_add(1, Ordering::Relaxed);
                            let bits = match by_pointer {
                                Some(colour) => format!(
                                    "0x{:08x},0x{:08x},0x{:08x},0x{:08x}",
                                    colour[0].to_bits(),
                                    colour[1].to_bits(),
                                    colour[2].to_bits(),
                                    colour[3].to_bits()
                                ),
                                None => "unreadable".to_string(),
                            };
                            tracing::info!(
                                resource = format_args!("0x{clear_resource:x}"),
                                source = if by_pointer.is_some() { "title" } else { "none" },
                                format = ?self.targets.get(&clear_resource).map(|target| target.format),
                                f32 = %match by_pointer {
                                    Some(colour) => format!("{:.6} {:.6} {:.6} {:.6}", colour[0], colour[1], colour[2], colour[3]),
                                    None => "unreadable".to_string(),
                                },
                                bits = %bits,
                                args2 = format_args!("0x{:x}", args[2]),
                                read = if by_pointer.is_some() { "ok" } else { "fail" },
                                by_value = %format!("{:.6} {:.6} {:.6} {:.6}", by_value[0], by_value[1], by_value[2], by_value[3]),
                                "clear colour"
                            );
                        }
                    }
                    if let Some(colour) = by_pointer {
                        clear = Some(colour);
                        report.clear_colour = Some(colour);
                    }
                    // A clear names its own view, so a list that never calls
                    // OMSetRenderTargets still says which image it fills: the
                    // console's compute and upload lists are exactly that shape.
                    if target.is_none()
                        && let Some(resource) = view_resource(read, args[1])
                        && let Some(entry) = resources.get(&resource).or_else(|| by_address(resources, resource))
                        && !entry.is_buffer()
                        && entry.width() != 0
                        && entry.height() != 0
                    {
                        target = Some((
                            resource,
                            vk::Extent2D {
                                width: entry.width() as u32,
                                height: entry.height(),
                            },
                        ));
                    }
                }
                slot::PIPELINE => {
                    state = Some(args[1]);
                    self.last_state = Some(args[1]);
                }
                slot::TOPOLOGY => {
                    title_topology = Some(args[1] as u32);
                    recorded.topology = Some(args[1] as u32);
                }
                // `RSSetViewports(NumViewports, pViewports)` and
                // `RSSetScissorRects(NumRects, pRects)`: the count is the first argument
                // after the list and the pointer the second. The loader copies the array at
                // the call, because a title reuses that stack address for the next state.
                slot::VIEWPORT => {
                    title_viewports += 1;
                    if draw_state() || draw_cover() {
                        recorded.viewports = RecordedState::viewports_from(read, args[1], args[2]);
                    }
                }
                slot::SCISSOR => {
                    title_scissors += 1;
                    if draw_state() || draw_cover() {
                        recorded.scissors = RecordedState::scissors_from(read, args[1], args[2]);
                    }
                }
                slot::DRAW | slot::DRAW_INDEXED => {
                    {
                        // The reading the arm needs, taken at the first draw of the run. The fault in
                        // Parts 63 lands in a later state's pipeline construction, and prints made at
                        // the run's end or on a late fill cannot survive it.
                        static FIRST_DRAW_LINES: AtomicU64 = AtomicU64::new(0);
                        if FIRST_DRAW_LINES.fetch_add(1, Ordering::Relaxed) == 0 {
                            let window_page = self
                                .windows
                                .get(&DATA_BINDING)
                                .map(|window| window.page)
                                .unwrap_or(0);
                            let bias = self.console.window_offset;
                            let walk_page = 0u64.wrapping_sub(bias) & !0xFFFFu64;
                            let writers = console_window_page();
                            tracing::warn!(
                                state = format_args!("0x{:x}", state.unwrap_or(0)),
                                window_page = format_args!("0x{window_page:x}"),
                                bias = format_args!("0x{bias:016x}"),
                                walk_page = format_args!("0x{walk_page:x}"),
                                from_pages = window_from_pages(),
                                writers_page = writers.map(|w| format!("0x{:x}", w.page)),
                                writers_writes = writers.map(|w| w.writes),
                                writers_slot = writers.map(|w| w.slot),
                                writers_object = writers.map(|w| format!("0x{:x}", w.object)),
                                replayed = WRITES_REPLAYED.load(Ordering::Relaxed),
                                window_hits = WRITE_WINDOW_HITS.load(Ordering::Relaxed),
                                before_window = WRITE_BEFORE_WINDOW.load(Ordering::Relaxed),
                                outside_window = WRITE_OUTSIDE_WINDOW.load(Ordering::Relaxed),
                                "first-draw: the console window at the first draw of the run"
                            );
                            // (3) `first-draw: window_page=0x0` said the run's opening frames sample an
                            // unseeded window. Seed it here, from the writers' page, before this draw runs:
                            // the fill that used to come five thousand lines later is too late for them.
                            let empty = self
                                .windows
                                .get(&DATA_BINDING)
                                .map(|window| window.page)
                                .unwrap_or(0)
                                == 0;
                            if window_from_pages() && empty {
                                if let Some(best) = console_window_page().filter(|entry| entry.writes != 0) {
                                    let mut bytes = vec![0u8; 1 << 16];
                                    let mut pages = 0u32;
                                    for page in 0..16usize {
                                        if read(best.page + (page as u64) * 4096, &mut bytes[page * 4096..(page + 1) * 4096]) {
                                            pages += 1;
                                        }
                                    }
                                    let seed_bias = 0u64.wrapping_sub(best.page);
                                    let seeded = unsafe {
                                        self.set_window_for(device, memory, DATA_BINDING, best.page, seed_bias, &bytes)
                                    };
                                    tracing::warn!(
                                        page = format_args!("0x{:x}", best.page),
                                        bias = format_args!("0x{seed_bias:016x}"),
                                        pages,
                                        reads = best.writes,
                                        seeded = seeded.is_ok(),
                                        "first-draw-seed: the window was empty at the first draw and is seeded from the writers' page before it runs"
                                    );
                                } else {
                                    tracing::warn!(
                                        "first-draw-seed: the window is empty at the first draw and no page the writers wrote exists yet"
                                    );
                                }
                            }
                        }
                    }
                    // Every draw the list records, in the order it recorded them.
                    // A list carries about 660, each with the pipeline state,
                    // vertex views and index buffer that were bound when the
                    // title recorded it, and every one is the title's own
                    // geometry.
                    draws.push(Pending {
                        state,
                        views_at: vertex_views.len(),
                        index: index_buffer,
                        parameters: [args[1], args[2], args[3], args[4]],
                        indexed: slot == slot::DRAW_INDEXED,
                        recorded: recorded.clone(),
                    });
                }
                slot::VERTEX_BUFFERS => {
                    // `IASetVertexBuffers(StartSlot, NumViews, pViews)`: three separate 32-bit arguments in D3D12, not
                    // the packed word D3D11 took. Reading `args[1]` as `{first, count}` gave `count = 0` for every one
                    // of the title's 124 390 calls -- all of them name start slot 0 -- so the arm stored nothing and
                    // every draw reported `bound_total=0`.
                    let first = args[1] as u32;
                    let count = args[2] as u32;
                    static ARM48: AtomicU64 = AtomicU64::new(0);
                    for index in 0..count.min(16) {
                        let view = args[3] + index as u64 * VERTEX_VIEW_BYTES;
                        let (Some(address), Some(size), Some(stride)) = (
                            read_u64(read, view),
                            read_u32(read, view + 8),
                            read_u32(read, view + 12),
                        ) else {
                            if ARM48.fetch_add(1, Ordering::Relaxed) < 8 {
                                tracing::warn!(
                                    start = first,
                                    count,
                                    views = format_args!("0x{:x}", args[3]),
                                    index,
                                    view = format_args!("0x{view:x}"),
                                    "slot48: the view would not read"
                                );
                            }
                            break;
                        };
                        // A view is validated before it is kept. A garbage parse used to travel into the draw loop,
                        // where a 64 MiB upload of nonsense failed and returned `Err` out of `run_into` -- which took
                        // the whole list with it. That is how a window recorded seven lists and no draws at all.
                        let mut raw = [0u8; 16];
                        let readable = read(view, &mut raw);
                        let mut probe = [0u8; 4];
                        let plausible = readable
                            && address >= 0x10000
                            && read(address, &mut probe)
                            && size > 0
                            && size <= 64 << 20
                            && stride > 0
                            && stride <= 256
                            && stride % 4 == 0;
                        if !plausible {
                            static REFUSED48: AtomicU64 = AtomicU64::new(0);
                            if REFUSED48.fetch_add(1, Ordering::Relaxed) < 8 {
                                tracing::warn!(
                                    start = first,
                                    count,
                                    index,
                                    views = format_args!("0x{:x}", args[3]),
                                    view = format_args!("0x{view:x}"),
                                    raw_ok = readable,
                                    raw = %raw.iter().map(|byte| format!("{byte:02x}")).collect::<Vec<_>>().join(" "),
                                    location = format_args!("0x{address:x}"),
                                    location_readable = read(address, &mut probe),
                                    size,
                                    stride,
                                    "slot48: refused view: these sixteen bytes are not a D3D12_VERTEX_BUFFER_VIEW"
                                );
                            }
                            continue;
                        }
                        bound_in_list += 1;
                        vertex_views.push((first + index, address, u64::from(size), u64::from(stride)));
                        // What the arm parsed and where it put it, beside the list it went into: eight calls, then quiet.
                        if ARM48.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(
                                start = first,
                                count,
                                views = format_args!("0x{:x}", args[3]),
                                index,
                                location = format_args!("0x{address:x}"),
                                size,
                                stride,
                                list = format_args!("0x{:x}", list as *const List as u64),
                                commands = list.len(),
                                stored = vertex_views.len(),
                                counter = "bindings_in_list",
                                "slot48: what the arm parsed and where it stored it"
                            );
                        }
                    }
                }
                slot::INDEX_BUFFER => {
                    // `(pView)`, a `D3D12_INDEX_BUFFER_VIEW`: sixteen bytes of `BufferLocation` (u64) at 0,
                    // `SizeInBytes` (u32) at 8, `Format` (u32) at 12. The format read as a qword at +16 was the next
                    // structure's bytes, so the index type was a coin flip: a sixteen-bit stream read as thirty-two
                    // bit draws plausible garbage and lands nothing.
                    let view = args[1];
                    if view != 0
                        && let (Some(address), Some(size), Some(format)) = (
                            read_u64(read, view),
                            read_u32(read, view + 8),
                            read_u32(read, view + 12),
                        )
                    {
                        index_buffer = Some((address, u64::from(size), format));
                        static SAID_INDEX: AtomicU64 = AtomicU64::new(0);
                        if SAID_INDEX.fetch_add(1, Ordering::Relaxed) < 1 {
                            let mut raw = [0u8; 16];
                            let raw_ok = read(view, &mut raw);
                            tracing::info!(
                                view = format_args!("0x{view:x}"),
                                raw_ok,
                                raw = %raw.iter().map(|byte| format!("{byte:02x}")).collect::<Vec<_>>().join(" "),
                                address = format_args!("0x{address:x}"),
                                size,
                                format,
                                kind = if format == INDEX_UINT32 { "uint32" } else { "uint16" },
                                "index-buffer: the view's sixteen bytes and the kind they name"
                            );
                        }
                    }
                }
                slot::ROOT_32 => {
                    // SetGraphicsRoot32BitConstant(root, value, dest): the console's
                    // user data are these constants, and the console's shader reads
                    // them as s0..s31.
                    let dest = (args[3] as usize).min(31);
                    if let Some(word) = user_data.get_mut(dest) {
                        *word = args[2] as u32;
                        if root_writes.len() < 32 {
                            root_writes.push((slot as u32, dest as u32, args[2] as u32));
                        }
                    }
                    note_root_write(state, slot as u32, dest as u32, args[2] as u32);
                }
                slot::ROOT_32S => {
                    // SetGraphicsRoot32BitConstants(root, count, src, dest): a run of
                    // dwords from the title's own memory into the same block.
                    let count = (args[2] as usize).min(32);
                    let dest = (args[4] as usize).min(31);
                    for at in 0..count {
                        if dest + at >= 32 {
                            break;
                        }
                        if let Some(word) = read_u64(read, args[3] + (at as u64) * 4) {
                            user_data[dest + at] = word as u32;
                            note_root_write(state, slot as u32, (dest + at) as u32, word as u32);
                        }
                    }
                }
                slot::ROOT_CBV => {
                    root_cbv = Some(args[2]);
                    if root_writes.len() < 32 {
                        root_writes.push((slot as u32, 0, (args[2] & 0xffff_ffff) as u32));
                    }
                    note_root_write(state, slot as u32, 0, (args[2] & 0xffff_ffff) as u32);
                }
                slot::ROOT_TABLE => table = Some(args[2]),
                slot::ROOT_SRV => root_srv = Some(args[2]),
                slot::ROOT_UAV => {
                    // Recorded, and used by the census rather than by a bind: this executor has no root-UAV path, so
                    // the honest report is that the address exists and nothing here binds it.
                    if args[2] != 0 {
                        root_uav = Some(args[2]);
                    }
                    static ROOT_UAV_LINES: AtomicU64 = AtomicU64::new(0);
                    const ROOT_UAV_CAP: u64 = 8;
                    let seen = ROOT_UAV_LINES.fetch_add(1, Ordering::Relaxed);
                    if args[2] != 0 && seen < ROOT_UAV_CAP {
                        tracing::warn!(
                            at = format_args!("0x{:x}", args[2]),
                            "root-uav: the list bound an unordered-access view as a root descriptor"
                        );
                    } else if seen == ROOT_UAV_CAP {
                        tracing::warn!(cap = ROOT_UAV_CAP, "root-uav: further lines capped");
                    }
                }
                slot::WRITE32 | slot::WRITE64 => {
                    // The console's own writers: recorded by the loader, dropped here. The count and the first
                    // destinations are what separate "the page is zero because nothing wrote it" from "the walk read
                    // the wrong page" -- the two readings the first windows could not tell apart.
                    let dropped = WRITES_DROPPED.fetch_add(1, Ordering::Relaxed) + 1;
                    // One write in every 256, sampled before anything else looks at it: the histogram answers where the
                    // writes go, which is the question the in-range counter's zero leaves open.
                    if dropped % WRITER_PAGE_SAMPLE == 0 {
                        record_writer_page(args[1] & !0xFFFu64);
                    }
                    note_writer_heap(args[1], if slot == slot::WRITE32 { 4 } else { 8 }, dropped);
                    let destination = args[1];
                    let page = destination & !0xFFFFu64;
                    // Whether this one aimed inside the buffer the painting stage reads, counted before anything is
                    // dropped or replayed: the question is where the title wrote, not whether this host performed it.
                    if let Some(binding) = &self.resource_binding {
                        note_writer_destination(
                            binding.base,
                            binding.bytes,
                            destination,
                            if slot == slot::WRITE32 { 4 } else { 8 },
                            write_replay(),
                        );
                    }
                    let seen = WRITE_LINES.fetch_add(1, Ordering::Relaxed);
                    if seen < 8 {
                        let mut head = [0u8; 8];
                        let readable = read(page, &mut head);
                        tracing::warn!(
                            slot,
                            dropped,
                            dest = format_args!("0x{destination:x}"),
                            page = format_args!("0x{page:x}"),
                            value = format_args!("0x{:x}", args[2]),
                            page_readable = if readable { "yes" } else { "no" },
                            window_page = format_args!("0x{:x}", window_data_page()),
                            in_window = if window_data_page() != 0
                                && destination >= window_data_page()
                                && destination < window_data_page() + 65536
                            {
                                "yes"
                            } else {
                                "no"
                            },
                            "write-drop: the console's own write, recorded and not performed"
                        );
                    } else if seen == 8 {
                        tracing::warn!(cap = 8, "write-drop: further lines capped");
                    }
                    if write_replay() {
                        // The console's own writer, performed. The argument convention is the loader's record, not a
                        // guess: `D3DRecordedCommand{Slot, Args}` is filled from `Arg(State, i)` for i in 0..6
                        // (loader.cpp:9356), and `Arg` is the Win64 register order, so `Args[0]` is the list,
                        // `Args[1]` the destination and `Args[2]` the value -- the same reading the loader's own
                        // census printer makes (`where = Args[1]`, `value = slot == 71 ? Args[2] & 0xFFFFFFFF :
                        // Args[2]`, loader.cpp:6905). Slot 71 writes four bytes, slot 72 eight.
                        let width: usize = if slot == slot::WRITE32 { 4 } else { 8 };
                        let value = args[2];
                        let bytes = value.to_le_bytes();
                        let wrote = match self.writer {
                            Some(writer) => writer(destination, &bytes[..width]),
                            None => false,
                        };
                        if wrote {
                            WRITES_REPLAYED.fetch_add(1, Ordering::Relaxed);
                            // The title's own return address for this call, and the object it was made on: the two
                            // facts that say whether this really is the console's writer at this slot.
                            let from = list.from.get(at).copied().unwrap_or(0);
                            record_console_write(page, destination, slot, from, args[0]);
                        }
                        {
                            // Every replayed write is classified, and only some are printed: the
                            // counts are what answer whether the title's writers ever aim at the
                            // page the window holds, and the page histogram says where they go.
                            static WP_LINES: AtomicU64 = AtomicU64::new(0);
                            static WP_HIT_LINES: AtomicU64 = AtomicU64::new(0);
                            let base = window_data_page();
                            let off = if base == 0 {
                                destination
                            } else {
                                destination.wrapping_sub(base)
                            };
                            let inside = base != 0 && off < 65536;
                            if base == 0 {
                                WRITE_BEFORE_WINDOW.fetch_add(1, Ordering::Relaxed);
                            } else if inside {
                                WRITE_WINDOW_HITS.fetch_add(1, Ordering::Relaxed);
                            } else {
                                WRITE_OUTSIDE_WINDOW.fetch_add(1, Ordering::Relaxed);
                            }
                            let page_of_write = destination & !0xFFFFu64;
                            if let Ok(mut counts) = WRITE_PAGE_COUNTS.lock() {
                                let at = counts.iter().position(|(page, _)| *page == page_of_write);
                                match at {
                                    Some(row) => counts[row].1 += 1,
                                    None if counts.len() < 8 => counts.push((page_of_write, 1)),
                                    None => {}
                                }
                            }
                            let wp = WP_LINES.fetch_add(1, Ordering::Relaxed);
                            let say = if wp < 16 {
                                true
                            } else if inside {
                                // A write that lands in the window is never hidden by the cap.
                                WP_HIT_LINES.fetch_add(1, Ordering::Relaxed) < 16
                            } else {
                                false
                            };
                            if say {
                                tracing::warn!(
                                    dest = format_args!("0x{destination:x}"),
                                    page = format_args!("0x{page_of_write:x}"),
                                    off = format_args!("0x{off:x}"),
                                    window_page = format_args!("0x{base:x}"),
                                    inside_window = if inside { "yes" } else { "no" },
                                    wrote = if wrote { "yes" } else { "no" },
                                    width,
                                    "write-page: where a replayed console write landed, in the window's own sixteen pages"
                                );
                            }
                            let replayed = WRITES_REPLAYED.load(Ordering::Relaxed);
                            if replayed != 0 && replayed % 2048 == 0 {
                                let top = write_page_top(4);
                                tracing::warn!(
                                    replayed,
                                    window_hits = WRITE_WINDOW_HITS.load(Ordering::Relaxed),
                                    before_window = WRITE_BEFORE_WINDOW.load(Ordering::Relaxed),
                                    outside_window = WRITE_OUTSIDE_WINDOW.load(Ordering::Relaxed),
                                    window_page = format_args!("0x{:x}", window_data_page()),
                                    top_pages = %top,
                                    "write-census: every replayed write, against the window that existed when it ran"
                                );
                            }
                        }
                        let said = WRITE_REPLAY_LINES.fetch_add(1, Ordering::Relaxed);
                        if said < 8 {
                            tracing::warn!(
                                slot,
                                dest = format_args!("0x{destination:x}"),
                                width,
                                value = format_args!("0x{value:x}"),
                                wrote = if wrote { "yes" } else { "no" },
                                window_page = format_args!("0x{:x}", window_data_page()),
                                in_window = if window_data_page() != 0
                                    && destination >= window_data_page()
                                    && destination < window_data_page() + 65536
                                {
                                    "yes"
                                } else {
                                    "no"
                                },
                                "write-replay: the console's own write, performed or refused"
                            );
                        } else if said == 8 {
                            tracing::warn!(cap = 8, "write-replay: further lines capped");
                        }
                    }
                }
                // `Dispatch(X, Y, Z)`: the pass that fills a texture with no copy, and the one
                // this executor has no case for. The census names the group counts, how many
                // distinct shapes they take, and which pipeline states issue them.
                other if other == 14 => {
                    static DISPATCHES: AtomicU64 = AtomicU64::new(0);
                    static SHAPES: std::sync::Mutex<Vec<(u64, u64, u64, u64)>> =
                        std::sync::Mutex::new(Vec::new());
                    static STATES: std::sync::Mutex<Vec<(u64, u64)>> =
                        std::sync::Mutex::new(Vec::new());
                    let count = DISPATCHES.fetch_add(1, Ordering::Relaxed) + 1;
                    // The op counter is at the replay loop, before this arm: a counter here would only count what
                    // the host had already classified as a dispatch. This arm keeps the shapes and states census.
                    let (x, y, z) = (args[1], args[2], args[3]);
                    {
                        let mut shapes = SHAPES.lock().expect("the dispatch shape lock");
                        let known = shapes
                            .iter()
                            .position(|(sx, sy, sz, _)| (*sx, *sy, *sz) == (x, y, z));
                        match known {
                            Some(index) => shapes[index].3 += 1,
                            None => {
                                if shapes.len() < 32 {
                                    shapes.push((x, y, z, 1));
                                }
                            }
                        }
                    }
                    {
                        // What this dispatch binds, and therefore what it could be writing: the whole
                        // table (sixty-four entries, the old sixteen was smaller than any real frame) and
                        // the root UAV, which is how a console module writes a heap it later samples.
                        let mut named = 0u64;
                        if let Some(table) = table {
                            for at in 0..64u64 {
                                let base = table.wrapping_add(at * 32);
                                let resource = read_u64(read, base + 8).unwrap_or(0);
                                if resource == 0 {
                                    continue;
                                }
                                if let Some((id, _)) = containing_id(resources, resource) {
                                    note_resource_op(id, "dispatch", self.frames);
                                    named += 1;
                                }
                            }
                        }
                        if let Some(at) = root_uav
                            && let Some((id, _)) = containing_id(resources, at)
                        {
                            note_resource_op(id, "dispatch", self.frames);
                            named += 1;
                        }
                        static DISPATCH_BOUND: AtomicU64 = AtomicU64::new(0);
                        if DISPATCH_BOUND.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(
                                frame = self.frames,
                                table = table.map(|table| format!("0x{table:x}")).unwrap_or_else(|| "none".to_owned()),
                                root_uav = root_uav.map(|at| format!("0x{at:x}")).unwrap_or_else(|| "none".to_owned()),
                                named,
                                "dispatch-bound: what this dispatch named, through its table and its root UAV"
                            );
                        }
                    }
                    if let Some(key) = state {
                        let mut states = STATES.lock().expect("the dispatch state lock");
                        match states.iter().position(|(seen, _)| *seen == key) {
                            Some(index) => states[index].1 += 1,
                            None => {
                                if states.len() < 32 {
                                    states.push((key, 1));
                                }
                            }
                        }
                    }
                    // `compute-binding`: the table the dispatch's own constants name, entry by
                    // entry, with the shape of every resource it holds. The question this answers
                    // is disjointness: whether any storage image the bake writes is a resource the
                    // presented draws sample, which decides whether a correct LUT can change the
                    // frame at all.
                    if self.title_compute.is_some() && self.compute_bindings_named < 2 {
                        self.compute_bindings_named += 1;
                        if let Some(table) = table {
                            for at in 0..16u64 {
                                let base = table.wrapping_add(at * 32);
                                let kind = read_u32(read, base).unwrap_or(0);
                                let format = read_u32(read, base + 4).unwrap_or(0);
                                let resource = read_u64(read, base + 8).unwrap_or(0);
                                if kind == 0 && resource == 0 {
                                    continue;
                                }
                                let entry = resources
                                    .get(&resource)
                                    .or_else(|| by_address(resources, resource));
                                let shape = entry
                                    .map(|entry| {
                                        format!(
                                            "dim={} extent={}x{}x{} mips={} format={} bytes={}",
                                            entry.dimension(),
                                            entry.width(),
                                            entry.height(),
                                            entry.depth_or_array(),
                                            entry.mips(),
                                            entry.format(),
                                            entry.bytes
                                        )
                                    })
                                    .unwrap_or_else(|| "not in the table".to_owned());
                                tracing::warn!(
                                    entry = at,
                                    kind,
                                    format,
                                    resource = format_args!("0x{resource:x}"),
                                    sampled_by_a_draw = self.sample_memory.contains_key(&resource),
                                    shape = %shape,
                                    "compute-binding: one entry of the table the dispatch names"
                                );
                            }
                        }
                        let sampled: Vec<String> = self
                            .sample_memory
                            .iter()
                            .map(|(resource, entry)| {
                                format!(
                                    "0x{resource:x}:{}x{}x{}:format={}:bytes={}",
                                    entry.width(),
                                    entry.height(),
                                    entry.depth_or_array(),
                                    entry.format(),
                                    entry.bytes
                                )
                            })
                            .collect();
                        tracing::warn!(
                            sampled = %sampled.join(","),
                            "compute-binding: every resource a draw of this batch samples, for the disjointness check"
                        );
                    }
                    // `VICTORY_COMPUTE_STAND_IN=1`: run the dispatch this executor has no case
                    // for, with a program this host wrote rather than the title's. The stand-in
                    // writes a pattern as a function of the invocation index into one page of
                    // storage, that page is read back after the submission completes, and it is
                    // carried into the sampled resource the presented draws read -- so a run
                    // says whether a dispatch's writes reach this process at all, without
                    // depending on whether the title's console program can be translated.
                    // The title's own module first, whether or not the stand-in is switched on:
                    // a pipeline made from it is the only witness to whether the driver accepts a
                    // module this host did not write, and it dispatches nothing.
                    if self.title_compute.is_none() && !self.title_compute_refused {
                        self.try_title_compute(
                            device,
                            state.or(self.last_state).unwrap_or(0),
                            states,
                            identify,
                            read,
                        );
                    }
                    if compute_switch() {
                        let command = self.command;
                        let made = self.ensure_compute(device, memory);
                        let told = match made {
                            Ok(Some(probe)) => {
                                unsafe { probe.dispatch(device, command) };
                                Some((
                                    probe.groups(),
                                    probe.local,
                                    probe.entry.clone(),
                                    probe.bytes / 4,
                                ))
                            }
                            Ok(None) => None,
                            Err(error) => {
                                static SAID: AtomicU64 = AtomicU64::new(0);
                                if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
                                    tracing::warn!(
                                        error = %format!("{error:#}"),
                                        "compute-probe: the stand-in pipeline could not be made"
                                    );
                                }
                                None
                            }
                        };
                        if let Some((groups, local, entry, words)) = told {
                            let first = self.compute_dispatches == 0;
                            self.compute_dispatches += 1;
                            self.compute_pending = true;
                            if first {
                                tracing::warn!(
                                    state = format_args!(
                                        "0x{:x}",
                                        state.or(self.last_state).unwrap_or(0)
                                    ),
                                    groups,
                                    local,
                                    entry = %entry,
                                    words,
                                    title_shaped = format_args!("{x}x{y}x{z}"),
                                    "compute-probe: the stand-in dispatch is recorded, not the title's"
                                );
                            }
                        }
                    }
                    // The compute state's description, walked the way the graphics path walks its
                    // own: four program slots, each `(pointer, length)`, probed for a container
                    // magic. Which slot a compute module lives in is a read, not a guess.
                    let dispatch_state = state.or(self.last_state);
                    if let Some(key) = dispatch_state {
                        static DESCRIBED: std::sync::Mutex<Vec<u64>> =
                            std::sync::Mutex::new(Vec::new());
                        let fresh = {
                            let mut seen = DESCRIBED.lock().expect("the dispatch state lock");
                            if seen.contains(&key) || seen.len() >= 4 {
                                false
                            } else {
                                seen.push(key);
                                true
                            }
                        };
                        let described = state_description(key);
                        if fresh && described.is_none() {
                            tracing::warn!(
                                state = format_args!("0x{key:x}"),
                                known = resources.len(),
                                "dispatch-state: this host was handed no description for the compute state"
                            );
                        }
                        if fresh && let Some(description) = described {
                            let quad = |at: usize| -> u64 {
                                description
                                    .get(at..at + 8)
                                    .map(|eight| {
                                        u64::from_le_bytes(eight.try_into().expect("eight bytes"))
                                    })
                                    .unwrap_or(0)
                            };
                            let mut slots: Vec<String> = Vec::new();
                            for base in [0x08usize, 0x18, 0x28, 0x38] {
                                let (at, len) = (quad(base), quad(base + 8));
                                let mut head = [0u8; 64];
                                let want = (len as usize).min(head.len());
                                let readable = at != 0 && want > 0 && read(at, &mut head[..want]);
                                let hex: String = head[..if readable { want } else { 0 }]
                                    .iter()
                                    .map(|byte| format!("{byte:02x}"))
                                    .collect();
                                let container = readable && want >= 4 && head[..4] == *b"DXBC";
                                slots.push(format!(
                                    "{base:#04x}:0x{at:x}+{len}:{}{hex}",
                                    if container { "DXBC:" } else { "" }
                                ));
                            }
                            tracing::warn!(
                                state = format_args!("0x{key:x}"),
                                bytes = description.len(),
                                slots = %slots.join(","),
                                "dispatch-state: the compute state's description, four program slots"
                            );
                        }
                    }
                    if count == 1 || count % 2048 == 0 {
                        let shapes: Vec<String> = {
                            let mut shapes = SHAPES.lock().expect("the dispatch shape lock").clone();
                            shapes.sort_by(|left, right| right.3.cmp(&left.3));
                            shapes
                                .iter()
                                .take(6)
                                .map(|(x, y, z, seen)| format!("{x}x{y}x{z}:{seen}"))
                                .collect()
                        };
                        let states: Vec<String> = {
                            let states = STATES.lock().expect("the dispatch state lock");
                            let mut states = states.clone();
                            states.sort_by(|left, right| right.1.cmp(&left.1));
                            states
                                .iter()
                                .take(6)
                                .map(|(key, seen)| format!("0x{key:x}:{seen}"))
                                .collect()
                        };
                        tracing::warn!(
                            dispatches = count,
                            distinct_shapes = SHAPES.lock().map(|shapes| shapes.len()).unwrap_or(0),
                            shapes = %shapes.join(","),
                            states = %states.join(","),
                            "dispatch-census: group counts and the pipeline states that issue them"
                        );
                    }
                }
                slot::CREATE_RESOURCE => {
                    // `CreateCommittedResource` is the title making a resource. The executor's
                    // table is the loader's report, not this call, so the two numbers to put side
                    // by side are how many of these arrived and how many resources the table holds
                    // by the time they are drained.
                    static CREATES: AtomicU64 = AtomicU64::new(0);
                    let calls = CREATES.fetch_add(1, Ordering::Relaxed) + 1;
                    if calls == 1 || calls % 8192 == 0 {
                        tracing::warn!(
                            calls,
                            known = resources.len(),
                            "resource-create: committed resources the title made, against the table this executor was given"
                        );
                    }
                }
                other => {
                    // A slot this executor has no case for is drained and dropped, which is a
                    // black frame with no skip to blame: the title's content arrives, and the step
                    // that moves it into a resource is a command nobody performed. Count them by
                    // slot and say the top five, so the copy slots can be recognised by name.
                    // Exact slot numbers, never a clamped bucket: a bucket reported as a slot
                    // reads like precision and is not.
                    static IGNORED: std::sync::Mutex<Vec<(u32, u64)>> =
                        std::sync::Mutex::new(Vec::new());
                    // The copy slots, counted by name rather than left to a top-ten list: a few
                    // hundred copies in a window never reach the print, and "absent from the
                    // histogram" is not "zero". `copy_memory` is 60, `copy_texture_region_x` 83,
                    // `copy_resource_x` 84, and the three PC copy slots are 15, 16 and 17.
                    static COPY_SLOTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
                    // The copy slots by name, and the two other ways a title can fill a texture
                    // without a copy: `Dispatch` (14) and a UAV bound as a root descriptor (46).
                    const COPY_NAMES: [u32; 9] = [15, 16, 17, 60, 83, 84, 14, 46, 26];
                    // A fixed list beside the ranking: `59` and `148` are the resolve-family slots
                    // the loader names, and a resolve or a clear runs at a size the top-ten print
                    // can hide.
                    static FIXED: [AtomicU64; 12] =
                        [const { AtomicU64::new(0) }; 12];
                    const FIXED_NAMES: [u32; 12] =
                        [15, 16, 17, 26, 59, 60, 83, 84, 146, 148, 19, 70];
                    if let Some(index) = FIXED_NAMES.iter().position(|slot| *slot == other) {
                        FIXED[index].fetch_add(1, Ordering::Relaxed);
                    }
                    if let Some(index) = COPY_NAMES.iter().position(|slot| *slot == other) {
                        COPY_SLOTS[index].fetch_add(1, Ordering::Relaxed);
                        // A copy is how a title fills a heap without a draw or a dispatch. The slot names
                        // come from the loader's own table (15 CopyBufferRegion, 16 CopyTextureRegion,
                        // 17 CopyResource); what each argument means differs per entry point, so the line
                        // prints every argument beside what it resolves to rather than assuming.
                        let copy_name = match other {
                            15 => "CopyBufferRegion",
                            16 => "CopyTextureRegion",
                            17 => "CopyResource",
                            60 => "CopyMemory",
                            83 => "CopyTextureRegionX",
                            84 => "CopyResourceX",
                            _ => "copy",
                        };
                        let mut resolved = 0u64;
                        for argument in [args[1], args[2], args[3], args[4]] {
                            if let Some((id, _)) = containing_id(resources, argument) {
                                note_resource_op(id, "copy", self.frames);
                                resolved += 1;
                            }
                        }
                        note_copy_slot(other, args, resources, read);
                        static COPY_NAMED: AtomicU64 = AtomicU64::new(0);
                        if COPY_NAMED.fetch_add(1, Ordering::Relaxed) < 8 {
                            let name_of = |argument: u64| {
                                containing_id(resources, argument)
                                    .map(|(id, _)| format!("0x{id:x}"))
                                    .unwrap_or_else(|| "unresolved".to_owned())
                            };
                            tracing::warn!(
                                frame = self.frames,
                                slot = other,
                                copy = copy_name,
                                a1 = format_args!("0x{:x}", args[1]),
                                a1_resource = %name_of(args[1]),
                                a2 = format_args!("0x{:x}", args[2]),
                                a2_resource = %name_of(args[2]),
                                a3 = format_args!("0x{:x}", args[3]),
                                a3_resource = %name_of(args[3]),
                                a4 = format_args!("0x{:x}", args[4]),
                                a4_resource = %name_of(args[4]),
                                resolved,
                                "copy-named: every argument of this copy, and what it resolves to"
                            );
                        }
                    }
                    {
                        // The mirror into the module-level histogram, inside the same lock section as the
                        // drain census so the two can never disagree about what was seen.
                        let mut slots = list_slot_counts().lock().expect("the list-slot census lock");
                        if slots.len() < 512 || slots.contains_key(&other) {
                            *slots.entry(other).or_insert(0) += 1;
                        }
                    }
                    let count = {
                        let mut counts = IGNORED.lock().expect("the drain census lock");
                        match counts.iter_mut().find(|(slot, _)| *slot == other) {
                            Some((_, count)) => {
                                *count += 1;
                                *count
                            }
                            None => {
                                counts.push((other, 1));
                                1
                            }
                        }
                    };
                    if count == 1 || count % 4096 == 0 {
                        let mut pairs = IGNORED.lock().expect("the drain census lock").clone();
                        pairs.sort_by(|left, right| right.1.cmp(&left.1));
                        let top: Vec<String> = pairs
                            .iter()
                            .take(10)
                            .map(|(slot, count)| format!("{slot}:{count}"))
                            .collect();
                        let barriers: Vec<String> = pairs
                            .iter()
                            .filter(|(slot, _)| (140..=160).contains(slot))
                            .map(|(slot, count)| format!("{slot}:{count}"))
                            .collect();
                        let copies: Vec<String> = COPY_NAMES
                            .iter()
                            .enumerate()
                            .map(|(index, slot)| {
                                format!(
                                    "{slot}:{}",
                                    COPY_SLOTS[index].load(Ordering::Relaxed)
                                )
                            })
                            .collect();
                        let fixed: Vec<String> = FIXED_NAMES
                            .iter()
                            .enumerate()
                            .map(|(index, slot)| {
                                format!("{slot}:{}", FIXED[index].load(Ordering::Relaxed))
                            })
                            .collect();
                        tracing::warn!(
                            slot = other,
                            ignored = %top.join(","),
                            between_140_160 = %barriers.join(","),
                            named_slots = %copies.join(","),
                            fixed_slots = %fixed.join(","),
                            "command-drain: the slots this executor does not handle, exact numbers, top ten"
                        );
                    }
                }
            }
        }

        // The console block for this list: the title's own 32-bit constants, and a
        // window bias that maps the console window into the 64 KiB binding. The
        // bias is the negative of the root buffer's region start, so a console
        // address in that region lands inside the window.
        {
            let mut console = self.seed.unwrap_or_default();
            console.user_data = user_data;
            // With the resolver on, the bias is the resolved page's own and the
            // root buffer's region is only the fallback: the page the walk named
            // is the one the module's arithmetic reads, and re-deriving it from
            // the root buffer here would overwrite the answer with a guess.
            if self.resolved.is_none()
                && let Some(address) = root_cbv
            {
                console.window_offset = 0u64.wrapping_sub(address & !0xFFFFu64);
            }
            // `VICTORY_TABLE_BASE=1`: the base from the list's own descriptor table, for a title
            // that sets a table and no root constants. The loader writes a CBV as `kind 1,
            // Resource 0, Extra = the GPU VA`, so the number is at `table + i*32 + 16`; which entry
            // it is gets decided by the resolver's probe, never by position.
            if console.user_data[8] == 0
                && console.user_data[9] == 0
                && table.is_some()
                && table_base_switch()
            {
                let at = table.unwrap_or(0);
                let mut cbvs: Vec<(u64, u64, u64)> = Vec::new();
                for index in 0..8u64 {
                    let record = at.wrapping_add(index * 32);
                    let kind = read_u32(read, record).unwrap_or(0);
                    let size = read_u32(read, record + 4).unwrap_or(0);
                    let extra = read_u64(read, record + 16).unwrap_or(0);
                    if kind == 0 && extra == 0 {
                        continue;
                    }
                    let candidate = kind == 1 && extra != 0;
                    if candidate {
                        cbvs.push((index, extra, size as u64));
                    }
                    tracing::warn!(
                        entry = index,
                        kind,
                        extra = format_args!("0x{extra:x}"),
                        size_believed = size,
                        candidate,
                        "table-base: one record of the list's descriptor table, for the base"
                    );
                }
                let chosen = match cbvs.len() {
                    0 => None,
                    1 => Some(cbvs[0]),
                    _ => {
                        // Several: prefer the one whose range contains the address the resolver's
                        // probe landed in. Nothing else is a defensible rule, and choosing by
                        // position is exactly the guess this print exists to prevent.
                        match self.resolved.map(|resolved| resolved.address) {
                            Some(address) => cbvs
                                .iter()
                                .find(|(_, extra, size)| {
                                    address >= *extra && address < extra.saturating_add(*size)
                                })
                                .copied(),
                            None => None,
                        }
                    }
                };
                match chosen {
                    Some((index, extra, _)) => {
                        console.table_base = Some(extra);
                        tracing::warn!(
                            entry = index,
                            base = format_args!("0x{extra:x}"),
                            candidates = cbvs.len(),
                            "table-base: the base this list's table establishes, taken from its CBV extra word"
                        );
                    }
                    None => tracing::warn!(
                        candidates = cbvs.len(),
                        resolved = self.resolved.is_some(),
                        "table-base: no base could be established from this table, and none was invented"
                    ),
                }
            }
            // `VICTORY_SRV_CONSTANTS=1`: for a pass whose module declares the console window and
            // nothing else, the descriptor address its shader adds the bias to is the root SRV the
            // title itself set. The module's own arithmetic — disassembled out of the app's cache —
            // reads that address from dwords 5:4 and a size from 6, so this writes exactly those and
            // prints every value it writes, rather than asserting that the values are right.
            if srv_constants_switch() && console.user_data[4..8].iter().all(|word| *word == 0) {
                let window_only = state.is_some_and(|key| {
                    self.pipelines.get(&key).is_some_and(|made| {
                        made.storage.len() == 1
                            && made.storage[0].1 == DATA_BINDING
                            && made.sampled.is_empty()
                    })
                });
                // The window is filled once a frame, from the SRV the last such draw named — and the
                // list's own root SRV moves one ring step per frame, so the address this block writes
                // has to be the SRV the window actually holds. `ZE1` wrote the list's own instead and
                // the index came out one ring step past the window (`0xbfa0` against 16 384 dwords).
                let from_record = pinned_window_srv()
                    .or_else(window_srv_page)
                    .map(|(srv, page, resource, address)| (srv, page, resource, address, "window-record"));
                let chosen = from_record.or_else(|| {
                    root_srv.filter(|srv| *srv != 0).and_then(|srv| {
                        containing_id(resources, srv)
                            .map(|(id, entry)| (srv, srv & !0xFFFFu64, id, entry.address, "this-list"))
                    })
                });
                if window_only && let Some((srv, page, resource, address, from)) = chosen {
                    let address_in = srv & !3u64;
                    let size = resources
                        .get(&resource)
                        .map(|entry| entry.bytes)
                        .unwrap_or_else(|| address.saturating_sub(0));
                    console.user_data[4] = address_in as u32;
                    console.user_data[5] = (address_in >> 32) as u32;
                    console.user_data[6] = size as u32;
                    console.user_data[7] = (size >> 32) as u32;
                    let index_count = window_srv_indices();
                    let index = console
                        .window_offset
                        .wrapping_add(address_in)
                        .wrapping_add(32)
                        .wrapping_shr(2) as u32;
                    // One index for the whole run is a single record; several say the module walks an
                    // array and each line of this print is one element of it.
                    note_window_index(index);
                    static LINES: AtomicU64 = AtomicU64::new(0);
                    if LINES.fetch_add(1, Ordering::Relaxed) < 6 {
                        let bias_page = 0u64.wrapping_sub(console.window_offset) & !0xFFFFu64;
                        tracing::warn!(
                            state = state.map(|key| format!("0x{key:x}")).unwrap_or_default(),
                            from,
                            srv = format_args!("0x{srv:x}"),
                            page = format_args!("0x{page:x}"),
                            bias_page = format_args!("0x{bias_page:x}"),
                            bias_matches_page = bias_page == page,
                            resource = format_args!("0x{resource:x}"),
                            resource_address = format_args!("0x{address:x}"),
                            d4 = format_args!("0x{:08x}", console.user_data[4]),
                            d5 = format_args!("0x{:08x}", console.user_data[5]),
                            d6 = format_args!("0x{:08x}", console.user_data[6]),
                            d7 = format_args!("0x{:08x}", console.user_data[7]),
                            size_field_of_d5 = (console.user_data[5] >> 16) & 0x7FFF,
                            size,
                            bias = format_args!("0x{:016x}", console.window_offset),
                            index = format_args!("0x{index:08x}"),
                            window_dwords = WINDOW_BYTES / 4,
                            in_window = (index as u64) + 3 < WINDOW_BYTES / 4,
                            indices_computed = index_count.0,
                            indices_distinct = index_count.1,
                            "painter-srv-constants: the root SRV the title set, written into the dwords the module reads its descriptor address and size from"
                        );
                    }
                }
            }
            // `VICTORY_PAINTER_INDEX=1`: the two record reads the module makes, computed from the block
            // and read out of the window the shader reads. Prints only.
            if painter_index_switch() && console.user_data[4..8].iter().all(|word| *word == 0) {
                let window_only = state.is_some_and(|key| {
                    self.pipelines.get(&key).is_some_and(|made| {
                        made.storage.len() == 1
                            && made.storage[0].1 == DATA_BINDING
                            && made.sampled.is_empty()
                    })
                });
                if window_only {
                    let made_input_hint = self
                        .pipelines
                        .get(&state.unwrap_or(0))
                        .map(|made| made.input)
                        .unwrap_or(false);
                    let bias = console.window_offset;
                    let base = console.window_offset;
                    let va1 = (console.user_data[8] as u64) & !3u64;
                    let first = bias.wrapping_add(va1).wrapping_shr(2) as u32;
                    let mut record = [0u8; 16];
                    let first_ok = u64::from(first) + 3 < WINDOW_BYTES / 4
                        && unsafe { self.window_bytes(device, u64::from(first) * 4, &mut record) };
                    let word = |bytes: &[u8; 16], at: usize| {
                        u32::from_le_bytes([
                            bytes[at * 4],
                            bytes[at * 4 + 1],
                            bytes[at * 4 + 2],
                            bytes[at * 4 + 3],
                        ])
                    };
                    let (r0, r1, r2) = (word(&record, 0), word(&record, 1), word(&record, 2));
                    let va2 = ((u64::from(r1) & 0xFFFF) << 32) | (u64::from(r0) & !3u64);
                    let second = bias.wrapping_add(va2).wrapping_add(32).wrapping_shr(2) as u32;
                    let mut colour = [0u8; 16];
                    let second_ok = u64::from(second) + 3 < WINDOW_BYTES / 4
                        && unsafe { self.window_bytes(device, u64::from(second) * 4, &mut colour) };
                    let field = (r1 >> 16) & 0x3FFF;
                    let size = u64::from(r2) * u64::from(if field == 0 { 1 } else { field });
                    let gate = match size {
                        48.. => 4,
                        44..=47 => 3,
                        40..=43 => 2,
                        36..=39 => 1,
                        _ => 0,
                    };
                    let mut head = [0u8; 64];
                    let head_ok = unsafe { self.window_bytes(device, 0, &mut head) };
                    note_painter_index(first, second);
                    static LINES: AtomicU64 = AtomicU64::new(0);
                    if LINES.fetch_add(1, Ordering::Relaxed) < 6 {
                        let hex = |bytes: &[u8]| {
                            bytes
                                .chunks_exact(4)
                                .map(|w| format!("{:08x}", u32::from_le_bytes([w[0], w[1], w[2], w[3]])))
                                .collect::<Vec<_>>()
                                .join(",")
                        };
                        let (reads, firsts, seconds) = painter_index_counts();
                        tracing::warn!(
                            state = state.map(|key| format!("0x{key:x}")).unwrap_or_default(),
                            bias = format_args!("0x{bias:016x}"),
                            pc8 = format_args!("0x{:08x}", console.user_data[8]),
                            pc32 = format_args!("0x{:08x}", console.window_offset as u32),
                            pc33 = format_args!("0x{:08x}", (console.window_offset >> 32) as u32),
                            base = format_args!("0x{base:016x}"),
                            va1 = format_args!("0x{va1:x}"),
                            index1 = format_args!("0x{first:08x}"),
                            index1_readable = first_ok,
                            record = %hex(&record),
                            va2 = format_args!("0x{va2:016x}"),
                            index2 = format_args!("0x{second:08x}"),
                            index2_readable = second_ok,
                            colour_words = %hex(&colour),
                            size_field = field,
                            size_source = format_args!("0x{r2:08x}"),
                            size,
                            words_the_colour_is_built_from = gate,
                            window_0_4 = if head_ok { hex(&head[0..16]) } else { "unreadable".to_string() },
                            window_4_8 = if head_ok { hex(&head[16..32]) } else { "unreadable".to_string() },
                            window_8_12 = if head_ok { hex(&head[32..48]) } else { "unreadable".to_string() },
                            window_12_16 = if head_ok { hex(&head[48..64]) } else { "unreadable".to_string() },
                            // The varying is not visible to this host: a fullscreen draw's vertex stage
                            // (dfafaf38…) loads it from its own storage binding, and a vertex-fed draw's is
                            // interpolated by the GPU. Saying which, rather than printing a zero as if it
                            // were a reading.
                            varying = if made_input_hint {
                                "not visible to this host: this draw is vertex-fed, so I is interpolated from the bound stream and only the stream can be printed"
                            } else {
                                "not visible to this host: the vertex stage (dfafaf38…) loads the four words from its own storage binding and writes them to Location 0"
                            },
                            // The colour as the arithmetic would end: the four words as floats, then the half
                            // the fp16 pack keeps. I is unknown here, so this is C * 1, not C * I.
                            colour_if_I_is_one = %colour
                                .chunks_exact(4)
                                .map(|w| {
                                    let value = f32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                                    let packed = half_bits(value);
                                    format!("{value:e}/half=0x{packed:04x}")
                                })
                                .collect::<Vec<_>>()
                                .join(","),
                            reads,
                            distinct_index1 = firsts,
                            distinct_index2 = seconds,
                            "painter-index: the two record reads the module makes, from the block and the window it reads"
                        );
                    }
                }
            }
            self.console = console;
        }
        static STAGE: AtomicU64 = AtomicU64::new(0);
        let stage = |name: &str, detail: u64| {
            let count = STAGE.fetch_add(1, Ordering::Relaxed);
            if count < 16 {
                tracing::info!(step = name, detail = format_args!("0x{detail:x}"), "the title's list is at");
            }
        };
        stage("planned", list.len() as u64);
        // Every draw the list recorded, before any guard runs: the census's
        // denominator, so a list that never reached a target still contributes
        // its draws to the total they were refused from.
        report.draws_recorded = draws.len() as u32;
        let Some((resource, extent)) = target else {
            // Every draw this list recorded goes with it: the drains used to
            // count the refusal as one skipped command and lose the draws, so a
            // frame whose lists all missed their target read as a frame that
            // drew nothing.
            report.refusals.no_target = draws.len() as u32;
            report.skip("target_none", slot::TARGETS, "no render target this host can bind");
            return Ok(report);
        };
        report.extent = Some(extent);
        report.target_resource = Some(resource);
        self.current = Some((resource, extent));
        {
            // `list-target`: every distinct resource a list reached this point with, the draws
            // that list recorded, and whether an image is made for it -- the executor's own
            // answer, taken where the target is used rather than where it was named.
            static LISTS: AtomicU64 = AtomicU64::new(0);
            let lists = LISTS.fetch_add(1, Ordering::Relaxed) + 1;
            let (fresh, distinct) = note_carried_target(resource);
            if fresh {
                tracing::warn!(
                    resource = format_args!("0x{resource:x}"),
                    extent = %format!("{}x{}", extent.width, extent.height),
                    draws = draws.len(),
                    image_already = self.targets.contains_key(&resource),
                    lists,
                    distinct,
                    "list-target: a list reached the draw path with this target"
                );
            }
        }
        stage("target", resource);
        unsafe { self.make_target(device, memory, resource, resources, extent)? };
        stage("target made", resource);
        // Something is about to be recorded into the frame's command buffer, so
        // the frame has work and is worth submitting.
        self.recorded = true;
        let view = self.targets[&resource].image.view;

        // One pipeline per state the list binds, built once and kept: a list
        // binds one or two states across its hundreds of draws, never one per
        // draw, so the table is the cache and the build is the cost of the first
        // frame that names a state.
        let mut wanted: Vec<u64> = Vec::new();
        for pending in &draws {
            if let Some(key) = pending.state
                && !self.pipelines.contains_key(&key)
                && !self.failed_states.contains_key(&key)
                && !wanted.contains(&key)
            {
                wanted.push(key);
            }
        }
        for key in wanted {
                match states.get(&key) {
                    None => {
                        // The handle a draw names beside every handle the host has, once,
                        // because the whole open question is whether these two are the
                        // same identity: 14,073 draws were counted both `no_pipeline` and
                        // `state_unrecorded` while the loader had registered the state and
                        // logged the record. One line, bounded, naming both sides.
                        static NAMED: AtomicU64 = AtomicU64::new(0);
                        if NAMED.fetch_add(1, Ordering::Relaxed) < 3 {
                            let registered: Vec<String> = states
                                .keys()
                                .take(8)
                                .map(|handle| format!("0x{handle:x}"))
                                .collect();
                            tracing::warn!(
                                drawn = format_args!("0x{key:x}"),
                                registered = %registered.join(","),
                                count = states.len(),
                                "a draw names a pipeline state the host did not record, beside the ones it did"
                            );
                        }
                        report.skip(
                            "state_unrecorded",
                            slot::PIPELINE,
                            format!("state 0x{key:x} unrecorded"),
                        )
                    }
                    Some(pipeline) => {
                        static BUILT: AtomicU64 = AtomicU64::new(0);
                        if BUILT.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::info!(state = format_args!("0x{key:x}"), bytes = pipeline.bytes.len(),
                                "building the title's pipeline state");
                        }
                        match unsafe {
                            self.build(
                                device,
                                memory,
                                key,
                                pipeline,
                                recorded.topology,
                                resources,
                                root_cbv,
                                root_srv,
                                table,
                                &vertex_views,
                                translate,
                                stand_in,
                                identify,
                                read,
                                sites,
                                true,
                            )
                        } {
                            Ok(made) => {
                                static READY: AtomicU64 = AtomicU64::new(0);
                                if READY.fetch_add(1, Ordering::Relaxed) < 8 {
                                    tracing::info!(state = format_args!("0x{key:x}"),
                                        "the title's pipeline state is ready");
                                }
                                self.pipelines.insert(key, made);
                                self.failure_once.remove(&key);
                                for (resource, index) in self.probe_pending.drain(..) {
                                    self.probe_uploads.insert(resource, (key, index));
                                }
                                self.constructed.insert(key);
                            }
                            Err(error) => {
                                // A record's programs are bound from the bake by
                                // their identity block, and the driver can still
                                // refuse the pipeline they make. That must not cost
                                // the state the picture it already had: build it
                                // again with this host's stand-ins, which is what
                                // these states drew with before the bake could name
                                // them, and say which picture is on screen.
                                let record_form = pipeline.bytes.len() == 0x248
                                    && !pipeline.bytes.starts_with(b"DXBC");
                                if record_form
                                    && let Ok(made) = unsafe {
                                        self.build(
                                            device,
                                            memory,
                                            key,
                                            pipeline,
                                            recorded.topology,
                                            resources,
                                            root_cbv,
                                            root_srv,
                                            table,
                                            &vertex_views,
                                            translate,
                                            stand_in,
                                            identify,
                                            read,
                                            sites,
                                            false,
                                        )
                                    }
                                {
                                    tracing::warn!(
                                        state = format_args!("0x{key:x}"),
                                        error = format_args!("{error:#}"),
                                        "the title's pipeline made from its own programs was refused; drawing its stand-in"
                                    );
                                    self.pipelines.insert(key, made);
                                self.failure_once.remove(&key);
                                for (resource, index) in self.probe_pending.drain(..) {
                                    self.probe_uploads.insert(resource, (key, index));
                                }
                                self.constructed.insert(key);
                                    continue;
                                }
                                // The pipeline is why the draws do not run, so its
                                // failure is named on its own line: the skip list is
                                // truncated to its first entries and a list with
                                // hundreds of target skips buries this one.
                                static FAILED: AtomicU64 = AtomicU64::new(0);
                                if FAILED.fetch_add(1, Ordering::Relaxed) < 8 {
                                    tracing::warn!(
                                        state = format_args!("0x{key:x}"),
                                        error = format_args!("{error:#}"),
                                        "the title's pipeline state could not be built"
                                    );
                                }
                                // One refusal is recorded and the state is built again on its
                                // next draw; a second refusal latches it. The driver's -13 was
                                // not deterministic between builds (K1: 23 049 unbuilt draws
                                // for a state J1 had built), and a cache that latched the
                                // first attempt turned one transient refusal into a verdict.
                                let known = self
                                    .failure_once
                                    .insert(key, format!("{error:#}"))
                                    .is_some();
                                if known {
                                    self.failed_states.insert(key, format!("{error:#}"));
                                }
                                static CACHE: AtomicU64 = AtomicU64::new(0);
                                if CACHE.fetch_add(1, Ordering::Relaxed) < 16 {
                                    tracing::warn!(
                                        state = format_args!("0x{key:x}"),
                                        key_kind = "the pipeline-state handle the list's slot names",
                                        attempt = if known { 2 } else { 1 },
                                        latched = known,
                                        error = format_args!("{error:#}"),
                                        "pipeline-cache: this state's pipeline was refused"
                                    );
                                }
                                report.failed_states.push(key);
                                report.skip(
                                    "state_unbuildable",
                                    slot::PIPELINE,
                                    format!("state 0x{key:x}: {error:#}"),
                                );
                            }
                        }
                    }
                }
        }

        // Record into the command buffer `begin` opened.
        stage("recording", draws.len() as u64);

        // A D3D12 list clears a target only when it recorded a clear, and this
        // host cleared on every list that reached one: the last list to touch a
        // target then wiped what the frame had drawn into it. In window135 that
        // was 37,719 lists cleared against 14,734 the title asked for, and the
        // presented target ended the frame on a clear in 3,729 frames and on a
        // draw in four. The one clear this host still owes is the first: a Vulkan
        // image nothing has written holds undefined contents.
        let first_touch = !self.cleared.contains(&resource);
        let forced = test_clear();
        // A clear this list records for a target it has already drawn into, in this
        // batch, is the title's clear of the image it is about to present. Recording it
        // here would wipe exactly what the display is meant to sample, so it is held for
        // the next batch instead (`begin`), one clear after the present and before the
        // next frame's draws.
        let draws_before = self.draws_by_target.get(&resource).copied().unwrap_or(0);
        let defer = clear.is_some() && forced.is_none() && draws_before > 0;
        let mut deferred_here = false;
        let mut ran_clear: Option<Tail> = None;
        let mut clear_used: Option<[f32; 4]> = None;
        let mut wrapper_colour: Option<[f32; 4]> = None;
        if clear.is_some() || first_touch || forced.is_some() {
            let colour = forced.or(clear).unwrap_or([0.0, 0.0, 0.0, 1.0]);
            clear_used = Some(colour);
            self.last_clear.insert(resource, colour);
            static USED: AtomicU64 = AtomicU64::new(0);
            if clear.is_some() && USED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    resource = format_args!("0x{resource:x}"),
                    source = if forced.is_some() {
                        "forced"
                    } else if clear.is_some() {
                        "title"
                    } else {
                        "first-touch"
                    },
                    format = ?self.targets.get(&resource).map(|target| target.format),
                    f32 = %format!("{:.6} {:.6} {:.6} {:.6}", colour[0], colour[1], colour[2], colour[3]),
                    bits = %format!(
                        "0x{:08x},0x{:08x},0x{:08x},0x{:08x}",
                        colour[0].to_bits(),
                        colour[1].to_bits(),
                        colour[2].to_bits(),
                        colour[3].to_bits()
                    ),
                    "clear colour used"
                );
            }
            if clear.is_some() {
                report.clears += 1;
            }
            report.cleared = true;
            self.cleared.insert(resource);
            if defer {
                deferred_here = true;
                self.deferred.push((resource, colour));
                self.deferred_total += 1;
                static DEFERRED: AtomicU64 = AtomicU64::new(0);
                if DEFERRED.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(
                        resource = format_args!("0x{resource:x}"),
                        at_list = self.batch_lists,
                        of_lists = self.batch_entries,
                        draws_before,
                        tail_before = "draw",
                        "clear after draw: the title's clear is held for the next batch"
                    );
                }
            } else {
                ran_clear = Some(if forced.is_some() {
                    Tail::Forced
                } else if clear.is_some() {
                    Tail::Title
                } else {
                    Tail::FirstTouch
                });
                unsafe {
                    device.cmd_clear_color_image(
                        self.command,
                        self.targets[&resource].image.image,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        &vk::ClearColorValue { float32: colour },
                        &[vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1)],
                    );
                }
            }
        }
        report.clear_recorded = clear.is_some();

        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        };
        // D3D's clip space has y up and a Vulkan attachment has y down, so the
        // flip belongs to the viewport and not to the shaders: the translated
        // modules reproduce the console's clip space exactly, and a negative
        // height (core in Vulkan 1.1) is where that space meets a Vulkan target.
        // The host's own stand-ins are assembled without naga's
        // ADJUST_COORDINATE_SPACE for the same reason: one flip, here.
        let viewport = vk::Viewport {
            x: 0.0,
            y: extent.height as f32,
            width: extent.width as f32,
            height: -(extent.height as f32),
            min_depth: 0.0,
            max_depth: 1.0,
        };
        // `VICTORY_OVERRIDE_PIPELINE=1`: the title's draws keep their own target, viewport,
        // scissor, bindings and vertex buffers and go through this host's own pass and
        // pipeline instead of the one built for their state. Z9 proved that pass paints into
        // the shown target and ZA1 proved our vertex module through the title's pipeline does
        // not, so the pipeline object is the last thing between a draw and a pixel: if a draw
        // paints here, the object we build for the title's state is the defect and the draw's
        // own bindings are innocent.
        let override_pipeline = std::env::var("VICTORY_OVERRIDE_PIPELINE")
            .map(|value| value == "1")
            .unwrap_or(false);
        // The title's own vertex data, copied into buffers this frame owns: a
        // title may rewrite its staging memory the moment a recording call
        // returns, so the copy is what makes a draw repeatable. One upload per
        // distinct buffer, not per draw: hundreds of draws share a few buffers.
        let mut open: Option<vk::RenderPass> = None;
        // The ring for this batch, in the order the operations were recorded: `note_op`
        // needs `&mut self` and the loop holds `&self.pipelines` for the pipeline it draws
        // with, so the entries are collected here and flushed at the end.
        let mut ops_here: Vec<(u64, &'static str, u64, Option<[f32; 4]>)> = Vec::new();
        // The target the last draw of this batch went into: a constant pass that names a
        // different one is a pass whose target this host has assigned, and the two numbers
        // beside each other say whether that assignment is the title's.
        let mut last_draw_target: Option<u64> = None;
        // The rectangle the open pass was given: the title can set a viewport, draw, set
        // another and draw again inside one pass, and a set made only at pass begin leaves the
        // second draw in the first draw's rectangle.
        let mut rect: Option<([f32; 6], [i32; 4])> = None;
        let mut bound: Option<u64> = None;
        // The trace's own budget: which frame a draw belongs to, which states that frame has
        // already printed, and the run's hard cap. Nothing decrements these, and `run_into` is
        // only ever called from the render thread, so the shared pair needs no more than a lock.
        static DRAW_TRACE_FRAMES_SEEN: AtomicU64 = AtomicU64::new(0);
        static DRAW_TRACE_BLOCKS_SAID: AtomicU64 = AtomicU64::new(0);
        static DRAW_TRACE_STATES: std::sync::Mutex<(u64, Vec<u64>)> =
            std::sync::Mutex::new((0, Vec::new()));

        for pending in &draws {
            // Which of the frame's draws this is, from the title's own data: the
            // vertex-fed draw carries 0xFFFFFFFF in its first vertex, the fill
            // does not. `read` is the reader the vertex upload itself uses, so a
            // buffer this host cannot read is counted as not-white rather than as
            // an error, and a draw with no vertex buffer at all is not white.
            let scope = &vertex_views[..pending.views_at];
            let white = !scope.is_empty() && {
                let mut head = [0u8; 16];
                read(scope[0].1, &mut head)
                    && head
                        .chunks_exact(4)
                        .any(|word| word == [0xff, 0xff, 0xff, 0xff])
            };
            report.drawn(white).recorded += 1;
            let Some(key) = pending.state else {
                report.refusals.no_state += 1;
                report.drawn(white).no_state += 1;
                continue;
            };
            // The split, here where nothing borrows `self` for a draw: close the
            // pass, submit the batch, wait for its fence, read the target back,
            // reopen recording. The image printed is the one the previous draw left,
            // so three draws become a sequence of images.
            if SPLIT_READY.swap(false, Ordering::Relaxed) && SPLIT_LEFT.load(Ordering::Relaxed) > 0 {
                const SPLIT_PER_BATCH: u32 = 3;
                let which = SPLIT_PER_BATCH - SPLIT_LEFT.fetch_sub(1, Ordering::Relaxed);
                unsafe {
                    if open.is_some() {
                        device.cmd_end_render_pass(self.command);
                        open = None;
                        bound = None;
                    }
                    self.flush(device)?;
                }
                match unsafe { self.summary_of(device, memory, resource) } {
                    Ok(Some(summary)) => tracing::warn!(
                        draw = which,
                        image = format_args!("0x{resource:x}"),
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
                        "draw-readback: the image after the previous draw, submitted and read"
                    ),
                    Ok(None) => tracing::warn!(
                        draw = which,
                        image = format_args!("0x{resource:x}"),
                        "draw-readback: this host holds no image for that target"
                    ),
                    Err(error) => tracing::warn!(
                        draw = which,
                        image = format_args!("0x{resource:x}"),
                        error = format_args!("{error:#}"),
                        "draw-readback: the readback failed"
                    ),
                }
                unsafe { self.begin(device)? };
                self.recorded = true;
            }
            // A fill's triangle into a target that already has draws is the title
            // clearing the image it is about to present, written as a draw. Its colour
            // is a literal in its own module, and executing it here would wipe exactly
            // what the display is meant to sample, so it becomes a clear of the next
            // batch instead: the same hold the title's own clears take.
            // The wrapper's own triangle, which paints the frame's last colour over
            // everything the batch drew: dropped, and its colour applied as a clear of the
            // next batch instead, so the content it covered is what the display samples.
            // A wrapper that binds a vertex buffer is still the wrapper (the port's takes
            // its three screen-space vertices from one), and one whose module never
            // decoded still clears, at the right time, rather than painting last.
            // A state this host draws with its own stand-ins and no descriptor set at all
            // is a fullscreen constant pass: its three vertices are this host's screen-space
            // triangle and its colour is a literal. Painting it last is what puts a hue over
            // the content, so it takes the same road as the title's own wrapper.
            let flat_pass = self.pipelines.get(&key).is_some_and(|built| {
                built.stand_in && built.sets.is_empty() && !built.blit
            });
            // A draw becomes a clear only when this host can prove it is one: shaped like the
            // wrapper, a decoded constant colour, and vertices the module itself makes -- a
            // three-vertex draw that takes its vertices from a buffer is an ordinary triangle,
            // and dropping it replaced a real draw with a clear of the whole target.
            let wrapper = self.pipelines.get(&key);
            let shaped = wrapper.is_some_and(|built| built.wrapper_shaped) || flat_pass;
            let decoded = wrapper.and_then(|built| built.wrapper_fill);
            let generated_vertices = wrapper.is_some_and(|built| !built.input);
            let proven = shaped
                && decoded.is_some()
                && generated_vertices
                && !pending.indexed
                && pending.parameters[0] == 3
                && (report.draws > 0 || draws_before > 0);
            if shaped && !proven {
                static UNPROVEN: AtomicU64 = AtomicU64::new(0);
                if UNPROVEN.fetch_add(1, Ordering::Relaxed) < 32 {
                    tracing::info!(
                        state = format_args!("0x{key:x}"),
                        target = format_args!("0x{resource:x}"),
                        vertices = pending.parameters[0],
                        indexed = pending.indexed,
                        fill = decoded.is_some(),
                        generated_vertices,
                        draws_before,
            "wrapper: unproven — the state is wrapper-shaped and this draw is kept, not replaced by a clear"
                    );
                }
            }
            if proven {
                let colour = decoded.unwrap_or([0.0, 0.0, 0.0, 1.0]);
                wrapper_colour = Some(colour);
                static WRAPPER_LINES: AtomicU64 = AtomicU64::new(0);
                if WRAPPER_LINES.fetch_add(1, Ordering::Relaxed) < 64 {
                    tracing::info!(
                        "wrapper: {} resource=0x{resource:x} state=0x{key:x} colour=0x{:02x}{:02x}{:02x}{:02x} f32={:.4},{:.4},{:.4},{:.4} draws_before={draws_before} views={}",
                        if decoded.is_some() {
                            "deferred-clear"
                        } else {
                            "undecoded"
                        },
                        (colour[0].clamp(0.0, 1.0) * 255.0) as u8,
                        (colour[1].clamp(0.0, 1.0) * 255.0) as u8,
                        (colour[2].clamp(0.0, 1.0) * 255.0) as u8,
                        (colour[3].clamp(0.0, 1.0) * 255.0) as u8,
                        colour[0],
                        colour[1],
                        colour[2],
                        colour[3],
                        scope.len()
                    );
                }
                // In place, not deferred: a clear held for the next batch is one batch
                // too late for a pass that comes before the frame's draws, and the presented
                // frame then keeps the constant while the content lands underneath it.
                //
                // U1 (104120Z) died under the first version of this, at 17 frames with no
                // draws at all, on a wild address -- signal 11 at 0x6231305f676ec9 in the
                // loader, 60 ms into startup. The version that ran then ended an open render
                // pass and cleared a target this command buffer could still hold as an
                // attachment, which is not a sequence to ship on a guess. So: the clear is
                // issued only where nothing is open, which is the case U1 showed anyway
                // (`position=before-draws cleared=in-place`), and every other state keeps the
                // held clear it had in T1 and says which state deferred it. The whole thing
                // sits behind `VICTORY_CLEAR_IN_PLACE=1` so the two builds can be told apart
                // by one run each.
                // The title's own order, and the only one that puts the frame together:
                // the constant pass is this batch's *first* act (`draws_before=0`), so its
                // clear belongs at the head of this batch and not in the next one's begin.
                // Nothing has been drawn into this target in this submission, and the clear
                // is a pass of its own whose colour attachment loads with CLEAR: no barrier,
                // no clear-image command, and the image is left in COLOR_ATTACHMENT_OPTIMAL
                // where the next pass wants it. A target another submission has already
                // painted keeps the held clear, because there the ordering the title asked
                // for is the one that would wipe its own frame.
                let asks = std::env::var("VICTORY_CLEAR_IN_PLACE").ok().as_deref() == Some("1");
                let (in_place, why) = if !asks {
                    (false, "switch-off")
                } else if self.depth_images.contains_key(&resource) {
                    (false, "depth-attachment")
                } else if !self.targets.contains_key(&resource) {
                    (false, "no-target")
                } else if draws_before == 0 {
                    (true, "pass-clear")
                } else {
                    (false, "after-draws")
                };
                if in_place {
                    // Nothing may be open when the clear pass begins, and the next draw for
                    // this target would end it anyway; the pass's own load op does the clear,
                    // so there is no barrier and no clear-image command between passes.
                    if open.is_some() {
                        unsafe { device.cmd_end_render_pass(self.command) };
                        open = None;
                        bound = None;
                    }
                    if unsafe { self.clear_with_pass(device, resource, colour)? } {
                        ops_here.push((resource, "clear(pass)", key, Some(colour)));
                        self.recorded = true;
                    }
                } else if !self.deferred.iter().any(|(other, _)| *other == resource) {
                    ops_here.push((resource, "clear(held)", key, Some(colour)));
                    self.deferred.push((resource, colour));
                }
                if !in_place {
                    self.deferred_total += 1;
                }
                static CONSTANT: AtomicU64 = AtomicU64::new(0);
                if CONSTANT.fetch_add(1, Ordering::Relaxed) < 24 {
                    tracing::info!(
                        state = format_args!("0x{key:x}"),
                        resource = format_args!("0x{resource:x}"),
                        position = if draws_before > 0 { "after-draws" } else { "before-draws" },
                        cleared = if in_place { "pass" } else { "deferred" },
                        colour = format_args!(
                            "0x{:02x}{:02x}{:02x}{:02x}",
                            (colour[0].clamp(0.0, 1.0) * 255.0) as u8,
                            (colour[1].clamp(0.0, 1.0) * 255.0) as u8,
                            (colour[2].clamp(0.0, 1.0) * 255.0) as u8,
                            (colour[3].clamp(0.0, 1.0) * 255.0) as u8
                        ),
                        draws_before,
                        reason = why,
                        batch = self.batch_lists,
                        pass_target = format_args!("0x{resource:x}"),
                        preceding_draw_target = %last_draw_target
                            .map(|target| format!("0x{target:x}"))
                            .unwrap_or_else(|| "none".to_owned()),
                        same = if last_draw_target == Some(resource) { "yes" } else { "no" },
                        "constant-pass: a fullscreen pass dropped and taken as a clear"
                    );
                }
                report.drawn(white).dropped += 1;
                continue;
            }
            static DRAW_SCOPE: AtomicU64 = AtomicU64::new(0);
            if DRAW_SCOPE.fetch_add(1, Ordering::Relaxed) < 4 {
                let seen = scope
                    .iter()
                    .map(|(slot, address, size, stride)| format!("slot{slot}@0x{address:x}+{size}s{stride}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                tracing::warn!(
                    target = format_args!("0x{resource:x}"),
                    state = ?pending.state,
                    list = format_args!("0x{:x}", list as *const List as u64),
                    commands = list.len(),
                    views_at = pending.views_at,
                    bound_total = vertex_views.len(),
                    scope = %seen,
                    "draw-shape: what the draw read back"
                );
            }
            if scope.is_empty() {
                static NOBUFFERS: AtomicU64 = AtomicU64::new(0);
                if NOBUFFERS.fetch_add(1, Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        target = format_args!("0x{resource:x}"),
                        views_at = pending.views_at,
                        bound_in_list,
                        bound_total = vertex_views.len(),
                        carried_only = bound_in_list == 0 && pending.views_at != 0,
                        "draw-shape: a draw reached with no vertex buffer in scope"
                    );
                }
            }
            let mut uploaded = Vec::with_capacity(scope.len());
            let mut uploads_ok = true;
            for (_, address, size, _) in scope {
                let length = (*size).clamp(1, 64 << 20);
                match self.uploaded.get(&(*address, length)).copied() {
                    Some(buffer) => uploaded.push(buffer),
                    None => match unsafe { self.upload(device, memory, *address, length) } {
                        Ok((buffer, allocated)) => {
                            self.held.push((buffer, allocated));
                            self.uploaded.insert((*address, length), buffer);
                            uploaded.push(buffer);
                        }
                        Err(error) => {
                            // One buffer that will not upload is one draw that cannot run. Returning it took the whole
                            // list with it, which is the difference between a missing draw and an empty frame.
                            static UPLOAD_REFUSED: AtomicU64 = AtomicU64::new(0);
                            if UPLOAD_REFUSED.fetch_add(1, Ordering::Relaxed) < 4 {
                                tracing::warn!(
                                    target = format_args!("0x{resource:x}"),
                                    address = format_args!("0x{address:x}"),
                                    length,
                                    error = format_args!("{error:#}"),
                                    "draw-shape: a vertex buffer would not upload; this draw is skipped"
                                );
                            }
                            uploads_ok = false;
                            break;
                        }
                    },
                }
            }
            if !uploads_ok {
                report.refusals.upload_failed += 1;
                report.drawn(white).upload_failed += 1;
                continue;
            }
            let index = pending
                .index
                .map(|(address, size, format)| (address, size.clamp(2, 64 << 20), format));
            if let Some((address, length, _)) = index
                && !self.uploaded.contains_key(&(address, length))
            {
                let (buffer, allocated) = unsafe { self.upload(device, memory, address, length)? };
                self.held.push((buffer, allocated));
                self.uploaded.insert((address, length), buffer);
            }
            // Counted here, not at the recorded draw: the question is what the draws this host actually issues can
            // do on the GPU, and a refused draw writes nothing either way.
            note_uav_draw(key, table, root_uav, read);
            if let Some(at) = root_srv
                && let Some((_, entry)) = containing_id(resources, at)
            {
                note_ring_page(entry.address, at - entry.address);
            }
            if draw_map() {
                // Bounded at the first three draws: those are the frame's own, and the map costs a page scan
                // per row, cached by range so two slots over one heap are one scan.
                static MAP_DRAWS: AtomicU64 = AtomicU64::new(0);
                let windows: Vec<(u32, u64, u64)> = self
                    .windows
                    .values()
                    .map(|window| (window.binding, window.page, window.bias))
                    .collect();
                let draw = MAP_DRAWS.fetch_add(1, Ordering::Relaxed);
                if draw < MAP_DRAWS_CAP {
                    enumerate_draw(
                        draw,
                        key,
                        resource,
                        depth_target,
                        root_cbv,
                        root_srv,
                        root_uav,
                        table,
                        &windows,
                        self.pipelines.get(&key),
                        resources,
                        read,
                    );
                }
            }
            {
                // A heap a draw writes through a UAV is invisible to a target-only census: bindings that
                // are not the render target still hold the title's data. The table is walked to the same
                // bound the dispatch census uses, and the root UAV beside it.
                if let Some(table) = table {
                    for at in 0..64u64 {
                        let base = table.wrapping_add(at * 32);
                        let resource = read_u64(read, base + 8).unwrap_or(0);
                        if resource == 0 {
                            continue;
                        }
                        if let Some((id, _)) = containing_id(resources, resource) {
                            note_resource_op(id, "draw_uav", self.frames);
                        }
                    }
                }
                if let Some(at) = root_uav
                    && let Some((id, _)) = containing_id(resources, at)
                {
                    note_resource_op(id, "draw_uav", self.frames);
                }
            }
            if !self.pipelines.contains_key(&key) {
                report.refusals.no_pipeline += 1;
                report.drawn(white).no_pipeline += 1;
                match report.refused_states.iter_mut().find(|(state, _)| *state == key) {
                    Some((_, count)) => *count += 1,
                    None => report.refused_states.push((key, 1)),
                }
                continue;
            }
            // One framebuffer per (pipeline, target) and kept: a frame's lists
            // revisit the same targets hundreds of times, and a framebuffer that
            // is created and not kept is a framebuffer that is never destroyed.
            // That leak exhausted host memory once the drain started taking a
            // hundred lists a frame instead of one.
            // `VICTORY_DEPTH_ATTACH=1`: the list's depth attachment, and a
            // framebuffer key that carries it -- two lists that differ only in
            // depth must not share the one built for the other.
            let depth_view = if depth_attach() {
                Some(
                    unsafe { self.depth_view_for(device, memory, depth_target, extent) }
                        .context("binding the list's depth view")?,
                )
            } else {
                None
            };
            let target_view = vk::Handle::as_raw(view);
            let framebuffer_key = match depth_view {
                Some(depth) => target_view ^ vk::Handle::as_raw(depth).rotate_left(17),
                None => target_view,
            };
            let framebuffer = match self
                .pipelines
                .get(&key)
                .and_then(|built| built.framebuffers.get(&framebuffer_key).copied())
            {
                Some(framebuffer) => framebuffer,
                None => {
                    let pass = self.pipelines[&key].pass;
                    let attachment_list: Vec<vk::ImageView> = match depth_view {
                        Some(depth) => vec![view, depth],
                        None => vec![view],
                    };
                    let create = vk::FramebufferCreateInfo::default()
                        .render_pass(pass)
                        .attachments(&attachment_list)
                        .width(extent.width)
                        .height(extent.height)
                        .layers(1);
                    let made = unsafe { device.create_framebuffer(&create, None) }
                        .context("framebuffering the title's target")?;
                    if let Some(built) = self.pipelines.get_mut(&key) {
                        built.framebuffers.insert(framebuffer_key, made);
                    }
                    made
                }
            };
            // A pass cannot stay open across an image barrier, so an override ends whatever
            // pass is open before it asks for the probe pass: the next draw of the title's
            // own pass begins it again, which is what a change of pass would do anyway.
            let probe_draw = if override_pipeline {
                if open.is_some() {
                    unsafe {
                        device.cmd_end_render_pass(self.command);
                    }
                    open = None;
                    bound = None;
                }
                match unsafe { self.probe_ready(device, resource, [1.0, 0.0, 1.0, 1.0]) } {
                    Ok(ready) => ready,
                    Err(error) => {
                        tracing::warn!(
                            state = format_args!("0x{key:x}"),
                            error = %error,
                            "pipeline-override: the probe pass would not build for this target"
                        );
                        None
                    }
                }
            } else {
                None
            };
            note_resource_op(resource, "draw_into", self.frames);
            {
                // Bounded by a counter, not by an exact frame number: a frame that draws twice would
                // otherwise print twice or not at all, and a census that never arrives is no census.
                static CENSUS_SAID: AtomicU64 = AtomicU64::new(0);
                if self.frames >= 300 && CENSUS_SAID.fetch_add(1, Ordering::Relaxed) == 0 {
                    print_list_slots(self.frames);
                }
                if self.frames >= 300 && CENSUS_SAID.load(Ordering::Relaxed) < 2 {
                    print_resource_ops(self.frames, self.title_compute.is_some());
                    CENSUS_SAID.fetch_add(1, Ordering::Relaxed);
                }
            }
            // Point of use, not build: a sample taken once, when the state was made, is a
            // snapshot of whatever the title had written by then -- and zero is the usual answer.
            if sample_refresh() {
                let mut slots: Vec<u64> = self
                    .pipelines
                    .get(&key)
                    .map(|built| {
                        let mut found: Vec<u64> =
                            built.sampled.iter().map(|(_, _, resource, _)| *resource).collect();
                        found.extend(built.texel_sampled.iter().copied());
                        found
                    })
                    .unwrap_or_default();
                let frame = self.frames;
                for resource in slots.drain(..) {
                    unsafe { self.refresh_sample(device, read, resource, frame) };
                }
            }
            let made = &self.pipelines[&key];
            // A pass whose depth attachment clears must be given a clear value for
            // every attachment up to it: a CLEAR load op with no clear values is
            // undefined behaviour, and on this driver it hung the render thread on
            // the first frame that carried one.
            let clear_values = [
                vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                },
            ];
            let clear_slice: &[vk::ClearValue] = match depth_view {
                Some(_) => &clear_values,
                None => &[],
            };
            let draw_pass = probe_draw.map(|(pass, ..)| pass).unwrap_or(made.pass);
            let draw_framebuffer = probe_draw
                .map(|(_, _, framebuffer, _)| framebuffer)
                .unwrap_or(framebuffer);
            let draw_pipeline = probe_draw
                .map(|(_, pipeline, ..)| pipeline)
                .unwrap_or(made.pipeline);
            let draw_extent = probe_draw.map(|(.., extent)| extent).unwrap_or(extent);
            // The probe pass has one colour attachment and no depth one, so it takes no
            // clear value at all and its framebuffer is built at the draw's own extent.
            let draw_clear: &[vk::ClearValue] = if probe_draw.is_some() {
                &[]
            } else {
                clear_slice
            };
            // The probe pass has no descriptors of its own: it is this host's own pipeline,
            // drawn to prove the target path works. A title draw binds its state's set.
            let draw_sets: &[vk::DescriptorSet] = &made.sets;
            if draw_sets.is_empty() {
                static NO_SETS: AtomicU64 = AtomicU64::new(0);
                if NO_SETS.fetch_add(1, Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        "no_sets: this draw binds no descriptor set, so every sampled slot reads nothing"
                    );
                }
            }
            // The rects this draw runs under: the title's own when `VICTORY_DRAW_STATE` applies
            // them, the whole attachment otherwise. Both are printed beside the title's record so
            // the two halves of that A/B sit on one line.
            let (draw_viewport, draw_area) = match (
                draw_state(),
                pending.recorded.viewports.first().copied(),
                pending.recorded.scissors.first().copied(),
            ) {
                (true, Some(viewport), Some(area)) => (
                    viewport.vulkan(),
                    vk::Rect2D {
                        offset: vk::Offset2D {
                            x: area.0,
                            y: area.1,
                        },
                        extent: vk::Extent2D {
                            width: (area.2 - area.0).max(0) as u32,
                            height: (area.3 - area.1).max(0) as u32,
                        },
                    },
                ),
                _ => (
                    // The console's clip space has y up and Vulkan's has it down, and neither the title's
                    // modules nor this host's stand-ins adjust y, so the flip is the viewport's: the origin
                    // moves to the rect's bottom edge and the height is negated. A positive height here
                    // draws the whole frame upside down.
                    vk::Viewport {
                        x: 0.0,
                        y: extent.height as f32,
                        width: extent.width as f32,
                        height: -(extent.height as f32),
                        min_depth: 0.0,
                        max_depth: 1.0,
                    },
                    vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent,
                    },
                ),
            };
            {
                // The geometry this draw runs under, said out loud: the block that computes it
                // is the one a splice repaired, so a viewport that goes wrong shows here first.
                static RECT: AtomicU64 = AtomicU64::new(0);
                let seen = RECT.fetch_add(1, Ordering::Relaxed);
                if seen < 3 {
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        viewport = %format!(
                            "{:.1},{:.1} {:.1}x{:.1} depth {:.1}..{:.1}",
                            draw_viewport.x,
                            draw_viewport.y,
                            draw_viewport.width,
                            draw_viewport.height,
                            draw_viewport.min_depth,
                            draw_viewport.max_depth
                        ),
                        scissor = %format!(
                            "{},{} {}x{}",
                            draw_area.offset.x,
                            draw_area.offset.y,
                            draw_area.extent.width,
                            draw_area.extent.height
                        ),
                        source = if draw_state() { "title" } else { "full" },
                        extent = %format!("{}x{}", extent.width, extent.height),
                        "draw-rect: the viewport and scissor this draw runs under, and where they came from"
                    );
                }
            }
            // `VICTORY_DRAW_TRACE=1`: one block per draw for a bounded sample -- eight draws
            // in each of the first three frames that draw, then silent for the run. Everything here is
            // state the draw is about to run under; nothing below changes because of it. The
            // question it exists for is why a draw that reaches a pipeline paints nothing, and
            // no instrument we had printed a vertex's decoded position beside the viewport it
            // was clipped by and the target it landed in.
            if draw_trace() && DRAW_TRACE_BLOCKS_SAID.load(Ordering::Relaxed) < DRAW_TRACE_BLOCKS {
                // `begin()` resets `batch_lists`, so a list that arrives with it at zero is its
                // frame's first. A frame is counted only where a draw was issued, so a frame of
                // clears costs no part of the budget.
                let frame = if self.batch_lists == 0
                    || DRAW_TRACE_FRAMES_SEEN.load(Ordering::Relaxed) == 0
                {
                    DRAW_TRACE_FRAMES_SEEN.fetch_add(1, Ordering::Relaxed) + 1
                } else {
                    DRAW_TRACE_FRAMES_SEEN.load(Ordering::Relaxed)
                };
                let fresh = if frame > DRAW_TRACE_FRAMES {
                    false
                } else {
                    let mut seen = DRAW_TRACE_STATES.lock().expect("the draw-trace budget");
                    if seen.0 != frame {
                        seen.0 = frame;
                        seen.1.clear();
                    }
                    if seen.1.contains(&key) || seen.1.len() >= DRAW_TRACE_DRAWS as usize {
                        false
                    } else {
                        seen.1.push(key);
                        true
                    }
                };
                if fresh {
                DRAW_TRACE_BLOCKS_SAID.fetch_add(1, Ordering::Relaxed);
                // The vertex input the title's own description asked for, at the element with
                // the lowest offset: the position for every layout this title has written, and
                // the format the decode must use. A state with no layout has no element, and
                // the line says that instead of printing a vertex nobody fetched.
                let position = made
                    .inputs
                    .iter()
                    .min_by_key(|(_, _, _, offset)| *offset)
                    .copied();
                let bound_to: Vec<String> = scope
                    .iter()
                    .take(4)
                    .map(|(slot, address, size, stride)| {
                        format!("{slot}:0x{address:x}+{size}s{stride}")
                    })
                    .collect();
                tracing::warn!(
                    frame,
                    draw = report.draws,
                    state = format_args!("0x{key:x}"),
                    count = pending.parameters[0],
                    instances = pending.parameters[1],
                    start = pending.parameters[2],
                    indexed = pending.indexed,
                    title_topology = %title_topology.map(|value| value.to_string()).unwrap_or_else(|| "none".to_owned()),
                    pipeline_topology = ?made.topology,
                    pipeline = %format!(
                        "{}{}/{}",
                        if probe_draw.is_some() { "probe" } else { made.kind },
                        if made.stand_in { "/stand-in" } else { "/title-module" },
                        made.module_source
                    ),
                    input = %made.input_shape,
                    "draw-trace: the draw, its topology and the pipeline it runs under"
                );
                tracing::warn!(
                    frame,
                    draw = report.draws,
                    applied = if draw_state() { "yes" } else { "no" },
                    viewport = %format!(
                        "{:.1},{:.1} {:.1}x{:.1} depth {:.1}..{:.1}",
                        draw_viewport.x,
                        draw_viewport.y,
                        draw_viewport.width,
                        draw_viewport.height,
                        draw_viewport.min_depth,
                        draw_viewport.max_depth
                    ),
                    scissor = %format!(
                        "{},{} {}x{}",
                        draw_area.offset.x,
                        draw_area.offset.y,
                        draw_area.extent.width,
                        draw_area.extent.height
                    ),
                    // The title's own rects beside the ones the draw ran under: a window with
                    // `VICTORY_DRAW_STATE` shows both halves of the A/B on one line, and the
                    // two disagreeing is the mismatch that hid for three nights.
                    title_viewport = %pending
                        .recorded
                        .viewports
                        .first()
                        .map(|v| format!(
                            "{:.1},{:.1} {:.1}x{:.1} depth {:.1}..{:.1}",
                            v.x, v.y, v.width, v.height, v.min_depth, v.max_depth
                        ))
                        .unwrap_or_else(|| "-".to_owned()),
                    title_scissor = %pending
                        .recorded
                        .scissors
                        .first()
                        .map(|r| format!("{},{},{},{}", r.0, r.1, r.2, r.3))
                        .unwrap_or_else(|| "-".to_owned()),
                    title_viewport_calls = title_viewports,
                    title_scissor_calls = title_scissors,
                    target = format_args!("0x{resource:x}"),
                    extent = %format!("{}x{}", extent.width, extent.height),
                    target_format = ?self.targets[&resource].format,
                    presented = if self.present_watch == Some(resource) { "yes" } else { "no" },
                    "draw-trace: the viewport, the scissor and the target as the state holds them"
                );
                tracing::warn!(
                    frame,
                    draw = report.draws,
                    views = scope.len(),
                    bound = %if bound_to.is_empty() { "-".to_owned() } else { bound_to.join(" ") },
                    element = %position
                        .map(|(binding, location, format, offset)| {
                            format!("binding{binding} location{location} offset{offset} {format:?}")
                        })
                        .unwrap_or_else(|| "none".to_owned()),
                    "draw-trace: the vertex buffers this draw is bound to"
                );
                // The three vertices this draw names, fetched from the bound buffer at the
                // draw's own start vertex or its index buffer's first three indices -- the
                // address the GPU will read, not one chosen here. Sixteen bytes per vertex is
                // the cap: enough for a position in any format this decoder reads and for the
                // bytes to be checked by hand when it does not.
                let mut indices = String::new();
                let mut starts: Vec<u64> = Vec::new();
                match (pending.indexed, index) {
                    (true, Some((address, length, format))) => {
                        let width: u64 = if format == INDEX_UINT32 { 4 } else { 2 };
                        let first = pending.parameters[2];
                        let base_vertex = pending.parameters[3] as i64;
                        let at = address.saturating_add(first.saturating_mul(width));
                        let room = length.saturating_sub(first.saturating_mul(width));
                        let want = (3 * width).min(room) as usize;
                        let mut raw = [0u8; 12];
                        if want >= width as usize && read(at, &mut raw[..want]) {
                            let mut at = 0;
                            while at + width as usize <= want {
                                let value = if width == 4 {
                                    u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]) as u64
                                } else {
                                    u16::from_le_bytes([raw[at], raw[at + 1]]) as u64
                                };
                                indices.push_str(&format!("{value} "));
                                starts.push(((value as i64).saturating_add(base_vertex)).max(0) as u64);
                                at += width as usize;
                            }
                        } else {
                            indices.push_str("unreadable");
                        }
                    }
                    _ => {
                        for at in 0..3u64 {
                            starts.push(pending.parameters[2].saturating_add(at));
                        }
                    }
                }
                let mut fetched = String::new();
                if let (Some((binding, _, format, offset)), false) = (position, starts.is_empty()) {
                    let source = scope
                        .iter()
                        .find(|(slot, ..)| *slot == binding)
                        .or_else(|| scope.first());
                    match source {
                        Some((_, address, size, stride)) if *stride > 0 => {
                            for start in starts.iter().take(3) {
                                let at = (offset as u64).saturating_add(start.saturating_mul(*stride));
                                if at.saturating_add(16) > *size {
                                    fetched.push_str(&format!("v{start}@{at}=out-of-range "));
                                    continue;
                                }
                                let mut raw = [0u8; 16];
                                if !read(address.saturating_add(at), &mut raw) {
                                    fetched.push_str(&format!("v{start}@{at}=unreadable "));
                                    continue;
                                }
                                let hex: String = raw[..12].iter().map(|byte| format!("{byte:02x}")).collect();
                                let decoded = trace_position(format, &raw).unwrap_or_else(|| "?".to_owned());
                                fetched.push_str(&format!("v{start}@{at}={hex} pos={decoded} "));
                            }
                        }
                        Some((slot, _, _, stride)) => {
                            fetched = format!("no stride: slot{slot} says {stride}");
                        }
                        None => fetched.push_str("no-vertex-buffer"),
                    }
                } else if position.is_none() {
                    fetched.push_str("no-input-layout");
                }
                tracing::warn!(
                    frame,
                    draw = report.draws,
                    indices = %if indices.is_empty() { "-".to_owned() } else { indices.trim_end().to_owned() },
                    vertices = %fetched.trim_end(),
                    "draw-trace: the first three vertices, from the buffer the GPU will read"
                );
                }
            }
            // What this draw is about to write, sampled **before** the pass opens:
            // the image's layout as this host tracks it, the layout a colour write
            // requires, the pipeline's own write mask and blend, and whether the
            // scissor this draw is given covers anything. The flush leaves every
            // target in `SHADER_READ_ONLY_OPTIMAL` and the draw pass declares
            // `COLOR_ATTACHMENT_OPTIMAL` as its initial layout with no transition of
            // its own, so this number is the one that decides whether the draw is
            // legal at all.
            let bound_layout = self
                .targets
                .get(&resource)
                .map(|target| target.layout)
                .unwrap_or(vk::ImageLayout::UNDEFINED);
            {
                static RT_BOUND: AtomicU64 = AtomicU64::new(0);
                let seen = RT_BOUND.fetch_add(1, Ordering::Relaxed);
                if seen < 12 || seen % 6000 == 0 {
                    let scissor_empty =
                        draw_area.extent.width == 0 || draw_area.extent.height == 0;
                    let outside = u64::from(
                        draw_area.offset.x >= extent.width as i32
                            || draw_area.offset.y >= extent.height as i32
                            || draw_area.offset.x + draw_area.extent.width as i32 <= 0
                            || draw_area.offset.y + draw_area.extent.height as i32 <= 0,
                    );
                    tracing::warn!(
                        image = format_args!("0x{resource:x}"),
                        layout = bound_layout.as_raw(),
                        want = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL.as_raw(),
                        layout_name = ?bound_layout,
                        writemask = %made.write_mask,
                        blend = %format!(
                            "{} {} {} {}",
                            made.blend, made.blend_src, made.blend_dst, made.blend_op
                        ),
                        scissor_empty,
                        outside,
                        scissor = format_args!(
                            "{}x{}@{},{}",
                            draw_area.extent.width, draw_area.extent.height,
                            draw_area.offset.x, draw_area.offset.y
                        ),
                        "rt-bound: the image this draw writes and its layout, before the pass opens"
                    );
                }
            }
            if force_rt_layout() && bound_layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                // The pass to come declares the attachment layout, so the image has to
                // be in it. The transition goes outside any pass, and only when the
                // tracked layout is not already the one the pass assumes.
                unsafe {
                    if open.is_some() {
                        device.cmd_end_render_pass(self.command);
                        open = None;
                        bound = None;
                    }
                    self.transition(
                        device,
                        target_image(&self.targets, resource),
                        bound_layout,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    );
                }
                if let Some(target) = self.targets.get_mut(&resource) {
                    target.layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                }
                static FORCED: AtomicU64 = AtomicU64::new(0);
                let forced = FORCED.fetch_add(1, Ordering::Relaxed);
                if forced < 8 || forced % 3000 == 0 {
                    tracing::warn!(
                        image = format_args!("0x{resource:x}"),
                        from = ?bound_layout,
                        forced = forced + 1,
                        "rt-bound: the target was not in the attachment layout; transitioned before the draw"
                    );
                }
            }
            let rect_key = (
                [
                    draw_viewport.x,
                    draw_viewport.y,
                    draw_viewport.width,
                    draw_viewport.height,
                    draw_viewport.min_depth,
                    draw_viewport.max_depth,
                ],
                [
                    draw_area.offset.x,
                    draw_area.offset.y,
                    draw_area.extent.width as i32,
                    draw_area.extent.height as i32,
                ],
            );
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(draw_pass)
                .framebuffer(draw_framebuffer)
                .render_area(draw_area)
                .clear_values(draw_clear);
            unsafe {
                if open != Some(draw_pass) {
                    if open.is_some() {
                        device.cmd_end_render_pass(self.command);
                        bound = None;
                    }
                    device.cmd_begin_render_pass(self.command, &pass_begin, vk::SubpassContents::INLINE);
                    open = Some(draw_pass);
                    rect = None;
                }
                if rect != Some(rect_key) {
                    device.cmd_set_viewport(self.command, 0, &[draw_viewport]);
                    device.cmd_set_scissor(self.command, 0, &[draw_area]);
                    rect = Some(rect_key);
                }
                if bound != Some(key) {
                    device.cmd_bind_pipeline(self.command, vk::PipelineBindPoint::GRAPHICS, draw_pipeline);
                    if !draw_sets.is_empty() {
                        device.cmd_bind_descriptor_sets(
                            self.command,
                            vk::PipelineBindPoint::GRAPHICS,
                            made.layout,
                            0,
                            draw_sets,
                            &[],
                        );
                    }
                    // Push constants are per pipeline layout, so a draw under a
                    // different one has to push them again. The console's block
                    // is the only one this host declares today: 32 user-data
                    // dwords and the tail that places the window.
                    if made.push_constants > 0 && probe_draw.is_none() {
                        let mut console = self.console;
                        if pc_from_page() {
                            let page = window_data_page();
                            if page != 0 {
                                let mut head = [0u8; 128];
                                if read(page, &mut head) {
                                    for at in 0..32usize {
                                        console.user_data[at] = u32::from_le_bytes([
                                            head[at * 4],
                                            head[at * 4 + 1],
                                            head[at * 4 + 2],
                                            head[at * 4 + 3],
                                        ]);
                                    }
                                    static PC_LINES: AtomicU64 = AtomicU64::new(0);
                                    if PC_LINES.fetch_add(1, Ordering::Relaxed) < 8 {
                                        let nonzero = console.user_data.iter().filter(|word| **word != 0).count();
                                        tracing::warn!(
                                            state = format_args!("0x{key:x}"),
                                            page = format_args!("0x{page:x}"),
                                            bias = format_args!("0x{:016x}", console.window_offset),
                                            src_dwords = %console
                                                .user_data
                                                .iter()
                                                .take(8)
                                                .map(|word| format!("{word:08x}"))
                                                .collect::<Vec<_>>()
                                                .join(","),
                                            nonzero,
                                            was = self.console.user_data.iter().filter(|word| **word != 0).count(),
                                            "pc-from-page: the push block's 32 user dwords taken from the console page the writers fill"
                                        );
                                    }
                                } else {
                                    tracing::warn!(
                                        page = format_args!("0x{page:x}"),
                                        "pc-from-page: the console page could not be read; the zeroed user data stands"
                                    );
                                }
                            }
                        }
                        let mut block = console.block();
                        if pc_full_page() || pc_pattern() {
                            let page = window_data_page();
                            if pc_full_page() {
                                let mut head = [0u8; 160];
                                if page != 0 && read(page, &mut head) {
                                    block.copy_from_slice(&head);
                                    tracing::warn!(
                                        state = format_args!("0x{key:x}"),
                                        page = format_args!("0x{page:x}"),
                                        d0_7 = %head
                                            .chunks_exact(4)
                                            .take(8)
                                            .map(|word| format!("{:08x}", u32::from_le_bytes([word[0], word[1], word[2], word[3]])))
                                            .collect::<Vec<_>>()
                                            .join(","),
                                        d32_39 = %head
                                            .chunks_exact(4)
                                            .skip(32)
                                            .take(8)
                                            .map(|word| format!("{:08x}", u32::from_le_bytes([word[0], word[1], word[2], word[3]])))
                                            .collect::<Vec<_>>()
                                            .join(","),
                                        "pc-full-page: all forty dwords taken from the console page, the synthesised window offset and base replaced"
                                    );
                                } else {
                                    tracing::warn!(
                                        page = format_args!("0x{page:x}"),
                                        "pc-full-page: the console page could not be read; the synthesised tail stands"
                                    );
                                }
                            }
                            if pc_pattern() {
                                for at in 0..40usize {
                                    let word = 0xD000_0000u32 | at as u32;
                                    block[at * 4..at * 4 + 4].copy_from_slice(&word.to_le_bytes());
                                }
                                static PATTERN_LINES: AtomicU64 = AtomicU64::new(0);
                                if PATTERN_LINES.fetch_add(1, Ordering::Relaxed) < 8 {
                                    let mut samples = Vec::new();
                                    for at in 0..4usize {
                                        let word = u32::from_le_bytes([
                                            block[at * 4],
                                            block[at * 4 + 1],
                                            block[at * 4 + 2],
                                            block[at * 4 + 3],
                                        ]);
                                        let offset = u64::from(word).wrapping_mul(4);
                                        let mut bytes = [0u8; 16];
                                        let got = unsafe { self.window_bytes(device, offset, &mut bytes) };
                                        samples.push(format!(
                                            "d{at}=0x{word:08x} off=0x{offset:x} readable={got} bytes={}",
                                            bytes
                                                .chunks_exact(4)
                                                .map(|word| format!("{:08x}", u32::from_le_bytes([word[0], word[1], word[2], word[3]])))
                                                .collect::<Vec<_>>()
                                                .join(",")
                                        ));
                                    }
                                    tracing::warn!(
                                        state = format_args!("0x{key:x}"),
                                        pattern = "0xD0000000|i",
                                        window_base = format_args!("0x{:x}", window_data_page()),
                                        samples = %samples.join(" | "),
                                        "pc-pattern: the push block replaced with a per-dword pattern; if the frame changes at all, the module reads these dwords"
                                    );
                                }
                            }
                        }
                        record_pushed_block(&block);
                        // The title's own root constants, as this list recorded them:
                        // slot 37 is one dword written at an offset, slot 39 is a
                        // count of dwords read from a guest pointer at an offset. The
                        // host's push block is the console's window and these were
                        // never written into it, so the shader has always read the
                        // window for these roots, not the title's bytes.
                        let mut roots: Vec<(u32, u32, u64)> = Vec::new();
                        for (slot, six) in list.slots.iter().zip(list.args.iter()) {
                            if *slot == 37 {
                                roots.push(((six[3] & 0xFFFF) as u32, 1, six[2] & 0xFFFF_FFFF));
                            } else if *slot == 39 {
                                roots.push((
                                    (six[4] & 0xFFFF) as u32,
                                    (six[2] & 0xFFFF) as u32,
                                    six[3],
                                ));
                            }
                        }
                        {
                            static ROOTS: AtomicU64 = AtomicU64::new(0);
                            static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
                            let seen = ROOTS.fetch_add(1, Ordering::Relaxed);
                            if (roots.is_empty() && seen < 6) || LAST.swap(roots.len() as u64, Ordering::Relaxed) != roots.len() as u64 {
                                if seen < 24 {
                                    tracing::warn!(
                                        state = format_args!("0x{key:x}"),
                                        writes = roots.len(),
                                        offsets = %roots
                                            .iter()
                                            .take(8)
                                            .map(|(offset, count, source)| format!("{offset}:{count}:0x{source:x}"))
                                            .collect::<Vec<_>>()
                                            .join(","),
                                        pc_bytes = made.push_constants,
                                        pc_head = %(0..8)
                                            .map(|word| format!("{:08x}", u32::from_le_bytes([
                                                block[word * 4],
                                                block[word * 4 + 1],
                                                block[word * 4 + 2],
                                                block[word * 4 + 3],
                                            ])))
                                            .collect::<Vec<_>>()
                                            .join(" "),
                                        applied = apply_root_constants(),
                                        "root-const: what the title recorded for this state, and what the shader receives"
                                    );
                                }
                            }
                        }
                        if apply_root_constants() {
                            let mut applied = 0u32;
                            for (offset, count, source) in roots.iter() {
                                let words = (*count).min(64);
                                for at in 0..words {
                                    let index = (*offset as usize + at as usize) * 4;
                                    if index + 4 > block.len() {
                                        break;
                                    }
                                    let value = if *count == 1 {
                                        *source as u32
                                    } else {
                                        let mut word = [0u8; 4];
                                        if !read(*source + at as u64 * 4, &mut word) {
                                            break;
                                        }
                                        u32::from_le_bytes(word)
                                    };
                                    block[index..index + 4].copy_from_slice(&value.to_le_bytes());
                                    applied += 1;
                                }
                            }
                            if applied != 0 {
                                static APPLIED: AtomicU64 = AtomicU64::new(0);
                                if APPLIED.fetch_add(1, Ordering::Relaxed) < 8 {
                                    tracing::warn!(
                                        state = format_args!("0x{key:x}"),
                                        applied,
                                        pc_head = %(0..8)
                                            .map(|word| format!("{:08x}", u32::from_le_bytes([
                                                block[word * 4],
                                                block[word * 4 + 1],
                                                block[word * 4 + 2],
                                                block[word * 4 + 3],
                                            ])))
                                            .collect::<Vec<_>>()
                                            .join(" "),
                                        "root-const: the title's constants applied to the push block"
                                    );
                                }
                            }
                        }
                        let size = (made.push_constants as usize).min(block.len());
                        // The push block, once per distinct base: the module's own
                        // base is in it, so the line says what the shader adds
                        // without a disassembly, and the hex says whether the rest
                        // of the block is what the console expects.
                        {
                            static SAID: AtomicU64 = AtomicU64::new(0);
                            static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
                            let base = (block[152] as u64)
                                | ((block[153] as u64) << 8)
                                | ((block[154] as u64) << 16)
                                | ((block[155] as u64) << 24)
                                | ((block[156] as u64) << 32)
                                | ((block[157] as u64) << 40)
                                | ((block[158] as u64) << 48)
                                | ((block[159] as u64) << 56);
                            if LAST.swap(base, Ordering::Relaxed) != base
                                && SAID.fetch_add(1, Ordering::Relaxed) < 8
                            {
                                let hex: String = block
                                    .iter()
                                    .map(|byte| format!("{byte:02x}"))
                                    .collect();
                                tracing::warn!(
                                    state = format_args!("0x{key:x}"),
                                    base = format_args!("0x{base:x}"),
                                    heap = format_args!("0x{:x}", self.console.window_offset),
                                    va = format_args!(
                                        "0x{:x}",
                                        (self.console.user_data[8] as u64)
                                            | ((self.console.user_data[9] as u64) << 32)
                                    ),
                                    block = %hex,
                                    "base-source=push-constant-152"
                                );
                            }
                        }
                        if std::env::var_os("VICTORY_SHADER_TRACE").is_some() {
                            tracing::info!(
                                declared = made.push_constants,
                                pushed = size,
                                block = %block[..size]
                                    .iter()
                                    .map(|byte| format!("{byte:02x}"))
                                    .collect::<String>(),
                                "the console's push-constant block"
                            );
                        }
                        device.cmd_push_constants(
                            self.command,
                            made.layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            &block[..size],
                        );
                    }
                    bound = if probe_draw.is_some() { None } else { Some(key) };
                }
                if !scope.is_empty() {
                    // The IA slot the title bound is the layout's binding number, and binding at 0 put every buffer at
                    // binding 0 whatever slot it came from -- so a layout whose bindings start above 0 got nothing.
                    // Runs of consecutive slots are bound where they belong.
                    let mut bound_slots: Vec<(u32, vk::Buffer)> = Vec::new();
                    for (slot, address, size, _) in scope.iter() {
                        let buffer = self.uploaded[&(*address, (*size).clamp(1, 64 << 20))];
                        if let Some(entry) = bound_slots.iter_mut().find(|(seen, _)| seen == slot) {
                            entry.1 = buffer;
                        } else {
                            bound_slots.push((*slot, buffer));
                        }
                    }
                    bound_slots.sort_by_key(|(slot, _)| *slot);
                    let mut at = 0;
                    while at < bound_slots.len() {
                        let mut end = at + 1;
                        while end < bound_slots.len() && bound_slots[end].0 == bound_slots[end - 1].0 + 1 {
                            end += 1;
                        }
                        let buffers: Vec<vk::Buffer> = bound_slots[at..end].iter().map(|(_, buffer)| *buffer).collect();
                        let offsets: Vec<u64> = vec![0; buffers.len()];
                        device.cmd_bind_vertex_buffers(self.command, bound_slots[at].0, &buffers, &offsets);
                        at = end;
                    }
                }
            }
            // What this draw bound, counted where it is issued: `scope.is_empty()`
            // is "did it have a vertex buffer at all", and the built pipeline's own
            // input flag is "did it have anywhere to put one". A target with both
            // zeroes is what the log has been saying without saying it.
            {
                let shape = self.shapes.entry(resource).or_default();
                shape.draws += 1;
                if scope.is_empty() {
                    shape.without_buffers += 1;
                } else {
                    shape.with_buffers += 1;
                }
                if made.input {
                    shape.input_some += 1;
                } else {
                    shape.input_none += 1;
                }
                if made.stand_in {
                    note_stand_in_draw(key, resource);
                }
            }
            // One detailed line for the first buffered draw into each target: the
            // census says a buffer was bound, and this says what was in it.
            if !scope.is_empty() {
                static DETAILED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
                let mut seen = DETAILED.lock().expect("the draw-detail lock");
                if seen.len() < 16 && !seen.contains(&resource) {
                    seen.push(resource);
                    drop(seen);
                    let first = scope.first().copied();
                    let mut head = [0u8; 16];
                    let sampled = first
                        .and_then(|(_, address, _, _)| read(address, &mut head).then_some(head))
                        .map(|bytes| bytes.iter().map(|byte| format!("{byte:02x}")).collect::<Vec<_>>().join(" "))
                        .unwrap_or_else(|| "unreadable".into());
                    // Three vertices of the first buffered draw into this target, at the
                    // bind's own stride and capped: if every position is zero the geometry
                    // is degenerate and no clear discussion can matter.
                    let stride = first.map(|(_, _, _, stride)| stride).unwrap_or(0);
                    let span = ((stride as usize).saturating_mul(3)).clamp(16, 64);
                    let mut vertices = vec![0u8; span];
                    let vertices = first
                        .and_then(|(_, address, size, _)| {
                            let want = (size as usize).min(span);
                            let slice = vertices.get_mut(..want)?;
                            read(address, slice).then_some(want)
                        })
                        .map(|want| {
                            vertices[..want]
                                .iter()
                                .map(|byte| format!("{byte:02x}"))
                                .collect::<Vec<_>>()
                                .join(" ")
                        })
                        .unwrap_or_else(|| "unreadable".into());
                    tracing::info!(
                        target = format_args!("0x{resource:x}"),
                        state = format_args!("0x{key:x}"),
                        buffers = scope.len(),
                        count = pending.parameters[0],
                        first = %first
                            .map(|(_, address, size, stride)| format!("0x{address:x} {size} {stride}"))
                            .unwrap_or_else(|| "none".into()),
                        head = %sampled,
                        stride,
                        vertices = %vertices,
                        "draw-shape: the first buffered draw into this target"
                    );
                }
            }
            if report.draw_detail.is_none() {
                let first = scope.first().copied();
                let mut head = [0u8; 16];
                let sampled = first
                    .and_then(|(_, address, _, _)| read(address, &mut head).then_some(head))
                    .map(|bytes| bytes.iter().map(|byte| format!("{byte:02x}")).collect::<Vec<_>>().join(" "))
                    .unwrap_or_else(|| "unreadable".into());
                report.draw_detail = Some(format!(
                    "build {} count {} instances {} start {} indexed {} buffers {} pipeline {:?} target {:?} first {} head {}",
                    crate::BUILD_STAMP,
                    pending.parameters[0],
                    pending.parameters[1],
                    pending.parameters[2],
                    pending.indexed,
                    scope.len(),
                    made.formats,
                    self.targets[&resource].format,
                    first.map(|(_, address, size, stride)| format!("0x{address:x} {size} {stride}")).unwrap_or_else(|| "none".into()),
                    sampled
                ));
            }
            // A pass whose module declares the console window and nothing else has one address of its
            // own: the root SRV its signature names. Recorded on every such draw rather than once, so a
            // ring of upload slots moves the page with the pass instead of pinning it to the first one.
            let window_only_pass =
                made.storage.len() == 1 && made.storage[0].1 == DATA_BINDING && made.sampled.is_empty();
            if window_only_pass
                && let Some(srv) = root_srv.filter(|srv| *srv != 0)
                && let Some((id, entry)) = containing_id(resources, srv)
            {
                note_window_srv(key, srv, srv & !0xFFFFu64, id, entry.address);
            }
            // Three prints about the one colour, once the module is known: it declares four variables and
            // writes `Location 0` from an `OpSelect` between two loads, so the colour it paints is decided
            // by what those loads hold and by the constants that index them. One line per frame — the
            // window's page moves once a frame — and each says what it could not resolve.
            if window_only_pass {
                static LAST_BIAS: AtomicU64 = AtomicU64::new(u64::MAX);
                static BLOCK_LINES: AtomicU64 = AtomicU64::new(0);
                static CENSUS_LINES: AtomicU64 = AtomicU64::new(0);
                static LAST_COUNT: AtomicU64 = AtomicU64::new(0);
                let bias = self.console.window_offset;
                let frame_changed = LAST_BIAS.swap(bias, Ordering::Relaxed) != bias;
                if frame_changed && BLOCK_LINES.fetch_add(1, Ordering::Relaxed) < 8 {
                    // (1) The window's own bytes at its base, which is where an index of zero reads.
                    let mut head = [0u8; 64];
                    let readable = unsafe { self.window_bytes(device, 0, &mut head) };
                    let dwords: Vec<String> = head
                        .chunks_exact(4)
                        .map(|word| format!("{:08x}", u32::from_le_bytes([word[0], word[1], word[2], word[3]])))
                        .collect();
                    let zero_basis = user_data.iter().all(|word| *word == 0);
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        window_offset = format_args!("0x{bias:016x}"),
                        readable,
                        d0_15 = %dwords.join(","),
                        index_basis = if zero_basis {
                            "all 32 push-constant dwords are zero, so every index the module forms from them is zero"
                        } else {
                            "a push-constant dword is non-zero: the indices are NOT resolved by this print"
                        },
                        resolved = if zero_basis {
                            "dwords 0..7, the two four-dword lookups from base 0"
                        } else {
                            "nothing indexed; the sixteen dwords above are all this print can say"
                        },
                        "painter-window-bytes: the console binding's bytes at the page base; the shader is not executed here, so an index it loads from the buffer itself is not resolved"
                    );
                    // (1b) What the four loads the module makes actually contain, and what surrounds the
                    // SRV: the index is `(bias + srv + 32) >> 2`, so the reads land at the SRV's address
                    // plus 32. Read from the window the shader reads, not from guest memory, because
                    // the window is what its binding holds.
                    if let Some((index_srv, index_page, _, _)) =
                        pinned_window_srv().or_else(window_srv_page)
                    {
                        let (computed, distinct) = window_srv_indices();
                        let address = index_srv & !3u64;
                        let index = bias
                            .wrapping_add(address)
                            .wrapping_add(32)
                            .wrapping_shr(2) as u32;
                        let inside = index_srv.wrapping_sub(index_page);
                        let mut at_index = [0u8; 16];
                        let read_index = unsafe {
                            self.window_bytes(device, u64::from(index) * 4, &mut at_index)
                        };
                        let mut around = [0u8; 64];
                        let start = inside.saturating_sub(32);
                        let read_around =
                            unsafe { self.window_bytes(device, start, &mut around) };
                        let words = |bytes: &[u8]| {
                            bytes
                                .chunks_exact(4)
                                .map(|word| {
                                    format!("{:08x}", u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                                })
                                .collect::<Vec<_>>()
                                .join(",")
                        };
                        tracing::warn!(
                            state = format_args!("0x{key:x}"),
                            srv = format_args!("0x{index_srv:x}"),
                            srv_in_window = format_args!("0x{inside:x}"),
                            index = format_args!("0x{index:08x}"),
                            read_at_index = read_index,
                            at_index = %words(&at_index),
                            read_around = read_around,
                            around_offset = format_args!("0x{start:x}"),
                            around_dwords = %words(&around),
                            indices_computed = computed,
                            indices_distinct = distinct,
                            "painter-index-bytes: the four dwords the module's one storage binding returns at the index it computes, and the sixteen dwords around the SRV it was given"
                        );
                    }
                    // The two terms of `C · I` on one line, for the draw that reads the window: the
                    // index the module would form from the push block, the address that index resolves to
                    // against the window base, the sixteen bytes there, and the vertex colour the title's
                    // own vertex buffer carries, with any constant buffer the list bound.
                    {
                        static TERM_LINES: AtomicU64 = AtomicU64::new(0);
                        if TERM_LINES.fetch_add(1, Ordering::Relaxed) < 12 {
                            let base = self
                                .windows
                                .get(&DATA_BINDING)
                                .map(|window| window.page)
                                .unwrap_or(0);
                            let (block, pushed) = pushed_block();
                            let dword = |at: usize| {
                                u32::from_le_bytes([
                                    block[at * 4],
                                    block[at * 4 + 1],
                                    block[at * 4 + 2],
                                    block[at * 4 + 3],
                                ])
                            };
                            let candidates: Vec<u32> = (0..4).map(|at| dword(at)).collect();
                            let mut at_index = [[0u8; 16]; 4];
                            let mut offsets = [0u64; 4];
                            for (slot, candidate) in candidates.iter().enumerate() {
                                let offset = u64::from(*candidate).wrapping_mul(4);
                                offsets[slot] = offset;
                                unsafe { self.window_bytes(device, offset, &mut at_index[slot]) };
                            }
                            let words = |bytes: &[u8]| {
                                bytes
                                    .chunks_exact(4)
                                    .map(|word| {
                                        format!("{:08x}", u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                                    })
                                    .collect::<Vec<_>>()
                                    .join(",")
                            };
                            let colours = scope
                                .first()
                                .map(|(_, address, size, stride)| {
                                    let stride = (*stride as usize).max(1);
                                    let span = stride.saturating_mul(3).min(*size as usize);
                                    let mut bytes = vec![0u8; span];
                                    if span == 0 || !read(*address, &mut bytes) {
                                        return "unreadable".to_string();
                                    }
                                    bytes
                                        .chunks_exact(stride)
                                        .map(|vertex| {
                                            if vertex.len() >= 16 {
                                                format!("{:02x}{:02x}{:02x}{:02x}", vertex[12], vertex[13], vertex[14], vertex[15])
                                            } else {
                                                "short".to_string()
                                            }
                                        })
                                        .collect::<Vec<_>>()
                                        .join(",")
                                })
                                .unwrap_or_else(|| "no-buffer".to_string());
                            let mut colour_buffer = [0u8; 32];
                            let colour_readable = root_cbv
                                .filter(|cbv| *cbv != 0)
                                .map(|cbv| read(cbv, &mut colour_buffer))
                                .unwrap_or(false);
                            tracing::warn!(
                                state = format_args!("0x{key:x}"),
                                block = if pushed == 0 { "console (nothing pushed yet)" } else { "pushed" },
                                pushes = pushed,
                                window_base = format_args!("0x{base:x}"),
                                bias = format_args!("0x{bias:016x}"),
                                index_candidates = %candidates.iter().map(|c| format!("{c:08x}")).collect::<Vec<_>>().join(","),
                                offsets = %offsets.iter().map(|o| format!("0x{o:x}")).collect::<Vec<_>>().join(","),
                                bytes_at_index = %at_index.iter().map(|b| words(b)).collect::<Vec<_>>().join(" | "),
                                vertex_colours = %colours,
                                cbv = root_cbv.map(|cbv| format!("0x{cbv:x}")).unwrap_or_else(|| "none".to_string()),
                                cbv_readable = colour_readable,
                                cbv_head = %words(&colour_buffer),
                                "painter-terms: the index the module forms, what it reads at that index, and the colour the vertex stage carries"
                            );
                        }
                    }
                    // The six dwords the shader's address chain and the title's writers share, from the block
                    // actually pushed and from the title's page at the same bias, beside the arena base the
                    // module forms and the guest addresses of both first dwords.
                    {
                        static CANARY_LINES: AtomicU64 = AtomicU64::new(0);
                        if CANARY_LINES.fetch_add(1, Ordering::Relaxed) < 12 {
                            let (pushed, pushes) = pushed_block();
                            let word_of = |bytes: &[u8; 160], at: usize| {
                                u32::from_le_bytes([bytes[at * 4], bytes[at * 4 + 1], bytes[at * 4 + 2], bytes[at * 4 + 3]])
                            };
                            let mut page_bytes = [0u8; 160];
                            let page = window_data_page();
                            let page_read = page != 0 && read(page, &mut page_bytes);
                            let six = |bytes: &[u8; 160]| {
                                [1usize, 2, 8, 9, 20, 21]
                                    .iter()
                                    .map(|at| format!("{:08x}", word_of(bytes, *at)))
                                    .collect::<Vec<_>>()
                                    .join(",")
                            };
                            let arena_base = (u64::from(word_of(&pushed, 2)) << 32) | u64::from(word_of(&pushed, 1));
                            let arena_offset = (u64::from(word_of(&pushed, 9)) << 32) | (u64::from(word_of(&pushed, 8)) & !3u64);
                            let record_byte = arena_base.wrapping_add(arena_offset);
                            let writers = console_window_page();
                            tracing::warn!(
                                state = format_args!("0x{key:x}"),
                                kind = made.kind,
                                push_constants = made.push_constants,
                                pushes,
                                pushed_pc1_2_8_9_20_21 = %six(&pushed),
                                page = format_args!("0x{page:x}"),
                                page_readable = page_read,
                                page_pc1_2_8_9_20_21 = if page_read { six(&page_bytes) } else { "unreadable".to_string() },
                                window_first_dword_va = format_args!("0x{page:x}"),
                                writers_page = writers.map(|entry| format!("0x{:x}", entry.page)).unwrap_or_else(|| "none".to_string()),
                                writers_minus_window = writers
                                    .map(|entry| format!("0x{:x}", entry.page.wrapping_sub(page)))
                                    .unwrap_or_else(|| "n-a".to_string()),
                                arena_base = format_args!("0x{arena_base:x}"),
                                arena_offset = format_args!("0x{arena_offset:x}"),
                                record_byte = format_args!("0x{record_byte:x}"),
                                record_index = format_args!("0x{:x}", record_byte.wrapping_shr(2)),
                                "canary: the six dwords the address chain and the writers share, the arena base the module forms, and both first-dword addresses"
                            );
                        }
                    }
                    // (2) The block this draw pushed, dwords 0..35, with the tail marked.
                    let block = pushed_block().0;
                    let word = |at: usize| {
                        u32::from_le_bytes([block[at * 4], block[at * 4 + 1], block[at * 4 + 2], block[at * 4 + 3]])
                    };
                    let zeroes: Vec<String> = (0..32).map(|at| format!("{:08x}", word(at))).collect();
                    let nonzero_user = (0..32).filter(|at| word(*at) != 0).count();
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        bytes = 144,
                        nonzero_user_dwords = nonzero_user,
                        d0_31 = %zeroes.join(","),
                        d32_33_window_offset = format_args!("{:08x},{:08x}", word(32), word(33)),
                        d34_35 = format_args!("{:08x},{:08x}", word(34), word(35)),
                        d38_39_base = format_args!("{:08x},{:08x}", word(38), word(39)),
                        base_reachable = "no: the module's PushConstant is {int32[32], int32, int32, int32, int32} at 0, 128, 132, 136, 140, and nothing at 152",
                        "painter-block: the console block this draw pushed, dwords 0..35, with the window offset and the unreachable base marked"
                    );
                }
                // (3) Every root-constant write, and in particular any that targets a list carrying a
                // pass that reads the console window alone.
                let total = ROOT_WRITE_COUNT.load(Ordering::Relaxed);
                let last = LAST_COUNT.swap(total, Ordering::Relaxed);
                let since = total.saturating_sub(last);
                if (frame_changed || since > 0) && CENSUS_LINES.fetch_add(1, Ordering::Relaxed) < 24 {
                    let (window_writes, seen, distinct) = match ROOT_WRITES.lock() {
                        Ok(held) => {
                            let window: Vec<&(u64, u32, u32, u32)> = held
                                .iter()
                                .filter(|(state, _, _, _)| *state == key || is_window_state(*state))
                                .collect();
                            let distinct: Vec<String> = window
                                .iter()
                                .take(16)
                                .map(|(_, slot, dest, value)| format!("slot{slot}/d{dest}=0x{value:08x}"))
                                .collect();
                            (window.len(), held.len(), distinct)
                        }
                        Err(_) => (0, 0, Vec::new()),
                    };
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        writes_total = total,
                        writes_since_last = since,
                        distinct_seen = seen,
                        for_window_only_lists = window_writes,
                        writes = if distinct.is_empty() {
                            "none: no ROOT_32, ROOT_32S or ROOT_CBV write has targeted a list carrying this state so far in this run".to_string()
                        } else {
                            distinct.join(",")
                        },
                        "painter-root-writes: every root-constant write in this frame, and whether one targets a list carrying a pass that reads the console window alone"
                    );
                }
            }
            {
                // `painter`: the state that draws into this target, and every resource it samples,
                // in the executor's own terms. A black target whose painter samples one texture is
                // a chain of resources, and each link can be read with `summary_of`.
                static PAINTERS: std::sync::Mutex<Vec<(u64, u64)>> =
                    std::sync::Mutex::new(Vec::new());
                let mut seen = PAINTERS.lock().expect("the painter lock");
                if !seen.contains(&(resource, key)) && seen.len() < 8 {
                    seen.push((resource, key));
                    drop(seen);
                    let sampled: Vec<String> = made
                        .sampled
                        .iter()
                        .map(|(set, binding, named, kind)| {
                            let shape = resources
                                .get(named)
                                .or_else(|| by_address(resources, *named))
                                .map(|entry| {
                                    format!(
                                        "dim={} extent={}x{}x{} format={}",
                                        entry.dimension(),
                                        entry.width(),
                                        entry.height(),
                                        entry.depth_or_array(),
                                        entry.format()
                                    )
                                })
                                .unwrap_or_else(|| "unknown".to_owned());
                            format!("s{set}/b{binding}:0x{named:x}:{kind:?}:{shape}")
                        })
                        .collect();
                    // The three values behind a wrapped console base, printed apart so a
                    // subtraction and a complement are distinguishable: the guest address the
                    // constants carry, the offset the window is computed with, and the base the
                    // shader is actually handed. Beside them, where the window's first bytes land
                    // and whether they are readable, and the vertex buffer with the resource it
                    // falls inside.
                    let block = self.console.block();
                    let word = |at: usize| {
                        u32::from_le_bytes([
                            block[at * 4],
                            block[at * 4 + 1],
                            block[at * 4 + 2],
                            block[at * 4 + 3],
                        ])
                    };
                    let block_base = u64::from(word(38)) | (u64::from(word(39)) << 32);
                    let mut probe = [0u8; 16];
                    let readable = block_base != 0 && read(block_base, &mut probe);
                    let zeros = !probe.iter().any(|byte| *byte != 0);
                    let (vb, vb_size, vb_stride) = scope
                        .first()
                        .map(|(_, address, size, stride)| (*address, *size, *stride))
                        .unwrap_or((0, 0, 0));
                    let in_resource = containing_id(resources, vb).map(|(id, _)| id).unwrap_or(0);
                    tracing::warn!(
                        target = format_args!("0x{resource:x}"),
                        state = format_args!("0x{key:x}"),
                        pushes = made.push_constants,
                        sampled = %sampled.join(","),
                        "painter: the state that draws into this target, and what it samples"
                    );
                    // The vertex stream as the pipeline will read it: each of the first three
                    // vertices' dwords at the stride the list bound, with the element map above.
                    // A position and a colour that arrive swapped show here and nowhere else
                    // until the pixels do.
                    if let Some((_, address, size, stride)) = scope.first().copied() {
                        let stride = if stride == 0 { 24 } else { stride };
                        let mut vertices: Vec<String> = Vec::new();
                        for index in 0..3u64 {
                            let at = address + index * stride;
                            if size != 0 && index * stride >= size {
                                break;
                            }
                            let mut raw = [0u8; 32];
                            let want = (stride as usize).min(raw.len());
                            if !read(at, &mut raw[..want]) {
                                break;
                            }
                            let dwords: Vec<String> = raw[..want]
                                .chunks_exact(4)
                                .map(|word| {
                                    format!(
                                        "{:08x}",
                                        u32::from_le_bytes(word.try_into().expect("four bytes"))
                                    )
                                })
                                .collect();
                            vertices.push(format!("v{index}@0x{at:x}:{}", dwords.join(",")));
                        }
                        tracing::warn!(
                            state = format_args!("0x{key:x}"),
                            inputs = %made.input_map.join(" "),
                            stride,
                            vertices = %vertices.join(" | "),
                            "painter-input: the element map this pipeline was built with, and the first vertices as it reads them"
                        );
                    }
                    // The push block exactly as it is sent, and the list's own root writes: a base
                    // that was never written and a base that was written and dropped read
                    // identically in the offset and differently in these two.
                    let sent: Vec<String> = block
                        .chunks_exact(4)
                        .take(40)
                        .map(|word| format!("{:08x}", u32::from_le_bytes(word.try_into().expect("four"))))
                        .collect();
                    let writes: Vec<String> = root_writes
                        .iter()
                        .map(|(slot, dest, value)| format!("slot{slot}/d{dest}=0x{value:08x}"))
                        .collect();
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        root_writes = %writes.join(","),
                        push_block = %sent.join(","),
                        "painter-constants: the push block as sent, and every root write this list made"
                    );
                    // What the fragment would compute from, and what the table actually names: the constant
                    // buffer behind a descriptor slot, its first dwords in the title's own memory, and the
                    // window's bytes at the page and at the offset the whole-page scan found data at.
                    {
                        static TERMS: AtomicU64 = AtomicU64::new(0);
                        if TERMS.fetch_add(1, Ordering::Relaxed) < 6 {
                            let mut slots: Vec<String> = Vec::new();
                            let mut cvb_found = 0u64;
                            if let Some(table_address) = table {
                                for slot in 0..8u64 {
                                    let at = table_address + slot * 32;
                                    let mut buf = [0u8; 32];
                                    if !read(at, &mut buf) {
                                        slots.push(format!("s{slot}:unreadable"));
                                        continue;
                                    }
                                    let value = u64::from_le_bytes(buf[0..8].try_into().expect("eight bytes"));
                                    let looks = value >= 0x1_0000 && value < 0x8000_0000_0000 && value & 0xf == 0;
                                    slots.push(format!("s{slot}:0x{value:x}{}", if looks { "*" } else { "" }));
                                    if looks && cvb_found == 0 {
                                        cvb_found = value;
                                    }
                                }
                            }
                            let mut cbv_dwords: Vec<String> = Vec::new();
                            if cvb_found != 0 {
                                let mut buf = [0u8; 32];
                                if read(cvb_found, &mut buf) {
                                    for at in 0..8usize {
                                        cbv_dwords.push(format!(
                                            "{:08x}",
                                            u32::from_le_bytes(buf[at * 4..at * 4 + 4].try_into().expect("four"))
                                        ));
                                    }
                                } else {
                                    cbv_dwords.push("unreadable".to_owned());
                                }
                                note_pc_cbv(cvb_found);
                            }
                            let window = self
                                .windows()
                                .find(|(binding, _, _)| *binding == DATA_BINDING)
                                .map(|(_, page, _)| page)
                                .unwrap_or(0);
                            let mut window_dwords: Vec<String> = Vec::new();
                            let mut tail_dwords: Vec<String> = Vec::new();
                            if window != 0 {
                                let mut buf = [0u8; 32];
                                if read(window, &mut buf) {
                                    for at in 0..8usize {
                                        window_dwords.push(format!(
                                            "{:08x}",
                                            u32::from_le_bytes(buf[at * 4..at * 4 + 4].try_into().expect("four"))
                                        ));
                                    }
                                }
                                let mut buf = [0u8; 32];
                                if read(window + 0x1fff0, &mut buf) {
                                    for at in 0..8usize {
                                        tail_dwords.push(format!(
                                            "{:08x}",
                                            u32::from_le_bytes(buf[at * 4..at * 4 + 4].try_into().expect("four"))
                                        ));
                                    }
                                }
                            }
                            tracing::warn!(
                                state = format_args!("0x{key:x}"),
                                table = format_args!("0x{:x}", table.unwrap_or(0)),
                                slots = %slots.join(","),
                                cbv = format_args!("0x{cvb_found:x}"),
                                cbv_dwords = %cbv_dwords.join(","),
                                window = format_args!("0x{window:x}"),
                                window_dwords = %window_dwords.join(","),
                                window_tail = %tail_dwords.join(","),
                                "painter-terms: the constant buffer the table names and the window's own bytes"
                            );
                        }
                    }
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        root_cbv = format_args!("0x{:x}", root_cbv.unwrap_or(0)),
                        table = format_args!("0x{:x}", table.unwrap_or(0)),
                        root_srv = format_args!("0x{:x}", root_srv.unwrap_or(0)),
                        window_offset = format_args!("0x{:016x}", self.console.window_offset),
                        guest_base = format_args!("0x{:016x}", word_base(self.console.user_data)),
                        block_base = format_args!("0x{:016x}", block_base),
                        block_readable = readable,
                        block_all_zero = zeros,
                        vertex_buffer = format_args!("0x{vb:x}"),
                        vertex_bytes = vb_size,
                        vertex_stride = vb_stride,
                        vertex_in_resource = format_args!("0x{in_resource:x}"),
                        "painter-window: the three values that make a console base, and the vertex stream beside them"
                    );
                    // Which source produced the window's bias, with the address every candidate offered.
                    // The bias is `0 - page`, arithmetic with a known answer, so the source is printed
                    // beside the value: the same shape of number arrives from the compositor's sampled
                    // texture, from the walk, and from this pass's own root SRV, and only one of them is
                    // memory this pass reads.
                    let (window_page, window_bias) = self
                        .windows()
                        .find(|(binding, _, _)| *binding == DATA_BINDING)
                        .map(|(_, page, bias)| (page, bias))
                        .unwrap_or((0, 0));
                    let (source, input) = window_choice().unwrap_or(("unrecorded", 0));
                    let srv_here = root_srv.unwrap_or(0);
                    let srv_page_here = srv_here & !0xFFFFu64;
                    let candidates = format!(
                        "root-cbv=0x{:x}{},root-srv=0x{:x}(page 0x{:x}),table=0x{:x},window-page=0x{:x}",
                        root_cbv.unwrap_or(0),
                        if root_cbv.is_none() { "(unset)" } else { "" },
                        srv_here,
                        srv_page_here,
                        table.unwrap_or(0),
                        window_page,
                    );
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        source,
                        input = format_args!("0x{input:x}"),
                        window_page = format_args!("0x{window_page:x}"),
                        window_bias = format_args!("0x{window_bias:016x}"),
                        console_bias = format_args!("0x{:016x}", self.console.window_offset),
                        d32_39 = %[32usize, 33, 34, 35, 36, 37, 38, 39]
                            .iter()
                            .map(|at| format!("{:08x}", word(*at)))
                            .collect::<Vec<_>>()
                            .join(","),
                        candidates = %candidates,
                        "painter-bias: the source that chose the console window's page, the address it offered, and the block that follows"
                    );
                    // The pass's own data path, once its signature is known to declare no constants
                    // and no table: a root signature that names a single root SRV hands the shader
                    // one address, and the resource that address falls inside is the whole chain.
                    // Read at that address as the guest holds it, and collected so the frame's
                    // readback loop asks the GPU the same question with `summary_of`/`summary_uploaded`.
                    let srv = root_srv.unwrap_or(0);
                    let srv_resource = if srv != 0 {
                        containing_id(resources, srv).map(|(id, _)| id).unwrap_or(0)
                    } else {
                        0
                    };
                    let mut srv_head = [0u8; 32];
                    let srv_readable = srv != 0 && read(srv, &mut srv_head);
                    let srv_nonzero = if srv_readable {
                        srv_head.iter().filter(|byte| **byte != 0).count()
                    } else {
                        0
                    };
                    if srv_resource != 0 {
                        if let Ok(mut held) = PAINTER_SRV.lock() {
                            if !held.contains(&srv_resource) && held.len() < 4 {
                                held.push(srv_resource);
                            }
                        }
                    }
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        root_srv = format_args!("0x{srv:x}"),
                        srv_resource = format_args!("0x{srv_resource:x}"),
                        srv_readable = srv_readable,
                        srv_nonzero = srv_nonzero,
                        srv_head = %srv_head
                            .iter()
                            .map(|byte| format!("{byte:02x}"))
                            .collect::<Vec<_>>()
                            .join(""),
                        "painter-srv: the root SRV this pass's signature names, and the resource it lands in"
                    );
                }
            }
            // `VICTORY_DRAW_ORDER=1`: who draws into this target, in the order the frame issues it —
            // sequence, state, topology, count, instances, indexed, viewports, scissors and the clear
            // that preceded it. One frame's worth per target, bounded, so a later reader can say which
            // draw painted and which covered it.
            if draw_order_switch() {
                static ORDER: AtomicU64 = AtomicU64::new(0);
                static SEQUENCE: std::sync::Mutex<Vec<(u64, u32)>> = std::sync::Mutex::new(Vec::new());
                let order = match SEQUENCE.lock() {
                    Ok(mut seen) => {
                        let slot = seen.iter_mut().find(|(target, _)| *target == resource);
                        match slot {
                            Some((_, count)) => {
                                *count += 1;
                                Some(*count)
                            }
                            None => {
                                if seen.len() < 8 {
                                    seen.push((resource, 1));
                                    Some(1)
                                } else {
                                    None
                                }
                            }
                        }
                    }
                    Err(_) => None,
                };
                if let Some(order) = order
                    && ORDER.fetch_add(1, Ordering::Relaxed) < 96
                {
                    let viewports: Vec<String> = pending
                        .recorded
                        .viewports
                        .iter()
                        .take(2)
                        .map(|v| format!("{:.0},{:.0} {:.0}x{:.0}", v.x, v.y, v.width, v.height))
                        .collect();
                    let scissors: Vec<String> = pending
                        .recorded
                        .scissors
                        .iter()
                        .take(2)
                        .map(|s| format!("{},{},{}x{}", s.0, s.1, s.2, s.3))
                        .collect();
                    tracing::warn!(
                        target = format_args!("0x{resource:x}"),
                        order,
                        state = format_args!("0x{key:x}"),
                        topology = pending.recorded.topology.unwrap_or(u32::MAX),
                        count = pending.parameters[0],
                        instances = pending.parameters[1],
                        indexed = pending.indexed,
                        vertex_buffer = !scope.is_empty(),
                        fullscreen = !made.input,
                        viewport = if viewports.is_empty() { "not recorded".to_string() } else { viewports.join(" | ") },
                        scissor = if scissors.is_empty() { "not recorded".to_string() } else { scissors.join(" | ") },
                        clear_before = if clear.is_some() { "yes" } else { "no" },
                        "draw-order: one draw into this target, in the order the frame issued it"
                    );
                }
            }
            // `VICTORY_DRAW_ORDER=1`, per draw: the target this draw actually binds, with the state
            // handle and the vertex count beside it. The once-per-bind line cannot settle which
            // resource a draw lands in; this one names it per draw.
            if draw_order_switch() {
                static RTV_LINES: AtomicU64 = AtomicU64::new(0);
                static RTV_SEEN: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());
                let fresh = match RTV_SEEN.lock() {
                    Ok(mut seen) => {
                        let pair = (resource, key);
                        if seen.contains(&pair) {
                            None
                        } else {
                            let total = seen.len();
                            if total < 32 {
                                seen.push(pair);
                            }
                            Some(total + 1)
                        }
                    }
                    Err(_) => None,
                };
                if let Some(seen) = fresh
                    && RTV_LINES.fetch_add(1, Ordering::Relaxed) < 32
                {
                    tracing::warn!(
                        target = format_args!("0x{resource:x}"),
                        state = format_args!("0x{key:x}"),
                        count = pending.parameters[0],
                        instances = pending.parameters[1],
                        indexed = pending.indexed,
                        distinct_pairs = seen,
                        extent = %format!("{}x{}", extent.width, extent.height),
                        "rtv-draw: the resource this draw binds as its target, with the state and the vertex count"
                    );
                }
            }
            // `VICTORY_DRAW_ORDER=1`: the vertex stream as the draw binds it — the first 64 bytes at
            // the address the list bound, with the resource's base and size from the record, so "the
            // title's data is zeros" and "we bound the wrong memory" are told apart.
            if draw_order_switch()
                && let Some((_, address, size, stride)) = scope.first().copied()
            {
                static STREAM_LINES: AtomicU64 = AtomicU64::new(0);
                if STREAM_LINES.fetch_add(1, Ordering::Relaxed) < 8 {
                    let mut head = [0u8; 64];
                    let readable = read(address, &mut head);
                    let (base, bytes) = containing_id(resources, address)
                        .map(|(_, entry)| (entry.address, entry.bytes))
                        .unwrap_or((0, 0));
                    let dwords = head
                        .chunks_exact(4)
                        .map(|word| format!("{:08x}", u32::from_le_bytes([word[0], word[1], word[2], word[3]])))
                        .collect::<Vec<_>>()
                        .join(",");
                    tracing::warn!(
                        target = format_args!("0x{resource:x}"),
                        state = format_args!("0x{key:x}"),
                        address = format_args!("0x{address:x}"),
                        size,
                        stride,
                        readable,
                        resource_base = format_args!("0x{base:x}"),
                        resource_bytes = bytes,
                        first_64 = %dwords,
                        "vertex-stream: the first 64 bytes at the address this draw binds, and the resource the record puts them in"
                    );
                }
            }
            // `VICTORY_SKIP_FULLSCREEN=1`: the subtraction that separates "the vertex-fed draws paint
            // and a fullscreen fill covers them" from "nothing paints": the fullscreen passes' draws are
            // dropped, and the frame's one readback of this target then answers it without a second
            // readback inside the frame.
            if skip_fullscreen_switch() && !made.input {
                static SKIPPED: AtomicU64 = AtomicU64::new(0);
                let seen = SKIPPED.fetch_add(1, Ordering::Relaxed);
                if seen < 4 || seen % 512 == 0 {
                    tracing::warn!(
                        target = format_args!("0x{resource:x}"),
                        state = format_args!("0x{key:x}"),
                        skipped = seen + 1,
                        "draw-skip: a draw by a pass with no vertex input is dropped, so what the vertex-fed draws paint can be read back"
                    );
                }
                report.drawn(white).dropped += 1;
                continue;
            }
            // `VICTORY_DRAW_COVER=1`: the query opens immediately before the draw and closes
            // immediately after it, inside its own pass, so the count is this draw's samples
            // and not its neighbours'.
            let cover_query = if draw_cover() {
                Self::cover_take(self.frames, key).filter(|_| self.cover_pool.is_some())
            } else {
                None
            };
            if let (Some(pool), Some(query)) = (self.cover_pool, cover_query) {
                unsafe {
                    device.cmd_begin_query(self.command, pool, query, vk::QueryControlFlags::empty());
                }
            }
            unsafe {
                match index {
                    Some((address, length, format)) => {
                        let buffer = self.uploaded[&(address, length)];
                        let kind = if format == INDEX_UINT32 {
                            vk::IndexType::UINT32
                        } else {
                            vk::IndexType::UINT16
                        };
                        device.cmd_bind_index_buffer(self.command, buffer, 0, kind);
                        device.cmd_draw_indexed(
                            self.command,
                            pending.parameters[0] as u32,
                            pending.parameters[1].max(1) as u32,
                            pending.parameters[2] as u32,
                            pending.parameters[3] as i32,
                            0,
                        );
                    }
                    None => {
                        device.cmd_draw(
                            self.command,
                            pending.parameters[0] as u32,
                            pending.parameters[1].max(1) as u32,
                            pending.parameters[2] as u32,
                            0,
                        );
                    }
                }
            }
            let cover_entry = if let (Some(pool), Some(query)) = (self.cover_pool, cover_query) {
                unsafe {
                    device.cmd_end_query(self.command, pool, query);
                }
                Some(CoverPending {
                    draw: report.draws,
                    query,
                    state: key,
                    target: resource,
                    presented: self.present_watch == Some(resource),
                    topology: made.topology,
                    write_mask: made.write_mask.clone(),
                    title: pending.recorded.viewports.first().copied(),
                    extent: draw_extent,
                })
            } else {
                None
            };
            // What the draws that paint this target sample, and the state of each of those
            // resources here: an image that exists and was never written is a different fact from
            // an image that was never made, and the log should not leave that to be guessed.
            if !made.sampled.is_empty() {
                static SAID_SAMPLES: AtomicU64 = AtomicU64::new(0);
                if SAID_SAMPLES.fetch_add(1, Ordering::Relaxed) < 8 {
                    let notes: Vec<String> = made
                        .sampled
                        .iter()
                        .take(6)
                        .map(|(set, binding, sampled, _)| {
                            let image = if self.targets.contains_key(sampled) { "yes" } else { "no" };
                            let (uploads, bytes) = self
                                .resources_gpu
                                .get(sampled)
                                .map(|entry| (entry.uploads, entry.bytes))
                                .unwrap_or((0, 0));
                            let carried = carried_target(*sampled);
                            format!(
                                "s{set}/b{binding}:0x{sampled:x}:image={image}:uploads={uploads}:bytes={bytes}:ever_list_target={carried}"
                            )
                        })
                        .collect();
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        target = format_args!("0x{resource:x}"),
                        sampled = %notes.join(","),
                        "sample-census: what a draw painting this target samples, and what it holds"
                    );
                }
            }
            // The bindings this draw actually reads, captured where they are in hand: `made.sampled` is the
            // pipeline's own list, so this needs neither a mapped format nor an armed walk. A state that
            // samples nothing says so here, which is itself the answer a window cannot give.
            {
                static ATTEMPTS: AtomicU64 = AtomicU64::new(0);
                let seen = ATTEMPTS.fetch_add(1, Ordering::Relaxed);
                if seen < 4 {
                    let first = made
                        .sampled
                        .first()
                        .map(|(_, _, sampled, _)| format!("0x{sampled:x}"))
                        .unwrap_or_else(|| "none".to_string());
                    let entry = made
                        .sampled
                        .first()
                        .and_then(|(_, _, sampled, _)| resources.get(sampled))
                        .map(|entry| format!("0x{:x}/{}", entry.address, entry.bytes))
                        .unwrap_or_else(|| "no-entry".to_string());
                    tracing::warn!(
                        sampled = made.sampled.len(),
                        first = %first,
                        entry = %entry,
                        state = format_args!("0x{key:x}"),
                        "window-capture: the bindings this draw reads, and the first one's host range"
                    );
                }
                if let Some((_, _, sampled, _)) = made.sampled.first()
                    && let Some(entry) = resources.get(sampled)
                    && entry.address != 0
                {
                    note_texel_resource(entry.address, entry.bytes.max(4));
                }
            }
            // What the presented target samples this frame: the question "does the image this
            // draw painted ever reach the screen" is answered from the bindings of the passes
            // that paint the presented target, not from this draw's own.
            let cover_sampled: Vec<u64> = if draw_cover() && self.present_watch == Some(resource) {
                made.sampled.iter().map(|(_, _, sampled, _)| *sampled).collect()
            } else {
                Vec::new()
            };
            if let Some((pass, pipeline, ..)) = probe_draw {
                static SEEN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
                let fresh = {
                    let mut seen = SEEN.lock().expect("the override budget");
                    if seen.contains(&key) || seen.len() >= 16 {
                        false
                    } else {
                        seen.push(key);
                        true
                    }
                };
                if fresh {
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        target = format_args!("0x{resource:x}"),
                        pass = format_args!("0x{:x}", vk::Handle::as_raw(pass)),
                        pipeline = format_args!("0x{:x}", vk::Handle::as_raw(pipeline)),
                        count = pending.parameters[0],
                        indexed = pending.indexed,
                        "pipeline-override: this draw ran through our own probe pass and pipeline into its own target"
                    );
                }
            }
            if pending.parameters[0] == 0 || (pending.indexed && index.is_none()) {
                // A GPU accepts this and draws nothing. Counted apart: a draw that
                // ran and a draw that covered no pixels are different answers.
                report.refusals.zero_count += 1;
                report.drawn(white).zero_count += 1;
            }
            report.draws += 1;
            report.drawn(white).issued += 1;
            note_issued_draw();
            // Marked for a split readback: the submit and the read happen at the top
            // of the next iteration, where nothing borrows `self` for a draw.
            if SPLIT_LEFT.load(Ordering::Relaxed) > 0 {
                SPLIT_READY.store(true, Ordering::Relaxed);
            }
            match self.batch_states.iter_mut().find(|(state, _)| *state == key) {
                Some((_, count)) => *count += 1,
                None => self.batch_states.push((key, 1)),
            }
            if self.present_watch == Some(resource)
                && std::env::var("VICTORY_PRESENT_DRAW").ok().as_deref() == Some("1")
            {
                static NAMED: AtomicU64 = AtomicU64::new(0);
                if NAMED.fetch_add(1, Ordering::Relaxed) < 24 {
                    // The first three vertices the state's own vertex stage fetches, read
                    // from the texel buffer it is bound to: for a pass-through shader these
                    // *are* the clip positions, and a set of them inside [-w, w] is a
                    // triangle that covers something.
                    let positions = self
                        .pipelines
                        .get(&key)
                        .map(|built| {
                            built
                                .sampled
                                .iter()
                                .find(|(_, _, _, kind)| {
                                    *kind == vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                                })
                                .and_then(|(_, _, texels, _)| resources.get(texels))
                                .filter(|entry| entry.address != 0 && entry.bytes >= 48)
                                .map(|entry| {
                                    let floats = unsafe {
                                        std::slice::from_raw_parts(
                                            entry.address as *const f32,
                                            12,
                                        )
                                    };
                                    (0..3)
                                        .map(|vertex| {
                                            format!(
                                                "({:.3},{:.3},{:.3},{:.3})",
                                                floats[vertex * 4],
                                                floats[vertex * 4 + 1],
                                                floats[vertex * 4 + 2],
                                                floats[vertex * 4 + 3]
                                            )
                                        })
                                        .collect::<Vec<_>>()
                                        .join(" ")
                                })
                        })
                        .flatten()
                        .unwrap_or_else(|| "none".to_owned());
                    tracing::warn!(
                        "present-draw: state=0x{key:x} module={} kind={} count={} instances={} indexed={} stand_in={} depth_test={} depth_write={} depth_attachment={} blend={} write_mask={} cull_mode={} fill_mode={} front_face={} depth_range=0..1 viewport={:.0},{:.0} {:.0}x{:.0} scissor={}x{}@{},{} decoded_fill={} formats={:?} depth_clip={} input={} constructed={} positions[3]={positions}",
                        made.module_source,
                        made.kind,
                        pending.parameters[0],
                        pending.parameters[1],
                        pending.indexed,
                        made.stand_in,
                        made.depth_test,
                        made.depth_write,
                        made.depth_attachment,
                        made.blend,
                        made.write_mask,
                        made.cull_mode,
                        made.fill_mode,
                        made.front_face,
                        draw_viewport.x,
                        draw_viewport.y,
                        draw_viewport.width,
                        draw_viewport.height,
                        draw_area.extent.width,
                        draw_area.extent.height,
                        draw_area.offset.x,
                        draw_area.offset.y,
                        made.fill.is_some(),
                        made.formats,
                        made.depth_clip,
                        made.input,
                        self.constructed.contains(&key)
                    );
                }
            }
            // The query's bookkeeping is recorded here, after the last read of the pipeline
            // this draw runs under: the draw body borrows `self.pipelines` immutably, so
            // nothing before this point may touch `&mut self`.
            if let Some(entry) = cover_entry {
                self.cover_pending.push(entry);
            }
            for sampled in cover_sampled {
                if !self.cover_sampled.contains(&sampled) {
                    self.cover_sampled.push(sampled);
                }
            }
            last_draw_target = Some(resource);
            ops_here.push((resource, "draw", key, None));
            *self.state_draws.entry(key).or_default() += 1;
            // One line per real draw into a target: every fact that can make a draw write
            // nothing, printed beside the draw that wrote nothing. A stand-in paints, so it
            // is not the thing to explain; a fill becomes a clear, so it is not a draw here.
            if !made.stand_in && made.fill.is_none() && !made.wrapper_shaped {
                // One line per distinct shape, not per draw: the first draw of each
                // (state, count, indexed) triple, so a state that draws thousands of
                // times cannot spend a budget the other states need.
                static INPUTS: std::sync::Mutex<Vec<(u64, u64, bool)>> = std::sync::Mutex::new(Vec::new());
                let fresh = {
                    let mut seen = INPUTS.lock().expect("the draw-input budget");
                    let triple = (key, u64::from(pending.parameters[0]), pending.indexed);
                    if seen.contains(&triple) || seen.len() >= 48 {
                        false
                    } else {
                        seen.push(triple);
                        true
                    }
                };
                if fresh {
                    let slot0 = scope.first().copied();
                    let stride = slot0.map(|(_, _, _, stride)| stride).unwrap_or(0);
                    let want = ((stride.max(4) as usize) * 8).min(256);
                    let mut bytes = [0u8; 256];
                    let readable = slot0.is_some_and(|(_, address, size, _)| {
                        size >= want as u64 && read(address, &mut bytes[..want])
                    });
                    let census = vertex_census(&bytes[..want], readable);
                    tracing::info!(
                        "draw-input: target=0x{resource:x} state=0x{key:x} module={} count={} instances={} \
                         indexed={} index_count={} views={} slot0={:?} input={} census={census} \
                         viewport=0,{} {}x-{} scissor=0,0 {}x{} extent={}x{} depth_clip={}",
                        made.module_source,
                        pending.parameters[0],
                        pending.parameters[1],
                        pending.indexed,
                        index.map(|(_, length, _)| length).unwrap_or(0),
                        scope.len(),
                        slot0.map(|(slot, address, size, stride)| format!("{slot}:0x{address:x}+{size}s{stride}")),
                        made.input_shape,
                        extent.height,
                        extent.width,
                        extent.height,
                        extent.width,
                        extent.height,
                        extent.width,
                        extent.height,
                        made.depth_clip
                    );
                }
            }
            if scope.is_empty()
                && !pending.indexed
                && pending.parameters[0] == 3
                && let Some(source) = self
                    .pipelines
                    .get(&key)
                    .and_then(|built| built.sampled.first())
                    .map(|(_, _, resource, _)| *resource)
            {
                self.composite_source.entry(resource).or_insert(source);
            }
            if resolve_prints() {
                if let Some(entry) = resources.get(&resource) {
                    if self.described.len() < 64 && self.described.insert(resource) {
                        tracing::info!(
                            "resource-info: resource=0x{resource:x} {}",
                            describe_resource(entry)
                        );
                    }
                }
                if self.rtv_named.len() < 16 && !self.rtv_named.contains_key(&(resource, key)) {
                    self.rtv_named.insert((resource, key), true);
                    tracing::info!(
                        "rtv-bind: resource=0x{resource:x} state=0x{key:x} draw={}",
                        self.draws_by_target.get(&resource).copied().unwrap_or(0) + 1
                    );
                }
                if let Some(built) = self.pipelines.get(&key) {
                    // Every sampled binding of the state, not just the first: the
                    // compositor's source is whichever slot its module reads, and the
                    // first slot is the title's own texture as often as not.
                    for (_, binding, sampled, _) in built.sampled.iter() {
                        // Recorded every batch and outside the print's dedup: the print
                        // happens once per resource, the binding happens every batch, and
                        // a set cleared with the batch would be empty when it is read.
                        let full = self.full_extent(resources.get(sampled));
                        if full && !self.sampled_full.contains(sampled) && self.sampled_full.len() < 8
                        {
                            self.sampled_full.push(*sampled);
                        }
                        if self.srv_named.len() >= 16
                            || self.srv_named.contains_key(&(*sampled, key))
                        {
                            continue;
                        }
                        self.srv_named.insert((*sampled, key), true);
                        if let Some(entry) = resources.get(sampled) {
                            if self.described.len() < 64 && self.described.insert(*sampled) {
                                tracing::info!(
                                    "resource-info: resource=0x{sampled:x} {}",
                                    describe_resource(entry)
                                );
                            }
                        }
                        tracing::info!(
                            "srv-bind: resource=0x{sampled:x} state=0x{key:x} slot={binding} full_extent={}",
                            if full { "yes" } else { "no" }
                        );
                    }
                }
                let triangle = scope.is_empty() && !pending.indexed && pending.parameters[0] == 3;
                let entry = self.order.entry(resource).or_insert((key, key, 0, false));
                entry.1 = key;
                entry.2 += 1;
                entry.3 = triangle;
            }
            {
                let recent = self.recent.entry(resource).or_default();
                recent.push_back(key);
                while recent.len() > 3 {
                    recent.pop_front();
                }
            }
        }
        unsafe {
            if open.is_some() {
                device.cmd_end_render_pass(self.command);
            }
        }
        // The binding this list leaves behind is the binding the next one starts from.
        self.bindings_vertex = vertex_views.clone();
        self.bindings_index = index_buffer;
        // What the target is left holding when this list is done: the clear runs
        // before the draws, so a list that issued one leaves a draw on top, and a
        // list that issued none leaves the clear. A frame's targets end whatever
        // the last list to touch them left.
        // What the display will sample from this target when the batch ends: draws
        // leave a draw, a clear that ran names its source, and a held clear leaves the
        // target as it was while the hold is recorded beside it.
        if report.draws > 0 {
            self.tail.insert(resource, Tail::Draw);
        } else if let Some(source) = ran_clear {
            self.tail.insert(resource, source);
        }
        if let Some(colour) = wrapper_colour {
            deferred_here = true;
            clear_used = Some(colour);
        }
        if deferred_here {
            self.held_clears.insert(resource);
        }
        self.touch.insert(
            resource,
            Touch {
                at_list: self.batch_lists + 1,
                of_lists: self.batch_entries,
                branch: if wrapper_colour.is_some() {
                    "wrapper"
                } else {
                    match ran_clear {
                        Some(Tail::Title) => "title",
                        Some(Tail::FirstTouch) => "first-touch",
                        Some(Tail::Forced) => "forced",
                        Some(Tail::Draw) | None => "none",
                    }
                },
                colour: clear_used.unwrap_or([0.0; 4]),
                deferred: deferred_here,
                draws_in_list: report.draws,
                draws_before,
                commands: list.len() as u32,
                refused: if report.refusals.no_pipeline > 0 {
                    "no_pipeline"
                } else if report.refusals.no_state > 0 {
                    "no_state"
                } else if report.refusals.zero_count > 0 {
                    "zero_count"
                } else {
                    "0"
                },
            },
        );
        *self.draws_by_target.entry(resource).or_default() += report.draws;
        *self.draws_run.entry(resource).or_default() += u64::from(report.draws);
        if report.draws > 0 {
            let state = bound.unwrap_or(0);
            *self
                .draws_by_state_target
                .entry((state, resource))
                .or_default() += report.draws;
            self.last_state_by_target.insert(resource, state);
            if let Some((door, rva)) = sites(state) {
                self.state_callsite.insert(state, (door, rva));
            }
        }

        // The layout transition belongs to the submission, not to the list: the
        // frame's lists share one command buffer and one queue submission, and a
        // target several lists filled is transitioned once.
        if !self.batched.iter().any(|(other, _)| *other == resource) {
            self.batched
                .push((resource, self.targets[&resource].image.image));
        }

        report.target = Some(view);
        self.batch_draws += report.draws;
        self.batch_lists += 1;
        for (resource, kind, state, colour) in ops_here {
            self.note_op(resource, kind, state, colour);
        }
        Ok(report)
    }

    /// What each target the last submitted batch recorded into is left holding:
    /// `true` when the last command on it was a draw, `false` when it was the clear.
    pub fn target_tail(&self) -> &HashMap<u64, Tail> {
        &self.submitted_tail
    }

    /// The extent of an image this host holds, when it holds one.
    pub fn target_extent(&self, resource: u64) -> Option<(u32, u32)> {
        self.targets
            .get(&resource)
            .map(|target| (target.extent.width, target.extent.height))
    }

    /// Per painting target, the resource its fullscreen triangle samples.
    pub fn composite_sources(&self) -> &HashMap<u64, u64> {
        &self.composite_source
    }

    /// `rt-check` on the texture the compositor samples, once a second: the same copy
    /// and count the target check makes, asked of the resource that feeds the screen, so
    /// "the draws into it produce nothing" and "our sampling loses it" are two lines.
    pub unsafe fn report_composite_source(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
    ) -> Result<()> {
        if !resolve_prints() {
            return Ok(());
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) % 60 != 0 {
            return Ok(());
        }
        let pairs: Vec<(u64, u64)> = self
            .composite_source
            .iter()
            .map(|(target, source)| (*target, *source))
            .collect();
        for (target, source) in pairs {
            let drawn = unsafe { self.summary_of(device, memory, source)? };
            let (summary, path) = match drawn {
                Some(summary) => (summary, "target"),
                None => match unsafe { self.summary_uploaded(device, memory, source)? } {
                    Some(summary) => (summary, "upload"),
                    None => continue,
                },
            };
            let top = summary
                .top
                .first()
                .map(|(rgba, count)| {
                    format!("#{:02x}{:02x}{:02x}{:02x}:{count}", rgba[0], rgba[1], rgba[2], rgba[3])
                })
                .unwrap_or_else(|| "none".to_owned());
            tracing::info!(
                "rt-check picked=rtv-source target=0x{target:x} resource=0x{source:x} path={path} extent={}x{}                  image_nonblack={} image_colours={} top={top}",
                summary.width,
                summary.height,
                summary.total.saturating_sub(summary.black),
                summary.top.len()
            );
        }
        Ok(())
    }

    /// How the draws into each target of this batch came in: first and last state, how
    /// many, and whether the last was a three-vertex triangle. Printed once a second
    /// while the resolution prints are on, so an overwrite is a fact and not a theory.
    pub fn report_draw_order(&self) {
        if !resolve_prints() {
            return;
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        let seen = SAID.fetch_add(1, Ordering::Relaxed);
        if seen % 60 != 0 {
            return;
        }
        for (resource, (first, last, count, triangle)) in &self.order {
            tracing::info!(
                "draw-order: target=0x{resource:x} count={count} first_state=0x{first:x} \
                 last_state=0x{last:x} last_draw_kind={}",
                if *triangle { "triangle" } else { "other" }
            );
        }
    }

    /// Per painting target, the resource its fullscreen sampling quad reads.
    pub fn recent_states(&self, resource: u64) -> Vec<u64> {
        self.recent
            .get(&resource)
            .map(|states| states.iter().copied().collect())
            .unwrap_or_default()
    }

    /// Whether a state's fragment module reads no console memory, when this host has
    /// built it: the wrapper predicate, asked before a list runs.
    pub fn state_no_storage(&self, state: u64) -> Option<bool> {
        self.state_no_storage.get(&state).copied()
    }

    /// The last list that touched a target this batch: what it cleared, with which
    /// colour, and how many draws it left.
    pub fn touch(&self, resource: u64) -> Option<Touch> {
        self.touch.get(&resource).copied()
    }

    /// Whether the title asked for a clear of this target and this host has not run it
    /// yet: the target still shows the draws the title put there.
    pub fn clear_held(&self, resource: u64) -> bool {
        self.held_clears.contains(&resource)
    }

    /// The callsite that built a state that drew, and whether it built at all.
    pub fn state_callsite(&self, state: u64) -> Option<(u32, u64)> {
        self.state_callsite.get(&state).copied()
    }

    pub fn state_constructed(&self, state: u64) -> bool {
        self.constructed.contains(&state)
    }

    /// How many of the title's clears this run held past the display, so the deferral
    /// is a number in the log and not an inference.
    pub fn deferred_clears(&self) -> u64 {
        self.deferred_total
    }

    /// The draws this frame issued into each target.
    /// What the frame presented and what that target is left holding: `current` is the last target the lists bound, and
    /// `tail` says whether the last command on it was a draw or the clear. A presented target that reads empty beside a
    /// sibling that is full is either not the target that was painted or a target whose clear ran after its draws.
    pub fn present_target(&self) -> Option<(u64, u32, Tail, Option<u64>)> {
        let (resource, _) = self.current?;
        // The last batch that ran, not the one that is open: a present happens between
        // the two, and reading the open batch there reported `draws=0 tail=clear` for a
        // target whose batch drew 83 924 times and ended on a clear.
        let draws = self.submitted_draws.get(&resource).copied().unwrap_or(0);
        let tail = self
            .submitted_tail
            .get(&resource)
            .copied()
            .unwrap_or(Tail::Draw);
        let last_state = self.last_state_by_target.get(&resource).copied();
        Some((resource, draws, tail, last_state))
    }

    pub fn draws_by_target(&self) -> &HashMap<u64, u32> {
        &self.draws_by_target
    }

    /// The targets the batch that was last submitted drew into, with how many
    /// draws each, largest first: what the frame's replay put pixels into, named
    /// by resource so it can be compared with the resource the display samples.
    /// The states that have drawn since this was last drained, with how many draws
    /// each. `begin` runs once per list, so a frame's states have to be drained and
    /// accumulated by the caller: reading this per list showed the last list's set,
    /// and the last list of a frame is usually the one that drew nothing.
    pub fn take_states(&mut self) -> Vec<(u64, u32)> {
        std::mem::take(&mut self.batch_states)
    }

    /// Everything about one built state that can make its draws write nothing, as
    /// the driver was given it: the viewport and scissor this loop actually sets,
    /// topology, cull and winding, blend and its write mask, depth test, write and
    /// compare, the depth attachment's presence, samples and the target's format.
    /// A draw that writes nothing is decided by one of these, and none of them is
    /// visible anywhere in the log today.
    pub fn state_line(&self, state: u64) -> Option<String> {
        let built = self.pipelines.get(&state)?;
        Some(format!(
            "state=0x{state:x} kind={} module={} input={} shape={} topology={:?} blend={} src={} dst={} op={} src_alpha={} dst_alpha={} mask={} cull={} fill={} front={} depth_test={} depth_write={} depth_compare={} dsv={} depth_clip={} samples={} targets={} format={}",
            built.kind,
            built.module_source,
            if built.input { "declared" } else { "none" },
            built.input_shape,
            built.topology,
            built.blend,
            built.blend_src,
            built.blend_dst,
            built.blend_op,
            built.blend_src_alpha,
            built.blend_dst_alpha,
            built.write_mask,
            built.cull_mode,
            built.fill_mode,
            built.front_face,
            built.depth_test,
            built.depth_write,
            built.depth_compare,
            if built.depth_attachment { "present" } else { "absent" },
            built.depth_clip,
            built.samples,
            built.target_count,
            built.target_format
        ))
    }

    pub fn batch_draw_targets(&self) -> Vec<(u64, u32)> {
        let mut rows: Vec<(u64, u32)> = self.submitted_draws.iter().map(|(at, draws)| (*at, *draws)).collect();
        rows.sort_by(|left, right| right.1.cmp(&left.1));
        rows.truncate(8);
        rows
    }

    /// How many targets the title's recorded lists actually drew into, counted
    /// this batch: a frame whose replay drew into two images and presents a third
    /// is a black frame with every draw issued, and this is the number that says so.
    pub fn batch_draw_target_count(&self) -> usize {
        self.submitted_draws.len()
    }

    /// The layout this host holds a target in. The present samples in
    /// `SHADER_READ_ONLY_OPTIMAL`; a target the replay drew into that is still in
    /// `COLOR_ATTACHMENT_OPTIMAL` at the present is a target the transition did
    /// not carry, and a present reading it would see nothing the draws wrote.
    pub fn target_layout(&self, resource: u64) -> Option<&'static str> {
        let layout = self.targets.get(&resource)?.layout;
        Some(match layout {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => "color-attachment",
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => "shader-read",
            vk::ImageLayout::GENERAL => "general",
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => "transfer-src",
            vk::ImageLayout::TRANSFER_DST_OPTIMAL => "transfer-dst",
            vk::ImageLayout::PRESENT_SRC_KHR => "present-src",
            vk::ImageLayout::UNDEFINED => "undefined",
            _ => "other",
        })
    }

    /// Whether a batch's submission is waited on before the present reads it. The
    /// flush submits and then waits for its own fence, so a frame whose draws are
    /// missing is not a frame that raced the present: this is a constant, printed
    /// beside the identity so the ordering question is answered by reading and not
    /// by inferring it a third time.
    pub fn submit_waits_for_fence(&self) -> bool {
        true
    }

    /// Every target this run has carried out of the attachment layout at a flush,
    /// cumulative: a number that matches the targets on the frame line is the
    /// receipt for the ordering, and one that does not is the defect named.
    pub fn targets_transitioned(&self) -> u64 {
        TARGET_TRANSITIONS.load(Ordering::Relaxed)
    }

    /// The states drawn with a stand-in, one line each with the colour, the reason and the target its draws reached:
    /// the print that makes a replaced refusal impossible to read as a healthy zero.
    pub fn report_stand_ins(&self) {
        let Ok(uses) = stand_ins().lock() else {
            return;
        };
        let (states, draws) = (uses.len(), uses.iter().map(|use_| use_.draws).sum::<u64>());
        tracing::info!(stand_in_states = states, stand_in_draws = draws, "stand-in census");
        for use_ in uses.iter().take(8) {
            tracing::warn!(
                state = format_args!("0x{:x}", use_.state),
                colour = format_args!("#{:02x}{:02x}{:02x}", use_.colour[0], use_.colour[1], use_.colour[2]),
                target = format_args!("0x{:x}", use_.target),
                draws = use_.draws,
                reason = %use_.reason,
                "stand-in: this state's own program was refused and its stand-in painted instead"
            );
        }
        if uses.len() > 8 {
            tracing::warn!(states = uses.len(), cap = 8, "stand-in: further states capped");
        }
    }

    /// What every draw into every target bound, printed beside the census. Two
    /// questions, one line: did the draw have a vertex buffer, and was its pipeline
    /// built with an input layout. When either answer is never yes, the line says
    /// so in words -- a zero that says nothing is what this replaces.
    pub fn report_draw_shapes(&self) {
        let mut rows: Vec<(u64, DrawShape)> = self.shapes.iter().map(|(target, shape)| (*target, *shape)).collect();
        rows.sort_by(|left, right| right.1.draws.cmp(&left.1.draws));
        for (target, shape) in rows.iter().take(16) {
            tracing::info!(
                target = format_args!("0x{target:x}"),
                draws = shape.draws,
                with_buffers = shape.with_buffers,
                without_buffers = shape.without_buffers,
                input_none = shape.input_none,
                input_some = shape.input_some,
                "draw-shape: what the draws into this target bound"
            );
            if shape.draws != 0 && shape.with_buffers == 0 {
                tracing::warn!(
                    target = format_args!("0x{target:x}"),
                    draws = shape.draws,
                    "draw-shape: every draw into this target bound no vertex buffer"
                );
            }
            if shape.draws != 0 && shape.input_none == shape.draws {
                tracing::warn!(
                    target = format_args!("0x{target:x}"),
                    draws = shape.draws,
                    "draw-shape: every draw into this target ran a pipeline built with no input layout"
                );
            }
        }
        if rows.len() > 16 {
            tracing::info!(targets = rows.len(), "draw-shape: further targets capped at 16");
        }
    }

    /// The resource the frame's present named. `VICTORY_RT_CHECK=auto` reads this to
    /// pick the image the display was given, which is the only target the black frame
    /// is actually about.
    pub fn note_present(&mut self, resource: u64) {
        self.presented_last = Some(resource);
        self.note_op(resource, "present", 0, None);
    }

    /// Which target `VICTORY_RT_CHECK=auto` compares: the resource the frame's own
    /// present named when this host holds an image for it; failing that, the target
    /// the title has drawn into most this run; failing that, the only target there
    /// is. An automatic pick is a guess about the frame, so the line it chose prints
    /// it rather than leaving the choice implicit.
    fn auto_target(&self) -> Option<u64> {
        if let Some(named) = self.presented_last
            && self.targets.contains_key(&named)
        {
            return Some(named);
        }
        self.draws_run
            .iter()
            .filter(|(resource, draws)| **draws > 0 && self.targets.contains_key(resource))
            .max_by_key(|(_, draws)| **draws)
            .map(|(resource, _)| *resource)
            .or_else(|| {
                (self.targets.len() == 1).then(|| *self.targets.keys().next().expect("one target"))
            })
    }


    /// The draws each pipeline state issued into each target, this frame.
    pub fn draws_by_state_target(&self) -> &HashMap<(u64, u64), u32> {
        &self.draws_by_state_target
    }

    /// The state whose draw was the last into each target this frame.
    pub fn last_state_by_target(&self) -> &HashMap<u64, u64> {
        &self.last_state_by_target
    }

    /// What the last submitted frame took and did, for the frame's own log.
    pub fn last_batch(&self) -> (u32, u32, u32, u32) {
        (
            self.batch_entries,
            self.batch_lists,
            self.batch_draws,
            self.batch_targets,
        )
    }

    /// What the target the last run drew into actually holds.
    ///
    /// The window was black for three nights while this log said the draws ran,
    /// and a screenshot cannot tell "the draws produced nothing" from "the
    /// window shows another image". This copies the target back and answers it
    /// in one line: the resource, how many pixels are not black, the colour that
    /// dominates, and a 16x16 downsample a person can read.
    pub unsafe fn target_summary(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
    ) -> Result<Option<Summary>> {
        let Some((resource, _)) = self.current else {
            return Ok(None);
        };
        unsafe { self.summary_of(device, memory, resource) }
    }

    /// What one image this host holds contains, by resource: the same readback
    /// `target_summary` makes, asked of a named target so a sampling quad's source can
    /// be read as easily as the frame's own target.
    pub unsafe fn summary_of(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        resource: u64,
    ) -> Result<Option<Summary>> {
        let Some(target) = self.targets.get(&resource) else {
            return Ok(None);
        };
        let (image, extent, from) = (target.image.image, target.extent, target.layout);
        unsafe { self.readback(device, memory, image, extent, from, resource) }
    }

    /// The same readback asked of the image a sampled texture was uploaded into: the
    /// composite's source is the title's own texture, not a target, and "the title
    /// never filled it" has to be told apart from "we lost what it filled".
    pub unsafe fn summary_uploaded(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        resource: u64,
    ) -> Result<Option<Summary>> {
        let Some((key, index)) = self.probe_uploads.get(&resource).copied() else {
            return Ok(None);
        };
        let Some((image, extent)) = self
            .pipelines
            .get(&key)
            .and_then(|built| built.images.get(index))
            .map(|image| (image.image, image.shape().1))
        else {
            return Ok(None);
        };
        unsafe {
            self.readback(
                device,
                memory,
                image,
                extent,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                resource,
            )
        }
    }

    /// One image copied to host memory and counted: what `rt-check` prints, asked of
    /// whichever image the caller names.
    unsafe fn readback(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        image: vk::Image,
        extent: vk::Extent2D,
        from: vk::ImageLayout,
        resource: u64,
    ) -> Result<Option<Summary>> {
        let bytes = extent.width as u64 * extent.height as u64 * 4;
        let create = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.create_buffer(&create, None) }
            .context("creating the readback buffer")?;
        let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let index = memory
            .memory_types
            .iter()
            .enumerate()
            .find(|(index, kind)| {
                needs.memory_type_bits & (1 << index) != 0
                    && kind
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
            })
            .map(|(index, _)| index as u32)
            .context("no host-visible memory for the readback")?;
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(index);
        let owned = unsafe { device.allocate_memory(&allocate, None) }
            .context("allocating the readback memory")?;
        unsafe { device.bind_buffer_memory(buffer, owned, 0) }
            .context("binding the readback memory")?;
        let result = (|| -> Result<Summary> {
            let reset = unsafe { device.reset_command_buffer(self.command, vk::CommandBufferResetFlags::empty()) };
            reset.context("resetting the readback command buffer")?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            unsafe { device.begin_command_buffer(self.command, &begin) }
                .context("beginning the readback")?;
            let to_source = vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1))
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            unsafe {
                device.cmd_pipeline_barrier(
                    self.command,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_source],
                )
            };
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1))
                .image_extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                });
            unsafe {
                device.cmd_copy_image_to_buffer(
                    self.command,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer,
                    &[region],
                )
            };
            let back = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1))
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::SHADER_READ);
            unsafe {
                device.cmd_pipeline_barrier(
                    self.command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[back],
                )
            };
            unsafe { device.end_command_buffer(self.command) }
                .context("ending the readback")?;
            let commands = [self.command];
            let submit = vk::SubmitInfo::default().command_buffers(&commands);
            unsafe { device.queue_submit(self.queue, &[submit], self.fence) }
                .context("submitting the readback")?;
            unsafe { device.wait_for_fences(&[self.fence], true, 3_000_000_000) }
                .context("waiting for the readback")?;
            let pointer = unsafe { device.map_memory(owned, 0, bytes, vk::MemoryMapFlags::empty()) }
                .context("mapping the readback")?;
            let pixels = unsafe { std::slice::from_raw_parts(pointer as *const u8, bytes as usize) };
            let mut summary = Summary {
                resource,
                width: extent.width,
                height: extent.height,
                total: extent.width as u64 * extent.height as u64,
                black: 0,
                alpha_written: 0,
                dominant: [0u8; 3],
                top: Vec::new(),
                corner_total: 0,
                corner_nonblack: 0,
                corner_alpha: 0,
                corner_colours: Vec::new(),
                sample: String::new(),
                pixels: pixels.to_vec(),
            };
            let mut counts: HashMap<[u8; 4], u64> = HashMap::new();
            let mut corner_counts: HashMap<[u8; 4], u64> = HashMap::new();
            let corner_x = extent.width as usize * 7 / 8;
            let corner_y = extent.height as usize * 7 / 8;
            let width = extent.width as usize;
            for (at, pixel) in pixels.chunks_exact(4).enumerate() {
                let colour = [pixel[0], pixel[1], pixel[2], pixel[3]];
                if pixel[3] != 0 {
                    summary.alpha_written += 1;
                }
                if pixel[0] == 0 && pixel[1] == 0 && pixel[2] == 0 {
                    summary.black += 1;
                }
                *counts.entry(colour).or_default() += 1;
                let (x, y) = (at % width, at / width);
                if x >= corner_x && y >= corner_y {
                    summary.corner_total += 1;
                    if pixel[3] != 0 {
                        summary.corner_alpha += 1;
                    }
                    if pixel[0] != 0 || pixel[1] != 0 || pixel[2] != 0 {
                        summary.corner_nonblack += 1;
                    }
                    *corner_counts.entry(colour).or_default() += 1;
                }
            }
            let mut corner: Vec<([u8; 4], u64)> = corner_counts.into_iter().collect();
            corner.sort_by(|left, right| right.1.cmp(&left.1));
            corner.truncate(4);
            summary.corner_colours = corner;
            let mut top: Vec<([u8; 4], u64)> = counts.iter().map(|(colour, count)| (*colour, *count)).collect();
            top.sort_by(|left, right| right.1.cmp(&left.1));
            top.truncate(4);
            summary.top = top;
            if let Some((colour, _)) = summary.top.first() {
                summary.dominant = [colour[0], colour[1], colour[2]];
            }
            for row in 0..16u32 {
                for column in 0..16u32 {
                    let x = extent.width * column / 16 + extent.width / 32;
                    let y = extent.height * row / 16 + extent.height / 32;
                    let at = ((y as usize * extent.width as usize) + x as usize) * 4;
                    let pixel = &pixels[at..at + 4];
                    summary.sample.push_str(&format!("{:02x}{:02x}{:02x} ", pixel[0], pixel[1], pixel[2]));
                }
            }
            unsafe { device.unmap_memory(owned) };
            Ok(summary)
        })();
        unsafe { device.destroy_buffer(buffer, None) };
        unsafe { device.free_memory(owned, None) };
        result.map(Some)
    }

    /// Whether a resource is a texture at one of this frame's targets' own size.
    fn full_extent(&self, entry: Option<&Resource>) -> bool {
        let Some(entry) = entry else {
            return false;
        };
        self.targets.values().any(|target| {
            target.extent.width == entry.width() as u32
                && target.extent.height == entry.height()
        })
    }

    /// The sampled textures this frame found whose extent is a target's: the
    /// composite's source is one, and a texture uploaded at a screen's size is the
    /// other thing a black frame can be hiding in.
    pub fn sampled_full(&self) -> &[u64] {
        &self.sampled_full
    }

    /// `VICTORY_RT_CHECK=<resource hex>|auto`: what the target image holds beside
    /// what title memory holds at the same resource, in one line. `auto` picks the
    /// resource the frame presented and prints the pick it made.
    ///
    /// The port has no copyback: a drawn image never goes into guest memory. This
    /// asks the question that follows from that in the terms that convict one side
    /// or the other — a target holding content while its resource reads zero is the
    /// missing copy, and a target holding nothing is the draws. Bounded on purpose:
    /// the image is copied whole (the target is already summarised this way), and
    /// 64 evenly spaced rows are read from guest rather than all 33 MB.
    pub unsafe fn rt_check(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        read: Reader<'_>,
        writer: BackWriter<'_>,
    ) -> Result<()> {
        let Some(choice) = rt_check_choice() else {
            return Ok(());
        };
        match choice {
            // `all` needs the run's census, which the caller holds: `rt_check_all`.
            RtCheck::All => Ok(()),
            RtCheck::Handle(wanted) => unsafe {
                self.rt_check_one(device, memory, read, writer, wanted, "handle")
            },
            RtCheck::Auto => {
                let Some(wanted) = self.auto_target() else {
                    static NOTHING: AtomicU64 = AtomicU64::new(0);
                    if NOTHING.fetch_add(1, Ordering::Relaxed) < 4 {
                        tracing::info!(
                            targets = self.targets.len(),
                            "rt-check: auto picked nothing: no present named a target and no target has drawn"
                        );
                    }
                    return Ok(());
                };
                unsafe { self.rt_check_one(device, memory, read, writer, wanted, "auto") }
            }
        }
    }

    /// Every target the census has counted a draw into, most drawn first, with its
    /// count and its extent. What `VICTORY_RT_CHECK=all` reads, and the row of the
    /// once-a-run line that names the world target beside the painting ones.
    pub fn drawn_targets(&self) -> Vec<(u64, (u64, u32, u32))> {
        let mut rows: Vec<(u64, (u64, u32, u32))> = self
            .targets
            .iter()
            .filter_map(|(resource, target)| {
                let draws = u64::from(self.draws_by_target.get(resource).copied().unwrap_or(0));
                (draws > 0).then(|| (*resource, (draws, target.extent.width, target.extent.height)))
            })
            .collect();
        rows.sort_by(|left, right| right.1.0.cmp(&left.1.0));
        rows
    }

    /// `VICTORY_RT_CHECK=all`: the same one-target readback asked of the census's
    /// targets, most drawn first, one round a second. The list comes from the caller so
    /// it is the run's census and not a batch's leftovers.
    pub unsafe fn rt_check_all(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        read: Reader<'_>,
        writer: BackWriter<'_>,
        wanted: &[(u64, u64)],
    ) -> Result<()> {
        static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
        static ROUNDS: AtomicU64 = AtomicU64::new(0);
        {
            let mut last = LAST.lock().expect("the all-targets gate");
            if last.is_some_and(|at| at.elapsed().as_millis() < 1000) {
                return Ok(());
            }
            *last = Some(std::time::Instant::now());
        }
        if ROUNDS.fetch_add(1, Ordering::Relaxed) >= 60 {
            return Ok(());
        }
        for (resource, _) in wanted.iter().take(8) {
            unsafe { self.rt_check_one(device, memory, read, writer, *resource, "all") }?;
        }
        Ok(())
    }

    /// One target's readback: the body `rt_check` used to have, with the pick named.
    unsafe fn rt_check_one(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        read: Reader<'_>,
        writer: BackWriter<'_>,
        wanted: u64,
        picked: &str,
    ) -> Result<()> {
        static SAID: AtomicU64 = AtomicU64::new(0);
        static MISSED: AtomicU64 = AtomicU64::new(0);
        let Some(target) = self.targets.get(&wanted) else {
            if MISSED.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::info!(
                    resource = format_args!("0x{wanted:x}"),
                    targets = self.targets.len(),
                    "rt-check: this resource is not a target this host drew into"
                );
            }
            return Ok(());
        };
        let (image, extent, from, base) = (
            target.image.image,
            target.extent,
            target.layout,
            target.base,
        );
        let width = extent.width.max(1);
        let height = extent.height.max(1);
        let bytes = u64::from(width) * u64::from(height) * 4;

        let create = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.create_buffer(&create, None) }
            .context("rt-check: a readback buffer")?;
        let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let memory_type = memory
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
            .context("rt-check: no host-visible memory")?;
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(memory_type);
        let owned = match unsafe { device.allocate_memory(&allocate, None) } {
            Ok(owned) => owned,
            Err(error) => {
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(error).context("rt-check: readback memory");
            }
        };
        if let Err(error) = unsafe { device.bind_buffer_memory(buffer, owned, 0) } {
            unsafe {
                device.free_memory(owned, None);
                device.destroy_buffer(buffer, None);
            }
            return Err(error).context("rt-check: binding readback memory");
        }

        let result = (|| -> Result<()> {
            let device = device;
            unsafe {
            device
                .reset_command_buffer(self.command, vk::CommandBufferResetFlags::empty())
                .context("rt-check: resetting")?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            device
                .begin_command_buffer(self.command, &begin)
                .context("rt-check: beginning")?;
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            let to_source = vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(image)
                .subresource_range(range)
                .src_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::SHADER_READ,
                )
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            device.cmd_pipeline_barrier(
                self.command,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_source],
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });
            device.cmd_copy_image_to_buffer(
                self.command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &[region],
            );
            let back = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(image)
                .subresource_range(range)
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::SHADER_READ);
            device.cmd_pipeline_barrier(
                self.command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[back],
            );
            device
                .end_command_buffer(self.command)
                .context("rt-check: ending")?;
            let commands = [self.command];
            let submit = vk::SubmitInfo::default().command_buffers(&commands);
            device
                .queue_submit(self.queue, &[submit], self.fence)
                .context("rt-check: submitting")?;
            device
                .wait_for_fences(&[self.fence], true, 3_000_000_000)
                .context("rt-check: waiting")?;
            let pointer = device
                .map_memory(owned, 0, bytes, vk::MemoryMapFlags::empty())
                .context("rt-check: mapping")?;
            let pixels = std::slice::from_raw_parts(pointer as *const u8, bytes as usize);

            let mut image_nonblack = 0u64;
            let mut colours: HashMap<[u8; 3], u64> = HashMap::new();
            for pixel in pixels.chunks_exact(4) {
                if pixel[0] == 0 && pixel[1] == 0 && pixel[2] == 0 {
                    continue;
                }
                image_nonblack += 1;
                if colours.len() < 4096 {
                    *colours.entry([pixel[0], pixel[1], pixel[2]]).or_default() += 1;
                }
            }
            // `VICTORY_RT_BACK`: the console's copyback, bounded to a corner. The linear readback is the image row by
            // row, and a 16x16 block of a 32-bit surface is one whole console tile and contiguous in its layout, which
            // is why a corner is worth trying before the full extent of a 3840x2160 frame.
            if let Some((wanted_back, back_w, back_h)) = rt_back_request()
                && wanted_back.map(|pick| pick == wanted).unwrap_or(true)
            {
                let columns = back_w.min(width).max(1) as usize;
                let rows = back_h.min(height).max(1) as usize;
                let mut corner = Vec::with_capacity(columns * rows * 4);
                let mut corner_nonblack = 0u64;
                for row in 0..rows {
                    let at = row * width as usize * 4;
                    let line = &pixels[at..at + columns * 4];
                    for pixel in line.chunks_exact(4) {
                        if pixel[0] != 0 || pixel[1] != 0 || pixel[2] != 0 {
                            corner_nonblack += 1;
                        }
                    }
                    corner.extend_from_slice(line);
                }
                if base == 0 {
                    static NO_BASE: AtomicU64 = AtomicU64::new(0);
                    if NO_BASE.fetch_add(1, Ordering::Relaxed) < 4 {
                        tracing::warn!(
                            wanted = format_args!("0x{wanted:x}"),
                            "rt-back: the resource has no placed base to write to"
                        );
                    }
                } else {
                    match writer(base, &corner) {
                        Ok(()) => {
                            static BACK: AtomicU64 = AtomicU64::new(0);
                            if BACK.fetch_add(1, Ordering::Relaxed) < 8 {
                                tracing::info!(
                                    wanted = format_args!("0x{wanted:x}"),
                                    base = format_args!("0x{base:x}"),
                                    corner = format_args!("{columns}x{rows}"),
                                    bytes = corner.len(),
                                    nonblack = corner_nonblack,
                                    "rt-back: the target's first corner written into title memory"
                                );
                            }
                        }
                        Err(code) => {
                            static BACK_MISSED: AtomicU64 = AtomicU64::new(0);
                            if BACK_MISSED.fetch_add(1, Ordering::Relaxed) < 4 {
                                tracing::warn!(
                                    wanted = format_args!("0x{wanted:x}"),
                                    base = format_args!("0x{base:x}"),
                                    bytes = corner.len(),
                                    reason = code,
                                    reason_text = match code {
                                        1 => "the range is outside guest memory",
                                        2 => "a page of it is not writable",
                                        3 => "larger than the loader's write cap",
                                        4 => "null",
                                        _ => "the loader gave no reason",
                                    },
                                    "rt-back: the title's memory refused the write"
                                );
                            }
                        }
                    }
                }
            }
            device.unmap_memory(owned);

            const ROWS: u32 = 64;
            let row_bytes = u64::from(width) * 4;
            let mut guest_nonblack = 0u64;
            let mut guest_read = 0u32;
            let mut guest_colours: HashMap<[u8; 3], u64> = HashMap::new();
            let mut row = vec![0u8; row_bytes as usize];
            for step in 0..ROWS {
                let y = (u64::from(height) * u64::from(step) / u64::from(ROWS)) as u32;
                let at = base.wrapping_add(u64::from(y) * row_bytes);
                if at == 0 || !read(at, &mut row) {
                    continue;
                }
                guest_read += 1;
                for pixel in row.chunks_exact(4) {
                    if pixel[0] == 0 && pixel[1] == 0 && pixel[2] == 0 {
                        continue;
                    }
                    guest_nonblack += 1;
                    if guest_colours.len() < 4096 {
                        *guest_colours.entry([pixel[0], pixel[1], pixel[2]]).or_default() += 1;
                    }
                }
            }
            let verdict = if image_nonblack == 0 {
                "draws"
            } else if guest_read == 0 {
                "unreadable"
            } else if guest_nonblack == 0 {
                "copyback"
            } else {
                "agree"
            };
            // `all` prints every target it was asked about on its round; the other picks
            // keep the eight-line cap they always had.
            let shout = picked == "all" || SAID.fetch_add(1, Ordering::Relaxed) < 8;
            if shout {
                let top = colours
                    .iter()
                    .max_by_key(|(_, count)| **count)
                    .map(|(colour, count)| format!("#{:02x}{:02x}{:02x}:{count}", colour[0], colour[1], colour[2]))
                    .unwrap_or_else(|| "none".to_owned());
                tracing::info!(
                    picked,
                    draws = u64::from(self.draws_by_target.get(&wanted).copied().unwrap_or(0)),
                    top,
                    resource = format_args!("0x{wanted:x}"),
                    base = format_args!("0x{base:x}"),
                    extent = format_args!("{width}x{height}"),
                    image_nonblack,
                    image_colours = colours.len(),
                    image_total = u64::from(width) * u64::from(height),
                    title_nonblack = guest_nonblack,
                    title_colours = guest_colours.len(),
                    title_rows = guest_read,
                    rows = ROWS,
                    verdict,
                    "rt-check: the target image against title memory"
                );
            }
            }
            Ok(())
        })();
        unsafe {
            device.destroy_buffer(buffer, None);
            device.free_memory(owned, None);
        }
        result
    }

    /// `VICTORY_PROBE_QUAD=1`: one fullscreen triangle of our own, drawn into a target with
    /// our own pipeline at the end of the batch.
    ///
    /// Everything the title draws can be wrong in ways this host cannot see, but the path
    /// from recording a draw to a pixel on screen is one that can be tested on its own: if
    /// this triangle does not appear, the fault is in this host's recording of the target and
    /// not in the title's shaders, and no further shader work can matter until it does.
    unsafe fn probe_ready(
        &mut self,
        device: &ash::Device,
        resource: u64,
        colour: [f32; 4],
    ) -> Result<Option<(vk::RenderPass, vk::Pipeline, vk::Framebuffer, vk::Extent2D)>> {
        let Some(target) = self.targets.get(&resource) else {
            return Ok(None);
        };
        let (view, extent, format, from) = (
            target.image.view,
            target.extent,
            target.format,
            target.layout,
        );
        if self.probe.is_none() {
            let Some((vertex_words, vertex_entry)) = super::interface::stand_in_vertex() else {
                return Ok(None);
            };
            let Some((pixel_words, pixel_entry)) =
                super::interface::stand_in_pixel([colour[0], colour[1], colour[2]], &[])
            else {
                return Ok(None);
            };
            let attachment = vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
            let reference = vk::AttachmentReference::default()
                .attachment(0)
                .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
            let subpass = vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(std::slice::from_ref(&reference));
            let pass_create = vk::RenderPassCreateInfo::default()
                .attachments(std::slice::from_ref(&attachment))
                .subpasses(std::slice::from_ref(&subpass));
            let pass = unsafe { device.create_render_pass(&pass_create, None) }
                .context("the probe pass")?;
            let layout_create = vk::PipelineLayoutCreateInfo::default();
            let layout = unsafe { device.create_pipeline_layout(&layout_create, None) }
                .context("the probe layout")?;
            let vertex = unsafe {
                pipeline::Stage::new(device, &vertex_words, CString::new(vertex_entry)?)?
            };
            let pixel = unsafe {
                pipeline::Stage::new(device, &pixel_words, CString::new(pixel_entry)?)?
            };
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vertex.module)
                    .name(&vertex.entry),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(pixel.module)
                    .name(&pixel.entry),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let blend_attachment = vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA);
            let blend = vk::PipelineColorBlendStateCreateInfo::default()
                .attachments(std::slice::from_ref(&blend_attachment));
            let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
            let create = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic_state)
                .layout(layout)
                .render_pass(pass);
            let made = unsafe {
                device.create_graphics_pipelines(vk::PipelineCache::null(), &[create], None)
            };
            unsafe {
                vertex.destroy(device);
                pixel.destroy(device);
            }
            let built = made.map_err(|(_, error)| anyhow::anyhow!("the probe pipeline: {error}"))?;
            let pipeline = built[0];
            self.probe = Some(Probe {
                pass,
                layout,
                pipeline,
                framebuffer: None,
            });
        }
        let probe = self.probe.as_ref().expect("just made");
        let (pass, pipeline) = (probe.pass, probe.pipeline);
        let key = (vk::Handle::as_raw(view), format);
        let cached = self
            .probe
            .as_ref()
            .and_then(|probe| probe.framebuffer)
            .filter(|(at, _)| *at == key)
            .map(|(_, framebuffer)| framebuffer);
        let framebuffer = match cached {
            Some(framebuffer) => framebuffer,
            None => {
                let views = [view];
                let create = vk::FramebufferCreateInfo::default()
                    .render_pass(pass)
                    .attachments(&views)
                    .width(extent.width)
                    .height(extent.height)
                    .layers(1);
                let made = unsafe { device.create_framebuffer(&create, None) }
                    .context("the probe framebuffer")?;
                if let Some(probe) = self.probe.as_mut() {
                    probe.framebuffer = Some((key, made));
                }
                made
            }
        };
        unsafe {
            self.transition(device, target_image(&self.targets, resource), from, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        }
        self.recorded = true;
        Ok(Some((pass, pipeline, framebuffer, extent)))
    }

    /// `VICTORY_PROBE_QUAD=1`: one fullscreen triangle of our own, drawn into a target with
    /// our own pipeline at the end of the batch.
    ///
    /// Everything the title draws can be wrong in ways this host cannot see, but the path
    /// from recording a draw to a pixel on screen is one that can be tested on its own: if
    /// this triangle does not appear, the fault is in this host's recording of the target and
    /// not in the title's shaders, and no further shader work can matter until it does.
    ///
    /// `VICTORY_OVERRIDE_PIPELINE=1` draws the title's own draws through the same pass and
    /// pipeline: `probe_ready` builds them, this draws three of our own vertices through
    /// them, and the draw loop's override draws the title's vertices through them.
    unsafe fn probe_quad(
        &mut self,
        device: &ash::Device,
        resource: u64,
        colour: [f32; 4],
    ) -> Result<bool> {
        let Some((pass, pipeline, framebuffer, extent)) =
            (unsafe { self.probe_ready(device, resource, colour) })?
        else {
            return Ok(false);
        };
        let area = vk::Rect2D::default()
            .offset(vk::Offset2D { x: 0, y: 0 })
            .extent(extent);
        let begin = vk::RenderPassBeginInfo::default()
            .render_pass(pass)
            .framebuffer(framebuffer)
            .render_area(area);
        let viewports = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        unsafe {
            device.cmd_begin_render_pass(self.command, &begin, vk::SubpassContents::INLINE);
            device.cmd_set_viewport(self.command, 0, &viewports);
            device.cmd_set_scissor(self.command, 0, &[area]);
            device.cmd_bind_pipeline(self.command, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_draw(self.command, 3, 1, 0, 0);
            device.cmd_end_render_pass(self.command);
        }
        self.recorded = true;
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                target = format_args!("0x{resource:x}"),
                pass = format_args!("0x{:x}", vk::Handle::as_raw(pass)),
                pipeline = format_args!("0x{:x}", vk::Handle::as_raw(pipeline)),
                colour = format_args!(
                    "0x{:02x}{:02x}{:02x}{:02x}",
                    (colour[0].clamp(0.0, 1.0) * 255.0) as u8,
                    (colour[1].clamp(0.0, 1.0) * 255.0) as u8,
                    (colour[2].clamp(0.0, 1.0) * 255.0) as u8,
                    (colour[3].clamp(0.0, 1.0) * 255.0) as u8
                ),
                drawn = "yes",
                "probe-quad: this host drew its own fullscreen triangle into the shown target"
            );
        }
        Ok(true)
    }

    /// Clears a target by beginning and ending a render pass whose colour attachment
    /// loads with `CLEAR`.
    ///
    /// This is the one idiom that needs neither an image barrier nor a `cmd_clear_color_image`:
    /// the load op *is* the clear, the pass's `initial_layout` of `UNDEFINED` tells the driver
    /// the previous contents may be thrown away, and the pass leaves the image in
    /// `COLOR_ATTACHMENT_OPTIMAL`, which is where the next pass wants it. It also has to be
    /// ended before it is begun -- a render pass is one attachment set -- so any pass already
    /// open is ended first, which is what the next draw for this target would do anyway.
    unsafe fn clear_with_pass(
        &mut self,
        device: &ash::Device,
        resource: u64,
        colour: [f32; 4],
    ) -> Result<bool> {
        let Some(target) = self.targets.get(&resource) else {
            return Ok(false);
        };
        let (view, extent) = (target.image.view, target.extent);
        let format = target.format;
        let pass = match self.clear_passes.get(&format) {
            Some(pass) => *pass,
            None => {
                let attachment = vk::AttachmentDescription::default()
                    .format(format)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
                let reference = vk::AttachmentReference::default()
                    .attachment(0)
                    .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
                let subpass = vk::SubpassDescription::default()
                    .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                    .color_attachments(std::slice::from_ref(&reference));
                let create = vk::RenderPassCreateInfo::default()
                    .attachments(std::slice::from_ref(&attachment))
                    .subpasses(std::slice::from_ref(&subpass));
                let made = unsafe { device.create_render_pass(&create, None) }
                    .context("creating the clear pass")?;
                self.clear_passes.insert(format, made);
                made
            }
        };
        let key = (vk::Handle::as_raw(view), format);
        let framebuffer = match self.clear_framebuffers.get(&key) {
            Some(framebuffer) => *framebuffer,
            None => {
                let views = [view];
                let create = vk::FramebufferCreateInfo::default()
                    .render_pass(pass)
                    .attachments(&views)
                    .width(extent.width)
                    .height(extent.height)
                    .layers(1);
                let made = unsafe { device.create_framebuffer(&create, None) }
                    .context("framebuffering the clear pass")?;
                self.clear_framebuffers.insert(key, made);
                made
            }
        };
        let area = vk::Rect2D::default()
            .offset(vk::Offset2D { x: 0, y: 0 })
            .extent(extent);
        let values = [vk::ClearValue {
            color: vk::ClearColorValue { float32: colour },
        }];
        let begin = vk::RenderPassBeginInfo::default()
            .render_pass(pass)
            .framebuffer(framebuffer)
            .render_area(area)
            .clear_values(&values);
        unsafe {
            device.cmd_begin_render_pass(self.command, &begin, vk::SubpassContents::INLINE);
            device.cmd_end_render_pass(self.command);
        }
        if let Some(target) = self.targets.get_mut(&resource) {
            target.layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        }
        self.last_clear.insert(resource, colour);
        Ok(true)
    }

    /// Names the resource the display samples, so a draw into it can be printed with
    /// everything that decides whether it paints anything.
    pub fn watch_present(&mut self, resource: Option<u64>) {
        self.present_watch = resource;
    }

    /// Notes one operation on a target, keeping the last eight.
    fn note_op(&mut self, resource: u64, kind: &'static str, state: u64, colour: Option<[f32; 4]>) {
        if self.ops.len() >= 16 && !self.ops.contains_key(&resource) {
            return;
        }
        self.ops_tick += 1;
        let tick = self.ops_tick;
        let ring = self.ops.entry(resource).or_default();
        // A run of draws under one state is one entry: the ring is for the order of the
        // clears and draws, and a target drawn two thousand times must not push everything
        // else out of it.
        if kind == "draw"
            && let Some(last) = ring.last_mut()
            && last.kind == "draw"
            && last.state == state
        {
            last.count += 1;
            return;
        }
        ring.push(FrameOp { tick, kind, state, count: 1, colour });
        if ring.len() > 8 {
            ring.remove(0);
        }
    }

    /// The last eight operations on a target, as text.
    pub fn frame_ops(&self, resource: u64) -> Vec<String> {
        self.ops
            .get(&resource)
            .map(|ring| ring.iter().map(FrameOp::describe).collect())
            .unwrap_or_default()
    }

    /// The colour a target was last cleared with, whichever road cleared it.
    pub fn last_clear(&self, resource: u64) -> Option<[f32; 4]> {
        self.last_clear.get(&resource).copied()
    }

    /// How many pixels of the last readback differ from a colour: the count of what a draw
    /// actually touched, taken from the image rather than inferred from its geometry.
    /// How many pixels differ from the frame's own clear colour.
    ///
    /// The clear's float becomes a pixel word by rounding to nearest, and a host that
    /// truncates calls a one-step difference a covered frame; this one rounds, so the count
    /// answers "did anything paint here" even when the paint covers everything.
    pub fn pixels_differing(pixels: &[u8], colour: [f32; 4]) -> u64 {
        let at = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        let want = [at(colour[0]), at(colour[1]), at(colour[2])];
        pixels
            .chunks_exact(4)
            .filter(|pixel| pixel[0] != want[0] || pixel[1] != want[1] || pixel[2] != want[2])
            .count() as u64
    }

    pub fn covered(pixels: &[u8], baseline: [u8; 4]) -> u64 {
        // Exact words, not a colour converted the way the clear's was: a requested 0x3cf254
        // lands in the image as 0x3df255 and a float round-trip then calls every pixel
        // covered. The baseline is the pixel the image actually holds most often.
        pixels
            .chunks_exact(4)
            .filter(|pixel| pixel[0] != baseline[0] || pixel[1] != baseline[1] || pixel[2] != baseline[2])
            .count() as u64
    }

    /// Every state that drew, most drawn first, with its draw count.
    pub fn drawn_states(&self) -> Vec<(u64, u64)> {
        let mut rows: Vec<(u64, u64)> = self.state_draws.iter().map(|(key, draws)| (*key, *draws)).collect();
        rows.sort_by(|left, right| right.1.cmp(&left.1));
        rows
    }

    /// What one state's descriptor set points at, with the first eight dwords of each
    /// resource read from the title's own memory: for a state that pulls its vertices out
    /// of a buffer by `SV_VertexID`, this is whether that buffer holds anything.
    pub fn state_descriptors(
        &self,
        key: u64,
        resources: &HashMap<u64, Resource>,
        read: Reader<'_>,
    ) -> String {
        let Some(built) = self.pipelines.get(&key) else {
            return "not built".to_owned();
        };
        let mut parts: Vec<String> = Vec::new();
        for (_, binding, resource, _) in built.sampled.iter().take(8) {
            let (address, bytes, head) = match resources.get(resource) {
                Some(entry) => (
                    entry.address,
                    entry.bytes,
                    buffer_head(read, entry.address, 32),
                ),
                None => (0, 0, "no resource row".to_owned()),
            };
            parts.push(format!(
                "srv{binding}=0x{resource:x}@0x{address:x}+{bytes}:{head}"
            ));
        }
        if !built.storage.is_empty() {
            let slots: Vec<String> = built
                .storage
                .iter()
                .take(8)
                .map(|(set, binding)| format!("{set}:{binding}"))
                .collect();
            let bound = match &self.resource_binding {
                Some(binding) => format!(
                    " base=0x{:x}+{} slots=[{}] head={}",
                    binding.base,
                    binding.bytes,
                    binding
                        .slots
                        .iter()
                        .take(8)
                        .map(|(slot, offset, range)| format!("{slot}:0x{offset:x}+{range}"))
                        .collect::<Vec<_>>()
                        .join(","),
                    buffer_head(read, binding.base, 32)
                ),
                None => " base=none".to_owned(),
            };
            parts.push(format!("storage=[{}]{bound}", slots.join(",")));
        }
        if parts.is_empty() {
            "no descriptors".to_owned()
        } else {
            parts.join(" ")
        }
    }

    /// Every sampled slot a built state's descriptor set holds, with the image the
    /// host made for it: what a fragment stage that paints black was reading.
    pub fn sampled_slots(&self, key: u64) -> Vec<SampledSlot> {
        let Some(built) = self.pipelines.get(&key) else {
            return Vec::new();
        };
        built
            .sampled
            .iter()
            .map(|(set, binding, resource, kind)| {
                let made = self
                    .probe_uploads
                    .get(resource)
                    .filter(|(owner, _)| *owner == key)
                    .map(|(_, index)| *index);
                SampledSlot {
                    set: *set,
                    binding: *binding,
                    resource: *resource,
                    kind: *kind,
                    image: made.is_some(),
                    shape: made.and_then(|index| built.images.get(index)).map(|image| image.shape()),
                }
            })
            .collect()
    }

    /// The largest resource a draw of this batch samples: the presented surface's own texture,
    /// which is the image whose contents decide whether the frame is black for want of a picture
    /// or for want of a road from the picture to the display.
    pub fn largest_sampled(&self) -> Option<u64> {
        self.sample_memory
            .iter()
            .max_by_key(|(_, entry)| entry.bytes)
            .map(|(resource, _)| *resource)
    }

    /// A target's guest base and extent, whether or not the caller's resource table
    /// still has a row for it: a print that needs both must not be gated on the table.
    pub fn target_shape(&self, resource: u64) -> Option<(u64, u32, u32)> {
        self.targets
            .get(&resource)
            .map(|target| (target.base, target.extent.width, target.extent.height))
    }

    /// The resource an image view belongs to, when it is one of this host's.
    pub fn resource_of_view(&self, view: vk::ImageView) -> Option<u64> {
        let raw = vk::Handle::as_raw(view);
        self.targets
            .iter()
            .find(|(_, target)| vk::Handle::as_raw(target.image.view) == raw)
            .map(|(resource, _)| *resource)
            .or_else(|| {
                self.pipelines.iter().find_map(|(key, built)| {
                    built
                        .images
                        .iter()
                        .position(|image| vk::Handle::as_raw(image.view) == raw)
                        .and_then(|index| {
                            self.probe_uploads
                                .iter()
                                .find(|(_, (owner, at))| *owner == *key && *at == index)
                                .map(|(resource, _)| *resource)
                        })
                })
            })
    }

    /// The image a resource was made into, when this executor made one.
    pub fn image_for(&self, resource: u64) -> Option<vk::ImageView> {
        self.targets.get(&resource).map(|target| target.image.view)
    }

    /// The layout a target was left in. A shader that samples a target this
    /// executor drew into needs it to be SHADER_READ_ONLY_OPTIMAL, and a
    /// descriptor that declares that layout while the image is in another one is
    /// a sample the driver is free to answer with zero.
    pub fn layout_for(&self, resource: u64) -> Option<vk::ImageLayout> {
        self.targets.get(&resource).map(|target| target.layout)
    }

    /// The sampler the image behind this view was made with, when this host
    /// made the image: a view is sampled by the sampler that came with it, so
    /// a picture never mixes one creation's view with another's sampler.
    pub fn sampler_for(&self, view: vk::ImageView) -> Option<vk::Sampler> {
        self.targets
            .values()
            .find(|target| target.image.view == view)
            .map(|target| target.image.sampler)
    }

    unsafe fn make_target(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        resource: u64,
        resources: &HashMap<u64, Resource>,
        extent: vk::Extent2D,
    ) -> Result<()> {
        if self.targets.contains_key(&resource) {
            return Ok(());
        }
        let entry = resources
            .get(&resource)
            .ok_or_else(|| anyhow!("resource 0x{resource:x} is not recorded"))?;
        let format = format_of(entry.format())
            .ok_or_else(|| anyhow!("format {} has no Vulkan equivalent here", entry.format()))?;
        let image = unsafe {
            Image::target(device, memory, format, extent, vk::SampleCountFlags::TYPE_1)
                .with_context(|| format!("making a target for 0x{resource:x}"))?
        };
        // A new image is in no layout at all; the first use transitions from
        // UNDEFINED, and the clear that follows does not care what was there.
        {
            // `target-made`: the resource an image was made for, with its address beside its id --
            // two ids over one address is the alias that makes a repair miss -- and how many states
            // this host re-pointed at it.
            static MADE: AtomicU64 = AtomicU64::new(0);
            let made = MADE.fetch_add(1, Ordering::Relaxed) + 1;
            if made <= 8 {
                let address = resources.get(&resource).map(|entry| entry.address).unwrap_or(0);
                tracing::warn!(
                    resource = format_args!("0x{resource:x}"),
                    address = format_args!("0x{address:x}"),
                    extent = %format!("{}x{}", extent.width, extent.height),
                    made,
                    "target-made: an image this host made for a render target"
                );
            }
        }
        self.targets.insert(
            resource,
            Target {
                image,
                extent,
                layout: vk::ImageLayout::UNDEFINED,
                format,
                base: entry.address,
            },
        );
        // A set built before this resource was a target holds the upload of its
        // empty bytes; point it at the image the port now draws into.
        unsafe { self.rebind_sampled(device, resource) };
        Ok(())
    }

    /// The depth image for one list, when `VICTORY_DEPTH_ATTACH=1`: the title's
    /// own view when the list named one that resolved, the frame's own image at
    /// the same extent when it named none or named one of another size. Kept, per
    /// resource and per extent, so a frame does not create one per list.
    ///
    /// # Safety
    ///
    /// The device must be alive and this executor must not be recording.
    unsafe fn depth_view_for(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        resource: Option<u64>,
        extent: vk::Extent2D,
    ) -> Result<vk::ImageView> {
        if let Some(resource) = resource
            && let Some(target) = self.depth_images.get(&resource)
            && target.extent == extent
        {
            return Ok(target.image.view);
        }
        if let Some(resource) = resource
            && !self.depth_images.contains_key(&resource)
        {
            let image = unsafe { Image::depth(device, memory, vk::Format::D32_SFLOAT, extent) }
                .with_context(|| format!("making a depth image for 0x{resource:x}"))?;
            let view = image.view;
            self.depth_images.insert(
                resource,
                Target {
                    image,
                    extent,
                    layout: vk::ImageLayout::UNDEFINED,
                    format: vk::Format::D32_SFLOAT,
                    base: 0,
                },
            );
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 6 {
                tracing::info!(
                    resource = format_args!("0x{resource:x}"),
                    extent = format_args!("{}x{}", extent.width, extent.height),
                    "a depth view the title named is attached"
                );
            }
            return Ok(view);
        }
        if let Some(target) = self.depth_scratch.get(&(extent.width, extent.height)) {
            return Ok(target.image.view);
        }
        let image = unsafe { Image::depth(device, memory, vk::Format::D32_SFLOAT, extent) }
            .context("making the frame's own depth image")?;
        let view = image.view;
        self.depth_scratch.insert(
            (extent.width, extent.height),
            Target {
                image,
                extent,
                layout: vk::ImageLayout::UNDEFINED,
                format: vk::Format::D32_SFLOAT,
                base: 0,
            },
        );
        Ok(view)
    }

    unsafe fn transition(
        &self,
        device: &ash::Device,
        image: vk::Image,
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) {
        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(from)
            .new_layout(to)
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::SHADER_READ,
            )
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            );
        unsafe {
            device.cmd_pipeline_barrier(
                self.command,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
    }

    /// A pipeline, its pass, and its descriptor sets, from one of the title's
    /// descriptions.
    #[allow(clippy::too_many_arguments)]
    /// The stand-in compute pipeline, made once.
    ///
    /// Nothing here is the title's program: it is the smallest compute pass this host can
    /// describe, so a failure names the pipeline, the set or the dispatch rather than a
    /// translation.
    fn ensure_compute(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
    ) -> Result<Option<&crate::vulkan::compute::Probe>> {
        if self.compute.is_none() && self.title_compute.is_none() && !self.title_compute_refused {
            let (words, entry) = crate::vulkan::compute::stand_in()?;
            let local = crate::vulkan::reflect::local_size(&words).unwrap_or(1);
            let made = unsafe {
                crate::vulkan::compute::probe(device, memory, &words, &entry, local)
            }
            .context("creating the compute stand-in's pipeline")?;
            self.compute = Some(made);
        }
        Ok(self.compute.as_ref())
    }

    /// Builds the pipeline for the title's own compute module, once.
    ///
    /// This runs whether or not the stand-in is switched on: it makes a pipeline and says what
    /// the module declares. It records no dispatch -- the module's descriptor sets are not bound,
    /// and a dispatch that binds none is invalid usage -- so it is inert on the frame.
    fn try_title_compute(
        &mut self,
        device: &ash::Device,
        key: u64,
        states: &HashMap<u64, PipelineState>,
        identify: Identify<'_>,
        read: Reader<'_>,
    ) {
        let Some(state) = states.get(&key) else {
            return;
        };
        let Some((words, entry)) = Self::title_compute_program(state, identify, read) else {
            return;
        };
        match unsafe { crate::vulkan::compute::from_module(device, &words, &entry) } {
            Ok(made) => {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    words = made.words,
                    entry = %made.entry,
                    bindings = %made.bindings,
                    push_constants = made.push_constants,
                    "compute-module: the title's compute pipeline was created"
                );
                self.title_compute = Some(made);
            }
            Err(error) => {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    words = words.len(),
                    entry = %entry,
                    error = %format!("{error:#}"),
                    "compute-module: the driver refused the title's compute pipeline"
                );
                self.title_compute_refused = true;
            }
        }
    }

    /// The compute program a state's record names, if the bake resolved one.
    ///
    /// The same walk the graphics path makes: a slice is classified by its own bytes, the bake
    /// answers for a 24-byte identity block, and the stage the module declares is what decides
    /// whether it belongs to this pass -- never the slot it sits in.
    fn title_compute_program(
        state: &PipelineState,
        identify: Identify<'_>,
        read: Reader<'_>,
    ) -> Option<(Vec<u32>, String)> {
        if state.kind != PipelineKind::Record || state.bytes.len() < 0x48 {
            return None;
        }
        let quad = |at: usize| -> u64 {
            state
                .bytes
                .get(at..at + 8)
                .map(|eight| u64::from_le_bytes(eight.try_into().expect("eight bytes")))
                .unwrap_or(0)
        };
        for index in 0..4usize {
            let at = quad(0x08 + index * 0x10);
            let len = quad(0x10 + index * 0x10);
            if at <= 0x10000 || len == 0 || len > 0x100_000 {
                continue;
            }
            let mut block = [0u8; 24];
            if !read(at, &mut block) {
                continue;
            }
            if let Some((stage, words, entry)) = identify(&block)
                && stage == ProgramStage::Compute
            {
                return Some((words, entry));
            }
        }
        None
    }

    /// Carries the dispatch's page into the sampled resource the presented draws read.
    ///
    /// The one thing this proves is the road: a compute shader ran, its writes came back to
    /// this process, and the bytes of a sampled resource changed because of it. The resource
    /// is the largest sampled one, which is the presented target's texture, and the write is
    /// one page -- the unit the sampled-page watch hashes.
    unsafe fn read_compute_probe(&mut self, device: &ash::Device) {
        let Some(probe) = self.compute.as_ref() else {
            return;
        };
        let mut page = vec![0u8; crate::vulkan::compute::WORDS as usize * 4];
        if let Err(error) = unsafe { probe.read(device, &mut page) } {
            tracing::warn!(
                error = %format!("{error:#}"),
                "compute-probe: the dispatch's page could not be read back"
            );
            return;
        }
        self.compute_readbacks += 1;
        let words: Vec<String> = page
            .chunks_exact(4)
            .take(4)
            .map(|word| {
                format!(
                    "0x{:08x}",
                    u32::from_le_bytes(word.try_into().expect("four bytes"))
                )
            })
            .collect();
        let pattern = (0..4u64).all(|index| {
            let at = index as usize * 4;
            u32::from_le_bytes(page[at..at + 4].try_into().expect("four bytes"))
                == (index as u32)
                    .wrapping_mul(2654435761)
                    .wrapping_add(1)
        });
        let target = self
            .sample_memory
            .iter()
            .max_by_key(|(_, entry)| entry.bytes)
            .map(|(resource, entry)| (*resource, *entry));
        let Some((resource, entry)) = target else {
            tracing::warn!(
                readbacks = self.compute_readbacks,
                "compute-probe: the page read back, but no sampled resource is known to carry it into"
            );
            return;
        };
        if entry.address == 0 || entry.bytes < 4096 {
            tracing::warn!(
                resource = format_args!("0x{resource:x}"),
                bytes = entry.bytes,
                "compute-probe: the sampled resource is too small or unbacked to carry a page"
            );
            return;
        }
        let before = Self::page_hash(entry.address, entry.bytes).unwrap_or(0);
        unsafe {
            std::ptr::copy_nonoverlapping(page.as_ptr(), entry.address as *mut u8, 4096);
        }
        let after = Self::page_hash(entry.address, entry.bytes).unwrap_or(0);
        // The first few and then every 300th: this line is printed once per frame a dispatch
        // runs, and a window is 300 seconds of them. The counts are the evidence after the
        // first four; the shape of the call is not worth megabytes of pipe.
        let readbacks = self.compute_readbacks;
        if readbacks <= 4 || readbacks % 300 == 0 {
            tracing::warn!(
                resource = format_args!("0x{resource:x}"),
                address = format_args!("0x{:x}", entry.address),
                readbacks,
                dispatches = self.compute_dispatches,
                first_four = %words.join(","),
                pattern,
                before = format_args!("0x{before:016x}"),
                after = format_args!("0x{after:016x}"),
                "compute-probe: the dispatch's page was carried into the sampled resource"
            );
        }
    }

    unsafe fn build(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        key: u64,
        pipeline: &PipelineState,
        // The topology the list set for the draws under this state
        // (`IASetPrimitiveTopology`), or `None` when it set none. Spent only when
        // `VICTORY_DRAW_STATE` is on.
        title_topology: Option<u32>,
        resources: &HashMap<u64, Resource>,
        root_cbv: Option<u64>,
        root_srv: Option<u64>,
        table: Option<u64>,
        vertex_views: &[(u32, u64, u64, u64)],
        translate: &Translator<'_>,
        stand_in: StandIn<'_>,
        identify: Identify<'_>,
        read: Reader<'_>,
        sites: Sites<'_>,
        record_programs: bool,
    ) -> Result<Built> {
        // Uploads recorded by this build belong to this build: a state that fails and
        // is rebuilt with stand-ins must not hand its images to the next state's key.
        self.probe_pending.clear();
        let description = &pipeline.bytes[..];
        // The title creates its pipeline states in two forms that are not
        // distinguishable by size: `CreatePipelineState` takes the 0x248-byte
        // graphics description, and the device extension takes a `{size, pointer}`
        // stream of subobjects that can be exactly that long. Reading one as the
        // other does not fail at the read: it feeds nonsense to the shader
        // translator and the render thread never comes back. The loader knows
        // which call a state came from and now says so; the length below is only
        // the fallback for a loader that did not.
        if description.len() == 0x248 {
            static WHOLE: AtomicU64 = AtomicU64::new(0);
            if WHOLE.fetch_add(1, Ordering::Relaxed) < 1 {
                let hex: String = description.iter().map(|byte| format!("{byte:02x}")).collect();
                tracing::info!(hex = %hex, "a graphics description, byte for byte");
            }
        }
        static RAW: AtomicU64 = AtomicU64::new(0);
        if RAW.fetch_add(1, Ordering::Relaxed) < 8 {
            let head: String = description
                .iter()
                .take(24)
                .map(|byte| format!("{byte:02x}"))
                .collect();
            tracing::info!(bytes = description.len(), head = %head, "the state, raw");
        }
        let converted;
        // The record is turned into a description before anything reads a field: the
        // rest of this function only knows how to read a 0x248 description, and a
        // 72-byte buffer indexed at 0x08/0x18 is an over-read of adjacent heap — which
        // is exactly how this record was misread as one for a week.
        let record_bytes;
        let was_record = pipeline.kind == PipelineKind::Record;
        let description: &[u8] = if was_record {
            record_bytes = record_description(description, read, key);
            &record_bytes
        } else {
            description
        };
        let form = if was_record {
            Shape::Description
        } else {
            shape(description.len(), pipeline.kind)
        };
        let streamed = form == Shape::Stream;
        let sniffed = if description.len() == 0x248 {
            Some(sniff(description, read))
        } else {
            None
        };
        // The sniff is a check on the loader's kind, never a replacement for it.
        // A stream whose bytes name containers at 0x08/0x18, or a description that
        // names none, is a disagreement worth one loud line - and the kind still
        // decides, so the log says which signal won.
        if let Some(sniffed) = sniffed {
            let agrees = matches!(
                (form, sniffed),
                (Shape::Description, Sniff::Containers)
                    | (Shape::Stream, Sniff::Half)
                    | (Shape::Stream, Sniff::Unnamed)
            );
            if !agrees {
                static DISAGREED: AtomicU64 = AtomicU64::new(0);
                if DISAGREED.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(
                        key = format_args!("0x{key:x}"),
                        bytes = description.len(),
                        kind = ?pipeline.kind,
                        sniff = ?sniffed,
                        walked = streamed,
                        "the loader's kind and the bytes disagree: the kind wins, the sniff is only a check"
                    );
                }
                // What the flag leaves open: a description read canonically whose
                // pairs name no container is either a layout this host has wrong or
                // a title that stores something else in those slots. Dump the blob
                // whole beside the heads it names, twice at most, so the answer
                // comes from the bytes rather than from another guess.
                static WHOLE: AtomicU64 = AtomicU64::new(0);
                if WHOLE.fetch_add(1, Ordering::Relaxed) < 2 {
                    for (index, part) in description.chunks(73).enumerate() {
                        tracing::warn!(
                            key = format_args!("0x{key:x}"),
                            at = format_args!("0x{:x}", index * 73),
                            hex = %part.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                            "the state that names no program, byte for byte"
                        );
                    }
                    let quad = |at: usize| {
                        u64::from_le_bytes(description[at..at + 8].try_into().expect("eight bytes"))
                    };
                    for (stage, at, len) in [
                        ("vertex", quad(0x08), quad(0x10)),
                        ("pixel", quad(0x18), quad(0x20)),
                    ] {
                        let mut head = [0u8; 64];
                        let read_ok = read(at, &mut head);
                        tracing::warn!(
                            key = format_args!("0x{key:x}"),
                            stage,
                            at = format_args!("0x{at:x}"),
                            len,
                            read_ok,
                            head = %head.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                            "the bytes the state's program slot names"
                        );
                    }
                }
            }
        }
        let description = if streamed {
            converted = unsafe { stream_description(description, read)? };
            &converted[..]
        } else {
            description
        };
        static DUMPED: AtomicU64 = AtomicU64::new(0);
        if DUMPED.fetch_add(1, Ordering::Relaxed) < 1 {
            let hex: String = description.iter().map(|byte| format!("{byte:02x}")).collect();
            tracing::info!(bytes = description.len(), hex = %hex, "the graphics description, byte for byte");
        }
        static SHAPES: AtomicU64 = AtomicU64::new(0);
        if SHAPES.fetch_add(1, Ordering::Relaxed) < 8 {
            let head: String = description
                .iter()
                .take(24)
                .map(|byte| format!("{byte:02x}"))
                .collect();
            tracing::info!(
                bytes = description.len(),
                head = %head,
                "the state description this host will parse"
            );
        }
        let state = Description { bytes: description };
        let (vertex_at, vertex_len) = state.vertex();
        let (pixel_at, pixel_len) = state.pixel();
        static HEADERS: AtomicU64 = AtomicU64::new(0);
        if HEADERS.fetch_add(1, Ordering::Relaxed) < 4 {
            // The offsets below are the ones this host assumes. The description's own
            // first words are printed beside them, because a layout read through the
            // wrong walk does not fail: it feeds a plausible pointer and a plausible
            // length to the translator, and the thing to check is whether the header
            // this state carries is the one the walk was written for.
            tracing::info!(
                key = format_args!("0x{key:x}"),
                bytes = description.len(),
                streamed,
                word0 = format_args!("0x{:08x}", state.word(0)),
                word4 = format_args!("0x{:08x}", state.word(4)),
                root = format_args!("0x{:x}", state.quad(0)),
                vertex = format_args!("0x{vertex_at:x}+{vertex_len}"),
                pixel = format_args!("0x{pixel_at:x}+{pixel_len}"),
                "the description's own header, beside the offsets this host reads"
            );
            // The sniff is never allowed to pass in silence: which branch a
            // description took, and the words that decided it, are in the log before
            // anything is translated - so a wrong rule shows up as a line to read,
            // not as a night of disassembly. A stream was already compared with the
            // kind above, and its bytes are not a description to narrate.
            if !streamed {
                match sniffed {
                    Some(Sniff::Containers) => tracing::info!(
                        key = format_args!("0x{key:x}"),
                        "a 584-byte description names DXBC at 0x08 and 0x18: the canonical walk is what it wants"
                    ),
                    Some(Sniff::Half) => tracing::warn!(
                        key = format_args!("0x{key:x}"),
                        vertex = format_args!("0x{vertex_at:x}+{vertex_len}"),
                        pixel = format_args!("0x{pixel_at:x}+{pixel_len}"),
                        "a 584-byte description names DXBC at only one of 0x08 and 0x18: one pair is not a program"
                    ),
                    Some(Sniff::Unnamed) => {
                        tracing::warn!(
                        key = format_args!("0x{key:x}"),
                        word0 = format_args!("0x{:08x}", state.word(0)),
                        vertex = format_args!("0x{vertex_at:x}+{vertex_len}"),
                        pixel = format_args!("0x{pixel_at:x}+{pixel_len}"),
                        "a 584-byte description names no DXBC at 0x08 or 0x18, and its first word is not a subobject tag: this host cannot walk it, and the shader stop is here rather than in the translator"
                    );
                        dump_record_shape(key, &state);
                    }
                    None => {}
                }
            }
        }
        if vertex_len == 0 || pixel_len == 0 {
            bail!("the state names no vertex or pixel program");
        }
        let snapshotted = snapshot_elements(&pipeline.layout);
        let from_snapshot = !snapshotted.is_empty();
        let mut elements = if from_snapshot { snapshotted } else { state.elements() };
        // A record's description carries no D3D12 input layout: the payload's
        // `+0x1E4`/`+0x1EC` are zero, and the vertex stage whose program came
        // from the payload would be fed nothing. The layout is in the payload
        // too, beside the programs, and this is the slice that names it.
        let identity_on = std::env::var("VICTORY_RECORD_IDENTITY")
            .map(|value| value != "0")
            .unwrap_or(true);
        if elements.is_empty() && description.len() == 0x248 && identity_on {
            for index in 0..13usize {
                let at = state.quad(0x08 + index * 16);
                let len = state.quad(0x10 + index * 16);
                if at <= 0x10000 || len == 0 || len > 0x100_000 {
                    continue;
                }
                let mut block = [0u8; 24];
                if !read(at, &mut block) || identify(&block).is_some() {
                    // A program slice, not the declaration: its identity block
                    // has a baked module, and its `+0x4C` is code.
                    continue;
                }
                let mut blob = vec![0u8; len as usize];
                if !read(at, &mut blob) {
                    continue;
                }
                let Some(named) = declaration(&blob) else {
                    continue;
                };
                static LAYOUT: AtomicU64 = AtomicU64::new(0);
                if LAYOUT.fetch_add(1, Ordering::Relaxed) < 4 {
                    tracing::info!(
                        state = format_args!("0x{key:x}"),
                        index,
                        len,
                        elements = named.len(),
                        named = %named
                            .iter()
                            .map(|(format, slot, offset, _)| format!("fmt{format}/slot{slot}/+{offset}"))
                            .collect::<Vec<_>>()
                            .join(" "),
                        "the record's own input declaration, from the payload"
                    );
                }
                if let Ok(mut slot) = RECORD_INPUT.lock() {
                    *slot = Some((key, named.clone()));
                }
                elements = named;
                break;
            }
        }
        // A D3D12 pipeline state carries no stride -- the view does -- so the binding has to be described from the
        // elements themselves. Deriving it from the views bound at build time was the defect behind every
        // `input_none`: a state built while the list had bound nothing had no binding for any slot, so each element was
        // skipped and the pipeline went to the GPU with no input layout at all, which rasterises nothing.
        let mut view_strides: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for (slot, _, _, stride) in vertex_views {
            view_strides.insert(*slot, *stride as u32);
        }
        let mut attributes: Vec<vk::VertexInputAttributeDescription> = Vec::new();
        let mut input_map: Vec<String> = Vec::new();
        let mut needed: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for (index, (format, slot, offset, class)) in elements.iter().enumerate() {
            // `DXGI_FORMAT_UNKNOWN` consumes no vertex data in a D3D12 input
            // layout: it holds a place in the element list without feeding the
            // shader. Vulkan has no such attribute, so it contributes nothing
            // here; the element keeps its index, because a D3D12 shader reads
            // locations by index. Logged, because a skipped element that was
            // really a mis-read pointer would otherwise be silent.
            if *format == 0 {
                static SKIPPED: AtomicU64 = AtomicU64::new(0);
                if SKIPPED.fetch_add(1, Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        index,
                        slot,
                        offset,
                        elements = elements.len(),
                        "an input element has format 0 (DXGI_FORMAT_UNKNOWN): it feeds no attribute"
                    );
                }
                continue;
            }
            let Some(vk_format) = format_of(*format) else {
                // Why this state did not build, in the terms the failure is made of: the element, the four fields read
                // from it, the layout the description pointed at, and the eight words actually in memory there. A
                // format that is not a vertex format at all (97 is BC7_TYPELESS, 111 is AI44) is evidence about the
                // read and not about the title, so the raw words and the semantic's own name are printed beside it.
                static REFUSED: AtomicU64 = AtomicU64::new(0);
                if REFUSED.fetch_add(1, Ordering::Relaxed) < 8 {
                    let layout = state.quad(0x1E4);
                    let count = state.inputs();
                    let mut raw = [0u8; 32];
                    let raw_ok = read(layout + index as u64 * 32, &mut raw);
                    let word = |at: usize| u32::from_le_bytes(raw[at..at + 4].try_into().expect("four bytes"));
                    let name_at = if raw_ok { word(0) as u64 } else { 0 };
                    let mut name = [0u8; 32];
                    let name_ok = name_at != 0 && read(name_at, &mut name);
                    let printable = |byte: &u8| *byte == b'_' || u8::is_ascii_graphic(byte);
                    let semantic: String = name
                        .iter()
                        .take_while(|byte| **byte != 0 && printable(byte))
                        .take(24)
                        .map(|byte| *byte as char)
                        .collect();
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        index,
                        format,
                        slot,
                        offset,
                        class,
                        elements = elements.len(),
                        count,
                        layout = format_args!("0x{layout:x}"),
                        elements_from = if from_snapshot { "layout-snapshot" } else { "the title's pointer, read at build time" },
                        raw_ok,
                        element_raw = %raw.iter().map(|byte| format!("{byte:02x}")).collect::<Vec<_>>().join(" "),
                        name_at = format_args!("0x{name_at:x}"),
                        name_ok,
                        semantic = %semantic,
                        bytes = description.len(),
                        streamed,
                        kind = ?pipeline.kind,
                        "state-failed: the element that refused this state, and the words its layout read gave it"
                    );
                    let list = elements
                        .iter()
                        .take(8)
                        .map(|(format, slot, offset, class)| format!("fmt{format}/slot{slot}/+{offset}/c{class}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        elements = elements.len(),
                        list = %list,
                        "state-failed: every element this state's layout named"
                    );
                    // The one thing this instrument cannot show, said rather than left as a gap: the refusal happens
                    // before the programs are translated, so no descriptor set or entry point exists yet to print.
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        descriptors = "not computed: the refusal is before the programs are translated",
                        "state-failed: what this block cannot say"
                    );
                }
                bail!("input element {index} of its vertex stage has format {format}, which has no Vulkan form here");
            };
            // Every element the layout names becomes an attribute, whether or not this list had bound its slot: the
            // pipeline is per state, and the buffers arrive per list.
            attributes.push(
                vk::VertexInputAttributeDescription::default()
                    .location(index as u32)
                    .binding(*slot)
                    .format(vk_format)
                    .offset(*offset),
            );
            // The mapping the pipeline is actually built with, kept for a print: the element's own
            // four fields, the location D3D12 order gave it, and the Vulkan format it became. A
            // `{position, colour}` stream whose elements arrive in the other order is invisible in
            // either list alone and obvious in this one.
            input_map.push(format!(
                "el{index}:fmt{format}/slot{slot}/+{offset}/c{class}->loc{index}:{vk_format:?}/+{offset}/bind{slot}"
            ));
            let end = offset.saturating_add(dxgi_element_bytes(*format) as u32);
            let entry = needed.entry(*slot).or_insert(0);
            if end > *entry {
                *entry = end;
            }
        }
        let mut bindings: Vec<vk::VertexInputBindingDescription> = Vec::new();
        let mut slots: Vec<u32> = needed.keys().copied().collect();
        slots.sort_unstable();
        for slot in &slots {
            // The view's own stride wins when this list has bound one; otherwise the layout's own extent is the
            // stride, which is what a tightly packed vertex stream has.
            let stride = view_strides
                .get(slot)
                .copied()
                .filter(|stride| *stride != 0)
                .unwrap_or(needed[slot]);
            bindings.push(
                vk::VertexInputBindingDescription::default()
                    .binding(*slot)
                    .stride(stride)
                    .input_rate(vk::VertexInputRate::VERTEX),
            );
        }
        let callsite = match sites(key) {
            Some((door, rva)) => format!("0x{rva:x} door{door}"),
            None => "unrecorded".to_string(),
        };
        if elements.is_empty() {
            // A state with no element at all is either a pass that legitimately takes no vertices (a full-screen
            // triangle built from `SV_VertexID`) or another parse gap, and the two are told apart by where it came from
            // and by whether its layout record existed at all.
            static NO_LAYOUT: AtomicU64 = AtomicU64::new(0);
            if NO_LAYOUT.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    callsite = %callsite,
                    bytes = description.len(),
                    streamed,
                    kind = ?pipeline.kind,
                    pair = format_args!("{:?}", layout_pair(description, pipeline.kind)),
                    snapshot_bytes = pipeline.layout.len(),
                    from_description = state.inputs(),
                    reason = if pipeline.layout.is_empty() && state.inputs() == 0 {
                        "the state names no input layout at all"
                    } else {
                        "the state names a layout this host cannot parse"
                    },
                    "input-layout: the state that builds with no element"
                );
            }
        }
        static LAYOUT_RAW: AtomicU64 = AtomicU64::new(0);
        if LAYOUT_RAW.fetch_add(1, Ordering::Relaxed) < 1 {
            let named = elements
                .iter()
                .take(8)
                .map(|(format, slot, offset, class)| format!("fmt{format}/slot{slot}/+{offset}/c{class}"))
                .collect::<Vec<_>>()
                .join(" ");
            tracing::info!(
                state = format_args!("0x{key:x}"),
                elements = elements.len(),
                attributes = attributes.len(),
                callsite = %callsite,
                named = %named,
                snapshot_bytes = pipeline.layout.len(),
                snapshot_raw = %pipeline.layout.iter().take(96).map(|byte| format!("{byte:02x}")).collect::<String>(),
                slots = ?slots,
                strides = ?bindings.iter().map(|binding| (binding.binding, binding.stride)).collect::<Vec<_>>(),
                view_strides = ?view_strides,
                "input-layout: the record's bytes and what this pipeline is built with"
            );
        }
        let input = (!attributes.is_empty()).then_some(pipeline::VertexInput {
            bindings: &bindings,
            attributes: &attributes,
        });
        static HEADED: AtomicU64 = AtomicU64::new(0);
        if HEADED.fetch_add(1, Ordering::Relaxed) < 1 {
            for (name, at, len) in [("vertex", vertex_at, vertex_len), ("pixel", pixel_at, pixel_len)] {
                let mut head = [0u8; 32];
                let read_ok = read(at, &mut head);
                tracing::info!(
                    stage = name,
                    at = format_args!("0x{at:x}"),
                    len,
                    read_ok,
                    head = %head.iter().map(|byte| format!("{byte:02x}")).collect::<Vec<_>>().join(" "),
                    "the program the state names"
                );
                let mut whole = vec![0u8; (len as usize).min(4096)];
                if read(at, &mut whole) && whole.len() >= 32 {
                    let count = u32::from_le_bytes(whole[28..32].try_into().expect("four bytes")) as usize;
                    let mut chunks = String::new();
                    for index in 0..count.min(32) {
                        let entry = 32 + index * 4;
                        if entry + 4 > whole.len() {
                            break;
                        }
                        let offset = u32::from_le_bytes(
                            whole[entry..entry + 4].try_into().expect("four bytes"),
                        ) as usize;
                        if offset + 8 > whole.len() {
                            break;
                        }
                        let fourcc = String::from_utf8_lossy(&whole[offset..offset + 4]).to_string();
                        let size = u32::from_le_bytes(
                            whole[offset + 4..offset + 8].try_into().expect("four bytes"),
                        );
                        if !chunks.is_empty() {
                            chunks.push(' ');
                        }
                        chunks.push_str(&format!("{fourcc}@{offset}+{size}"));
                    }
                    tracing::info!(stage = name, chunks = %chunks, "the program's container");
                    for (index, part) in whole.chunks(256).enumerate() {
                        tracing::info!(
                            stage = name,
                            part = index,
                            hex = %part.iter().map(|byte| format!("{byte:02x}")).collect::<Vec<_>>().join(""),
                            "the program's bytes"
                        );
                    }
                }
            }
        }
        static PROGRAM_HEADS: AtomicU64 = AtomicU64::new(0);
        let mut probe = [0u8; 4];
        let container = read(vertex_at, &mut probe) && probe == *b"DXBC";
        if !container && PROGRAM_HEADS.fetch_add(1, Ordering::Relaxed) < 1 {
            for (name, at, len) in [("vertex", vertex_at, vertex_len), ("pixel", pixel_at, pixel_len)] {
                let mut head = [0u8; 32];
                let read_ok = read(at, &mut head);
                tracing::info!(
                    stage = name,
                    len,
                    read_ok,
                    head = %head.iter().map(|byte| format!("{byte:02x}")).collect::<Vec<_>>().join(""),
                    "the program the description names"
                );
            }
        }
        let vertex = unsafe { guest(vertex_at, vertex_len) }?;
        let pixel = unsafe { guest(pixel_at, pixel_len) }?;
        // For the states created from the title's cached record, the two slots
        // above are not its programs: the payload's pairs are shader objects, and
        // for exactly these states the pair at +0x08/+0x18 holds signature
        // metadata. The program objects are found by content, not by index: each
        // begins with the 24 bytes that end the `FSSM` header of the container it
        // was compiled from, and that block names exactly one container in the
        // title's shader database, so the bake files the container's module under
        // the block. Walk the record's own {pointer, length} pairs and take the
        // first module of each stage; the pairs are the payload's own order, and a
        // payload read past its end spills into its neighbour, whose programs come
        // after its own.
        let mut vertex_baked: Option<(Vec<u32>, String)> = None;
        let mut pixel_baked: Option<(Vec<u32>, String)> = None;
        let mut vertex_slice: Option<usize> = None;
        let mut pixel_slice: Option<usize> = None;
        // The 24-byte block each stage was baked under, kept for the refusal line: a state the
        // driver refuses is useless without the name of the container its programs came from.
        let mut vertex_identity: Option<[u8; 24]> = None;
        let mut pixel_identity: Option<[u8; 24]> = None;
        // `VICTORY_RECORD_IDENTITY=0` turns the identity lookup off, so the
        // picture a record state drew before the bake could name it is one run
        // away without a rebuild. On by default.
        let identity_on = std::env::var("VICTORY_RECORD_IDENTITY")
            .map(|value| value != "0")
            .unwrap_or(true);
        if record_programs
            && identity_on
            && !(vertex.starts_with(b"DXBC") && pixel.starts_with(b"DXBC"))
        {
            for index in 0..13usize {
                if vertex_baked.is_some() && pixel_baked.is_some() {
                    break;
                }
                let at = state.quad(0x08 + index * 16);
                let len = state.quad(0x10 + index * 16);
                if at <= 0x10000 || len == 0 || len > 0x100_000 {
                    continue;
                }
                let mut block = [0u8; 24];
                if !read(at, &mut block) {
                    continue;
                }
                let Some((stage, words, entry)) = identify(&block) else {
                    continue;
                };
                // A module for a stage this pass does not have is not a pixel program: a
                // record that carries a compute slice must not be bound where the fragment
                // stage belongs, which is what flattening the stage to "is it the vertex
                // stage" did.
                if !matches!(stage, ProgramStage::Vertex | ProgramStage::Pixel) {
                    continue;
                }
                let is_vertex = stage == ProgramStage::Vertex;
                // `VICTORY_RECORD_HALF=vertex|pixel` binds the identity module for
                // that stage only and leaves the other on this host's stand-in, so
                // one run says which of the two the driver refuses.
                let wanted = match std::env::var("VICTORY_RECORD_HALF").as_deref() {
                    Ok("vertex") => is_vertex,
                    Ok("pixel") => !is_vertex,
                    _ => true,
                };
                if !wanted {
                    continue;
                }
                static SLICED: AtomicU64 = AtomicU64::new(0);
                if SLICED.fetch_add(1, Ordering::Relaxed) < 8 {
                    // The identity block itself and the size of the module it resolved to:
                    // without the block hex the container behind a stage is an inference from
                    // word counts, and with it the line is a measurement.
                    let block_hex: String =
                        block.iter().map(|byte| format!("{byte:02x}")).collect();
                    tracing::info!(
                        state = format_args!("0x{key:x}"),
                        index,
                        at = format_args!("0x{at:x}"),
                        len,
                        stage = if is_vertex { "vertex" } else { "pixel" },
                        identity = %block_hex,
                        words = words.len(),
                        entry = %entry,
                        "a program slice of the record, bound from the bake by its identity block"
                    );
                }
                if is_vertex {
                    if vertex_baked.is_none() {
                        vertex_baked = Some((words, entry));
                        vertex_slice = Some(index);
                        vertex_identity = Some(block);
                    }
                } else if pixel_baked.is_none() {
                    pixel_baked = Some((words, entry));
                    pixel_slice = Some(index);
                    pixel_identity = Some(block);
                }
            }
        }
        // A record whose two description slots are signature metadata rather than
        // programs: the payload's own {pointer, length} pairs hold the containers, and the
        // emit chain reads them exactly as it reads a description's. The stage comes from
        // the container's own program header, so nothing here depends on pair order.
        let mut record_vertex: Option<(Vec<u32>, String)> = None;
        let mut record_pixel: Option<(Vec<u32>, String)> = None;
        if record_programs && !vertex.starts_with(b"DXBC") && !pixel.starts_with(b"DXBC") {
            let mut found = 0u32;
            for index in 0..13usize {
                if record_vertex.is_some() && record_pixel.is_some() {
                    break;
                }
                let at = state.quad(0x08 + index * 16);
                let len = state.quad(0x10 + index * 16);
                // What each pair holds and why the walk passed it: a count of zero says
                // nothing about whether the programs are there under a shape this filter
                // rejects, which is the difference between "no programs" and "our filter".
                let mut head = [0u8; 32];
                let read_ok = read(at, &mut head);
                let skip = if at == 0 && len == 0 {
                    "empty"
                } else if at <= 0x10000 {
                    "low address"
                } else if len < 0x40 {
                    "short"
                } else if len > 0x100_000 {
                    "long"
                } else if !read_ok {
                    "unreadable"
                } else if head[..4] != *b"DXBC" {
                    "not DXBC"
                } else {
                    "container"
                };
                static PAIRS: AtomicU64 = AtomicU64::new(0);
                if PAIRS.fetch_add(1, Ordering::Relaxed) < 4 * 13 {
                    tracing::info!(
                        state = format_args!("0x{key:x}"),
                        index,
                        at = format_args!("0x{at:x}"),
                        len,
                        skip,
                        head = %head.iter().map(|byte| format!("{byte:02x}")).collect::<Vec<_>>().join(""),
                        "record-emit: one pair of the record's payload"
                    );
                }
                if skip != "container" && (skip == "empty" || skip == "low address" || skip == "short") {
                    continue;
                }
                let Ok(bytes) = (unsafe { guest(at, len) }) else {
                    continue;
                };
                // A pair whose head is not `DXBC` can still be a container this host
                // reads - one whose parts are laid out differently, or one carrying
                // console code in an `ACCC` part - so the test is whether it parses,
                // not what its first four bytes happen to be.
                let parses = victory_shader::container_digest(bytes).is_some();
                if !parses && !victory_shader::carries_console_code(bytes) {
                    continue;
                }
                found += 1;
                let Some(kind) = victory_shader::program_kind(bytes) else {
                    static UNFILED: AtomicU64 = AtomicU64::new(0);
                    if UNFILED.fetch_add(1, Ordering::Relaxed) < 4 {
                        tracing::info!(
                            state = format_args!("0x{key:x}"),
                            index,
                            at = format_args!("0x{at:x}"),
                            len,
                            "record-emit: a container in the record with no shader kind"
                        );
                    }
                    continue;
                };
                let stage = match kind {
                    0 => &mut record_pixel,
                    1 => &mut record_vertex,
                    _ => continue,
                };
                if stage.is_some() {
                    continue;
                }
                match translate(bytes) {
                    Ok((words, entry, _)) => *stage = Some((words, entry)),
                    Err(error) => {
                        static REFUSED: AtomicU64 = AtomicU64::new(0);
                        if REFUSED.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(
                                state = format_args!("0x{key:x}"),
                                at = format_args!("0x{at:x}"),
                                len,
                                kind,
                                error = format_args!("{error:#}"),
                                "record-emit: a container in the record's payload could not be translated"
                            );
                        }
                    }
                }
            }
            static NAMED: AtomicU64 = AtomicU64::new(0);
            if NAMED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    state = format_args!("0x{key:x}"),
                    containers = found,
                    vertex = record_vertex.as_ref().map(|(words, _)| words.len()).unwrap_or(0),
                    pixel = record_pixel.as_ref().map(|(words, _)| words.len()).unwrap_or(0),
                    "record-emit: the containers in a record's payload"
                );
            }
        }
        dump_stages(key, description, read, [("vertex", vertex_at, vertex_len), ("pixel", pixel_at, pixel_len)]);
        // A state whose programs the bake does not hold and the DXIL path cannot
        // read is drawn with a stand-in this host assembles: flat colour per state,
        // fullscreen triangle, announced in the log with the state and its colour.
        let override_colour = standin_colour_override();
        let colour = override_colour.unwrap_or_else(|| state_colour(key));
        let mut stood_in = false;
        let mut vertex_stood_in = false;
        let mut pixel_stood_in = false;
        let mut standin_reason: Option<String> = None;
        let mut standing = |vertex: bool, reason: &str| -> Result<(Vec<u32>, String)> {
            stood_in = true;
            if vertex {
                vertex_stood_in = true;
            } else {
                pixel_stood_in = true;
            }
            if standin_reason.is_none() {
                standin_reason = Some(reason.to_owned());
            }
            note_stand_in(key, colour, reason);
            static STOOD: AtomicU64 = AtomicU64::new(0);
            if STOOD.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    stage = if vertex { "vertex" } else { "pixel" },
                    colour = format_args!(
                        "#{:02x}{:02x}{:02x}",
                        (colour[0] * 255.0) as u8,
                        (colour[1] * 255.0) as u8,
                        (colour[2] * 255.0) as u8
                    ),
                    "this state's own program cannot be translated; drawing its stand-in"
                );
            }
            stand_in(vertex, colour)
        };
        let vertex_from_identity = vertex_baked.is_some();
        let pixel_from_identity = pixel_baked.is_some();
        let (vertex_words, vertex_entry, vertex_cached) = match vertex_baked {
            Some((words, entry)) => (words, entry, false),
            None => match record_vertex {
                Some((words, entry)) => (words, entry, false),
                None => match translate(vertex) {
                    Ok(pair) => pair,
                    Err(error)
                        if victory_shader::carries_console_code(vertex)
                            || !translatable(vertex)
                            || record_programs =>
                    {
                        let (words, entry) = standing(true, &format!("{error:#}"))?;
                        (words, entry, false)
                    }
                    Err(error) => return Err(error).context("translating the vertex stage"),
                },
            },
        };
        let (pixel_words, pixel_entry, pixel_cached) = match pixel_baked {
            Some((words, entry)) => (words, entry, false),
            None => match record_pixel {
                Some((words, entry)) => (words, entry, false),
                None => match translate(pixel) {
                    Ok(pair) => pair,
                    Err(error)
                        if victory_shader::carries_console_code(pixel)
                            || !translatable(pixel)
                            || record_programs =>
                    {
                        let (words, entry) = standing(false, &format!("{error:#}"))?;
                        (words, entry, false)
                    }
                    Err(error) => return Err(error).context("translating the pixel stage"),
                },
            },
        };
        // `VICTORY_FORCE_STANDIN_VERTEX=1`: draw with this host's own fullscreen triangle
        // instead of the state's emitted vertex module, keeping the state's pixel stage and
        // every binding. Z9 proved the host's own draw reaches the screen and the title's two
        // do not; this separates the vertex module from everything downstream of coverage in
        // one window.
        let (mut vertex_words, vertex_entry) = if !vertex_stood_in
            && std::env::var("VICTORY_FORCE_STANDIN_VERTEX").ok().as_deref() == Some("1")
        {
            match super::interface::stand_in_vertex() {
                Some((words, entry)) => {
                    static OVERRODE: AtomicU64 = AtomicU64::new(0);
                    if OVERRODE.fetch_add(1, Ordering::Relaxed) < 24 {
                        tracing::warn!(
                            state = format_args!("0x{key:x}"),
                            kind = if pixel_stood_in { "standin" } else { "own" },
                            words = words.len(),
                            replaced = vertex_words.len(),
                            overridden = "yes",
                            "vertex-override: the host's own triangle draws this state"
                        );
                    }
                    (words, entry)
                }
                None => (vertex_words, vertex_entry),
            }
        } else {
            (vertex_words, vertex_entry)
        };
        // Vulkan links the two stages by location, and the console numbers its user varyings
        // after `SV_Position`, so a state whose vertex module writes Locations 1 and 2 paired
        // with a stand-in pixel shader reading Location 0 is an interface no driver builds --
        // Adreno reports it as `VK_ERROR_UNKNOWN`, the same word a broken module gets. The
        // stand-in's inputs are therefore the varyings the vertex module actually writes,
        // read out of the module rather than assumed.
        let mut blit_pixel = false;
        let (mut pixel_words, pixel_entry) = if pixel_stood_in {
            let written = super::interface::outputs(&vertex_words);
            // A pass whose own container did not convert is often a blit: it samples the
            // frame and writes it out. Painting a hue over that puts a flat colour on
            // screen after the content landed, so when the draw names a texture this host
            // can show, the stand-in samples it at the uv the vertex stage writes. The
            // resource is resolved here, from the draw's own bindings, because the module
            // decides the layout: naming a slot the fill cannot fill would be a read of
            // uninitialised memory.
            let picture = if root_srv.is_some() || table.is_some() {
                let named = match (root_srv, table) {
                    (Some(address), handle) => containing_id(resources, address)
                        .filter(|(_, entry)| !entry.is_buffer())
                        .or_else(|| {
                            handle.and_then(|handle| {
                                table_texture(read, resources, handle, 0)
                            })
                        }),
                    (None, Some(handle)) => table_texture(read, resources, handle, 0),
                    _ => None,
                };
                named.filter(|(_, entry)| {
                    !entry.is_buffer()
                        && matches!(entry.format(), 28 | 87)
                        && entry.width() > 0
                        && entry.height() > 0
                })
            } else {
                None
            };
            let blit = picture.and_then(|(_, shape)| {
                let uv = written
                    .iter()
                    .find(|(_, components)| *components == 2)
                    .map(|(location, _)| *location)?;
                super::interface::stand_in_blit(uv, (0, 0), &written)
                    .map(|(words, entry)| (words, entry, uv, (shape.width(), shape.height())))
            });
            // Which branch chose, and why: Z6 showed the same state as `blit` in one run and a
            // flat fill in the next, and the classification moving is the thing worth naming.
            let why = match (&blit, picture.is_none(), root_srv.is_some() || table.is_some()) {
                (Some(_), _, _) => "a texture this host can upload, at the uv the vertex stage writes".to_owned(),
                (None, true, false) => "the draw named no descriptor table and no root SRV".to_owned(),
                (None, true, true) => "the draw named no resource this host can show".to_owned(),
                (None, false, _) => {
                    if written.iter().any(|(_, components)| *components == 2) {
                        "the handled resource is not an uploadable texture or has no extent".to_owned()
                    } else {
                        "the vertex stage writes no two-component varying for a uv".to_owned()
                    }
                }
            };
            let (words, entry, mode, sampled) = match blit {
                Some((words, entry, uv, shape)) => {
                    blit_pixel = true;
                    (words, entry, "blit", format!("uv{uv} at 0:0 of a {}x{} texture", shape.0, shape.1))
                }
                None => match super::interface::stand_in_pixel(colour, &written) {
                    Some((words, entry)) => (words, entry, "flat", "none".to_owned()),
                    None => (pixel_words, pixel_entry, "flat", "none".to_owned()),
                },
            };
            static MATCHED: AtomicU64 = AtomicU64::new(0);
            if MATCHED.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    vertex_outputs = %written
                        .iter()
                        .map(|(location, components)| format!("{location}:{components}"))
                        .collect::<Vec<_>>()
                        .join(","),
                    words = words.len(),
                    mode,
                    sampled = %sampled,
                    reason = %why,
                    override = if override_colour.is_some() { "yes" } else { "no" },
                    colour = format_args!(
                        "0x{:02x}{:02x}{:02x}{:02x}",
                        (colour[0].clamp(0.0, 1.0) * 255.0) as u8,
                        (colour[1].clamp(0.0, 1.0) * 255.0) as u8,
                        (colour[2].clamp(0.0, 1.0) * 255.0) as u8,
                        0xff
                    ),
                    "standin-pixel: what it draws with"
                );
            }
            (words, entry)
        } else {
            (pixel_words, pixel_entry)
        };
        // A frame that comes back black has two possible authors, the geometry or the module
        // painting over it, and a fragment module whose colour is a literal is the module's
        // doing whatever the geometry was. Once per state, so the next black frame says which.
        {
            static LITERAL: AtomicU64 = AtomicU64::new(0);
            if LITERAL.fetch_add(1, Ordering::Relaxed) < 16 {
                let written = super::interface::constant_colour(&pixel_words);
                tracing::info!(
                    state = format_args!("0x{key:x}"),
                    pixel = if pixel_stood_in { "standin" } else { "own" },
                    fragment_output = %match written {
                        Some(colour) => format!(
                            "constant({}, {}, {}, {})",
                            colour[0], colour[1], colour[2], colour[3]
                        ),
                        None => "computed".to_owned(),
                    },
                    "fragment-output: what this state's pixel stage writes into Location 0"
                );
                // Which module's descriptors the colour is made of. A fragment module that
                // declares none paints a varying the vertex stage computed, and then the vertex
                // module's bindings are the ones a census has to read.
                let count = |words: &[u32]| -> usize {
                    super::reflect::module(words)
                        .map(|module| module.bindings.len())
                        .unwrap_or(0)
                };
                tracing::info!(
                    state = format_args!("0x{key:x}"),
                    pixel_bindings = count(&pixel_words),
                    vertex_bindings = count(&vertex_words),
                    pixel_inputs = %super::interface::inputs(&pixel_words)
                        .iter()
                        .map(|(location, components)| format!("{location}:{components}"))
                        .collect::<Vec<_>>()
                        .join(","),
                    vertex_outputs = %super::interface::outputs(&vertex_words)
                        .iter()
                        .map(|(location, components)| format!("{location}:{components}"))
                        .collect::<Vec<_>>()
                        .join(","),
                    "colour-source: the descriptors each module declares"
                );
                // What the pixel module itself declares, and its own bytes on disk for an offline read:
                // `colour-source` says how many bindings there are, this says which, what kind, and whether
                // the module declares a push block at all — the difference between "reads a binding" and
                // "computes from constants that were never written" in one line.
                if let Ok(module) = super::reflect::module(&pixel_words) {
                    let declared: Vec<String> = module
                        .bindings
                        .iter()
                        .map(|binding| {
                            format!(
                                "set{}:b{}({:?},x{},format{})",
                                binding.set, binding.binding, binding.kind, binding.count, binding.format
                            )
                        })
                        .collect();
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        push_constants = module.push_constants,
                        bindings = %declared.join(","),
                        "painter-module: every binding and the push block the pixel module declares"
                    );
                    let path = format!("/data/user/0/com.victory.android/files/victory/module-{}.spv", pixel_words.len());
                    if !std::path::Path::new(&path).exists() {
                        let mut body = Vec::with_capacity(pixel_words.len() * 4);
                        for word in &pixel_words {
                            body.extend_from_slice(&word.to_le_bytes());
                        }
                        match std::fs::write(&path, &body) {
                            Ok(()) => tracing::warn!(path = %path, "dump-module"),
                            Err(error) => tracing::warn!(path = %path, %error, "dump-module failed"),
                        }
                    }
                }
            }
        }
        // Where this state's vertex stage reads geometry from, once per state: a state that
        // pulls vertices by `SV_VertexID` reads them through a descriptor, and which kind it
        // is decides which buffer a census has to be taken of.
        static PULLS: AtomicU64 = AtomicU64::new(0);
        if PULLS.fetch_add(1, Ordering::Relaxed) < 64 {
            let sampled_here = self.pipelines.get(&key).map(|built| built.sampled.len()).unwrap_or(0);
            let storage_here = self.pipelines.get(&key).map(|built| built.storage.len()).unwrap_or(0);
            tracing::info!(
                "vertex-pull state=0x{key:x} reads={} physical_storage={} sampled={sampled_here} storage={storage_here} elements={} words={}",
                match (sampled_here > 0, storage_here > 0) {
                    (true, true) => "sampled+storage",
                    (true, false) => "sampled",
                    (false, true) => "storage",
                    (false, false) => "none",
                },
                super::reflect::uses_physical_storage(&vertex_words),
                attributes.len(),
                vertex_words.len()
            );
        }
        // Either bake road counts. The record's own identity block was the first, and
        // `bake1` read `false` for two states whose word counts were the cache's: the
        // container-hash road had supplied them and nothing said so.
        let vertex_from_bake = vertex_from_identity || vertex_cached;
        let pixel_from_bake = pixel_from_identity || pixel_cached;
        // Which road produced each module, once per state and whether or not a switch is
        // set: a window has to say plainly which states went through the emit chain, and
        // a state drawn with a stand-in has to say so instead of reading as a black module.
        static SOURCES: AtomicU64 = AtomicU64::new(0);
        let mut vertex_road = "unknown";
        let mut pixel_road = "unknown";
        if SOURCES.fetch_add(1, Ordering::Relaxed) < 96 {
            let road = |baked: bool, cached: bool, stood: bool, bytes: &[u8]| {
                if stood {
                    "standin"
                } else if baked {
                    "bake"
                } else if cached {
                    "cache"
                } else if victory_shader::carries_console_code(bytes) {
                    "emit"
                } else {
                    "dxil"
                }
            };
            let digest = |bytes: &[u8]| {
                victory_shader::container_digest(bytes)
                    .map(|digest| digest.iter().map(|byte| format!("{byte:02x}")).collect::<String>())
                    .unwrap_or_else(|| "none".to_owned())
            };
            vertex_road = road(vertex_from_identity, vertex_cached, vertex_stood_in, vertex);
            pixel_road = road(pixel_from_identity, pixel_cached, pixel_stood_in, pixel);
            tracing::info!(
                "module-source={} vs_digest={} vs_words={} ps={} ps_digest={} ps_words={} state=0x{key:x} fallback={}",
                road(vertex_from_identity, vertex_cached, vertex_stood_in, vertex),
                digest(vertex),
                vertex_words.len(),
                road(pixel_from_identity, pixel_cached, pixel_stood_in, pixel),
                digest(pixel),
                pixel_words.len(),
                standin_reason
                    .as_deref()
                    .map(|reason| format!("standin reason={reason}"))
                    .unwrap_or_else(|| "none".to_owned())
            );
        }

        // `VICTORY_DUMP_MODULES=<dir>`: the modules this state resolved to, exactly as the driver
        // was given them. A cross needs the record's own two and a working state's two, and this is
        // how they leave a boot.
        if let Ok(dir) = std::env::var("VICTORY_DUMP_MODULES") {
            static DUMPED: AtomicU64 = AtomicU64::new(0);
            if DUMPED.fetch_add(1, Ordering::Relaxed) < 12 {
                let write = |suffix: &str, words: &[u32]| {
                    let mut bytes = Vec::with_capacity(words.len() * 4);
                    for word in words {
                        bytes.extend_from_slice(&word.to_le_bytes());
                    }
                    let path = std::path::Path::new(&dir).join(format!("{suffix}-{key:016x}.spv"));
                    // The first modules a state resolves to are the ones worth having: the state
                    // is rebuilt with a stand-in after a refusal, and that second pair must not
                    // overwrite the record's own.
                    if path.exists() {
                        return;
                    }
                    if let Err(error) = std::fs::write(&path, &bytes) {
                        tracing::warn!(path = %path.display(), error = %error, "could not write a module");
                    } else {
                        tracing::warn!(path = %path.display(), words = words.len(), "wrote a module");
                    }
                };
                // The record's element widths against the module's declared inputs, before the
                // module is written out or handed to the driver: a shader input wider than the
                // attribute is invalid usage, and D3D12 fills the difference with zeros and one.
                if let Some(input) = input.as_ref() {
                    let widths: Vec<(u32, u32)> = input
                        .attributes
                        .iter()
                        .map(|attribute| (attribute.location, components_of(attribute.format)))
                        .collect();
                    let notes = super::inputs::narrow_inputs(&mut vertex_words, &widths);
                    let _ = notes;
                }
                // 64-bit packs whose uses all recover 32 bits are lowered away; a pack whose value
                // is consumed as 64 bits — an address, a memory operation — is left alone and said
                // out loud, because that is a construct this driver refuses and a rewrite of it
                // would be wrong rather than slow.
                {
                    static SAID: AtomicU64 = AtomicU64::new(0);
                    let report = |stage: &str, verdict: super::lower::Verdict| {
                        if SAID.fetch_add(1, Ordering::Relaxed) < 12 {
                            match verdict {
                                super::lower::Verdict::Nothing => tracing::info!(
                                    stage,
                                    "lower-i64: no 64-bit pack in this module"
                                ),
                                super::lower::Verdict::Lowered { pack, uses } => tracing::warn!(
                                    stage,
                                    pack = format_args!("%{pack}"),
                                    uses,
                                    "lower-i64: every use of the pack recovers 32 bits, so it can be lowered"
                                ),
                                super::lower::Verdict::Refused {
                                    pack,
                                    use_instruction,
                                    use_site,
                                } => tracing::warn!(
                                    stage,
                                    pack = format_args!("%{pack}"),
                                    instruction = %super::lower::opcode_name_of(use_instruction),
                                    use_site = %use_site,
                                    "lower-i64: refused, the pack's value is consumed as 64 bits; this module is left as it arrived"
                                ),
                            }
                        }
                    };
                    report(
                        "vertex",
                        super::lower::analyse_i64_packs(&vertex_words),
                    );
                    report(
                        "fragment",
                        super::lower::analyse_i64_packs(&pixel_words),
                    );
                }
                write("vertex", &vertex_words);
                write("pixel", &pixel_words);
            }
        }

        // The fragment module's 64-bit address chain, computed in 32 bits: every use of the packed
        // value recovers 32 bits, so the arithmetic carries nothing a `u32` cannot hold, and the
        // driver refuses a pipeline over the 64-bit form. `VICTORY_LOWER_I64=off` hands the module
        // over as it arrived.
        if std::env::var("VICTORY_LOWER_I64").map(|value| value != "off").unwrap_or(true)
            && super::lower::has_i64(&pixel_words)
        {
            static SAID: AtomicU64 = AtomicU64::new(0);
            let mut attempt = pixel_words.clone();
            match super::lower::lower_address_chain(&mut attempt) {
                Ok(line) => {
                    if SAID.fetch_add(1, Ordering::Relaxed) < 12 {
                        tracing::warn!(
                            words = attempt.len(),
                            line,
                            "lower-i64: the fragment address chain is computed in 32 bits"
                        );
                    }
                    pixel_words = attempt;
                }
                Err(error) => {
                    if SAID.fetch_add(1, Ordering::Relaxed) < 12 {
                        tracing::warn!(
                            error = %error,
                            words = pixel_words.len(),
                            "lower-i64: the rewrite declined; the module is handed over as it arrived"
                        );
                    }
                }
            }
        }

        // The vertex's 64-bit multiplies, in 32-bit partial products: the driver creates a pipeline
        // over a vertex module whose `OpIMul %ulong` is replaced and accepts the packing, adds,
        // selects, comparisons and truncations around it untouched — measured one class at a time.
        // `VICTORY_LOWER_I64=off` turns both rewrites off.
        if std::env::var("VICTORY_LOWER_I64").map(|value| value != "off").unwrap_or(true)
            && super::lower::has_i64(&vertex_words)
        {
            static SAID: AtomicU64 = AtomicU64::new(0);
            // The whole island first: the driver refuses a vertex with 64-bit arithmetic and accepts
            // one without, so the arithmetic is rewritten rather than neutralised instruction by
            // instruction — a lowered multiply that keeps the re-pack in 64 bits was still refused.
            let mut attempt = vertex_words.clone();
            let whole = match super::lower::lower_i64_island(&mut attempt) {
                Ok(line) => {
                    if SAID.fetch_add(1, Ordering::Relaxed) < 12 {
                        tracing::warn!(
                            words = attempt.len(),
                            line,
                            "lower-i64: the vertex's 64-bit island is 32-bit arithmetic"
                        );
                    }
                    vertex_words = attempt;
                    true
                }
                Err(error) => {
                    if SAID.fetch_add(1, Ordering::Relaxed) < 12 {
                        tracing::warn!(
                            error = %error,
                            "lower-i64: the island rewrite declined on this vertex"
                        );
                    }
                    false
                }
            };
            if !whole && super::lower::has_i64_multiply(&vertex_words) {
                let mut multiply_only = vertex_words.clone();
                match super::lower::lower_i64_multiplies(&mut multiply_only) {
                    Ok(line) => {
                        if SAID.fetch_add(1, Ordering::Relaxed) < 12 {
                            tracing::warn!(
                                words = multiply_only.len(),
                                line,
                                "lower-i64: only the vertex's 64-bit multiplies were lowered"
                            );
                        }
                        vertex_words = multiply_only;
                    }
                    Err(error) => {
                        if SAID.fetch_add(1, Ordering::Relaxed) < 12 {
                            tracing::warn!(
                                error = %error,
                                words = vertex_words.len(),
                                "lower-i64: the vertex rewrite declined; the module is handed over as it arrived"
                            );
                        }
                    }
                }
            }
        }

        let vertex_entry_name = vertex_entry.clone();
        let pixel_entry_name = pixel_entry.clone();
        // `empty-layout`: a pipeline built with no vertex input element, beside the inputs the
        // module itself declares. A module that declares locations and a pipeline that supplies
        // none is a build-order bug; a module that declares none is a pass that reads no vertex
        // stream at all, and the empty layout is correct for it.
        if attributes.is_empty() {
            static EMPTY: AtomicU64 = AtomicU64::new(0);
            if EMPTY.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    kind = ?pipeline.kind,
                    bytes = pipeline.bytes.len(),
                    from_snapshot,
                    elements = elements.len(),
                    snapshot_bytes = pipeline.layout.len(),
                    declared_inputs = %super::reflect::interface(&vertex_words),
                    "empty-layout: this pipeline was built with no vertex input element, and the module's own inputs are beside it"
                );
            }
        }
        let vertex_stage = unsafe { Stage::new(device, &vertex_words, CString::new(vertex_entry.clone())?) }?;
        let pixel_stage = unsafe { Stage::new(device, &pixel_words, CString::new(pixel_entry.clone())?) }?;

        let mut reflections = [
            super::reflect::module(&vertex_words).unwrap_or_default(),
            super::reflect::module(&pixel_words).unwrap_or_default(),
        ];
        // A sampled slot's descriptor type follows the resource it names, not the shader's
        // declaration alone: a slot the module calls an image but whose resource is a buffer has
        // to be a `UNIFORM_TEXEL_BUFFER`, or the fill skips it and the fragment samples nothing.
        {
            let named = root_srv.and_then(|address| containing_id(resources, address));
            if let Some((buffer_resource, buffer_entry)) = named.filter(|(_, entry)| entry.is_buffer()) {
                let sampled_images = |module: &super::reflect::Module| {
                    module
                        .bindings
                        .iter()
                        .filter(|binding| matches!(binding.kind, super::reflect::Kind::SampledImage))
                        .count()
                };
                let declared_images = reflections.iter().map(sampled_images).max().unwrap_or(0);
                // Only a module that declares exactly one sampled image can be re-typed without
                // guessing which binding the root SRV fills. The shader keeps its own OpTypeImage,
                // so a descriptor built as UNIFORM_TEXEL_BUFFER against a declaration that says
                // SAMPLED_IMAGE is an invalid pipeline; with more than one image declared, nothing
                // is re-typed and the line below says which state it was.
                if declared_images == 1 {
                    let mut declared = 0u32;
                    let mut flipped = 0u64;
                    for module in reflections.iter_mut() {
                        if sampled_images(module) != 1 {
                            continue;
                        }
                        for binding in module.bindings.iter_mut() {
                            if matches!(binding.kind, super::reflect::Kind::SampledImage) {
                                binding.kind = super::reflect::Kind::SampledTexelBuffer;
                                declared = binding.format;
                                flipped += 1;
                            }
                        }
                    }
                    static TEXEL_SLOT: AtomicU64 = AtomicU64::new(0);
                    if flipped > 0 && TEXEL_SLOT.fetch_add(1, Ordering::Relaxed) < 16 {
                        tracing::warn!(
                            resource = format_args!("0x{buffer_resource:x}"),
                            format = declared,
                            bytes = buffer_entry.bytes,
                            slots = flipped,
                            "texel-slot: the sampled slot names a buffer, so its descriptor type follows the resource and the texel arm fills it"
                        );
                    }
                } else {
                    static TEXEL_SLOT_SKIP: AtomicU64 = AtomicU64::new(0);
                    if TEXEL_SLOT_SKIP.fetch_add(1, Ordering::Relaxed) < 8 {
                        tracing::warn!(
                            resource = format_args!("0x{buffer_resource:x}"),
                            sampled_images = declared_images,
                            retyped = if declared_images == 0 { "no-declaration" } else { "more-than-one: the slot cannot be identified" },
                            "texel-slot: the sampled slot names a buffer and the module does not declare exactly one sampled image, so the descriptors it fills are left as declared"
                        );
                    }
                }
            }
        }
        let borrowed: Vec<&super::reflect::Module> = reflections.iter().collect();
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let layouts = unsafe { descriptor::layouts(device, &borrowed, stages) }?;
        // A state that binds both the table (`b2`) and the data (`b31`) is the painting stage the fill has to follow:
        // its table page names the page its data binding reads, and only the module's own arithmetic knows which.
        let mut storage_bindings: Vec<u32> = Vec::new();
        for set in &layouts.sets {
            for entry in &set.bindings {
                if matches!(entry.kind, super::reflect::Kind::StorageBuffer)
                    && !storage_bindings.contains(&entry.binding)
                {
                    storage_bindings.push(entry.binding);
                }
            }
        }
        if storage_bindings.contains(&TABLE_BINDING) && storage_bindings.contains(&DATA_BINDING) {
            unsafe {
                self.resolve_state(key, &storage_bindings, resources, root_cbv, root_srv, table, read, sites)
            };
        }
        // The descriptors the two programs name, once per few states: a pipeline
        // the driver refuses with a generic error is usually a layout that does
        // not agree with the module, and this is the side of the comparison the
        // host owns.
        static NAMED: AtomicU64 = AtomicU64::new(0);
        if NAMED.fetch_add(1, Ordering::Relaxed) < 4 {
            let describe = |module: &super::reflect::Module| -> String {
                module
                    .bindings
                    .iter()
                    .map(|binding| {
                        format!(
                            "s{}/b{}/{:?}/x{}",
                            binding.set, binding.binding, binding.kind, binding.count
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            };
            tracing::info!(
                state = format_args!("0x{key:x}"),
                vertex = %describe(&reflections[0]),
                pixel = %describe(&reflections[1]),
                vertex_push = reflections[0].push_constants,
                pixel_push = reflections[1].push_constants,
                "the descriptors the state's own programs name"
            );
        }

        // The title's own fixed state, from the numbers its description holds.
        // One attachment, because the framebuffer this host builds for the list
        // has the one target it bound: a state that names four colour targets
        // gets a pass of one, and the log says so. A pass with as many
        // attachments as the state names is the next step for the G-buffer
        // lists, and it is not this one.
        let declared: Vec<vk::Format> = (0..state.targets().min(1))
            .filter_map(|index| format_of(state.target_format(index)))
            .collect();
        // The pipeline is used with the attachment the list bound, and Vulkan
        // requires the two formats to agree: when the description's own format
        // is one this host cannot map (or it names no target), the attachment
        // that is actually bound is the only format that can decide. The value
        // the description carried is logged rather than dropped, because a
        // disagreement here is either a layout this host reads wrong or a title
        // that names a format it does not bind.
        let formats: Vec<vk::Format> = if declared.is_empty() {
            let bound = self
                .current
                .and_then(|(resource, _)| self.targets.get(&resource))
                .map(|target| target.format);
            let Some(bound) = bound else {
                bail!("its targets are not a format this host can make, and no target is bound");
            };
            static UNMAPPED: AtomicU64 = AtomicU64::new(0);
            if UNMAPPED.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(
                    key = format_args!("0x{key:x}"),
                    declared_targets = state.targets(),
                    declared_format = state.target_format(0),
                    bound = ?bound,
                    "the state names no target format this host maps; the bound attachment decides"
                );
            }
            vec![bound]
        } else {
            declared
        };
        if state.targets() > 1 {
            // Recorded once per list shape by the caller's `skipped` list.
            let _ = state.targets();
        }
        let mut pipeline_state = State::screen(formats[0]);
        pipeline_state.targets = formats.iter().map(|format| Output::opaque(*format)).collect();
        // The pipeline's own description names the class; the list's `IASetPrimitiveTopology`
        // names the form inside that class, and Vulkan bakes it into the pipeline object, so
        // the recorded value is spent here, once per state, rather than at each draw.
        let declared = pipeline::topology(state.topology())
            .unwrap_or(vk::PrimitiveTopology::TRIANGLE_LIST);
        pipeline_state.topology = topology_used(declared, title_topology, draw_state());
        if draw_state()
            && let Some(value) = title_topology
            && pipeline_state.topology != declared
        {
            static FORM: AtomicU64 = AtomicU64::new(0);
            if FORM.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    title_topology = value,
                    declared = ?declared,
                    used = ?pipeline_state.topology,
                    "draw-state: the pipeline is built with the form the title's own topology asked for"
                );
            }
        } else if draw_state()
            && title_topology.is_some_and(|value| console_topology(value).is_none())
        {
            static REFUSED: AtomicU64 = AtomicU64::new(0);
            if REFUSED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    title_topology = format_args!("{value:?}", value = title_topology),
                    declared = ?declared,
                    used = ?pipeline_state.topology,
                    "draw-state: the title's topology is not one this host can draw; the pipeline keeps its class"
                );
            }
        }
        if let Some(blend) = state.blend(0) {
            pipeline_state.targets[0].blend = pipeline::Blend::d3d12(blend).unwrap_or(Output::opaque(formats[0]).blend);
            pipeline_state.targets[0].blend.enable = blend.enable;
        }
        pipeline_state.raster = pipeline::Raster::d3d12(state.raster()).unwrap_or(pipeline_state.raster);
        // `VICTORY_DEPTH_ATTACH=1`: the pass declares a depth attachment, so a
        // state that depth-tests runs with the state the title asked for instead
        // of having the test turned off. Without the switch the colour-only pass
        // is what it was, and the block below is the reason it exists.
        let depth_format = if depth_attach() {
            pipeline_state.depth_format = Some(vk::Format::D32_SFLOAT);
            static PASS: AtomicU64 = AtomicU64::new(0);
            if PASS.fetch_add(1, Ordering::Relaxed) < 3 {
                tracing::info!(attachments = "colour,depth", "the pass this host builds");
            }
            Some(vk::Format::D32_SFLOAT)
        } else {
            None
        };
        let asked = pipeline::Depth::d3d12(state.depth()).unwrap_or(pipeline_state.depth);
        if depth_format.is_none() && (asked.test || asked.write) {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::info!(
                    test = asked.test,
                    write = asked.write,
                    "the title's state depth-tests and this host has no depth image: the test is off"
                );
            }
            pipeline_state.depth = pipeline::Depth::OFF;
        } else {
            pipeline_state.depth = asked;
        }

        // `VICTORY_FORCE_CULL_NONE=1`: every one of the title's pipelines draws with culling
        // off. A wrongly-wound triangle is discarded silently and every draw in a game then
        // looks exactly like a draw that shades nothing, which is what ZA1 was: this host's own
        // fullscreen triangle, through the title's pipeline, produced no pixel while the same
        // triangle through this host's own pipeline painted.
        if std::env::var("VICTORY_FORCE_CULL_NONE").ok().as_deref() == Some("1") {
            let original = pipeline_state.raster.cull;
            if original != vk::CullModeFlags::NONE {
                pipeline_state.raster.cull = vk::CullModeFlags::NONE;
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 24 {
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        cull = format_args!("{original:?}->NONE"),
                        "raster-override: this state draws with culling off"
                    );
                }
            }
        }
        let mut attachments: Vec<vk::AttachmentDescription> = formats
            .iter()
            .map(|format| {
                vk::AttachmentDescription::default()
                    .format(*format)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            })
            .collect();
        let references: Vec<vk::AttachmentReference> = (0..formats.len())
            .map(|index| {
                vk::AttachmentReference::default()
                    .attachment(index as u32)
                    .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            })
            .collect();
        // The depth attachment and the subpass reference to it. Cleared at pass
        // begin: `ClearDepthStencilView` (slot 51) is still unimplemented here, so
        // the title's own clear value never reaches this pass.
        let depth_reference = vk::AttachmentReference::default()
            .attachment(formats.len() as u32)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        if let Some(format) = depth_format {
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(format)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            );
        }
        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&references);
        if depth_format.is_some() {
            subpass = subpass.depth_stencil_attachment(&depth_reference);
        }
        let pass_create = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(std::slice::from_ref(&subpass));
        let pass = unsafe { device.create_render_pass(&pass_create, None) }
            .context("creating the title's pass")?;

        let target = Pass::pass(pass, layouts.pipeline);
        // The side-by-side the two camps asked for: one line for every state this host builds,
        // in one format, carrying each field a driver looks at when it refuses a pipeline with a
        // generic error. A state that builds and one that does not can then be compared field by
        // field instead of inferred from what each attempt logged on its own.
        static SIDED: AtomicU64 = AtomicU64::new(0);
        if SIDED.fetch_add(1, Ordering::Relaxed) < 6 {
            let blend = pipeline_state.targets.first().map(|target| target.blend);
            let write = pipeline_state.targets.first().map(|target| target.write);
            let strides: Vec<u32> = input
                .as_ref()
                .map(|input| input.bindings.iter().map(|binding| binding.stride).collect())
                .unwrap_or_default();
            tracing::info!(
                state = format_args!("0x{key:x}"),
                bytes = pipeline.bytes.len(),
                record = pipeline.bytes.len() == 0x248 && !pipeline.bytes.starts_with(b"DXBC"),
                vertex_from_bake,
                pixel_from_bake,
                vertex_entry = %vertex_entry_name,
                pixel_entry = %pixel_entry_name,
                vertex_words = vertex_words.len(),
                pixel_words = pixel_words.len(),
                // The module's own SPIR-V version beside the instance's API version: a 1.5 module on a
                // 1.1 instance is invalid usage and a driver answers it with VK_ERROR_UNKNOWN.
                vertex_spirv = %format!("{}.{}", (vertex_words[1] >> 16) & 0xff, (vertex_words[1] >> 8) & 0xff),
                pixel_spirv = %format!("{}.{}", (pixel_words[1] >> 16) & 0xff, (pixel_words[1] >> 8) & 0xff),
                render_targets = pipeline_state.targets.len(),
                formats = ?formats,
                samples = ?pipeline_state.samples,
                depth_format = ?pipeline_state.depth_format,
                depth_test = pipeline_state.depth.test,
                depth_write = pipeline_state.depth.write,
                depth_compare = ?pipeline_state.depth.compare,
                polygon = ?pipeline_state.raster.fill,
                cull = ?pipeline_state.raster.cull,
                front_face = ?pipeline_state.raster.front_face,
                depth_clip = pipeline_state.raster.depth_clip,
                topology = ?pipeline_state.topology,
                blend_enable = ?blend.map(|blend| blend.enable),
                blend_src = ?blend.map(|blend| blend.source_colour),
                blend_dst = ?blend.map(|blend| blend.destination_colour),
                blend_write = ?write,
                push_constants = layouts.push_constants,
                sets = layouts.sets.len(),
                set_bindings = %layouts
                    .sets
                    .iter()
                    .map(|set| set.bindings.len().to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                vertex_bindings = ?input.as_ref().map(|input| input.bindings.len()),
                vertex_attributes = ?input.as_ref().map(|input| input.attributes.len()),
                strides = ?strides,
                // Asked of the module that was just built, not assumed from where it
                // came by: nothing staged so far declares physical storage buffers, and a
                // module that did would need a device feature this one may not offer.
                vertex_physical_storage = super::reflect::uses_physical_storage(&vertex_words),
                pixel_physical_storage = super::reflect::uses_physical_storage(&pixel_words),
                "the construction this state's pipeline is built from"
            );
        }
        fn rebuild<'a>(source: &pipeline::VertexInput<'a>) -> pipeline::VertexInput<'a> {
            pipeline::VertexInput {
                bindings: source.bindings,
                attributes: source.attributes,
            }
        }
        fn input_for<'a>(
            which: &Option<pipeline::VertexInput<'a>>,
        ) -> Option<pipeline::VertexInput<'a>> {
            which.as_ref().map(rebuild)
        }
        /// The module's own descriptor declarations, as `(set,binding,kind,count)` triples. The
        /// comparison that names a cause is a triple the module declares and the layout does not
        /// hold, so both sides are printed in the same line rather than inferred from each.
        fn declares(words: &[u32]) -> String {
            match super::reflect::module(words) {
                Ok(module) => {
                    let mut triples = module
                        .bindings
                        .iter()
                        .take(16)
                        .map(|binding| {
                            format!(
                                "{}:{}:{:?}:{}",
                                binding.set, binding.binding, binding.kind, binding.count
                            )
                        })
                        .collect::<Vec<_>>();
                    if module.bindings.len() > 16 {
                        triples.push(format!("+{}", module.bindings.len() - 16));
                    }
                    if module.push_constants > 0 {
                        triples.push(format!("push:{}", module.push_constants));
                    }
                    triples.join(",")
                }
                Err(error) => format!("unreadable({error})"),
            }
        }
        let created = unsafe {
            pipeline::create(
                device,
                &Graphics {
                    target: &target,
                    state: &pipeline_state,
                    vertex: &vertex_stage,
                    fragment: &pixel_stage,
                    input: input_for(&input),
                },
            )
        };
        // The stages live until both arms are done: the variant run hands fresh modules to the driver
        // while these are still valid, and the crash XBOX-23 found was a module destroyed before a
        // second create.
        let pipeline = match created {
            Ok(pipeline) => pipeline,
            Err(error) => {
                // Every field a driver looks at when it refuses a pipeline, printed for the state
                // that failed and for every one that fails: the side-by-side below is capped at six
                // builds and the failing state is thousands of builds in, which is why the refusal
                // has never been seen in the same terms as the successes. Once per state key, no
                // cap, and the same line for both creates -- `create=` says which one this is.
                {
                    static REFUSED: std::sync::Mutex<Vec<(u64, bool)>> =
                        std::sync::Mutex::new(Vec::new());
                    let fresh = {
                        let mut seen = REFUSED.lock().expect("the refusal budget");
                        let entry = (key, record_programs);
                        if seen.contains(&entry) {
                            false
                        } else {
                            seen.push(entry);
                            true
                        }
                    };
                    if fresh {
                        let blend = pipeline_state.targets.first().map(|target| target.blend);
                        let write = pipeline_state.targets.first().map(|target| target.write);
                        let strides: Vec<u32> = input
                            .as_ref()
                            .map(|input| input.bindings.iter().map(|binding| binding.stride).collect())
                            .unwrap_or_default();
                        let hex = |block: Option<[u8; 24]>| {
                            block
                                .map(|block| block.iter().map(|byte| format!("{byte:02x}")).collect::<String>())
                                .unwrap_or_else(|| "dxil".to_owned())
                        };
                        let dump = std::env::var("VICTORY_DUMP_MODULES")
                            .map(|dir| {
                                format!(
                                    "{dir}/vertex-{key:016x}.spv {dir}/pixel-{key:016x}.spv"
                                )
                            })
                            .unwrap_or_else(|_| "off".to_owned());
                        tracing::warn!(
                            create = if record_programs { "title-programs" } else { "stand-in" },
                            error = format_args!("{error:#}"),
                            state = format_args!("0x{key:x}"),
                            bytes = pipeline.bytes.len(),
                            record = pipeline.bytes.len() == 0x248 && !pipeline.bytes.starts_with(b"DXBC"),
                            vertex_from_bake,
                            pixel_from_bake,
                            vertex_identity = %hex(vertex_identity),
                            pixel_identity = %hex(pixel_identity),
                            dump = %dump,
                            vertex_entry = %vertex_entry_name,
                            pixel_entry = %pixel_entry_name,
                            vertex_entry_model = ?super::reflect::entry_point_model(&vertex_words),
                            pixel_entry_model = ?super::reflect::entry_point_model(&pixel_words),
                            vertex_declares = %declares(&vertex_words),
                            pixel_declares = %declares(&pixel_words),
                            vertex_in_module = %super::reflect::interface(&vertex_words),
                            pixel_in_module = %super::reflect::interface(&pixel_words),
                            attributes_handed = %input
                                .as_ref()
                                .map(|input| input
                                    .attributes
                                    .iter()
                                    .map(|attribute| format!(
                                        "loc{}:b{}@+{}+{:?}",
                                        attribute.location, attribute.binding, attribute.offset, attribute.format
                                    ))
                                    .collect::<Vec<_>>()
                                    .join(" "))
                                .unwrap_or_else(|| "none".to_owned()),
                            bindings_handed = %input
                                .as_ref()
                                .map(|input| input
                                    .bindings
                                    .iter()
                                    .map(|binding| format!("b{}:stride{}", binding.binding, binding.stride))
                                    .collect::<Vec<_>>()
                                    .join(" "))
                                .unwrap_or_else(|| "none".to_owned()),
                            record_declares = %RECORD_INPUT
                                .lock()
                                .ok()
                                .and_then(|slot| slot.clone())
                                .filter(|(stored, _)| *stored == key)
                                .map(|(_, elements)| {
                                    format!(
                                        "elements={} {}",
                                        elements.len(),
                                        elements
                                            .iter()
                                            .map(|(format, slot, offset, class)| format!("fmt{format}/slot{slot}/+{offset}/{class}"))
                                            .collect::<Vec<_>>()
                                            .join(" ")
                                    )
                                })
                                .unwrap_or_else(|| "not parsed for this state".to_owned()),
                            vertex_words = vertex_words.len(),
                            pixel_words = pixel_words.len(),
                            vertex_spirv = %format!("{}.{}", (vertex_words[1] >> 16) & 0xff, (vertex_words[1] >> 8) & 0xff),
                            pixel_spirv = %format!("{}.{}", (pixel_words[1] >> 16) & 0xff, (pixel_words[1] >> 8) & 0xff),
                            render_targets = pipeline_state.targets.len(),
                            formats = ?formats,
                            samples = ?pipeline_state.samples,
                            depth_format = ?pipeline_state.depth_format,
                            depth_test = pipeline_state.depth.test,
                            depth_write = pipeline_state.depth.write,
                            depth_compare = ?pipeline_state.depth.compare,
                            polygon = ?pipeline_state.raster.fill,
                            cull = ?pipeline_state.raster.cull,
                            front_face = ?pipeline_state.raster.front_face,
                            depth_clip = pipeline_state.raster.depth_clip,
                            topology = ?pipeline_state.topology,
                            blend_enable = ?blend.map(|blend| blend.enable),
                            blend_src = ?blend.map(|blend| blend.source_colour),
                            blend_dst = ?blend.map(|blend| blend.destination_colour),
                            blend_write = ?write,
                            push_constants = layouts.push_constants,
                            sets = layouts.sets.len(),
                            set_bindings = %layouts
                                .sets
                                .iter()
                                .map(|set| set.bindings.len().to_string())
                                .collect::<Vec<_>>()
                                .join(","),
                            vertex_bindings = ?input.as_ref().map(|input| input.bindings.len()),
                            vertex_attributes = ?input.as_ref().map(|input| input.attributes.len()),
                            strides = ?strides,
                            vertex_physical_storage = super::reflect::uses_physical_storage(&vertex_words),
                            pixel_physical_storage = super::reflect::uses_physical_storage(&pixel_words),
                            tid = thread_id(),
                            thread = %std::thread::current().name().unwrap_or("unnamed"),
                            "state-refused: the construction this state's pipeline was refused from"
                        );
                    }
                }
                // What we actually hand the driver for this state's sets and pipeline layout, and
                // the two push-constant sizes side by side: the range we declare against the block
                // the modules declare. A range narrower than the block is a VUID breach the driver
                // answers with the same generic error as everything else, and it is the last field
                // on this side nobody has compared.
                if std::env::var_os("VICTORY_LAYOUT_INFO").is_some() {
                    let bindings: Vec<String> = layouts
                        .sets
                        .iter()
                        .enumerate()
                        .flat_map(|(index, set)| {
                            set.bindings.iter().map(move |binding| {
                                format!(
                                    "s{index}/b{}/{:?}/count{}{}",
                                    binding.binding,
                                    binding.kind.descriptor_type(),
                                    if binding.count == 0 { reflect_reserve() } else { binding.count },
                                    if binding.count == 0 { "+PARTIALLY_BOUND" } else { "" }
                                )
                            })
                        })
                        .collect();
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        set_layouts = layouts.sets.len(),
                        bindings = %bindings.join(" "),
                        stage_flags = ?stages,
                        layout_flags = ?vk::DescriptorSetLayoutCreateFlags::empty(),
                        binding_flags_struct = %if layouts.sets.iter().any(|set| set.bindings.iter().any(|binding| binding.count == 0)) { "on pNext" } else { "none" },
                        declared_push_range = layouts.push_constants,
                        vertex_push_block = reflections.first().map(|module| module.push_constants),
                        pixel_push_block = reflections.get(1).map(|module| module.push_constants),
                        "layout-info: the descriptor sets and push ranges this state's pipeline is created with"
                    );
                }
                // `VICTORY_FIXED_COUNT_LAYOUT=1`: the same modules against a layout that holds every
                // binding they declare, at a fixed count of one and with no partially-bound flag.
                // The bare layout could not answer the layout question, because a shader that uses
                // set 0 binding 0 against a layout with no sets is invalid usage on its own account.
                if std::env::var_os("VICTORY_FIXED_COUNT_LAYOUT").is_some() {
                    let stages_here = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
                    match unsafe { descriptor::fixed(device, &borrowed, stages_here) } {
                        Ok(fixed) => {
                            let target = Pass::pass(pass, fixed.pipeline);
                            let built = unsafe {
                                pipeline::create(
                                    device,
                                    &Graphics {
                                        target: &target,
                                        state: &pipeline_state,
                                        vertex: &vertex_stage,
                                        fragment: &pixel_stage,
                                        input: input_for(&input),
                                    },
                                )
                            };
                            let detail = match &built {
                                Ok(_) => String::new(),
                                Err(error) => format!("{error:#}"),
                            };
                            if let Ok(pipeline) = built {
                                unsafe { device.destroy_pipeline(pipeline, None) };
                            }
                            unsafe { device.destroy_pipeline_layout(fixed.pipeline, None) };
                            tracing::warn!(
                                state = format_args!("0x{key:x}"),
                                created = detail.is_empty(),
                                error = %detail,
                                "fixed-count retry: the same modules against every binding at a count of one and no partially-bound flag"
                            );
                        }
                        Err(error) => tracing::warn!(
                            state = format_args!("0x{key:x}"),
                            created = false,
                            error = %format!("fixed layout: {error:#}"),
                            "fixed-count retry: the layout itself could not be built"
                        ),
                    }
                }
                // `VICTORY_BISECT=1`: feed the driver progressively simpler copies of the same two
                // modules, keeping every declaration and changing only bodies or single
                // instructions. The first variant that creates names the construct the driver
                // refuses. A variant that creates is not a correct program: these compute nothing
                // useful and exist to be compiled.
                if std::env::var_os("VICTORY_BISECT").is_some() {
                    let control = Pass::pass(pass, layouts.pipeline);
                    let attempt = |label: &str,
                                   vertex_words: &[u32],
                                   pixel_words: &[u32]| {
                        let vertex = unsafe {
                            Stage::new(
                                device,
                                vertex_words,
                                CString::new(vertex_entry.clone()).unwrap_or_default(),
                            )
                        };
                        let pixel = unsafe {
                            Stage::new(
                                device,
                                pixel_words,
                                CString::new(pixel_entry.clone()).unwrap_or_default(),
                            )
                        };
                        let (vertex, pixel) = match (&vertex, &pixel) {
                            (Ok(vertex), Ok(pixel)) => (vertex, pixel),
                            (Err(error), _) | (_, Err(error)) => {
                                tracing::warn!(
                                    state = format_args!("0x{key:x}"),
                                    variant = label,
                                    created = false,
                                    error = %format!("{error:#}"),
                                    "bisect: this variant could not become a module"
                                );
                                return;
                            }
                        };
                        let created = unsafe {
                            pipeline::create(
                                device,
                                &Graphics {
                                    target: &control,
                                    state: &pipeline_state,
                                    vertex,
                                    fragment: pixel,
                                    input: input_for(&input),
                                },
                            )
                        };
                        match &created {
                            Ok(pipeline) => {
                                unsafe { device.destroy_pipeline(*pipeline, None) };
                                tracing::warn!(
                                    state = format_args!("0x{key:x}"),
                                    variant = label,
                                    created = true,
                                    vertex_words = vertex_words.len(),
                                    pixel_words = pixel_words.len(),
                                    "bisect: this variant creates"
                                );
                            }
                            Err(error) => tracing::warn!(
                                state = format_args!("0x{key:x}"),
                                variant = label,
                                created = false,
                                vertex_words = vertex_words.len(),
                                pixel_words = pixel_words.len(),
                                error = %format!("{error:#}"),
                                "bisect: this variant is refused"
                            ),
                        }
                        unsafe {
                            vertex.destroy(device);
                            pixel.destroy(device);
                        }
                    };
                    let hollow = |words: &[u32]| -> Vec<u32> {
                        let mut copy = words.to_vec();
                        let note =
                            super::bisect::apply(&mut copy, super::bisect::Variant::HollowBody);
                        tracing::warn!(
                            state = format_args!("0x{key:x}"),
                            note = %note,
                            words = copy.len(),
                            "bisect: hollowed a module"
                        );
                        copy
                    };
                    attempt("control", &vertex_words, &pixel_words);
                    let hollow_vertex = hollow(&vertex_words);
                    let hollow_pixel = hollow(&pixel_words);
                    attempt("hollow-both", &hollow_vertex, &hollow_pixel);
                    attempt("hollow-vertex-real-pixel", &hollow_vertex, &pixel_words);
                    attempt("real-vertex-hollow-pixel", &vertex_words, &hollow_pixel);
                    // One class of the vertex's 64-bit population at a time, against the real
                    // pixel, which is known to create against a hollow vertex: the class that is
                    // refused names the construct, where `int64-null` only names the stage.
                    attempt("class-control-real-vertex", &vertex_words, &pixel_words);
                    // The lowered pair itself, and the same pair with the one instruction the
                    // multiply lowering adds taken out: together they say whether the driver
                    // objects to `OpUMulExtended` or to the 64-bit re-pack around it.
                    {
                        let mut copy = vertex_words.clone();
                        let note = super::bisect::apply(
                            &mut copy,
                            super::bisect::Variant::ExtendedMultiplyToNull,
                        );
                        tracing::warn!(
                            state = format_args!("0x{key:x}"),
                            note = %note,
                            "bisect: nulled the extended multiplies of the lowered vertex"
                        );
                        attempt("post-null-umul", &copy, &pixel_words);
                    }
                    attempt("class-control-hollow-pixel", &vertex_words, &hollow_pixel);
                    for variant in [
                        super::bisect::Variant::Int64PacksToNull,
                        super::bisect::Variant::Int64AddsToNull,
                        super::bisect::Variant::Int64MulsToNull,
                        super::bisect::Variant::Int64RecoveriesToNull,
                        super::bisect::Variant::Int64InsertsToNull,
                        super::bisect::Variant::Int64SelectsToNull,
                        super::bisect::Variant::Int64ComparesToNull,
                    ] {
                        let mut vertex_copy = vertex_words.clone();
                        let note = super::bisect::apply(&mut vertex_copy, variant);
                        let label = variant.name().to_owned();
                        tracing::warn!(
                            state = format_args!("0x{key:x}"),
                            variant = %label,
                            vertex = %note,
                            "bisect: transformed the vertex only"
                        );
                        attempt(&label, &vertex_copy, &pixel_words);
                    }
                    for variant in [
                        super::bisect::Variant::SubgroupToNull,
                        super::bisect::Variant::Int64ToNull,
                        super::bisect::Variant::StaticIndexZero,
                    ] {
                        let mut vertex_copy = vertex_words.clone();
                        let mut pixel_copy = pixel_words.clone();
                        let vertex_note = super::bisect::apply(&mut vertex_copy, variant);
                        let pixel_note = super::bisect::apply(&mut pixel_copy, variant);
                        let label = variant.name().to_owned();
                        tracing::warn!(
                            state = format_args!("0x{key:x}"),
                            variant = %label,
                            vertex = %vertex_note,
                            fragment = %pixel_note,
                            "bisect: transformed a module"
                        );
                        attempt(&label, &vertex_copy, &pixel_copy);
                    }
                }
                // The one datum that separates a layout problem from everything else: the same
                // module pair, the same pass, the same fixed-function state, created once more
                // against a layout with no descriptor sets at all. `VICTORY_BARE_LAYOUT=1` and off
                // otherwise: it has answered its question (a bare layout is refused exactly like
                // the reflected one), it costs a driver call on every failed create, and a create
                // that violates the descriptor rule on purpose is not something a window should do
                // unasked.
                if std::env::var_os("VICTORY_BARE_LAYOUT").is_some() {
                    let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
                    let (built_against_bare, detail) =
                        match unsafe { descriptor::bare(device, layouts.push_constants, stages) } {
                            Ok(bare) => {
                                let target = Pass::pass(pass, bare.pipeline);
                                let built = unsafe {
                                    pipeline::create(
                                        device,
                                        &Graphics {
                                            target: &target,
                                            state: &pipeline_state,
                                            vertex: &vertex_stage,
                                            fragment: &pixel_stage,
                                            input: input_for(&input),
                                        },
                                    )
                                };
                                let detail = match &built {
                                    Ok(_) => String::new(),
                                    Err(error) => format!("{error:#}"),
                                };
                                if let Ok(pipeline) = built {
                                    unsafe { device.destroy_pipeline(pipeline, None) };
                                }
                                unsafe { device.destroy_pipeline_layout(bare.pipeline, None) };
                                (detail.is_empty(), detail)
                            }
                            Err(error) => (false, format!("bare layout: {error:#}")),
                        };
                    tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        created = built_against_bare,
                        error = %detail,
                        "bare-layout retry: the same modules against a layout with no descriptor sets"
                    );
                }
                if std::env::var_os("VICTORY_PIPELINE_VARIANTS").is_some() {
                    unsafe {
                        try_variants(
                            device,
                            pass,
                            &pipeline_state,
                            input.as_ref(),
                            stand_in,
                            colour,
                            key,
                        )
                    }
                }
                if std::env::var_os("VICTORY_PIPELINE_CROSS").is_some() {
                    unsafe {
                        try_cross(device, pass, &pipeline_state, input.as_ref(), key)
                    }
                }
                if std::env::var("VICTORY_PIPELINE_LAYOUT").ok().as_deref() == Some("1") {
                    unsafe {
                        probe_layouts(
                            device,
                            &target,
                            &pipeline_state,
                            input.as_ref(),
                            key,
                            (&vertex_words, &vertex_entry),
                            (&pixel_words, &pixel_entry),
                        )
                    }
                }
                if std::env::var("VICTORY_PIPELINE_PIECES").ok().as_deref() == Some("1") {
                    unsafe {
                        let (stand_in_vertex, stand_in_entry) = stand_in(true, colour)?;
                        let (stand_in_pixel, stand_in_pixel_entry) = stand_in(false, colour)?;
                        probe_pairings(
                            device,
                            &target,
                            &pipeline_state,
                            input.as_ref(),
                            key,
                            (&vertex_words, &vertex_entry),
                            (&pixel_words, &pixel_entry),
                            (&stand_in_vertex, &stand_in_entry),
                            (&stand_in_pixel, &stand_in_pixel_entry),
                        );
                        tracing::info!(
                            state = format_args!("0x{key:x}"),
                            elements = input.as_ref().map(|input| input.attributes.len()).unwrap_or(0),
                            bindings = ?input.as_ref().map(|input| input
                                .bindings
                                .iter()
                                .map(|binding| format!("{}:stride{}", binding.binding, binding.stride))
                                .collect::<Vec<_>>()),
                            attributes = %input
                                .as_ref()
                                .map(|input| input
                                    .attributes
                                    .iter()
                                    .map(|attribute| format!(
                                        "loc{}:b{}@{}+{:?}",
                                        attribute.location, attribute.binding, attribute.offset, attribute.format
                                    ))
                                    .collect::<Vec<_>>()
                                    .join(","))
                                .unwrap_or_default(),
                            isg1 = %victory_shader::signature_head(vertex),
                            "pipeline-pieces: the layout the pipeline is handed beside the module's own signature"
                        );
                    }
                }
                unsafe {
                    vertex_stage.destroy(device);
                    pixel_stage.destroy(device);
                    device.destroy_render_pass(pass, None);
                }
                return Err(error).context("creating the title's pipeline");
            }
        };
        unsafe {
            vertex_stage.destroy(device);
            pixel_stage.destroy(device);
        }

        // Descriptors: one slot per binding the modules declare, filled from the
        // root views the list bound. The mapping is positional and said so: the
        // first root CBV goes in the first uniform slot and the first root SRV in
        // the first sampled slot.
        let pool = unsafe { descriptor::pool(device, &layouts) }?;
        let set_layouts = layouts.handles();
        let allocate = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&set_layouts);
        let sets = unsafe { device.allocate_descriptor_sets(&allocate) }
            .context("allocating the title's descriptor sets")?;

        let mut storage_slots: Vec<(usize, u32)> = Vec::new();
        let mut buffers: Vec<(vk::Buffer, vk::DeviceMemory)> = Vec::new();
        let mut texel_views: Vec<vk::BufferView> = Vec::new();
        let mut texel_sampled: Vec<u64> = Vec::new();
        let mut images: Vec<Image> = Vec::new();
        let mut buffer_infos: Vec<vk::DescriptorBufferInfo> = Vec::new();
        let mut image_infos: Vec<vk::DescriptorImageInfo> = Vec::new();
        let mut kinds: Vec<(usize, u32, vk::DescriptorType)> = Vec::new();
        let mut samplers: Vec<vk::Sampler> = Vec::new();
        let mut sampled: Vec<(u32, u32, u64, vk::DescriptorType)> = Vec::new();
        // Which sampled slot of this set is being filled, so a root descriptor
        // table is read in the order the set names its textures.
        let mut sampled_at = 0usize;
        for (index, set) in sets.iter().enumerate() {
            let _ = set;
            // What the layout this host built actually holds, for the first few
            // builds: a slot that stays unwritten has to be told apart from a
            // slot that was never in the layout at all.
            static FILLING: AtomicU64 = AtomicU64::new(0);
            for binding in layouts.set(index) {
                if FILLING.fetch_add(1, Ordering::Relaxed) < 24 {
                    tracing::warn!(
                        state = format!("0x{key:x}"),
                        set = index,
                        binding = binding.binding,
                        kind = ?binding.kind,
                        count = binding.count,
                        "filling a descriptor"
                    );
                }
                match binding.kind {
                    super::reflect::Kind::UniformBuffer => {
                        let Some(address) = root_cbv else { continue };
                        // A root constant buffer is a GPU virtual address, and
                        // this host only copies what it can name: a resource the
                        // loader recorded and this process owns. A size guessed
                        // here would read past the title's own buffer.
                        let Some(entry) = containing(resources, address) else {
                            bail!(
                                "the root constant buffer at 0x{address:x} is not inside a resource this host recorded"
                            );
                        };
                        let offset = address - entry.address;
                        let size = entry.bytes.saturating_sub(offset).clamp(16, 0x10000);
                        let (buffer, allocated) =
                            unsafe { self.uniform(device, memory, address, size)? };
                        buffer_infos.push(
                            vk::DescriptorBufferInfo::default()
                                .buffer(buffer)
                                .offset(0)
                                .range(size),
                        );
                        kinds.push((index, binding.binding, vk::DescriptorType::UNIFORM_BUFFER));
                        buffers.push((buffer, allocated));
                    }
                    super::reflect::Kind::StorageBuffer => {
                        storage_slots.push((index, binding.binding));
                        // Part 199: the arena at window offset 0, for the two bindings the console's modules
                        // resolve their own addresses through.
                        if arena_zero()
                            && (binding.binding == DATA_BINDING || binding.binding == TABLE_BINDING)
                            && let Some((id, entry)) = arena_resource(resources)
                        {
                            let arena_bytes = entry.bytes;
                            let _ = unsafe { self.gpu_resource(device, memory, id, arena_bytes) };
                            if let Some((buffer, held)) = self.gpu_resource_object(id) {
                                arena_note(id, vk::Handle::as_raw(buffer), held, true);
                                buffer_infos.push(
                                    vk::DescriptorBufferInfo::default()
                                        .buffer(buffer)
                                        .offset(0)
                                        .range(held),
                                );
                                kinds.push((index, binding.binding, vk::DescriptorType::STORAGE_BUFFER));
                                static ARENA_LINES: AtomicU64 = AtomicU64::new(0);
                                if ARENA_LINES.fetch_add(1, Ordering::Relaxed) < 4 {
                                    tracing::warn!(
                                        state = format_args!("0x{key:x}"),
                                        set = index,
                                        binding = binding.binding,
                                        id = format_args!("0x{id:x}"),
                                        buffer = format_args!("0x{:x}", vk::Handle::as_raw(buffer)),
                                        bytes = held,
                                        window_offset = 0,
                                        "arena-bound: the console buffer itself is the data window, at offset 0"
                                    );
                                }
                                continue;
                            }
                            arena_note(id, 0, arena_bytes, false);
                        }
                        // A console module's memory binding: its own window, and
                        // nothing per draw. This is the one place a shader's
                        // addresses come from, so a host that binds it here has
                        // the whole memory model for the title's own code --
                        // and each binding gets its own buffer, because the
                        // painting stage's `b2` and `b31` hold different pages.
                        let (buffer, bytes) = unsafe { self.ensure_window(device, memory, binding.binding)? };
                        buffer_infos.push(
                            vk::DescriptorBufferInfo::default()
                                .buffer(buffer)
                                .offset(0)
                                .range(bytes),
                        );
                        kinds.push((index, binding.binding, vk::DescriptorType::STORAGE_BUFFER));
                    }
                    super::reflect::Kind::CombinedImageSampler | super::reflect::Kind::SampledImage => {
                        // A root SRV names a resource by address; a root
                        // descriptor table names its first descriptor, which
                        // names the resource. Both are the same resource at the
                        // point a shader samples it, and the table's first entry
                        // is the only one this host can identify without the
                        // root signature's own layout.
                        let ordinal = sampled_at;
                        sampled_at += 1;
                        // A root SRV first, but only when it names something a
                        // shader can sample: the frame-painting list's root view
                        // lands inside the arena that the descriptor heap's span
                        // overlaps, which is a buffer and not a texture, and
                        // stopping there skipped the table that holds the real
                        // one. A buffer falls through to the table.
                        let named = match (root_srv, table) {
                            (Some(address), table_handle) => containing_id(resources, address)
                                .filter(|(_, entry)| !entry.is_buffer())
                                .or_else(|| {
                                    table_handle
                                        .and_then(|handle| table_texture(read, resources, handle, ordinal))
                                }),
                            (None, Some(handle)) => table_texture(read, resources, handle, ordinal),
                            _ => None,
                        };
                        let Some((resource, entry)) = named else {
                            static NAMED_NOTHING: AtomicU64 = AtomicU64::new(0);
                            if NAMED_NOTHING.fetch_add(1, Ordering::Relaxed) < 8 {
                                tracing::warn!(
                                    state = format!("0x{key:x}"),
                                    ordinal,
                                    root_srv = ?root_srv,
                                    table = ?table,
                                    "srv-named-nothing: this sampled slot was left unwritten"
                                );
                            }
                            continue;
                        };
                        note_resource_op(resource, "reads", self.frames);
                        if entry.is_buffer() {
                            continue;
                        }
                        if entry.address != 0 && self.sampled_address.is_none() {
                            self.sampled_address = Some(entry.address);
                            tracing::warn!(
                                resource = format!("0x{resource:x}"),
                                address = format!("0x{:x}", entry.address),
                                page = format!("0x{:x}", entry.address & !0xFFFFu64),
                                "sampled-page: the window follows the stage that paints"
                            );
                        }
                        // A resource this frame has drawn into is sampled from the
                        // port's own image; anything else keeps the upload.
                        if let Some((view, sampler)) =
                            unsafe { self.sampled_target(device, resource, entry) }
                        {
                            {
                                static FROM_TARGET: std::sync::Mutex<Vec<u64>> =
                                    std::sync::Mutex::new(Vec::new());
                                let fresh = {
                                    let mut seen = FROM_TARGET.lock().expect("the from-target lock");
                                    if seen.contains(&resource) || seen.len() >= 64 {
                                        false
                                    } else {
                                        seen.push(resource);
                                        true
                                    }
                                };
                                if fresh {
                                    let head = if entry.address != 0 && entry.bytes >= 16 {
                                        let mut bytes = [0u8; 16];
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                entry.address as *const u8,
                                                bytes.as_mut_ptr(),
                                                16,
                                            );
                                        }
                                        bytes
                                            .iter()
                                            .map(|byte| format!("{byte:02x}"))
                                            .collect::<String>()
                                    } else {
                                        "short".to_owned()
                                    };
                                    tracing::info!(
                                        resource = format!("0x{resource:x}"),
                                        is_target = true,
                                        format = entry.format(),
                                        extent = format!("{}x{}", entry.width(), entry.height()),
                                        bytes = entry.bytes,
                                        head = %head,
                                        "srv-uploaded-from-title"
                                    );
                                }
                            }
                            image_infos.push(
                                vk::DescriptorImageInfo::default()
                                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                                    .image_view(view)
                                    .sampler(sampler),
                            );
                            kinds.push((index, binding.binding, binding.kind.descriptor_type()));
                            sampled.push((
                                index as u32,
                                binding.binding,
                                resource,
                                binding.kind.descriptor_type(),
                            ));
                            self.remember_sample(resource, entry);
                            continue;
                        }
                        // One line per sampled resource, whichever arm it took: `is_target`
                        // alone decides whether the fault is a missing upload or a binding that
                        // refused a target this executor already has.
                        static UPLOADED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
                        let fresh_upload = {
                            let mut seen = UPLOADED.lock().expect("the upload census lock");
                            if seen.contains(&resource) || seen.len() >= 64 {
                                false
                            } else {
                                seen.push(resource);
                                true
                            }
                        };
                        if fresh_upload {
                            // The memory the upload reads, as it is at this instant: if these
                            // bytes are zero the snapshot was taken before the title wrote, and
                            // the image is empty for the rest of the run.
                            let head = if entry.address != 0 && entry.bytes >= 16 {
                                let mut bytes = [0u8; 16];
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        entry.address as *const u8,
                                        bytes.as_mut_ptr(),
                                        16,
                                    );
                                }
                                bytes
                                    .iter()
                                    .map(|byte| format!("{byte:02x}"))
                                    .collect::<String>()
                            } else {
                                "short".to_owned()
                            };
                            let zero = entry.address != 0
                                && entry.bytes >= 16
                                && head.chars().all(|digit| digit == '0');
                            tracing::info!(
                                resource = format!("0x{resource:x}"),
                                is_target = self.targets.contains_key(&resource),
                                format = entry.format(),
                                extent = format!("{}x{}", entry.width(), entry.height()),
                                bytes = entry.bytes,
                                address = format!("0x{:x}", entry.address),
                                head = %head,
                                all_zero = zero,
                                "srv-uploaded-from-title"
                            );
                        }
                        let full = self.targets.values().any(|target| {
                            target.extent.width == entry.width() as u32
                                && target.extent.height == entry.height()
                        });
                        let made = unsafe { self.texture(device, memory, entry)? };
                        if full && resolve_prints() {
                            self.probe_pending.push((resource, images.len()));
                        }
                        image_infos.push(
                            vk::DescriptorImageInfo::default()
                                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                                .image_view(made.view)
                                .sampler(made.sampler),
                        );
                        kinds.push((index, binding.binding, binding.kind.descriptor_type()));
                        sampled.push((
                            index as u32,
                            binding.binding,
                            resource,
                            binding.kind.descriptor_type(),
                        ));
                        self.remember_sample(resource, entry);
                        images.push(made);
                    }
                    super::reflect::Kind::StorageTexelBuffer
                    | super::reflect::Kind::SampledTexelBuffer => {
                        // A texel buffer is a buffer SRV: D3D12 reads it through a descriptor
                        // naming a buffer, and Vulkan needs a `VkBufferView` whose format is
                        // exactly the fetch's -- a scalar fetch and an `R32G32B32A32_UINT` view
                        // are not the same read, and the pair is rejected. The console
                        // container's own `ImageFormat` is usually undeclared (`0`), so the
                        // shape comes from the module's fetch when it is.
                        let ordinal = sampled_at;
                        sampled_at += 1;
                        let named = match (root_srv, table) {
                            (Some(address), handle) => containing_id(resources, address)
                                .filter(|(_, entry)| entry.is_buffer())
                                .or_else(|| {
                                    handle.and_then(|handle| {
                                        table_texture(read, resources, handle, ordinal)
                                    })
                                })
                                .or_else(|| containing_id(resources, address)),
                            (None, Some(handle)) => {
                                table_texture(read, resources, handle, ordinal)
                            }
                            _ => None,
                        };
                        let fetch = super::interface::texel_fetch(
                            &vertex_words,
                            index as u32,
                            binding.binding,
                        )
                        .or_else(|| {
                            super::interface::texel_fetch(
                                &pixel_words,
                                index as u32,
                                binding.binding,
                            )
                        });
                        let format = declared_texel_format(binding.format).or_else(|| {
                            fetch.and_then(|(components, kind)| {
                                texel_view_format(components, kind)
                            })
                        });
                        static TEXEL: AtomicU64 = AtomicU64::new(0);
                        const TEXEL_CAP: u64 = 16;
                        let say = |bound: bool, size: u64, reason: &str| {
                            if TEXEL.fetch_add(1, Ordering::Relaxed) < TEXEL_CAP {
                                tracing::warn!(
                                    state = format_args!("0x{key:x}"),
                                    set = index,
                                    binding = binding.binding,
                                    kind = ?binding.kind,
                                    declared_format = binding.format,
                                    format = ?format,
                                    fetch = ?fetch,
                                    fetch_reason = if fetch.is_none() {
                                        super::interface::texel_fetch_why(&pixel_words, index as u32, binding.binding)
                                    } else {
                                        "a-fetch-was-found"
                                    },
                                    resource = named
                                        .map(|(resource, _)| format!("0x{resource:x}"))
                                        .unwrap_or_else(|| "none".to_owned()),
                                    bytes = size,
                                    bound = if bound { "yes" } else { "no" },
                                    reason,
                                    "texel-buffer: a buffer SRV and the view this host made for it"
                                );
                            }
                        };
                        // The title tells us what the view is: the SRV descriptor it wrote
                        // into the heap names a `DXGI_FORMAT`, and a typed buffer view must
                        // be made at exactly that format. Inference from the load type is the
                        // fallback, and `source=none` says plainly that neither answered.
                        let mut mapped_vk = format;
                        let mut format_d3d = binding.format;
                        let mut format_dimension = 0u32;
                        let mut format_source = if format.is_some() { "declared" } else { "none" };
                        let mut declared_by_title = None;
                        if let Some(address) = root_srv {
                            // The loader's own record of the create call is the title's word; the
                            // bytes at the slot hold a handle, so they are only read beside it.
                            declared_by_title = srv_format_of(address);
                            let mut head = [0u8; 16];
                            if read(address, &mut head) {
                                format_d3d = u32::from_le_bytes(
                                    head[0..4].try_into().expect("four bytes"),
                                );
                                format_dimension = u32::from_le_bytes(
                                    head[4..8].try_into().expect("four bytes"),
                                );
                            }
                        }
                        // `root_srv` is only sometimes a slot this loader wrote: the title also
                        // passes constant-buffer addresses and its own heap handles there, and the
                        // bytes at one of those read as `2275, 3812, -1.0f`. The table handle is the
                        // other answer the root signature gives, so ask its slots too, bounded.
                        let mut declared_slot = None;
                        if declared_by_title.is_some() {
                            declared_slot = root_srv;
                        }
                        if declared_by_title.is_none()
                            && let Some(base) = table
                        {
                            for step in 0..4u64 {
                                let slot = base + step * 0x20;
                                if let Some(declared) = srv_format_of(slot) {
                                    declared_by_title = Some(declared);
                                    declared_slot = Some(slot);
                                    break;
                                }
                            }
                        }
                        let mut unmapped = None;
                        if let Some((declared, dimension)) = declared_by_title {
                            format_d3d = declared;
                            format_dimension = dimension;
                            if let Some(mapped) = dxgi_format(declared) {
                                mapped_vk = Some(mapped);
                                format_source = "descriptor";
                            } else if declared != 0 {
                                unmapped = Some(declared);
                            }
                        }
                        if mapped_vk.is_none() {
                            if let Some(done) = fetch.and_then(|(components, kind)| {
                                texel_view_format(components, kind)
                            }) {
                                mapped_vk = Some(done);
                                format_source = "inferred";
                            }
                        }
                        {
                            static SRV_FORMAT: AtomicU64 = AtomicU64::new(0);
                            if SRV_FORMAT.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    state = format_args!("0x{key:x}"),
                                    slot = binding.binding,
                                    heap_entry = format_args!(
                                        "0x{}",
                                        declared_slot.map(|address| format!("{address:x}"))
                                            .unwrap_or_else(|| "none".to_owned())
                                    ),
                                    format_d3d,
                                    dimension = format_dimension,
                                    mapped_vk = ?mapped_vk,
                                    source = format_source,
                                    "srv-format: the format the title wrote into its SRV, and the Vulkan format it maps to"
                                );
                            }
                        }
                        if mapped_vk.is_none() && let Some((name, forced)) = texel_format_override() {
                            static FORCED_FORMAT: AtomicU64 = AtomicU64::new(0);
                            if FORCED_FORMAT.fetch_add(1, Ordering::Relaxed) < 8 {
                                let first = match named.map(|(_, entry)| entry.address) {
                                    Some(address) if address != 0 => {
                                        let mut word = [0u8; 4];
                                        if read(address, &mut word) {
                                            format!("0x{}", u32::from_le_bytes(word))
                                        } else {
                                            "unreadable".to_owned()
                                        }
                                    }
                                    _ => "no address".to_owned(),
                                };
                                tracing::warn!(
                                    state = format_args!("0x{key:x}"),
                                    slot = binding.binding,
                                    name,
                                    forced = ?forced,
                                    first_texel = %first,
                                    "texel-format: the title's declaration could not be read, so this arm binds the named format"
                                );
                            }
                            mapped_vk = Some(forced);
                            format_source = "forced";
                        }
                        if let Some(value) = unmapped {
                            // A format this host cannot map is the title telling us something we
                            // have not learned; guessing one would hide it behind a bound slot.
                            static UNMAPPED: AtomicU64 = AtomicU64::new(0);
                            if UNMAPPED.fetch_add(1, Ordering::Relaxed) < 8 {
                                tracing::warn!(
                                    state = format_args!("0x{key:x}"),
                                    slot = binding.binding,
                                    value,
                                    "format_unmapped: the title declared a format this host cannot map, so the slot stays unbound"
                                );
                            }
                            continue;
                        }
                        let Some(format) = mapped_vk else {
                            say(false, 0, "no format: the descriptor, the container and the fetch all name none");
                            continue;
                        };
                        let readable = named.filter(|(_, entry)| {
                            entry.address != 0 && entry.bytes >= 4 && entry.is_buffer()
                        });
                        // The view covers the resource's own range: a shader that indexes by byte
                        // offset lands tens of megabytes in, and a capped view cannot reach there.
                        let (address, size) = match readable {
                            Some((_, entry)) => (entry.address, entry.bytes.max(4)),
                            None => (0, TEXEL_BYTES),
                        };
                        if let Some((resource, _)) = readable {
                            note_resource_op(resource, "reads", self.frames);
                        }
                        // Captured here, before any format mapping decides whether this binding can be bound at
                        // all: the page the fragment samples is a property of the descriptor, not of the host's
                        // ability to guess a Vulkan format for it, and a capture that only ran when a format was
                        // guessed was silent in exactly the arms that needed it.
                        if address != 0 {
                            note_texel_resource(address, size);
                        }
                        let cached = self.texel_cache.get(&(address, size, format)).copied();
                        let (buffer, allocated, view) = match cached {
                            Some((buffer, allocated, view)) => (buffer, allocated, view),
                            None => {
                                let (buffer, allocated) = unsafe {
                                    self.texel(device, memory, address, size, address == 0)?
                                };
                                let view = unsafe {
                                    device.create_buffer_view(
                                        &vk::BufferViewCreateInfo::default()
                                            .buffer(buffer)
                                            .format(format)
                                            .offset(0)
                                            .range(size),
                                        None,
                                    )
                                }
                                .context("a texel buffer view")?;
                                self.texel_cache.insert((address, size, format), (buffer, allocated, view));
                                (buffer, allocated, view)
                            }
                        };
                        {
                            // Several offsets, because a zero at offset 0 says nothing about a 174 MB buffer:
                            // these are read straight out of the title's own bytes at the address the view covers.
                            static PROBE: AtomicU64 = AtomicU64::new(0);
                            if PROBE.fetch_add(1, Ordering::Relaxed) < 16 {
                                let read_at = |offset: u64| -> String {
                                    if offset + 4 > size {
                                        return "beyond-view".to_owned();
                                    }
                                    let mut word = [0u8; 4];
                                    if read(address + offset, &mut word) {
                                        format!("0x{}", u32::from_le_bytes(word))
                                    } else {
                                        "unreadable".to_owned()
                                    }
                                };
                                let resource_bytes = readable.map(|(_, entry)| entry.bytes).unwrap_or(0);
                                let covers = if resource_bytes == 0 {
                                    0
                                } else {
                                    (size.saturating_mul(100) / resource_bytes).min(100)
                                };
                                tracing::warn!(
                                    state = format_args!("0x{key:x}"),
                                    slot = binding.binding,
                                    format = ?format,
                                    covers = %format!("{covers}%"),
                                    bytes = size,
                                    at_0 = %read_at(0),
                                    at_64 = %read_at(64),
                                    at_1mi = %read_at(1 << 20),
                                    at_16mi = %read_at(16 << 20),
                                    at_32mi = %read_at(32 << 20),
                                    at_64mi = %read_at(64 << 20),
                                    at_96mi = %read_at(96 << 20),
                                    at_128mi = %read_at(128 << 20),
                                    at_160mi = %read_at(160 << 20),
                                    at_180mi = %read_at(180 << 20),
                                    "texel-probe: the bound format, the range it covers, and the title's own dwords at eight offsets"
                                );
                                // One pass over the resource in 4 KiB pages, each read whole: a page head is not a page,
                                // and a record at +32 is invisible to a four-byte probe. The first page that holds
                                // anything answers "empty heap" against "data further in" in one line, and a page this
                                // host cannot read is counted rather than passed over as empty.
                                let pages = size / 4096;
                                let mut first = None;
                                let mut page = 0u64;
                                let mut unreadable = 0u64;
                                let mut block = vec![0u8; 4096];
                                while page < pages {
                                    if !read(address + page * 4096, &mut block) {
                                        unreadable += 1;
                                        page += 1;
                                        continue;
                                    }
                                    let held = block
                                        .chunks_exact(4)
                                        .position(|word| word != [0u8, 0u8, 0u8, 0u8]);
                                    if let Some(at) = held {
                                        let word = u32::from_le_bytes([
                                            block[at * 4],
                                            block[at * 4 + 1],
                                            block[at * 4 + 2],
                                            block[at * 4 + 3],
                                        ]);
                                        first = Some((page * 4096 + at as u64 * 4, word));
                                        break;
                                    }
                                    page += 1;
                                }
                                tracing::warn!(
                                    state = format_args!("0x{key:x}"),
                                    slot = binding.binding,
                                    resource = format_args!("0x{address:x}"),
                                    bytes = size,
                                    pages,
                                    scanned = page.min(pages),
                                    sample = "every page read whole",
                                    unreadable,
                                    first_nonzero = first
                                        .map(|(offset, word)| format!("off=0x{offset:x} dword=0x{word:08x}"))
                                        .unwrap_or_else(|| {
                                            format!(
                                                "none: all {pages} pages read whole and every dword is zero (unreadable={unreadable})"
                                            )
                                        }),
                                    "texel-scan: the first 4 KiB page of the bound range that holds anything"
                                );
                                match super::interface::texel_index_constant(&pixel_words, index as u32, binding.binding) {
                                    Some(coordinate) => tracing::warn!(
                                        state = format_args!("0x{key:x}"),
                                        slot = binding.binding,
                                        coordinate,
                                        byte_offset = format_args!("0x{:x}", u64::from(coordinate) * 4),
                                        dword = %{
                                            let mut word = [0u8; 4];
                                            let at = address + u64::from(coordinate) * 4;
                                            if read(at, &mut word) {
                                                format!("0x{}", u32::from_le_bytes(word))
                                            } else {
                                                "beyond_view".to_owned()
                                            }
                                        },
                                        "texel-index: the constant coordinate this module fetches at"
                                    ),
                                    None => tracing::warn!(
                                        state = format_args!("0x{key:x}"),
                                        slot = binding.binding,
                                        "texel-index: cannot compute reason=coordinate-is-not-a-constant: the module computes this index at run time and this host does not evaluate it"
                                    ),
                                }
                            }
                        }
                        {
                            static VIEW: AtomicU64 = AtomicU64::new(0);
                            if VIEW.fetch_add(1, Ordering::Relaxed) < 16 {
                                let resource_bytes = readable.map(|(_, entry)| entry.bytes).unwrap_or(0);
                                let covers = if resource_bytes == 0 {
                                    0
                                } else {
                                    (size.saturating_mul(100) / resource_bytes).min(100)
                                };
                                tracing::warn!(
                                    state = format_args!("0x{key:x}"),
                                    slot = binding.binding,
                                    resource = format_args!(
                                        "0x{}",
                                        readable
                                            .map(|(resource, _)| format!("{resource:x}"))
                                            .unwrap_or_else(|| "none".to_owned())
                                    ),
                                    bytes = size,
                                    resource_bytes,
                                    covers = %format!("{covers}%"),
                                    offset = 0,
                                    format = ?format,
                                    "texel-view: the range this view covers, and how much of the resource that is"
                                );
                            }
                        }
                        buffers.push((buffer, allocated));
                        if let Some((resource, entry)) = readable {
                            // Refreshing copies into the buffer the descriptor already names, so the
                            // sample follows the title's writes instead of the build-time snapshot.
                            self.texel_sources.insert(
                                resource,
                                TexelSource {
                                    memory: allocated,
                                    bound: size,
                                    address: entry.address,
                                    resource_bytes: entry.bytes,
                                    last_frame: 0,
                                    refreshed: 0,
                                },
                            );
                            texel_sampled.push(resource);
                        }
                        texel_views.push(view);
                        kinds.push((index, binding.binding, binding.kind.descriptor_type()));
                        say(
                            true,
                            size,
                            if address == 0 {
                                "this binding named no readable buffer; the title's zero page is bound"
                            } else {
                                "the resource's own bytes"
                            },
                        );
                    }
                    super::reflect::Kind::StorageImage => {
                        // A typed UAV is the one binding whose buffer view has to carry the module's own element format,
                        // and the format is the module's to declare. Printing it before binding anything is deliberate:
                        // a texel buffer view at the wrong format is undefined behaviour in the shader's writes, and a
                        // wrong descriptor would be indistinguishable from the dead slot this arm exists to fix. The
                        // first window that prints these lines settles the table, and the binding is arithmetic after.
                        static TYPED: AtomicU64 = AtomicU64::new(0);
                        const TYPED_CAP: u64 = 12;
                        let seen = TYPED.fetch_add(1, Ordering::Relaxed);
                        if seen < TYPED_CAP {
                            tracing::warn!(
                                state = format_args!("0x{key:x}"),
                                set = index,
                                binding = binding.binding,
                                kind = ?binding.kind,
                                declared_format = binding.format,
                                vulkan_format = texel_format(binding.format),
                                "typed-uav: a binding this host can see and does not yet fill"
                            );
                        } else if seen == TYPED_CAP {
                            tracing::warn!(cap = TYPED_CAP, "typed-uav: further lines capped");
                        }
                    }
                    super::reflect::Kind::Sampler => {
                        // A module that declares its sampler apart from its texture: D3D12 keeps samplers in a heap of
                        // their own and the console's shaders name one by register, so the slot exists here and the
                        // catch-all was leaving it unwritten -- an unwritten sampler descriptor is undefined behaviour
                        // in Vulkan, not a missing feature. The state is the same fixed CLAMP/LINEAR one this host
                        // already hands to every combined slot: the root signature's sampler state is not parsed here,
                        // and a guessed filter set would be a wrong descriptor rather than a dead one.
                        let sampler = unsafe { self.binding_sampler(device)? };
                        image_infos.push(vk::DescriptorImageInfo::default().sampler(sampler));
                        kinds.push((index, binding.binding, vk::DescriptorType::SAMPLER));
                        samplers.push(sampler);
                        static ARMED: AtomicU64 = AtomicU64::new(0);
                        const ARM_CAP: u64 = 8;
                        let seen = ARMED.fetch_add(1, Ordering::Relaxed);
                        if seen < ARM_CAP {
                            tracing::warn!(
                                state = format_args!("0x{key:x}"),
                                set = index,
                                binding = binding.binding,
                                "sampler-arm: a bare sampler slot is now bound, where the catch-all left it unwritten"
                            );
                        } else if seen == ARM_CAP {
                            tracing::warn!(cap = ARM_CAP, "sampler-arm: further lines capped");
                        }
                    }
                    _ => {}
                }
            }
        }
        {
            let mut writes = Vec::new();
            let mut buffer_at = 0;
            let mut image_at = 0;
            let mut view_at = 0;
            for (set, binding, kind) in &kinds {
                if *kind == vk::DescriptorType::UNIFORM_BUFFER
                    || *kind == vk::DescriptorType::STORAGE_BUFFER
                {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(sets[*set])
                            .dst_binding(*binding)
                            .descriptor_type(*kind)
                            .buffer_info(std::slice::from_ref(&buffer_infos[buffer_at])),
                    );
                    buffer_at += 1;
                } else if *kind == vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                    || *kind == vk::DescriptorType::STORAGE_TEXEL_BUFFER
                {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(sets[*set])
                            .dst_binding(*binding)
                            .descriptor_type(*kind)
                            .texel_buffer_view(std::slice::from_ref(&texel_views[view_at])),
                    );
                    view_at += 1;
                } else {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(sets[*set])
                            .dst_binding(*binding)
                            .descriptor_type(*kind)
                            .image_info(std::slice::from_ref(&image_infos[image_at])),
                    );
                    image_at += 1;
                }
            }
            if !writes.is_empty() {
                unsafe { device.update_descriptor_sets(&writes, &[]) };
            }
        }

        {
            // Declared beside bound, one row per slot: a declared binding with nothing bound is a defect
            // this host can see, a bound slot with no declaration is a slot-number mismatch, and the row
            // whose bound type disagrees with its declaration is the one to look at first.
            static TABLE: AtomicU64 = AtomicU64::new(0);
            if TABLE.fetch_add(1, Ordering::Relaxed) < 3 {
                let bound_list: Vec<(u32, u32, String, Option<u64>)> = kinds
                    .iter()
                    .map(|(set, binding, kind)| {
                        let what = match *kind {
                            vk::DescriptorType::SAMPLED_IMAGE => "image",
                            vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                            | vk::DescriptorType::STORAGE_TEXEL_BUFFER => "texel-buffer",
                            vk::DescriptorType::UNIFORM_BUFFER
                            | vk::DescriptorType::STORAGE_BUFFER => "storage-buffer",
                            vk::DescriptorType::SAMPLER => "sampler",
                            _ => "other",
                        };
                        let resource = sampled
                            .iter()
                            .find(|(slot_set, slot, _, _)| {
                                *slot_set == *set as u32 && *slot == *binding
                            })
                            .map(|(_, _, resource, _)| *resource);
                        (*set as u32, *binding, what.to_owned(), resource)
                    })
                    .collect();
                tracing::warn!(
                    state = format_args!("0x{key:x}"),
                    declared = layouts.sets.iter().map(|set| set.bindings.len()).sum::<usize>(),
                    bound = bound_list.len(),
                    "slot-table: what this state declares and what this host bound, one row per slot"
                );
                for (set_index, set) in layouts.sets.iter().enumerate() {
                    for declaration in set.bindings.iter() {
                        let row = bound_list.iter().find(|(bound_set, bound_slot, _, _)| {
                            *bound_set == set_index as u32 && *bound_slot == declaration.binding
                        });
                        let agree = match row.map(|(_, _, what, _)| what.as_str()) {
                            Some("image") => matches!(declaration.kind, super::reflect::Kind::SampledImage),
                            Some("texel-buffer") => matches!(
                                declaration.kind,
                                super::reflect::Kind::SampledTexelBuffer
                                    | super::reflect::Kind::StorageTexelBuffer
                            ),
                            Some("storage-buffer") => matches!(
                                declaration.kind,
                                super::reflect::Kind::StorageBuffer
                            ),
                            Some("sampler") => true,
                            Some(_) => false,
                            None => false,
                        };
                        tracing::warn!(
                            state = format_args!("0x{key:x}"),
                            set = set_index,
                            binding = declaration.binding,
                            declared = ?declaration.kind,
                            count = declaration.count,
                            declared_format = declaration.format,
                            bound = row.map(|(_, _, what, _)| what.as_str()).unwrap_or("none"),
                            resource = row
                                .and_then(|(_, _, _, resource)| *resource)
                                .map(|resource| format!("0x{resource:x}"))
                                .unwrap_or_else(|| "none".to_owned()),
                            agrees = if agree { "yes" } else { "no" },
                            "slot-row: one declared binding beside what this host bound at it"
                        );
                    }
                    for (bound_set, bound_slot, what, resource) in bound_list.iter() {
                        let declared = set
                            .bindings
                            .iter()
                            .any(|declaration| declaration.binding == *bound_slot)
                            && *bound_set == set_index as u32;
                        if !declared && *bound_set == set_index as u32 {
                            tracing::warn!(
                                state = format_args!("0x{key:x}"),
                                set = bound_set,
                                binding = bound_slot,
                                bound = what,
                                resource = resource
                                    .map(|resource| format!("0x{resource:x}"))
                                    .unwrap_or_else(|| "none".to_owned()),
                                "slot-row: a slot this host bound that the module does not declare"
                            );
                        }
                    }
                }
            }
        }
        let no_storage = !reads_console_memory(&pixel_words);
        self.state_no_storage.insert(key, no_storage);
        let no_sets = sets.is_empty();
        let built = Built {
            input_map,
            pipeline,
            layout: layouts.pipeline,
            push_constants: layouts.push_constants,
            storage: storage_slots,
            sampled,
            sets,
            pass,
            framebuffers: HashMap::new(),
            buffers,
            texel_views,
            texel_sampled,
            images,
            samplers,
            formats,
            fill: fill_colour(&pixel_words),
            wrapper_fill: fill_colour(&pixel_words).or(if stood_in {
                Some([colour[0], colour[1], colour[2], 1.0])
            } else {
                None
            }),
            wrapper_shaped: no_sets
                && !pipeline_state.depth.test
                && !pipeline_state.depth.write
                && pipeline_state
                    .targets
                    .first()
                    .map(|target| !target.blend.enable)
                    .unwrap_or(true),
            no_storage,
            blit: blit_pixel,
            kind: if blit_pixel {
                "blit"
            } else if pixel_stood_in {
                "flat"
            } else {
                "own"
            },
            blend: pipeline_state
                .targets
                .first()
                .map(|target| target.blend.enable)
                .unwrap_or(false),
            cull_mode: format!("{:?}", pipeline_state.raster.cull),
            fill_mode: format!("{:?}", pipeline_state.raster.fill),
            front_face: format!("{:?}", pipeline_state.raster.front_face),
            write_mask: pipeline_state
                .targets
                .first()
                .map(|target| format!("{:?}", target.write))
                .unwrap_or_else(|| "none".to_owned()),
            samples: format!("{:?}", pipeline_state.samples),
            target_format: format!("{:?}", pipeline_state.targets.first().map(|target| target.format)),
            target_count: pipeline_state.targets.len(),
            depth_compare: format!("{:?}", pipeline_state.depth.compare),
            blend_src: format!(
                "{:?}",
                pipeline_state.targets.first().map(|target| target.blend.source_colour)
            ),
            blend_dst: format!(
                "{:?}",
                pipeline_state.targets.first().map(|target| target.blend.destination_colour)
            ),
            blend_op: format!(
                "{:?}",
                pipeline_state.targets.first().map(|target| target.blend.operation_colour)
            ),
            blend_src_alpha: format!(
                "{:?}",
                pipeline_state.targets.first().map(|target| target.blend.source_alpha)
            ),
            blend_dst_alpha: format!(
                "{:?}",
                pipeline_state.targets.first().map(|target| target.blend.destination_alpha)
            ),
            depth_test: pipeline_state.depth.test,
            depth_write: pipeline_state.depth.write,
            depth_attachment: depth_format.is_some(),
            stand_in: stood_in,
            input_shape: format!(
                "stride={} elements={} formats={}",
                bindings.first().map(|binding| binding.stride).unwrap_or(0),
                attributes.len(),
                attributes
                    .iter()
                    .map(|attribute| format!("{:?}", attribute.format))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            module_source: format!("{vertex_road}/{pixel_road}"),
            depth_clip: pipeline_state.raster.depth_clip,
            input: input.is_some(),
            inputs: attributes
                .iter()
                .map(|attribute| (attribute.binding, attribute.location, attribute.format, attribute.offset))
                .collect(),
            topology: pipeline_state.topology,
        };
        // A pipeline built after the resource bind has to be pointed at the same object, or its storage slots would be
        // windows again and the object's writes would stop reaching the shader.
        if let Some(binding) = &self.resource_binding {
            unsafe { apply_resource_binding(device, &built, binding) };
        }
        Ok(built)
    }

    /// A buffer this frame owns, filled from `address`.
    unsafe fn upload(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        address: u64,
        size: u64,
    ) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        if address == 0 {
            bail!("a vertex buffer at address zero");
        }
        let create = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::VERTEX_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.create_buffer(&create, None) }.context("a vertex buffer")?;
        let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let allocated = unsafe {
            super::image::allocate(
                device,
                memory,
                needs,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                "a vertex buffer",
            )?
        };
        unsafe { device.bind_buffer_memory(buffer, allocated, 0) }?;
        let mapped = unsafe { device.map_memory(allocated, 0, size, vk::MemoryMapFlags::empty()) }?;
        unsafe {
            std::ptr::copy_nonoverlapping(address as *const u8, mapped.cast::<u8>(), size as usize);
            device.unmap_memory(allocated);
        }
        Ok((buffer, allocated))
    }

    /// A buffer a descriptor set can view as texels: the resource's own bytes, or the
    /// title's zero page when the binding named nothing this host can read.
    unsafe fn texel(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        address: u64,
        size: u64,
        zero: bool,
    ) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        let create = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.create_buffer(&create, None) }.context("a texel buffer")?;
        let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let allocated = unsafe {
            super::image::allocate(
                device,
                memory,
                needs,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                "a texel buffer",
            )?
        };
        unsafe { device.bind_buffer_memory(buffer, allocated, 0) }?;
        let mapped = unsafe { device.map_memory(allocated, 0, size, vk::MemoryMapFlags::empty()) }?;
        unsafe {
            if zero {
                std::ptr::write_bytes(mapped.cast::<u8>(), 0, size as usize);
            } else {
                std::ptr::copy_nonoverlapping(address as *const u8, mapped.cast::<u8>(), size as usize);
            }
            device.unmap_memory(allocated);
        }
        Ok((buffer, allocated))
    }

    unsafe fn uniform(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        address: u64,
        size: u64,
    ) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        let create = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::UNIFORM_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.create_buffer(&create, None) }.context("a constant buffer")?;
        let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let allocated = unsafe {
            super::image::allocate(
                device,
                memory,
                needs,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                "a constant buffer",
            )?
        };
        unsafe { device.bind_buffer_memory(buffer, allocated, 0) }?;
        let mapped = unsafe { device.map_memory(allocated, 0, size, vk::MemoryMapFlags::empty()) }?;
        unsafe {
            std::ptr::copy_nonoverlapping(address as *const u8, mapped.cast::<u8>(), size as usize);
            device.unmap_memory(allocated);
        }
        Ok((buffer, allocated))
    }

    /// The port's own image for an SRV that names a live target, or nothing.
    ///
    /// This port draws a target into its own `vk::Image` and never writes the
    /// result back into the title's bytes, so an SRV that names a target would
    /// sample zeroes -- which is why the presented image stayed black while every
    /// draw ran. Binding the port's image is the narrow fix: no copy, and the
    /// content stays where the GPU already has it. It is taken only when the two
    /// views agree, so a resource that is not a live target, or one that is still
    /// an attachment, keeps the upload of the title's bytes.
    /// The sampler a bare `Sampler` binding is given: CLAMP/LINEAR/NEAREST-mip, the same state every combined slot
    /// already uses at `sampled_target`, and one object per pipeline build.
    unsafe fn binding_sampler(&self, device: &ash::Device) -> Result<vk::Sampler> {
        let create = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(0.0);
        unsafe { device.create_sampler(&create, None) }.context("a sampler for a bare sampler slot")
    }

    /// Copies the title's own bytes into a sampled texel buffer again, once per frame, and says
    /// which kind of sample source this draw reads. A sampled *image* has no refresh here: its
    /// bytes reach a device-local image through a staging copy at build, and the honest answer for
    /// it is `refreshed=no reason=uploaded-once` rather than a zero that looks like data.
    unsafe fn refresh_sample(
        &mut self,
        device: &ash::Device,
        read: Reader<'_>,
        resource: u64,
        frame: u64,
    ) {
        let Some(source) = self.texel_sources.get_mut(&resource) else {
            static SAID_IMAGE: AtomicU64 = AtomicU64::new(0);
            if SAID_IMAGE.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    resource = format_args!("0x{resource:x}"),
                    frame,
                    "sample-source: kind=image resource=0x{resource:x} refreshed=no reason=uploaded-once"
                );
            }
            return;
        };
        let age = frame.saturating_sub(source.last_frame);
        if source.last_frame == frame {
            return;
        }
        let bytes = source.bound;
        let address = source.address;
        let memory = source.memory;
        let resource_bytes = source.resource_bytes;
        let copyable = address != 0 && bytes != 0 && read(address, &mut [0u8; 4]);
        let mut copied = false;
        if copyable {
            let mapped =
                unsafe { device.map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty()) };
            if let Ok(mapped) = mapped {
                unsafe {
                    std::ptr::copy_nonoverlapping(address as *const u8, mapped.cast::<u8>(), bytes as usize);
                    device.unmap_memory(memory);
                }
                copied = true;
            }
        }
        if let Some(last) = self.texel_sources.get_mut(&resource) {
            last.last_frame = frame;
            if copied {
                last.refreshed = last.refreshed.saturating_add(1);
            }
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
            let withheld = resource_bytes.saturating_sub(bytes);
            tracing::warn!(
                "sample-source: kind=buffer resource=0x{resource:x} refreshed={} age_frames={age} bound={bytes} resource={resource_bytes} beyond_bound={withheld} address=0x{address:x}",
                if copied { "yes" } else { "no" }
            );
        }
    }

    unsafe fn sampled_target(
        &mut self,
        device: &ash::Device,
        resource: u64,
        entry: &Resource,
    ) -> Option<(vk::ImageView, vk::Sampler)> {
        let (image, format, extent, layout) = match self.targets.get(&resource) {
            Some(target) => (target.image.image, target.format, target.extent, target.layout),
            None => return None,
        };
        let agrees = format_of(entry.format()) == Some(format)
            && extent.width == entry.width() as u32
            && extent.height == entry.height();
        if !agrees {
            static MISMATCH: AtomicU64 = AtomicU64::new(0);
            if MISMATCH.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    srv = format!("0x{resource:x}"),
                    target = format!("0x{:x}", ash::vk::Handle::as_raw(image)),
                    fmt_srv = entry.format(),
                    fmt_target = format.as_raw(),
                    extent_srv = format!("{}x{}", entry.width(), entry.height()),
                    extent_target = format!("{}x{}", extent.width, extent.height),
                    "srv-target-mismatch: the views disagree, so the title's bytes are sampled"
                );
            }
            return None;
        }
        if layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
            // Still an attachment in this batch: a target cannot be sampled while
            // the pass that draws it is open, so this keeps today's path and names
            // the reason instead of leaving a black texture unexplained.
            static BUSY: AtomicU64 = AtomicU64::new(0);
            if BUSY.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    resource = format!("0x{resource:x}"),
                    layout = ?layout,
                    "srv-from-target-busy: the target is still an attachment"
                );
            }
            return None;
        }
        if let Some((view, sampler)) = self.sampled_targets.get(&resource) {
            let (view, sampler) = (*view, *sampler);
            self.count_sampled_target(resource, image);
            return Some((view, sampler));
        }
        let view_create = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        let view = match unsafe { device.create_image_view(&view_create, None) } {
            Ok(view) => view,
            Err(error) => {
                tracing::warn!(
                    resource = format!("0x{resource:x}"),
                    %error,
                    "a target's view could not be made"
                );
                return None;
            }
        };
        let sampler_create = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(0.0);
        let sampler = match unsafe { device.create_sampler(&sampler_create, None) } {
            Ok(sampler) => sampler,
            Err(error) => {
                unsafe { device.destroy_image_view(view, None) };
                tracing::warn!(
                    resource = format!("0x{resource:x}"),
                    %error,
                    "a target's sampler could not be made"
                );
                return None;
            }
        };
        self.sampled_targets.insert(resource, (view, sampler));
        self.count_sampled_target(resource, image);
        Some((view, sampler))
    }

    /// Re-points every cached descriptor set that samples `resource` at the
    /// image this port keeps for it.
    ///
    /// The set for the frame-painting state is built once, on the first draw that
    /// names it, and that build happens before the surface it samples has ever
    /// been a target: the slot was filled by uploading the resource's bytes, which
    /// are empty, and nothing would ever look again. This is the second half of
    /// the fix and the half that makes it visible -- the binding moves when the
    /// target appears, not when the shader is first asked to sample it.
    unsafe fn rebind_sampled(&mut self, device: &ash::Device, resource: u64) {
        let wanted: Vec<u64> = self
            .pipelines
            .iter()
            .filter(|(_, built)| built.sampled.iter().any(|(_, _, named, _)| *named == resource))
            .map(|(key, _)| *key)
            .collect();
        // `rebind`: three numbers, because this function returning quietly is exactly how a
        // repair fails invisibly -- no state named the resource, or a state named it and this host
        // holds no view, or the rewrite happened.
        static SAID: AtomicU64 = AtomicU64::new(0);
        let said = SAID.fetch_add(1, Ordering::Relaxed) < 8;
        if wanted.is_empty() {
            if said {
                tracing::warn!(
                    resource = format_args!("0x{resource:x}"),
                    states_matching = 0usize,
                    "rebind: no built state samples this resource, so nothing was re-pointed"
                );
            }
            return;
        }
        let found = unsafe { self.target_view(device, resource) };
        let Some((view, sampler)) = found else {
            if said {
                tracing::warn!(
                    resource = format_args!("0x{resource:x}"),
                    states_matching = wanted.len(),
                    "rebind: states sample this resource but this host holds no view for it"
                );
            }
            return;
        };
        if said {
            // The success path, printed because a repair that silently finds nothing to repair
            // and a repair that works look identical from outside: the numbers beside it are the
            // difference.
            tracing::warn!(
                resource = format_args!("0x{resource:x}"),
                states_matching = wanted.len(),
                "rebind: states sample this resource and a view was found, so the slots are being re-pointed"
            );
        }
        let mut infos: Vec<vk::DescriptorImageInfo> = Vec::new();
        let mut places: Vec<(vk::DescriptorSet, u32, vk::DescriptorType)> = Vec::new();
        for key in &wanted {
            let Some(built) = self.pipelines.get(key) else {
                continue;
            };
            for (set, binding, named, kind) in &built.sampled {
                if *named != resource {
                    continue;
                }
                let Some(descriptor_set) = built.sets.get(*set as usize).copied() else {
                    continue;
                };
                infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .image_view(view)
                        .sampler(sampler),
                );
                places.push((descriptor_set, *binding, *kind));
            }
        }
        if infos.is_empty() {
            return;
        }
        let writes: Vec<vk::WriteDescriptorSet> = places
            .iter()
            .enumerate()
            .map(|(at, (set, binding, kind))| {
                vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(*binding)
                    .descriptor_type(*kind)
                    .image_info(std::slice::from_ref(&infos[at]))
            })
            .collect();
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        tracing::info!(
            resource = format!("0x{resource:x}"),
            bindings = writes.len(),
            "srv-rebound-to-target"
        );
    }

    /// The cached view and sampler of a target's image, made on first use.
    unsafe fn target_view(
        &mut self,
        device: &ash::Device,
        resource: u64,
    ) -> Option<(vk::ImageView, vk::Sampler)> {
        if let Some((view, sampler)) = self.sampled_targets.get(&resource) {
            return Some((*view, *sampler));
        }
        let (image, format) = match self.targets.get(&resource) {
            Some(target) => (target.image.image, target.format),
            None => return None,
        };
        let view_create = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        let view = match unsafe { device.create_image_view(&view_create, None) } {
            Ok(view) => view,
            Err(_) => return None,
        };
        let sampler_create = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(0.0);
        let sampler = match unsafe { device.create_sampler(&sampler_create, None) } {
            Ok(sampler) => sampler,
            Err(_) => {
                unsafe { device.destroy_image_view(view, None) };
                return None;
            }
        };
        self.sampled_targets.insert(resource, (view, sampler));
        Some((view, sampler))
    }

    /// One line per resource sampled from its own target, and every five
    /// hundredth afterwards: proof the path is live, bounded.
    fn count_sampled_target(&mut self, resource: u64, image: vk::Image) {
        let count = self.sampled_target_binds.entry(resource).or_insert(0);
        *count += 1;
        let samples = *count;
        if samples == 1 || samples % 512 == 0 {
            tracing::info!(
                resource = format!("0x{resource:x}"),
                image = format!("0x{:x}", ash::vk::Handle::as_raw(image)),
                samples,
                "srv-from-target"
            );
        }
    }

    /// A texture from the title's own texels, which have to be RGBA8 for now.
    unsafe fn texture(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        entry: &Resource,
    ) -> Result<Image> {
        if entry.format() != 28 && entry.format() != 87 {
            bail!(
                "a texture of format {} is not RGBA8, and no decoder for it is wired yet",
                entry.format()
            );
        }
        let width = entry.width() as u32;
        let height = entry.height();
        if width == 0 || height == 0 {
            bail!("a texture of {}x{} has no texels", width, height);
        }
        let bytes = width as usize * height as usize * 4;
        let pixels = unsafe { std::slice::from_raw_parts(entry.address as *const u8, bytes) };
        let copy = unsafe { super::image::Copy::new(device, self.family)? };
        let image =
            unsafe { Image::upload(device, memory, &copy, self.queue, pixels, width, height)? };
        Ok(image)
    }
}
/// The subobject table: tag, name, payload size, and whether the payload follows
/// its tag at eight bytes or at four. A payload that carries a pointer or a
/// bytecode pair is eight-aligned; everything else follows at four.
const SUBOBJECTS: [(u32, &str, usize, bool); 22] = [
    (0, "root signature", 8, true),
    (1, "vertex shader", 16, true),
    (2, "pixel shader", 16, true),
    (3, "domain shader", 16, true),
    (4, "hull shader", 16, true),
    (5, "geometry shader", 16, true),
    (6, "compute shader", 16, true),
    (7, "stream output", 16, true),
    (8, "blend", 0x148, false),
    (9, "sample mask", 4, false),
    (10, "rasterizer", 0x2C, false),
    (11, "depth stencil", 0x34, false),
    (12, "input layout", 16, true),
    (13, "index strip cut", 4, false),
    (14, "primitive topology", 4, false),
    (15, "render target formats", 36, false),
    (16, "depth stencil format", 4, false),
    (17, "sample description", 8, false),
    (18, "node mask", 4, false),
    (19, "cached state", 16, true),
    (20, "flags", 4, false),
    (21, "depth stencil 1", 0x38, false),
];

fn subobject(tag: u32) -> Option<&'static (u32, &'static str, usize, bool)> {
    SUBOBJECTS.iter().find(|entry| entry.0 == tag)
}

/// Every subobject boundary a stream could have: the tag at `at`, its payload at
/// `at + 8` or `at + 4`, and the next subobject eight bytes further on.
fn step(stream: &[u8], at: usize) -> Option<(u32, usize, usize)> {
    if at + 4 > stream.len() {
        return None;
    }
    let tag = u32::from_le_bytes(stream[at..at + 4].try_into().ok()?);
    let (_, _, size, aligned8) = *subobject(tag)?;
    let payload = at + if aligned8 { 8 } else { 4 };
    if payload + size > stream.len() {
        return None;
    }
    Some((tag, payload, (payload + size + 7) & !7))
}

/// A stream walked with the greedy rule: take the size the tag declares and keep
/// going. It is right when the stream was written the way the header says; it is
/// kept as the fast path and as a cross-check on the search.
fn greedy(stream: &[u8]) -> Option<Vec<(u32, usize, usize)>> {
    let mut walked = Vec::new();
    let mut at = 0usize;
    while at < stream.len() {
        let (tag, payload, next) = step(stream, at)?;
        if next <= at {
            return None;
        }
        walked.push((tag, payload, next - at - if next - at > 0 { 0 } else { 0 }));
        at = next;
    }
    if at == stream.len() { Some(walked) } else { None }
}

/// The legal segmentations of a stream, best first.
///
/// The stream's length is known, so a walk that does not end exactly on it is
/// wrong - which is what a size table with one entry off produces. This tries the
/// legal steps and keeps the walks that end exactly at the end with every tag
/// known, scored by how many distinct subobjects they name, because a real
/// graphics stream names each one once.
fn segmentations(stream: &[u8]) -> Vec<Vec<(u32, usize)>> {
    let mut found: Vec<Vec<(u32, usize)>> = Vec::new();
    let mut path: Vec<(u32, usize)> = Vec::new();
    fn walk(
        stream: &[u8],
        at: usize,
        path: &mut Vec<(u32, usize)>,
        found: &mut Vec<Vec<(u32, usize)>>,
    ) {
        if found.len() >= 64 {
            return;
        }
        if at == stream.len() {
            found.push(path.clone());
            return;
        }
        if at > stream.len() || at + 8 > stream.len() {
            return;
        }
        let tag = u32::from_le_bytes(stream[at..at + 4].try_into().expect("four bytes"));
        let Some(entry) = subobject(tag) else {
            return;
        };
        let payload = at + if entry.3 { 8 } else { 4 };
        if payload + entry.2 > stream.len() {
            return;
        }
        let next = (payload + entry.2 + 7) & !7;
        path.push((tag, payload));
        walk(stream, next, path, found);
        path.pop();
    }
    walk(stream, 0, &mut path, &mut found);
    found.sort_by_key(|candidate| {
        let mut seen: Vec<u32> = Vec::new();
        let mut repeats = 0usize;
        for (tag, _) in candidate {
            if seen.contains(tag) {
                repeats += 1;
            } else {
                seen.push(*tag);
            }
        }
        (repeats, std::cmp::Reverse(seen.len()))
    });
    found
}

/// One subobject of a `D3D12_PIPELINE_STATE_STREAM_DESC`: a four-byte tag, four
/// or eight bytes before the payload, everything eight-byte aligned.
///
/// The walk copies the subobjects this host understands into the same 0x248-byte
/// description the rest of it parses, and names the ones it does not. A stream
/// whose greedy walk does not end exactly at its own length is re-segmented, and
/// the two answers are compared in the log: a disagreement is the size table
/// saying it is wrong.
///
/// SAFETY: the shader and input-layout pointers stay guest addresses, exactly as
/// they are in the graphics description, so the caller reads them the same way.
/// What a 584-byte description actually is, decided by what it names rather than by
/// its length. The length alone is not evidence: a blob of exactly the canonical size
/// that names no container is not a description this host can walk, and it is not a
/// subobject stream either (a stream starts with a tag, and its first word is not one).
/// Whether a pipeline blob is read as the canonical graphics description or
/// walked as a subobject stream.

/// The title's own 72-byte cache record, turned into the description this host
/// already parses.
///
/// The record is a root signature pointer and four `{pointer, u32 length}`
/// bytecode slices (XBOX-15 read the insert path and the value: node 0x60, header
/// 0x18, value at `node+0x18`, 0x50 copied). It carries **no** blend, rasterizer,
/// depth-stencil, DSV/RTV format, sample count or topology state — the layout is
/// complete, so those fields are absent, not unfound. This function therefore
/// fills only what the record has, and says in the log which fields were not in
/// it; anything built from the result is built from invented fixed-function state
/// and must be reported as such.
///
/// A slice is classified by its own bytes, never by its index: a `DXBC` head is a
/// program this host can translate, an inline `POSITION`/`COLOR`/`TEXCOORD` table
/// is the vertex stage's signature, and anything else is named and left alone.
fn record_description(bytes: &[u8], read: Reader<'_>, key: u64) -> Vec<u8> {
    let mut out = vec![0u8; 0x248];
    if bytes.len() < 0x48 {
        tracing::warn!(key = format_args!("0x{key:x}"), bytes = bytes.len(),
                       "a record shorter than 72 bytes: nothing to parse");
        return out;
    }
    let quad = |at: usize| {
        u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"))
    };
    let word = |at: usize| {
        u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
    };
    let root = quad(0x00);
    out[0..8].copy_from_slice(&root.to_le_bytes());
    static SAID: AtomicU64 = AtomicU64::new(0);
    let loud = SAID.fetch_add(1, Ordering::Relaxed) < 3;
    let mut programs: Vec<(usize, u64, u32)> = Vec::new();
    let mut signature: Option<(usize, u64, u32)> = None;
    for index in 0..4 {
        let pointer = quad(0x08 + index * 0x10);
        let len = word(0x10 + index * 0x10);
        let mut head = [0u8; 32];
        let read_ok = pointer != 0 && len > 0 && len <= (1 << 20) && read(pointer, &mut head);
        let container = read_ok && head[..4] == *b"DXBC";
        let reflective = read_ok
            && (head.windows(4).any(|w| w == b"POSI")
                || head.windows(4).any(|w| w == b"COLO")
                || head.windows(4).any(|w| w == b"TEXC"));
        if loud {
            let hex: String = head.iter().map(|byte| format!("{byte:02x}")).collect();
            tracing::info!(
                key = format_args!("0x{key:x}"),
                slice = index,
                pointer = format_args!("0x{pointer:x}"),
                len,
                read_ok,
                container,
                signature = reflective,
                head = %hex,
                "a slice of the 72-byte record"
            );
        }
        if container {
            programs.push((index, pointer, len));
        } else if reflective && signature.is_none() {
            signature = Some((index, pointer, len));
        }
    }
    // The vertex stage is the slice that names its own signature; the pixel stage is
    // the first program that is not it. A record with fewer than two programs cannot
    // become a pipeline, and saying so here is the honest answer rather than a
    // pipeline built from guesses.
    let vertex = signature
        .map(|(_, pointer, len)| (pointer, len))
        .or_else(|| programs.first().map(|(_, pointer, len)| (*pointer, *len)));
    let pixel = programs
        .iter()
        .find(|(_, pointer, len)| Some((*pointer, *len)) != vertex)
        .map(|(_, pointer, len)| (*pointer, *len));
    match (vertex, pixel) {
        (Some((vp, vl)), Some((pp, pl))) => {
            out[0x08..0x10].copy_from_slice(&vp.to_le_bytes());
            out[0x10..0x14].copy_from_slice(&vl.to_le_bytes());
            out[0x18..0x20].copy_from_slice(&pp.to_le_bytes());
            out[0x20..0x24].copy_from_slice(&pl.to_le_bytes());
            tracing::warn!(
                key = format_args!("0x{key:x}"),
                vertex = format_args!("0x{vp:x}+{vl}"),
                pixel = format_args!("0x{pp:x}+{pl}"),
                "the record's two programs are being read as its stages; every other pipeline field is invented, because the record carries none of them (blend, rasterizer, depth-stencil, formats, samples, topology)"
            );
        }
        _ => {
            tracing::warn!(
                key = format_args!("0x{key:x}"),
                programs = programs.len(),
                signature = signature.is_some(),
                "the record's slices name no pair of programs this host can translate: the stand-in is what will draw"
            );
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Description,
    Stream,
    Record,
}

/// The form to read a blob as: the loader's kind when it gave one, the length
/// when it did not — which is what this host did before the kind existed.
pub fn shape(bytes: usize, kind: PipelineKind) -> Shape {
    match kind {
        PipelineKind::Description => Shape::Description,
        PipelineKind::Stream => Shape::Stream,
        PipelineKind::Record => Shape::Record,
        PipelineKind::Unknown if bytes == 0x248 => Shape::Description,
        PipelineKind::Unknown => Shape::Stream,
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Sniff {
    /// `0x08` and `0x18` both name a `DXBC` envelope: the canonical walk is right.
    Containers,
    /// Neither does. Whatever this is, no walk of it produces a program.
    Unnamed,
    /// Exactly one does: a walk that would feed one good pair and one bad one.
    Half,
}

/// Reads the two program pairs and asks whether either names a container.
pub fn sniff(description: &[u8], read: Reader<'_>) -> Sniff {
    let quad = |at: usize| -> u64 {
        if at + 8 > description.len() {
            return 0;
        }
        u64::from_le_bytes(description[at..at + 8].try_into().expect("eight bytes"))
    };
    let names = |at: u64| -> bool {
        let mut head = [0u8; 4];
        at != 0 && read(at, &mut head) && head == *b"DXBC"
    };
    match (names(quad(0x08)), names(quad(0x18))) {
        (true, true) => Sniff::Containers,
        (false, false) => Sniff::Unnamed,
        _ => Sniff::Half,
    }
}

unsafe fn stream_description(stream: &[u8], read: Reader<'_>) -> Result<Vec<u8>> {
    const GRAPHICS: usize = 0x248;
    let _ = read;
    let greedy_walk = greedy(stream);
    let chosen = match greedy_walk {
        Some(walked) if walked.last().map(|entry| entry.2) != Some(0) => walked.iter().map(|entry| (entry.0, entry.1)).collect(),
        _ => {
            let candidates = segmentations(stream);
            let Some(best) = candidates.first() else {
                bail!(
                    "its pipeline stream ({}) has no legal walk: every segmentation either meets a tag this host does not know or ends off the end",
                    stream.len()
                );
            };
            if let Some(greedy_walk) = &greedy_walk {
                let names: Vec<&str> = greedy_walk.iter().map(|entry| subobject(entry.0).map_or("?", |e| e.1)).collect();
                let better: Vec<&str> = best.iter().map(|entry| subobject(entry.0).map_or("?", |e| e.1)).collect();
                tracing::warn!(greedy = ?names, chosen = ?better, "the stream's greedy walk does not end on its own length");
            }
            best.clone()
        }
    };
    static DUMPED: AtomicU64 = AtomicU64::new(0);
    if DUMPED.fetch_add(1, Ordering::Relaxed) < 1 {
        let hex: String = stream.iter().map(|byte| format!("{byte:02x}")).collect();
        tracing::info!(bytes = stream.len(), hex = %hex, "its pipeline stream, byte for byte");
    }
    let mut out = vec![0u8; GRAPHICS];
    let mut tags = String::new();
    for (tag, payload) in &chosen {
        let (_, name, size, _) = *subobject(*tag).expect("every chosen tag is known");
        if payload + size > stream.len() {
            bail!("its pipeline stream ends inside the {name} subobject at byte {payload}");
        }
        if !tags.is_empty() {
            tags.push(' ');
        }
        tags.push_str(&format!("{name}({size})"));
        let body = &stream[*payload..*payload + size];
        match tag {
            0 => out[0x00..0x08].copy_from_slice(&body[0..8]),
            1 => {
                out[0x08..0x10].copy_from_slice(&body[0..8]);
                out[0x10..0x18].copy_from_slice(&body[8..16]);
            }
            2 => {
                out[0x18..0x20].copy_from_slice(&body[0..8]);
                out[0x20..0x28].copy_from_slice(&body[8..16]);
            }
            3 => {
                out[0x28..0x30].copy_from_slice(&body[0..8]);
                out[0x30..0x38].copy_from_slice(&body[8..16]);
            }
            4 => {
                out[0x38..0x40].copy_from_slice(&body[0..8]);
                out[0x40..0x48].copy_from_slice(&body[8..16]);
            }
            5 => {
                out[0x48..0x50].copy_from_slice(&body[0..8]);
                out[0x50..0x58].copy_from_slice(&body[8..16]);
            }
            8 => out[0x80..0x80 + size].copy_from_slice(body),
            10 => out[0x184..0x184 + size].copy_from_slice(body),
            12 => {
                // `D3D12_INPUT_LAYOUT_DESC` is `{pInputElementDescs; UINT
                // NumElements}`, and the title's stream carries that struct: its
                // body reads `80 b9 06 a7 74 00 00 00 | 03 00 00 00`, a pointer and
                // then three elements. Read the other way round the count becomes
                // the pointer's low half (2,802,235,776, clamped to 32) and the
                // pointer becomes an address built out of the count -- which is how
                // every one of those 32 elements arrived with format 0.
                out[0x1E4..0x1EC].copy_from_slice(&body[0..8]);
                out[0x1EC..0x1F0].copy_from_slice(&body[8..12]);
                // Both readings stay printed for the first few streams, so the next
                // window says which order the title wrote instead of this comment.
                static LAYOUTS: AtomicU64 = AtomicU64::new(0);
                if LAYOUTS.fetch_add(1, Ordering::Relaxed) < 4 {
                    tracing::info!(
                        body = %body.iter().map(|byte| format!("{byte:02x}")).collect::<Vec<_>>().join(" "),
                        count_first = u32::from_le_bytes(body[0..4].try_into().expect("four bytes")),
                        pointer_first = format_args!(
                            "0x{:x}",
                            u64::from_le_bytes(body[0..8].try_into().expect("eight bytes"))
                        ),
                        "the stream's input layout, both readings"
                    );
                }
            }
            14 => out[0x1F8..0x1FC].copy_from_slice(body),
            15 => {
                out[0x1FC..0x200].copy_from_slice(&body[32..36]);
                out[0x200..0x220].copy_from_slice(&body[0..32]);
            }
            _ => {}
        }
    }
    static WALKED: AtomicU64 = AtomicU64::new(0);
    let traced = std::env::var_os("VICTORY_SHADER_TRACE").is_some();
    if WALKED.fetch_add(1, Ordering::Relaxed) < if traced { 12 } else { 3 } {
        tracing::info!(
            bytes = stream.len(),
            subobjects = chosen.len(),
            consumed = chosen.last().map_or(0, |(tag, payload)| {
                payload + subobject(*tag).map_or(0, |entry| entry.2)
            }),
            vertex = format_args!(
                "0x{:x}+{}",
                u64::from_le_bytes(out[0x08..0x10].try_into().expect("eight bytes")),
                u64::from_le_bytes(out[0x10..0x18].try_into().expect("eight bytes"))
            ),
            pixel = format_args!(
                "0x{:x}+{}",
                u64::from_le_bytes(out[0x18..0x20].try_into().expect("eight bytes")),
                u64::from_le_bytes(out[0x20..0x28].try_into().expect("eight bytes"))
            ),
            tags = %tags,
            "its pipeline stream holds"
        );
    }
    Ok(out)
}

/// A clear colour forced over every clear the title records, for the self-test
/// that proves the draw path without a human guessing at black pixels.
///
/// The title clears to transparent black and the fixture draws opaque black, so
/// the two are the same picture. With `VICTORY_TEST_CLEAR=FF00FF` the target is
/// cleared to a colour no shader produces, and a dark triangle on it is the
/// executor working end to end. Unset, nothing changes.
static TEST_CLEAR: std::sync::Mutex<Option<[f32; 4]>> = std::sync::Mutex::new(None);

/// Forces (or stops forcing) the clear colour. Called once, at startup.
pub fn set_test_clear(colour: Option<[f32; 4]>) {
    *TEST_CLEAR.lock().expect("the test clear lock") = colour;
}

/// Which target `rt_check` compares against title memory.
#[derive(Clone, Copy)]
enum RtCheck {
    /// A resource handle, as the caller typed it.
    Handle(u64),
    /// Whichever target the frame presented, because a handle changes every run.
    Auto,
    /// Every target the census counted draws into, biggest first: the readback that
    /// has worked all night, asked of all of them so no gate can hide the answer.
    All,
}

/// `VICTORY_RT_CHECK=<resource hex>|auto`: the target `rt_check` compares against
/// title memory, parsed once. `auto` is read before the hex, since a handle is
/// always hex and `auto` never is. Unset or unreadable: no comparison, no cost.
fn rt_check_choice() -> Option<RtCheck> {
    static WANT: std::sync::OnceLock<Option<RtCheck>> = std::sync::OnceLock::new();
    *WANT.get_or_init(|| {
        let asked = std::env::var("VICTORY_RT_CHECK").ok()?;
        let asked = asked.trim();
        if asked.eq_ignore_ascii_case("auto") {
            return Some(RtCheck::Auto);
        }
        if asked.eq_ignore_ascii_case("all") {
            return Some(RtCheck::All);
        }
        let asked = asked
            .strip_prefix("0x")
            .or_else(|| asked.strip_prefix("0X"))
            .unwrap_or(asked);
        u64::from_str_radix(asked, 16).ok().map(RtCheck::Handle)
    })
}

/// `VICTORY_RT_BACK=[auto|<resource hex>][,w,h]`: write the target's top-left corner back into the title's memory —
/// the console's copyback, which this port does not otherwise perform. It starts small on purpose: one 16x16 block of a
/// 32-bit surface is one whole console tile, so a tiling this host has wrong cannot smear a 3840x2160 frame.
fn rt_back_request() -> Option<(Option<u64>, u32, u32)> {
    static WANT: std::sync::OnceLock<Option<(Option<u64>, u32, u32)>> = std::sync::OnceLock::new();
    *WANT.get_or_init(|| {
        let asked = std::env::var("VICTORY_RT_BACK").ok()?;
        let mut parts = asked.split(',');
        let which = parts.next().unwrap_or("auto").trim();
        let width = parts.next().and_then(|value| value.trim().parse::<u32>().ok()).unwrap_or(16);
        let height = parts.next().and_then(|value| value.trim().parse::<u32>().ok()).unwrap_or(16);
        let pick = if which.is_empty() || which.eq_ignore_ascii_case("auto") {
            None
        } else {
            let digits = which
                .strip_prefix("0x")
                .or_else(|| which.strip_prefix("0X"))
                .unwrap_or(which);
            Some(u64::from_str_radix(digits, 16).ok()?)
        };
        Some((pick, width.clamp(1, 4096), height.clamp(1, 2160)))
    })
}

fn test_clear() -> Option<[f32; 4]> {
    *TEST_CLEAR.lock().expect("the test clear lock")
}

/// What one target holds, in the terms that decide whether the picture can be
/// black: how much of it is not black at all, the colour that dominates it, and a
/// 16x16 downsample.
/// The host's own pass and pipeline, built once, for the triangle that proves the recording
/// path: `VICTORY_PROBE_QUAD=1`.
struct Probe {
    pass: vk::RenderPass,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    framebuffer: Option<((u64, vk::Format), vk::Framebuffer)>,
}

fn target_image(targets: &HashMap<u64, Target>, resource: u64) -> vk::Image {
    targets
        .get(&resource)
        .map(|target| target.image.image)
        .unwrap_or(vk::Image::null())
}

/// One operation this host performed on a presented target, in the order it was
/// recorded: a clear, a draw, or the present that showed the target afterwards.
#[derive(Clone, Copy)]
pub struct FrameOp {
    pub tick: u64,
    pub kind: &'static str,
    pub state: u64,
    pub count: u64,
    pub colour: Option<[f32; 4]>,
}

impl FrameOp {
    pub fn describe(&self) -> String {
        let colour = match self.colour {
            Some(colour) => format!(
                " colour=0x{:02x}{:02x}{:02x}{:02x}",
                (colour[0].clamp(0.0, 1.0) * 255.0) as u8,
                (colour[1].clamp(0.0, 1.0) * 255.0) as u8,
                (colour[2].clamp(0.0, 1.0) * 255.0) as u8,
                (colour[3].clamp(0.0, 1.0) * 255.0) as u8
            ),
            None => String::new(),
        };
        let state = if self.state == 0 {
            String::new()
        } else {
            format!(" state=0x{:x}", self.state)
        };
        let count = if self.count > 1 {
            format!(" draws={}", self.count)
        } else {
            String::new()
        };
        format!("t{} {}{state}{count}{colour}", self.tick, self.kind)
    }
}

/// One sampled descriptor of a built state.
pub struct SampledSlot {
    pub set: u32,
    pub binding: u32,
    pub resource: u64,
    pub kind: vk::DescriptorType,
    /// Whether this host made a Vulkan image for it, and that image's format and size.
    pub image: bool,
    pub shape: Option<(vk::Format, vk::Extent2D)>,
}

pub struct Summary {
    pub resource: u64,
    pub width: u32,
    pub height: u32,
    pub total: u64,
    pub black: u64,
    /// Pixels an alpha of zero cannot tell apart: a draw that writes black with
    /// alpha 1 over a clear of black with alpha 0 moves this count and not
    /// `black`, which is the whole difference between "nothing was drawn" and
    /// "what was drawn is black".
    pub alpha_written: u64,
    pub dominant: [u8; 3],
    /// The four most frequent colours, RGBA and count, largest first. One uniform colour is either a clear or a shader
    /// writing a constant, and only a histogram tells those apart.
    pub top: Vec<([u8; 4], u64)>,
    /// The bottom-right eighth of the frame on its own: the corner the menu's two labels sit in. A dark, opaque
    /// menu and a transparent clear are the same brightness, so the discriminators are this corner's non-black
    /// count, the distinct colours in it, and how many of its pixels carry a non-zero alpha.
    pub corner_total: u64,
    pub corner_nonblack: u64,
    pub corner_alpha: u64,
    pub corner_colours: Vec<([u8; 4], u64)>,
    pub sample: String,
    /// Every pixel, RGBA8, row by row: what the target held, for a caller that
    /// wants the picture and not just the counts.
    pub pixels: Vec<u8>,
}

/// A description of one of the title's pipeline states, as `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// lays it out.
pub struct Description<'a> {
    pub bytes: &'a [u8],
}

impl Description<'_> {
    fn quad(&self, at: usize) -> u64 {
        if at + 8 > self.bytes.len() {
            return 0;
        }
        let mut b = [0u8; 8];
        b.copy_from_slice(&self.bytes[at..at + 8]);
        u64::from_le_bytes(b)
    }

    fn word(&self, at: usize) -> u32 {
        if at + 4 > self.bytes.len() {
            return 0;
        }
        let mut b = [0u8; 4];
        b.copy_from_slice(&self.bytes[at..at + 4]);
        u32::from_le_bytes(b)
    }

    fn byte(&self, at: usize) -> bool {
        self.bytes.get(at).is_some_and(|byte| *byte != 0)
    }

    /// The vertex program's bytecode.
    pub fn vertex(&self) -> (u64, u64) {
        (self.quad(0x08), self.quad(0x10))
    }

    /// The pixel program's bytecode.
    pub fn pixel(&self) -> (u64, u64) {
        (self.quad(0x18), self.quad(0x20))
    }

    /// How many input elements the vertex stage declares.
    pub fn inputs(&self) -> u32 {
        self.word(0x1EC)
    }

    /// The input elements, in the title's own order: `(format, slot, offset,
    /// class)`, where class 1 is per instance.
    ///
    /// `D3D12_INPUT_ELEMENT_DESC` is 32 bytes: the semantic's name pointer, its
    /// index, the format, the slot, the offset, the class and the step rate.
    pub fn elements(&self) -> Vec<(u32, u32, u32, u32)> {
        let count = self.inputs().min(32);
        let at = self.quad(0x1E4);
        let mut elements = Vec::with_capacity(count as usize);
        if at == 0 {
            return elements;
        }
        for index in 0..count {
            let base = at + index as u64 * 32;
            if base == 0 {
                break;
            }
            // SAFETY: the description's own pointer, into the title's memory,
            // which this process owns; the count is bounded above.
            let words = unsafe { std::slice::from_raw_parts(base as *const u32, 8) };
            // `D3D12_INPUT_ELEMENT_DESC` is 32 bytes: the semantic's name pointer
            // (two words), its index, the format, the slot, the offset, the class
            // and the step rate. The four fields wanted here start at word 3, not
            // word 2: read one early, the "format" is the semantic index -- always
            // zero -- and the "slot" is the real format, which is how a layout
            // whose three formats are 6, 28 and 16 arrived as three zeros.
            elements.push((words[3], words[4], words[5], words[6]));
        }
        elements
    }

    /// `D3D12_PRIMITIVE_TOPOLOGY_TYPE`.
    pub fn topology(&self) -> u32 {
        self.word(0x1F8)
    }

    pub fn targets(&self) -> u32 {
        self.word(0x1FC)
    }

    pub fn target_format(&self, index: u32) -> u32 {
        self.word(0x200 + index as usize * 4)
    }

    /// One target's blend description: `D3D12_RENDER_TARGET_BLEND_DESC` is 32
    /// bytes, and the array starts at 0x80 inside `D3D12_BLEND_DESC`.
    pub fn blend(&self, index: u32) -> Option<D3d12Blend> {
        let at = 0x80 + index as usize * 32;
        if at + 32 > self.bytes.len() {
            return None;
        }
        Some(D3d12Blend {
            enable: self.byte(at),
            source_colour: self.word(at + 4),
            destination_colour: self.word(at + 8),
            operation_colour: self.word(at + 12),
            source_alpha: self.word(at + 16),
            destination_alpha: self.word(at + 20),
            operation_alpha: self.word(at + 24),
        })
    }

    /// `D3D12_RASTERIZER_DESC` at 0x184.
    pub fn raster(&self) -> D3d12Raster {
        D3d12Raster {
            fill: self.word(0x184),
            cull: self.word(0x188),
            front_counter_clockwise: self.byte(0x18C),
            depth_clip: self.byte(0x19C),
        }
    }

    /// `D3D12_DEPTH_STENCIL_DESC` at 0x1B0.
    pub fn depth(&self) -> D3d12Depth {
        D3d12Depth {
            enable: self.byte(0x1B0),
            write: self.word(0x1B4) != 0,
            compare: self.word(0x1B8),
        }
    }
}

/// The failing record is not a description, so its bytes are printed in the shape its
/// pairs suggest before anything is written to interpret them: the root signature the
/// record names, then each `{pointer, length}` entry with a readable head. A layout earns
/// belief when every non-zero field lands inside it (bringup-state section 22).
fn dump_record_shape(key: u64, state: &Description<'_>) {
    const PAIRS: [usize; 12] = [
        0x08, 0x18, 0x28, 0x38, 0x48, 0x58, 0x168, 0x178, 0x188, 0x198, 0x1A8, 0x1B8,
    ];
    let root = state.quad(0x00);
    if root != 0 {
        // SAFETY: the title's own pointer, into memory this process owns; four words are
        // read and nothing is written through it.
        let head = unsafe { std::slice::from_raw_parts(root as *const u64, 4) };
        tracing::warn!(
            key = format_args!("0x{key:x}"),
            root = format_args!("0x{root:x}"),
            words = %head
                .iter()
                .map(|word| format!("{word:016x}"))
                .collect::<Vec<_>>()
                .join(" "),
            "the record's root signature, and the four words at it"
        );
    }
    for (index, at) in PAIRS.iter().enumerate() {
        let (pointer, len) = (state.quad(*at), state.quad(at + 8));
        if pointer == 0 || len == 0 || len > (1 << 20) {
            tracing::warn!(
                key = format_args!("0x{key:x}"),
                index,
                at = format_args!("+{at:#05x}"),
                pointer = format_args!("0x{pointer:x}"),
                len,
                "an entry this record names, not read"
            );
            continue;
        }
        // The four dense entries are machine code, and 48 bytes of a 3904-byte program
        // cannot name an instruction set. Those four are dumped whole, in chunks small
        // enough that no logcat line is truncated; every other entry keeps the head.
        let full = matches!(index, 2 | 4 | 8 | 10);
        let take = if full { len as usize } else { (len as usize).min(48) };
        // SAFETY: as above, and the read is bounded to the entry's own length.
        let head = unsafe { std::slice::from_raw_parts(pointer as *const u8, take) };
        if full {
            for (chunk, bytes) in head.chunks(256).enumerate() {
                tracing::warn!(
                    index,
                    at = format_args!("+{at:#05x}"),
                    pointer = format_args!("0x{pointer:x}"),
                    len,
                    chunk,
                    hex = %bytes.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                    "blob bytes"
                );
            }
        } else {
            let distinct = head.iter().collect::<std::collections::BTreeSet<_>>().len();
            tracing::warn!(
                key = format_args!("0x{key:x}"),
                index,
                at = format_args!("+{at:#05x}"),
                pointer = format_args!("0x{pointer:x}"),
                len,
                distinct,
                head = %head.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                "an entry this record names, by its own pairs"
            );
        }
    }
    // Three entries outside the two program slots, read to a fixed 32 bytes each
    // whatever their declared length says. A container's name is four bytes at its
    // head, and the case that matters is one where the length this record carries is
    // not a length the host can use: the pointer is still the only way to look. Inert
    // unless `GDK_DUMP_STAGE` names a directory, like the byte dumps it belongs with.
    if std::env::var("GDK_DUMP_STAGE").is_ok() {
        for index in [4usize, 8, 10] {
            let at = PAIRS[index];
            let (pointer, len) = (state.quad(at), state.quad(at + 8));
            if pointer < 0x1_0000 || pointer >= 0x0000_8000_0000_0000 {
                tracing::warn!(
                    key = format_args!("0x{key:x}"),
                    index,
                    at = format_args!("+{at:#05x}"),
                    pointer = format_args!("0x{pointer:x}"),
                    len,
                    "an entry of the record names no readable pointer"
                );
                continue;
            }
            // SAFETY: a pointer the title's own record carries, into memory this
            // process owns; 32 bytes are read and nothing is written through it.
            let head = unsafe { std::slice::from_raw_parts(pointer as *const u8, 32) };
            tracing::warn!(
                key = format_args!("0x{key:x}"),
                index,
                at = format_args!("+{at:#05x}"),
                pointer = format_args!("0x{pointer:x}"),
                len,
                hex = %head.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                "an entry of the record, its first 32 bytes whatever its length says"
            );
        }
    }
}

/// The resource a view handle names, out of the descriptor the loader wrote:
/// `{kind, pad, resource, extra, format, dimension, reserved}`, 32 bytes.
/// The resource a CPU descriptor handle names.
///
/// The loader's descriptor is `(kind, format, resource, extra, dimension,
/// reserved)`, so the resource is the third word: offset 8, not 16.
fn view_resource(read: Reader<'_>, handle: u64) -> Option<u64> {
    read_u64(read, handle.checked_add(8)?)
}

/// What a declined depth bind's handle holds. `bindable` is the policy refusal
/// -- a depth view this host could bind and does not -- and every other class is
/// a different fault that the single `target_depth` counter has been hiding.
fn depth_class(
    read: Reader<'_>,
    resources: &HashMap<u64, Resource>,
    handle: u64,
) -> (&'static str, u32, u64) {
    let mut descriptor = [0u8; 32];
    if !read(handle, &mut descriptor) {
        return ("unreadable", 0, 0);
    }
    let kind = u32::from_le_bytes([descriptor[0], descriptor[1], descriptor[2], descriptor[3]]);
    let resource = u64::from_le_bytes([
        descriptor[8],
        descriptor[9],
        descriptor[10],
        descriptor[11],
        descriptor[12],
        descriptor[13],
        descriptor[14],
        descriptor[15],
    ]);
    if kind != 5 {
        return ("wrong_kind", kind, resource);
    }
    match resources.get(&resource).or_else(|| by_address(resources, resource)) {
        Some(_) if resource != 0 => ("bindable", kind, resource),
        _ => ("unrecorded", kind, resource),
    }
}

/// Whether the title's own writers aim at the buffer the painting stage reads.
///
/// The console writes through slots 71 and 72 and this host drops every one of them, so the only question worth
/// counting there is where they would have landed: a write into the range that the loader already ruled out on the
/// storage path and the GPU would be the third candidate, and the one nobody has measured.
///
/// The range is the resource object this host bound (`resource-buffer-bind … base=… bytes=…`), and the overlap is an
/// interval, `dest < base + bytes && dest + size > base`, for the same reason the storage queue's is: a write that
/// starts before the range and runs into it is a write into the range.

/// Where the console's own writes actually aim, by 4 KiB page.
///
/// The in-range counter answers yes or no about one buffer; this answers the question underneath it, which is where
/// 432 083 writes do go. One write in every 256 is sampled into a fixed table, so the hot path allocates nothing, takes
/// no lock and cannot grow: a page already in the table is an atomic increment, a new one is a compare-exchange into an
/// empty slot, and a table that fills is counted rather than silently dropping rows.
const WRITER_PAGE_SLOTS: usize = 256;
const WRITER_PAGE_SAMPLE: u64 = 256;
const WRITER_PAGE_ROWS: usize = 24;

struct WriterPageSlot {
    page: AtomicU64,
    count: AtomicU64,
}

impl WriterPageSlot {
    const fn new() -> Self {
        Self {
            page: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }
}

static WRITER_PAGES: [WriterPageSlot; WRITER_PAGE_SLOTS] =
    [const { WriterPageSlot::new() }; WRITER_PAGE_SLOTS];
static WRITER_PAGES_SAMPLED: AtomicU64 = AtomicU64::new(0);
static WRITER_PAGES_OVERFLOW: AtomicU64 = AtomicU64::new(0);

/// One sampled write's destination page. Linear probing from the page's own low bits, bounded by the table's size.
fn record_writer_page(page: u64) {
    if page == 0 {
        return;
    }
    WRITER_PAGES_SAMPLED.fetch_add(1, Ordering::Relaxed);
    let mask = WRITER_PAGE_SLOTS - 1;
    let mut at = ((page >> 12) as usize) & mask;
    for _ in 0..WRITER_PAGE_SLOTS {
        let slot = &WRITER_PAGES[at];
        let current = slot.page.load(Ordering::Relaxed);
        if current == page {
            slot.count.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if current == 0 {
            if slot
                .page
                .compare_exchange(0, page, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                slot.count.fetch_add(1, Ordering::Relaxed);
                return;
            }
            continue;
        }
        at = (at + 1) & mask;
    }
    WRITER_PAGES_OVERFLOW.fetch_add(1, Ordering::Relaxed);
}

static WRITER_IN_HEAP: AtomicU64 = AtomicU64::new(0);
static HEAP_PAGES_SAMPLED: AtomicU64 = AtomicU64::new(0);
static HEAP_PAGES_OVERFLOW: AtomicU64 = AtomicU64::new(0);
static HEAP_PAGES: [WriterPageSlot; WRITER_PAGE_SLOTS] = [const { WriterPageSlot::new() }; WRITER_PAGE_SLOTS];

fn record_heap_page(page: u64) {
    if page == 0 {
        return;
    }
    HEAP_PAGES_SAMPLED.fetch_add(1, Ordering::Relaxed);
    let mask = WRITER_PAGE_SLOTS - 1;
    let mut at = ((page >> 12) as usize) & mask;
    for _ in 0..WRITER_PAGE_SLOTS {
        let slot = &HEAP_PAGES[at];
        let current = slot.page.load(Ordering::Relaxed);
        if current == page {
            slot.count.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if current == 0 {
            if slot
                .page
                .compare_exchange(0, page, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                slot.count.fetch_add(1, Ordering::Relaxed);
                return;
            }
            continue;
        }
        at = (at + 1) & mask;
    }
    HEAP_PAGES_OVERFLOW.fetch_add(1, Ordering::Relaxed);
}

/// One console write against the heaps: counted when its destination falls inside one, sampled into the heap's own page
/// table every 256th time. Called for every write, so the count is the truth and the table is the shape.
pub fn note_writer_heap(destination: u64, size: u64, dropped: u64) {
    if destination == 0 || size == 0 {
        return;
    }
    let Some((heap, offset, _)) = heap_containing(destination) else {
        return;
    };
    let writes = WRITER_IN_HEAP.fetch_add(1, Ordering::Relaxed) + 1;
    static FIRST: AtomicU64 = AtomicU64::new(0);
    static HEAP_LINES: AtomicU64 = AtomicU64::new(0);
    let mut expected = 0u64;
    let first = FIRST
        .compare_exchange(expected, destination, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok();
    let seen = HEAP_LINES.fetch_add(1, Ordering::Relaxed);
    if seen < 8 {
        tracing::warn!(
            dest = format_args!("0x{destination:x}"),
            size,
            heap = format_args!("0x{:x}", heap.handle),
            heap_base = format_args!("0x{:x}", heap.base),
            offset = format_args!("0x{offset:x}"),
            writes,
            dropped,
            first = if first { "yes" } else { "no" },
            "writer-in-heap: the console's own write aimed inside a descriptor heap"
        );
    } else if seen == 8 {
        tracing::warn!(cap = 8, "writer-in-heap: further lines capped");
    }
    if dropped % WRITER_PAGE_SAMPLE == 0 {
        record_heap_page(destination & !0xFFFu64);
    }
}

/// The heap writes' own census: how many, and the pages they concentrate on.
pub fn report_heap_pages() {
    let mut rows: Vec<(u64, u64)> = HEAP_PAGES
        .iter()
        .filter_map(|slot| {
            let page = slot.page.load(Ordering::Relaxed);
            (page != 0).then(|| (page, slot.count.load(Ordering::Relaxed)))
        })
        .collect();
    rows.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(&right.0)));
    let present = rows.len();
    tracing::info!(
        writes_in_heap = WRITER_IN_HEAP.load(Ordering::Relaxed),
        sampled = HEAP_PAGES_SAMPLED.load(Ordering::Relaxed),
        every = WRITER_PAGE_SAMPLE,
        pages = present,
        overflow = HEAP_PAGES_OVERFLOW.load(Ordering::Relaxed),
        heaps = descriptor_heap_table().lock().map_or(0, |table| table.len()),
        "heap-pages: the console's own writes inside descriptor heaps"
    );
    for (index, (page, count)) in rows.iter().take(WRITER_PAGE_ROWS).enumerate() {
        tracing::info!(
            rank = index + 1,
            page = format_args!("0x{page:x}"),
            sampled = count,
            approx = count * WRITER_PAGE_SAMPLE,
            "heap-pages: one destination page"
        );
    }
    if present > WRITER_PAGE_ROWS {
        tracing::info!(cap = WRITER_PAGE_ROWS, pages = present, "heap-pages: further pages capped at 24");
    }
}


/// The top pages by sampled write count, the two named pages whether or not they are among them, and the table's own
/// coverage. `sampled` is what makes a row readable: with one write in every 256, each sample stands for about 256.
pub fn report_writer_pages() {
    let mut rows: Vec<(u64, u64)> = WRITER_PAGES
        .iter()
        .filter_map(|slot| {
            let page = slot.page.load(Ordering::Relaxed);
            (page != 0).then(|| (page, slot.count.load(Ordering::Relaxed)))
        })
        .collect();
    rows.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(&right.0)));
    let present = rows.len();
    let sampled = WRITER_PAGES_SAMPLED.load(Ordering::Relaxed);
    let overflow = WRITER_PAGES_OVERFLOW.load(Ordering::Relaxed);
    tracing::info!(
        sampled,
        every = WRITER_PAGE_SAMPLE,
        pages = present,
        slots = WRITER_PAGE_SLOTS,
        overflow,
        "writer-pages: where the console's own writes aimed, one write in every 256"
    );
    for (index, (page, count)) in rows.iter().take(WRITER_PAGE_ROWS).enumerate() {
        tracing::info!(
            rank = index + 1,
            page = format_args!("0x{page:x}"),
            sampled = count,
            approx = count * WRITER_PAGE_SAMPLE,
            "writer-pages: one destination page"
        );
    }
    if present > WRITER_PAGE_ROWS {
        tracing::info!(cap = WRITER_PAGE_ROWS, pages = present, "writer-pages: further pages capped at 24");
    }
    let named = |page: u64| {
        rows.iter()
            .find(|(seen, _)| *seen == page)
            .map_or(0, |(_, count)| *count)
    };
    tracing::info!(
        range_base_page = format_args!("0x608ed50000"),
        range_base_sampled = named(0x608ed50000),
        range_base_approx = named(0x608ed50000) * WRITER_PAGE_SAMPLE,
        table_page = format_args!("0x608eda0000"),
        table_sampled = named(0x608eda0000),
        table_approx = named(0x608eda0000) * WRITER_PAGE_SAMPLE,
        "writer-pages: the placed range's first page and the resolving state's descriptor-table page, counted or absent"
    );
}


/// The title's shader-visible descriptor heaps, as the loader reported them: a span of placed memory plus the number of
/// descriptors in it. A heap is not a resource, so nothing in the resource table can say whether an address a state
/// names is inside one, and a write into one is invisible to a counter measured against the 182 MB resource.
#[derive(Clone, Copy, Debug)]
pub struct DescriptorHeap {
    pub handle: u64,
    pub base: u64,
    pub descriptors: u64,
    pub flags: u32,
}

static DESCRIPTOR_HEAPS: std::sync::OnceLock<std::sync::Mutex<Vec<DescriptorHeap>>> =
    std::sync::OnceLock::new();

fn descriptor_heap_table() -> &'static std::sync::Mutex<Vec<DescriptorHeap>> {
    DESCRIPTOR_HEAPS.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

pub fn note_descriptor_heap(handle: u64, base: u64, descriptors: u64, flags: u32) {
    let Ok(mut table) = descriptor_heap_table().lock() else {
        return;
    };
    if table.iter().any(|heap| heap.handle == handle) {
        return;
    }
    if table.len() >= 32 {
        return;
    }
    table.push(DescriptorHeap {
        handle,
        base,
        descriptors,
        flags,
    });
    tracing::info!(
        heap = format_args!("0x{handle:x}"),
        base = format_args!("0x{base:x}"),
        end = format_args!("0x{:x}", base + descriptors * 32),
        descriptors,
        flags,
        "descriptor-heap: a shader-visible heap, reported by the loader"
    );
}

/// The heap a guest address falls in, with the descriptor offset inside it: `(heap, offset, descriptor index)`.
pub fn heap_containing(address: u64) -> Option<(DescriptorHeap, u64, u64)> {
    let table = descriptor_heap_table().lock().ok()?;
    table.iter().find_map(|heap| {
        let end = heap.base.saturating_add(heap.descriptors.saturating_mul(32));
        (address >= heap.base && address < end)
            .then(|| (*heap, address - heap.base, (address - heap.base) / 32))
    })
}

static WRITER_EVENTS: AtomicU64 = AtomicU64::new(0);
static WRITES_IN_RANGE: AtomicU64 = AtomicU64::new(0);
static WRITER_IN_RANGE_BYTES: AtomicU64 = AtomicU64::new(0);
static WRITER_IN_RANGE_REPLAYED: AtomicU64 = AtomicU64::new(0);
static WRITER_IN_RANGE_FIRST: AtomicU64 = AtomicU64::new(0);

/// One console write, against the bound range. Returns whether it overlapped, so a caller can say so beside its own
/// line; the counters are global and the census prints them.
pub fn note_writer_destination(base: u64, bytes: u64, destination: u64, size: u64, replayed: bool) -> bool {
    if base == 0 || bytes == 0 || destination == 0 || size == 0 {
        return false;
    }
    WRITER_EVENTS.fetch_add(1, Ordering::Relaxed);
    let stop = destination.saturating_add(size);
    let end = base.saturating_add(bytes);
    if destination >= end || stop <= base {
        return false;
    }
    const CAP: u64 = 8;
    WRITES_IN_RANGE.fetch_add(1, Ordering::Relaxed);
    let inside = stop.min(end) - destination.max(base);
    WRITER_IN_RANGE_BYTES.fetch_add(inside, Ordering::Relaxed);
    if replayed {
        WRITER_IN_RANGE_REPLAYED.fetch_add(1, Ordering::Relaxed);
    }
    let mut expected = 0u64;
    let first = WRITER_IN_RANGE_FIRST
        .compare_exchange(expected, destination, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok();
    static LINES: AtomicU64 = AtomicU64::new(0);
    let seen = LINES.fetch_add(1, Ordering::Relaxed);
    if seen < CAP {
        tracing::warn!(
            dest = format_args!("0x{destination:x}"),
            size,
            page = format_args!("0x{:x}", destination & !0xFFFFu64),
            base = format_args!("0x{base:x}"),
            bytes,
            inside,
            replayed,
            first = if first { "yes" } else { "no" },
            "writer-in-range: the console's own write aimed inside the buffer the painting stage reads"
        );
    } else if seen == CAP {
        tracing::warn!(cap = CAP, "writer-in-range: further lines capped");
    }
    true
}

/// `(events_measured, writes_in_range, bytes_in_range, replayed_in_range, first_destination)` for the run so far. The
/// first is what keeps a zero honest: it counts every console write the comparison ran on, so `writes_in_range=0` beside
/// `events_measured=0` says the counter never ran rather than that nothing aimed there.
pub fn writer_census() -> (u64, u64, u64, u64, u64) {
    (
        WRITER_EVENTS.load(Ordering::Relaxed),
        WRITES_IN_RANGE.load(Ordering::Relaxed),
        WRITER_IN_RANGE_BYTES.load(Ordering::Relaxed),
        WRITER_IN_RANGE_REPLAYED.load(Ordering::Relaxed),
        WRITER_IN_RANGE_FIRST.load(Ordering::Relaxed),
    )
}


/// Whether the title's draws can write memory on the GPU at all.
///
/// D3D12 puts an unordered-access view in the same descriptor table as its SRVs, and its kind is 3. A table with no
/// kind 3 in it cannot write memory from a shader, so a run whose every issued draw lacks one rules the GPU fill out
/// for the whole run -- and the answer is a counter, not a reading of one table, because the painting state's table is
/// one state among thousands.
///
/// The scan is cached per `(state, table)`, so a window with 194,000 draws costs one scan per distinct pair.
static UAV_STATES: AtomicU64 = AtomicU64::new(0);
static UAV_DRAWS: AtomicU64 = AtomicU64::new(0);
static UAV_UNREADABLE: AtomicU64 = AtomicU64::new(0);

fn uav_cache() -> &'static std::sync::Mutex<std::collections::HashMap<(u64, u64), Option<bool>>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<(u64, u64), Option<bool>>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// One issued draw: does its root table name a UAV? `None` is a table this host could not read, counted apart so a
/// zero `draws_with_uav` cannot be an unreadable table wearing the same number.
pub fn note_uav_draw(key: u64, table: Option<u64>, root_uav: Option<u64>, read: Reader<'_>) -> Option<bool> {
    if root_uav.is_some() {
        // A root UAV needs no table scan: the address is the answer.
        draw_uav(key, None);
        return Some(true);
    }
    const CAP: u64 = 8;
    let Some(at) = table else {
        return Some(false);
    };
    let answer = {
        let cache = uav_cache();
        let mut cache = match cache.lock() {
            Ok(cache) => cache,
            Err(_) => return None,
        };
        if let Some(answer) = cache.get(&(key, at)) {
            *answer
        } else {
            let mut answer = Some(false);
            for index in 0..CAP {
                match read_u32(read, at.wrapping_add(index * 32)) {
                    Some(3) => {
                        answer = Some(true);
                        break;
                    }
                    Some(_) => {}
                    None => {
                        answer = None;
                        break;
                    }
                }
            }
            cache.insert((key, at), answer);
            answer
        }
    };
    match answer {
        Some(true) => draw_uav(key, Some(at)),
        None => {
            UAV_UNREADABLE.fetch_add(1, Ordering::Relaxed);
        }
        Some(false) => {}
    }
    answer
}

/// One issued draw whose UAV this host can name. Shared by the table and root paths so a run's total cannot depend on
/// which of the two a caption happened to use.
fn draw_uav(key: u64, table: Option<u64>) {
    UAV_DRAWS.fetch_add(1, Ordering::Relaxed);
    {
        static NAMED: AtomicU64 = AtomicU64::new(0);
        static SEEN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
        const CAP: u64 = 8;
        let first = match SEEN.lock() {
            Ok(mut seen) => {
                if seen.contains(&key) {
                    false
                } else {
                    seen.push(key);
                    true
                }
            }
            Err(_) => false,
        };
        if first {
            UAV_STATES.fetch_add(1, Ordering::Relaxed);
            let seen = NAMED.fetch_add(1, Ordering::Relaxed);
            if seen < CAP {
                match table {
                    Some(at) => tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        table = format_args!("0x{at:x}"),
                        "uav-state: a drawn state whose root table names an unordered-access descriptor"
                    ),
                    None => tracing::warn!(
                        state = format_args!("0x{key:x}"),
                        "uav-state: a drawn state whose list bound an unordered-access view as a root descriptor"
                    ),
                }
            } else if seen == CAP {
                tracing::warn!(cap = CAP, "uav-state: further lines capped");
            }
        }
    }
}


/// `(states_with_uav, draws_with_uav, tables_unreadable)` for the run so far.
pub fn uav_census() -> (u64, u64, u64) {
    (
        UAV_STATES.load(Ordering::Relaxed),
        UAV_DRAWS.load(Ordering::Relaxed),
        UAV_UNREADABLE.load(Ordering::Relaxed),
    )
}


/// `VICTORY_STANDIN_COLOUR=magenta|RRGGBB`: every stand-in pixel stage paints this colour
/// instead of its own, and a blit stand-in stops sampling and paints it too.
///
/// The point is not the colour: it turns "is this draw covering anything at all" into a
/// question the screen answers. Magenta where the frame was the clear means the draw covered
/// and its content was empty; the clear still there means it covered nothing.
fn standin_colour_override() -> Option<[f32; 3]> {
    static ONCE: std::sync::OnceLock<Option<[f32; 3]>> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| {
        let text = std::env::var("VICTORY_STANDIN_COLOUR").ok()?;
        let named = text.trim().to_ascii_lowercase();
        let hex = match named.as_str() {
            "magenta" => "ff00ff",
            "red" => "ff0000",
            "green" => "00ff00",
            "blue" => "0000ff",
            "black" => "000000",
            "white" => "ffffff",
            other => other,
        };
        if hex.len() != 6 {
            tracing::warn!(value = %text, "VICTORY_STANDIN_COLOUR is not a name or RRGGBB");
            return None;
        }
        let value = u32::from_str_radix(hex, 16).ok()?;
        Some([
            ((value >> 16) & 0xff) as f32 / 255.0,
            ((value >> 8) & 0xff) as f32 / 255.0,
            (value & 0xff) as f32 / 255.0,
        ])
    })
}

/// The most a texel buffer this host makes will hold: well under the 2^27 elements
/// every Vulkan implementation must offer, and enough to answer a read at any offset
/// a title's own buffer reaches in a frame.
const TEXEL_BYTES: u64 = 1 << 22;

/// The view format a texel buffer needs, from the fetch the module makes: the
/// component count of the fetch's result and the image's sampled type (float,
/// signed, unsigned). Anything else is left unbound rather than guessed.
fn texel_view_format(components: u32, kind: u32) -> Option<vk::Format> {
    Some(match (components, kind) {
        (1, 0) => vk::Format::R32_SFLOAT,
        (1, 1) => vk::Format::R32_SINT,
        (1, 2) => vk::Format::R32_UINT,
        (2, 0) => vk::Format::R32G32_SFLOAT,
        (2, 1) => vk::Format::R32G32_SINT,
        (2, 2) => vk::Format::R32G32_UINT,
        (4, 0) => vk::Format::R32G32B32A32_SFLOAT,
        (4, 1) => vk::Format::R32G32B32A32_SINT,
        (4, 2) => vk::Format::R32G32B32A32_UINT,
        _ => return None,
    })
}

/// The view format a module's own `ImageFormat` names, which wins over the fetch:
/// a container that declares one declares it for the read it makes.
/// The `DXGI_FORMAT` a title wrote into an SRV, as the Vulkan format a typed buffer view
/// needs. Only the formats a buffer view can take are listed: an image format here would be
/// a guess, and `None` is the honest answer for one.
fn dxgi_format(value: u32) -> Option<vk::Format> {
    Some(match value {
        2 => vk::Format::R32G32B32A32_SFLOAT,
        3 => vk::Format::R32G32B32A32_UINT,
        4 => vk::Format::R32G32B32A32_SINT,
        6 => vk::Format::R32G32B32_SFLOAT,
        7 => vk::Format::R32G32B32_UINT,
        8 => vk::Format::R32G32B32_SINT,
        10 => vk::Format::R16G16B16A16_SFLOAT,
        11 => vk::Format::R16G16B16A16_UNORM,
        12 => vk::Format::R16G16B16A16_UINT,
        13 => vk::Format::R16G16B16A16_SNORM,
        14 => vk::Format::R16G16B16A16_SINT,
        16 => vk::Format::R32G32_SFLOAT,
        17 => vk::Format::R32G32_UINT,
        18 => vk::Format::R32G32_SINT,
        24 => vk::Format::A2B10G10R10_UNORM_PACK32,
        25 => vk::Format::A2B10G10R10_UINT_PACK32,
        28 => vk::Format::R8G8B8A8_UNORM,
        29 => vk::Format::R8G8B8A8_SRGB,
        30 => vk::Format::R8G8B8A8_UINT,
        31 => vk::Format::R8G8B8A8_SNORM,
        34 => vk::Format::R16G16_SFLOAT,
        35 => vk::Format::R16G16_UNORM,
        36 => vk::Format::R16G16_UINT,
        37 => vk::Format::R16G16_SNORM,
        38 => vk::Format::R16G16_SINT,
        41 => vk::Format::R32_SFLOAT,
        42 => vk::Format::R32_UINT,
        43 => vk::Format::R32_SINT,
        54 => vk::Format::R16_SFLOAT,
        56 => vk::Format::R16_UNORM,
        57 => vk::Format::R16_UINT,
        58 => vk::Format::R16_SNORM,
        59 => vk::Format::R16_SINT,
        61 => vk::Format::R8_UNORM,
        62 => vk::Format::R8_UINT,
        63 => vk::Format::R8_SNORM,
        _ => return None,
    })
}

fn declared_texel_format(format: u32) -> Option<vk::Format> {
    Some(match format {
        1 => vk::Format::R32G32B32A32_SFLOAT,
        3 => vk::Format::R32_SFLOAT,
        6 => vk::Format::R32G32_SFLOAT,
        21 => vk::Format::R32G32B32A32_SINT,
        24 => vk::Format::R32_SINT,
        25 => vk::Format::R32G32_SINT,
        30 => vk::Format::R32G32B32A32_UINT,
        33 => vk::Format::R32_UINT,
        35 => vk::Format::R32G32_UINT,
        _ => return None,
    })
}

/// The `ImageFormat` a SPIR-V module declares, as the Vulkan format a texel buffer view has to carry.
///
/// Straight from the SPIR-V specification's `ImageFormat` table, and printed rather than acted on until a window says
/// which of them this title's modules actually carry: the binding pass that follows uses this same function, so a wrong
/// row would be caught by the log before it reached a descriptor.
pub fn texel_format(format: u32) -> &'static str {
    match format {
        0 => "none",
        1 => "Rgba32f/RGBA32_SFLOAT",
        2 => "Rgba16f/RGBA16_SFLOAT",
        3 => "R32f/R32_SFLOAT",
        4 => "Rgba8/RGBA8_UNORM",
        5 => "Rgba8Snorm/RGBA8_SNORM",
        6 => "Rg32f/RG32_SFLOAT",
        7 => "Rg16f/RG16_SFLOAT",
        8 => "R11fG11fB10f/B10G11R11_UFLOAT_PACK32",
        9 => "R16f/R16_SFLOAT",
        10 => "Rgba16/RGBA16_UNORM",
        11 => "Rgb10A2/A2B10G10R10_UNORM_PACK32",
        12 => "Rg16/RG16_UNORM",
        13 => "Rg8/RG8_UNORM",
        14 => "R16/R16_UNORM",
        15 => "R8/R8_UNORM",
        16 => "Rgba16Snorm/RGBA16_SNORM",
        17 => "Rg16Snorm/RG16_SNORM",
        18 => "Rg8Snorm/RG8_SNORM",
        19 => "R16Snorm/R16_SNORM",
        20 => "R8Snorm/R8_SNORM",
        21 => "Rgba32i/RGBA32_SINT",
        22 => "Rgba16i/RGBA16_SINT",
        23 => "Rgba8i/RGBA8_SINT",
        24 => "R32i/R32_SINT",
        25 => "Rg32i/RG32_SINT",
        26 => "Rg16i/RG16_SINT",
        27 => "Rg8i/RG8_SINT",
        28 => "R16i/R16_SINT",
        29 => "R8i/R8_SINT",
        30 => "Rgba32ui/RGBA32_UINT",
        31 => "Rgba16ui/RGBA16_UINT",
        32 => "Rgba8ui/RGBA8_UINT",
        33 => "R32ui/R32_UINT",
        34 => "Rgb10a2ui/A2B10G10R10_UINT_PACK32",
        35 => "Rg32ui/RG32_UINT",
        36 => "Rg16ui/RG16_UINT",
        37 => "Rg8ui/RG8_UINT",
        38 => "R16ui/R16_UINT",
        39 => "R8ui/R8_UINT",
        _ => "unknown",
    }
}


fn read_u32(read: Reader<'_>, at: u64) -> Option<u32> {
    if at == 0 {
        return None;
    }
    let mut bytes = [0u8; 4];
    if !read(at, &mut bytes) {
        return None;
    }
    Some(u32::from_le_bytes(bytes))
}

fn read_u64(read: Reader<'_>, at: u64) -> Option<u64> {
    if at == 0 {
        return None;
    }
    let mut bytes = [0u8; 8];
    if !read(at, &mut bytes) {
        return None;
    }
    Some(u64::from_le_bytes(bytes))
}

fn read_f32x4(read: Reader<'_>, at: u64) -> Option<[f32; 4]> {
    if at == 0 {
        return None;
    }
    let mut bytes = [0u8; 16];
    if !read(at, &mut bytes) {
        return None;
    }
    let mut colour = [0f32; 4];
    for (index, slot) in colour.iter_mut().enumerate() {
        *slot = f32::from_le_bytes([
            bytes[index * 4],
            bytes[index * 4 + 1],
            bytes[index * 4 + 2],
            bytes[index * 4 + 3],
        ]);
    }
    Some(colour)
}

unsafe fn guest(at: u64, len: u64) -> Result<&'static [u8]> {
    if at == 0 || len == 0 {
        bail!("the description names no program at 0x{at:x}");
    }
    if len > 16 << 20 {
        bail!("a {len}-byte program is not one this host will read");
    }
    Ok(unsafe { std::slice::from_raw_parts(at as *const u8, len as usize) })
}

pub fn containing(resources: &HashMap<u64, Resource>, address: u64) -> Option<&Resource> {
    resources.values().find(|entry| {
        entry.address != 0
            && address >= entry.address
            && address < entry.address.saturating_add(entry.bytes.max(1))
    })
}

/// The `ordinal`-th descriptor in a root descriptor table that names a texture.
///
/// The table's first entry is what this host has always used, and the frame-
/// painting state's table puts a buffer view there and its texture second, so the
/// first-entry path named nothing and bound nothing -- which is a second reason a
/// drawn strip can be black. Walking the table in order finds both, and the
/// ordinal keeps the positional mapping the set was built on. The walk is bounded
/// to eight entries and stops at the first that cannot be read.
fn table_texture<'a>(
    read: Reader<'_>,
    resources: &'a HashMap<u64, Resource>,
    table: u64,
    ordinal: usize,
) -> Option<(u64, &'a Resource)> {
    let mut seen = 0usize;
    for at in 0..8u64 {
        let Some(handle) = read_u64(read, table.wrapping_add(at * 32).wrapping_add(8)) else {
            break;
        };
        let Some(entry) = resources.get(&handle) else {
            continue;
        };
        if entry.is_buffer() {
            continue;
        }
        if seen == ordinal {
            return Some((handle, entry));
        }
        seen += 1;
    }
    None
}

/// The same lookup, keeping the id: a sampled resource has to be named by the
/// handle a target is keyed by, and an address alone does not carry it.
/// The resources a pass that paints the frame names through its root signature, collected when the
/// painter line prints. A signature that declares one root SRV and no constants gives the shader a
/// single address, so the resource that address falls inside is the whole of its data path — and it
/// is read back by name with the same instrument that found the black target.
static PAINTER_SRV: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// The resources the passes that paint the frame name through their root signature.
pub fn painter_sources() -> Vec<u64> {
    PAINTER_SRV
        .lock()
        .map(|held| held.clone())
        .unwrap_or_default()
}

/// The page a pass that declares the console window and nothing else names through its root SRV, as
/// `(the SRV's own address, the page that address falls in, the resource it lands in, that resource's
/// address)`, recorded on every such draw. The console window is filled once a frame at the frame
/// boundary, which is not a state's draw, so the fill cannot see a root SRV; what the pass itself
/// reported here is the only way the fill can know what that pass reads.
static WINDOW_SRV: std::sync::Mutex<Option<(u64, u64, u64, u64)>> = std::sync::Mutex::new(None);

/// `VICTORY_WINDOW_SRV=1`: fill the console window from the page a window-only pass's root SRV names,
/// instead of from the page of the stage that paints. Off, the shipped rule is unchanged.
fn window_srv_switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_WINDOW_SRV").is_some()
            || std::env::var_os("VICTORY_SRV_CONSTANTS").is_some()
    })
}

/// `VICTORY_SRV_CONSTANTS=1`: write the root SRV's address and its resource's size into push-constant
/// dwords 4..7 for a pass that declares the console window and nothing else — the address its shader
/// adds the window bias to, in the module's own convention. It also puts the window on that page,
/// because an address the window does not hold is a read out of range however the constants read.
fn srv_constants_switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SRV_CONSTANTS").is_some())
}

/// The window-only pass's root SRV page, when the switch asks for it and a pass has named one.
pub fn window_srv_page() -> Option<(u64, u64, u64, u64)> {
    if !window_srv_switch() {
        return None;
    }
    WINDOW_SRV.lock().ok().and_then(|held| *held)
}

/// Every distinct dword index a window-only pass's shader computed for its one storage binding, and how
/// many times one was computed: one index for the whole run means a single record and its four dwords
/// are the whole story, several mean the module is walking an array and this is one element. The same
/// counts are on the census line, where no print cap can hide them.
static WINDOW_INDICES: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
static WINDOW_INDEX_COUNT: AtomicU64 = AtomicU64::new(0);

/// The SRV record the frame boundary filled the window from, pinned for the frame. The live record
/// moves with every window-only draw, so a block built from it a few lists later addresses a page the
/// window no longer holds; `ZF1` measured exactly that as an index one ring step (0x20000) out.
static WINDOW_PIN: std::sync::Mutex<Option<(u64, u64, u64, u64)>> = std::sync::Mutex::new(None);

/// Pins the record the window was just filled from, or clears it when the fill used another page.
pub fn pin_window_srv(record: Option<(u64, u64, u64, u64)>) {
    if let Ok(mut held) = WINDOW_PIN.lock() {
        *held = record;
    }
}

/// The record the window currently holds, which is what a console block has to address.
pub fn pinned_window_srv() -> Option<(u64, u64, u64, u64)> {
    WINDOW_PIN.lock().ok().and_then(|held| *held)
}

fn note_window_index(index: u32) {
    WINDOW_INDEX_COUNT.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut held) = WINDOW_INDICES.lock()
        && !held.contains(&index)
        && held.len() < 256
    {
        held.push(index);
    }
}

/// `(how many indices were computed, how many were distinct)` for the window-only passes so far.
pub fn window_srv_indices() -> (u64, usize) {
    (
        WINDOW_INDEX_COUNT.load(Ordering::Relaxed),
        WINDOW_INDICES.lock().map(|held| held.len()).unwrap_or(0),
    )
}

/// The half-precision bits a float becomes under the pack the painter's module does: round to nearest
/// even, flush denormals to zero (the module's math is denormal-flushed), saturate to inf above 65504.
fn half_bits(value: f32) -> u16 {
    let sign = if value.is_sign_negative() { 0x8000u16 } else { 0 };
    let value = value.abs();
    if value.is_nan() {
        return sign | 0x7E00;
    }
    if value == 0.0 || value < 6.103_515_6e-5 {
        return sign;
    }
    if value >= 65520.0 {
        return sign | 0x7C00;
    }
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mantissa = bits & 0x7F_FFFF;
    if exponent <= 0 {
        return sign;
    }
    if exponent >= 31 {
        return sign | 0x7C00;
    }
    sign | ((exponent as u16) << 10) | ((mantissa >> 13) as u16)
}

fn draw_order_switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DRAW_ORDER").is_some())
}

fn skip_fullscreen_switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SKIP_FULLSCREEN").is_some())
}

/// `VICTORY_PAINTER_INDEX=1`: the pass's two record reads, from the module's own instructions — the
/// first at `(base + pc[8]) >> 2`, whose four words become the second record's address and size, and the
/// second at `(base + that address + 32) >> 2`, whose words become the colour. No behaviour changes:
/// this reads the window and prints it.
fn painter_index_switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAINTER_INDEX").is_some())
}

static PAINTER_INDEX_FIRST: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
static PAINTER_INDEX_SECOND: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
static PAINTER_INDEX_READS: AtomicU64 = AtomicU64::new(0);

fn note_painter_index(first: u32, second: u32) {
    PAINTER_INDEX_READS.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut held) = PAINTER_INDEX_FIRST.lock()
        && !held.contains(&first)
        && held.len() < 256
    {
        held.push(first);
    }
    if let Ok(mut held) = PAINTER_INDEX_SECOND.lock()
        && !held.contains(&second)
        && held.len() < 256
    {
        held.push(second);
    }
}

/// `(reads, distinct first indices, distinct second indices)` for the census line.
pub fn painter_index_counts() -> (u64, usize, usize) {
    (
        PAINTER_INDEX_READS.load(Ordering::Relaxed),
        PAINTER_INDEX_FIRST.lock().map(|held| held.len()).unwrap_or(0),
        PAINTER_INDEX_SECOND.lock().map(|held| held.len()).unwrap_or(0),
    )
}

/// Records where a window-only pass's root SRV lands, and says so when that lands somewhere new: a
/// ring of upload slots moves the SRV every frame, and a page that changes under the window has to be
/// in the log rather than inferred from a colour.
/// The pipeline states whose module declares the console window and nothing else, by the loader's
/// state handle: the passes that paint through the window alone. Used to answer, for a frame's root
/// writes, which of them went to a list carrying one of those states.
static WINDOW_STATES: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// Every root-constant write made since the last census line, as `(list state, slot, dword, value)`
/// and a running count. The console's 32 user-data dwords have exactly one source — `ROOT_32`,
/// `ROOT_32S` and `ROOT_CBV` — so "the title writes them for the passes that paint and we lose them"
/// and "the title writes them nowhere" are told apart by this census and by nothing else.
static ROOT_WRITES: std::sync::Mutex<Vec<(u64, u32, u32, u32)>> = std::sync::Mutex::new(Vec::new());
static ROOT_WRITE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Records one root-constant write against the list's own pipeline state, bounded.
fn note_root_write(state: Option<u64>, slot: u32, dest: u32, value: u32) {
    ROOT_WRITE_COUNT.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut held) = ROOT_WRITES.lock() {
        let entry = (state.unwrap_or(0), slot, dest, value);
        if !held.contains(&entry) && held.len() < 64 {
            held.push(entry);
        }
    }
}

fn is_window_state(state: u64) -> bool {
    WINDOW_STATES
        .lock()
        .map(|held| held.contains(&state))
        .unwrap_or(false)
}

fn note_window_srv(key: u64, srv: u64, page: u64, resource: u64, address: u64) {
    static LINES: AtomicU64 = AtomicU64::new(0);
    const CAP: u64 = 8;
    if let Ok(mut states) = WINDOW_STATES.lock()
        && !states.contains(&key)
        && states.len() < 32
    {
        states.push(key);
    }
    let changed = match WINDOW_SRV.lock() {
        Ok(mut held) => {
            let changed = held.map(|(_, held_page, _, _)| held_page) != Some(page);
            *held = Some((srv, page, resource, address));
            changed
        }
        Err(_) => false,
    };
    if !changed {
        return;
    }
    let seen = LINES.fetch_add(1, Ordering::Relaxed);
    if seen < CAP {
        tracing::warn!(
            srv = format_args!("0x{srv:x}"),
            page = format_args!("0x{page:x}"),
            resource = format_args!("0x{resource:x}"),
            resource_address = format_args!("0x{address:x}"),
            offset_in_page = format_args!("0x{:x}", srv & 0xFFFF),
            offset_in_resource = format_args!("0x{:x}", srv.wrapping_sub(address)),
            "window-srv-note: a pass that declares only the console window named a root SRV; this is the page it reads and the resource it lands in"
        );
    } else if seen == CAP {
        tracing::warn!(cap = CAP, "window-srv-note: further pages capped");
    }
}

/// What chose the page the console window holds, as the frame boundary's own word for it and the page
/// it was offered. The bias is arithmetic with a known answer, so the source is printed beside the
/// value: a page that arrived from the compositor's sampled texture and a page that came from the
/// painter's own SRV produce the same shape of number and different pictures.
static WINDOW_CHOICE: std::sync::Mutex<Option<(&'static str, u64)>> = std::sync::Mutex::new(None);

/// Records the source of the window's page, once per frame, before the fill happens.
pub fn note_window_choice(source: &'static str, input: u64) {
    if let Ok(mut held) = WINDOW_CHOICE.lock() {
        *held = Some((source, input));
    }
}

/// The last recorded source of the window's page, for the draw path to print.
pub fn window_choice() -> Option<(&'static str, u64)> {
    WINDOW_CHOICE.lock().ok().and_then(|held| *held)
}

fn containing_id(resources: &HashMap<u64, Resource>, address: u64) -> Option<(u64, &Resource)> {
    resources
        .iter()
        .find(|(_, entry)| {
            entry.address != 0
                && address >= entry.address
                && address < entry.address.saturating_add(entry.bytes.max(1))
        })
        .map(|(id, entry)| (*id, entry))
}

/// Ids found by the address a bind names, so a view that names a resource by its
/// GPU virtual address resolves to the entry this host already holds.
///
/// A descriptor the loader wrote names its resource by id; a descriptor the title
/// wrote names it by address (the same one address space, see [`Resource`]). Only
/// hits are kept: the table is append-only, so an id once found stays the resource
/// at that address, and a miss costs one scan the next time it is asked.
static BY_ADDRESS: std::sync::OnceLock<std::sync::Mutex<HashMap<u64, u64>>> =
    std::sync::OnceLock::new();
static RESOLVED_BY_ADDRESS: AtomicU64 = AtomicU64::new(0);

fn by_address<'a>(resources: &'a HashMap<u64, Resource>, address: u64) -> Option<&'a Resource> {
    let cache = BY_ADDRESS.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    if let Some(id) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&address).copied()
        && let Some(entry) = resources.get(&id)
    {
        return Some(entry);
    }
    let (id, entry) = resources.iter().find(|(_, entry)| {
        entry.address != 0
            && address >= entry.address
            && address < entry.address.saturating_add(entry.bytes.max(1))
    })?;
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(address, *id);
    let seen = RESOLVED_BY_ADDRESS.fetch_add(1, Ordering::Relaxed) + 1;
    if seen <= 8 || seen % 512 == 0 {
        tracing::info!(
            address = format_args!("0x{address:x}"),
            resource = format_args!("0x{id:x}"),
            seen,
            "a bind named an address; the resource it lands in resolves it"
        );
    }
    Some(entry)
}

/// The Microsoft `DXGI_FORMAT` numbers this host can name, which are the ones a render
/// target or a texel of this title's has needed so far. Each row carries the enum's own
/// name for the number, because this table has already been wrong the other way: 34 was
/// `R8G8_UNORM` (it is `R16G16_FLOAT`), 37 `R16G16_UNORM` (`R16G16_SNORM`), 45
/// `R8G8B8A8_SRGB` (`D24_UNORM_S8_UINT`), 49 `R8_UNORM` (`R8G8_UNORM`) and 88
/// `B8G8R8A8_UNORM` (`B8G8R8X8_UNORM`) — every one of them a wrong number fed to a
/// vertex element, not a naming quibble. The unit test below pins all of them.
pub fn format_of(format: u32) -> Option<vk::Format> {
    Some(match format {
        2 => vk::Format::R32G32B32A32_SFLOAT,  // R32G32B32A32_FLOAT
        6 => vk::Format::R32G32B32_SFLOAT,     // R32G32B32_FLOAT
        10 => vk::Format::R16G16B16A16_SFLOAT, // R16G16B16A16_FLOAT
        11 => vk::Format::R16G16B16A16_UNORM,  // R16G16B16A16_UNORM
        16 => vk::Format::R32G32_SFLOAT,       // R32G32_FLOAT
        28 => vk::Format::R8G8B8A8_UNORM,      // R8G8B8A8_UNORM
        34 => vk::Format::R16G16_SFLOAT,       // R16G16_FLOAT
        37 => vk::Format::R16G16_SNORM,        // R16G16_SNORM
        41 => vk::Format::R32_SFLOAT,          // R32_FLOAT
        45 => vk::Format::D24_UNORM_S8_UINT,   // D24_UNORM_S8_UINT
        49 => vk::Format::R8G8_UNORM,          // R8G8_UNORM
        54 => vk::Format::R16_SFLOAT,          // R16_FLOAT
        87 => vk::Format::B8G8R8A8_UNORM,      // B8G8R8A8_UNORM
        // ash 0.38 has no B8G8R8X8 constant; VK_FORMAT_B8G8R8X8_UNORM is 51.
        88 => vk::Format::from_raw(51),        // B8G8R8X8_UNORM
        91 => vk::Format::B8G8R8A8_SRGB,       // B8G8R8A8_UNORM_SRGB
        _ => return None,
    })
}

#[cfg(test)]
mod format_numbers {

    /// A stream built by hand, where every field is known: the walk must land on the `INPUT_LAYOUT` subobject and
    /// return exactly the pair its body carries.
    #[test]
    fn a_stream_names_its_input_layout_pair() {
        let mut stream = Vec::new();
        let mut record = |tag: u32, size: usize, aligned: bool, body: &[u8]| {
            stream.extend_from_slice(&tag.to_le_bytes());
            if aligned {
                stream.extend_from_slice(&0u32.to_le_bytes());
            }
            stream.extend_from_slice(body);
            let used = if aligned { size } else { size };
            let _ = used;
        };
        record(0, 8, true, &0x608ed50000u64.to_le_bytes());
        let mut layout = Vec::new();
        layout.extend_from_slice(&0x7f00100040u64.to_le_bytes());
        layout.extend_from_slice(&3u32.to_le_bytes());
        layout.extend_from_slice(&0u32.to_le_bytes());
        record(12, 16, true, &layout);
        assert_eq!(stream.len(), 40);
        assert_eq!(
            layout_pair(&stream, PipelineKind::Stream),
            Some((0x7f00100040, 3))
        );
    }

    /// A stream of the length the `--io` window captured, built here instead of copied: the
    /// walk has to consume all 688 bytes and name a layout that could be read, which is the
    /// property the snapshot depends on. The title's own bytes are not in this tree -- the
    /// repository's asset policy says nothing from the game is committed, and a captured
    /// stream is the game's bytes; the window that read them is in the report, and what is
    /// asserted here is the walk.
    #[test]
    fn a_stream_of_the_captured_length_walks_end_to_end() {
        let mut stream = Vec::new();
        let mut record = |tag: u32, aligned: bool, body: &[u8]| {
            stream.extend_from_slice(&tag.to_le_bytes());
            if aligned {
                stream.extend_from_slice(&0u32.to_le_bytes());
            }
            stream.extend_from_slice(body);
        };
        let mut layout = Vec::new();
        layout.extend_from_slice(&0x7f00100040u64.to_le_bytes());
        layout.extend_from_slice(&3u32.to_le_bytes());
        layout.extend_from_slice(&0u32.to_le_bytes());
        for _ in 0..40 {
            record(0, true, &0x608ed50000u64.to_le_bytes());
        }
        for _ in 0..2 {
            record(12, true, &layout);
        }
        assert_eq!(stream.len(), 688);
        let walked = greedy(&stream).expect("a stream of this length walks");
        assert_eq!(walked.iter().map(|entry| entry.2).sum::<usize>(), 688);
        // The stream is built here, so the pair is known: an exact assertion, because a read at
        // the wrong offset answers inside any bounds a test could state.
        assert_eq!(
            layout_pair(&stream, PipelineKind::Stream),
            Some((0x7f00100040, 3))
        );
    }

    use super::*;

    /// Every number this host names, against the Windows `dxgiformat.h` name it means.
    /// The failure this test exists for is silent: a wrong row does not fail a build, it
    /// feeds a vertex element the wrong format and draws a wrong picture.
    #[test]
    fn the_microsoft_numbers_name_the_formats_they_mean() {
        let expected = [
            (2u32, vk::Format::R32G32B32A32_SFLOAT),  // R32G32B32A32_FLOAT
            (6, vk::Format::R32G32B32_SFLOAT),        // R32G32B32_FLOAT
            (10, vk::Format::R16G16B16A16_SFLOAT),    // R16G16B16A16_FLOAT
            (11, vk::Format::R16G16B16A16_UNORM),     // R16G16B16A16_UNORM
            (16, vk::Format::R32G32_SFLOAT),          // R32G32_FLOAT
            (28, vk::Format::R8G8B8A8_UNORM),         // R8G8B8A8_UNORM
            (34, vk::Format::R16G16_SFLOAT),          // R16G16_FLOAT
            (37, vk::Format::R16G16_SNORM),           // R16G16_SNORM
            (41, vk::Format::R32_SFLOAT),             // R32_FLOAT
            (45, vk::Format::D24_UNORM_S8_UINT),      // D24_UNORM_S8_UINT
            (49, vk::Format::R8G8_UNORM),             // R8G8_UNORM
            (54, vk::Format::R16_SFLOAT),             // R16_FLOAT
            (87, vk::Format::B8G8R8A8_UNORM),         // B8G8R8A8_UNORM
            (88, vk::Format::from_raw(51)),           // B8G8R8X8_UNORM
            (91, vk::Format::B8G8R8A8_SRGB),          // B8G8R8A8_UNORM_SRGB
        ];
        for (number, format) in expected {
            assert_eq!(format_of(number), Some(format), "DXGI format {number}");
        }
    }

    /// The numbers that must stay unnamed, including the ones the wrong table was off by
    /// one against (89/90/92 are the neighbours of the rows that moved) and 116, which is
    /// Xbox's `R10G10B10_7E3_A2_FLOAT`: Vulkan has no 3/7 split, so naming any of its
    /// packed formats here would be a wrong number, not a fallback.
    #[test]
    fn the_unnamed_numbers_stay_unnamed() {
        for number in [
            0u32, 1, 9, 27, 33, 35, 36, 48, 50, 53, 55, 56, 89, 90, 92, 116,
        ] {
            assert_eq!(
                format_of(number),
                None,
                "DXGI format {number} must not be given a Vulkan format here"
            );
        }
    }
}

/// The two descriptions Run 6 dumped, kept as fixtures: the whole class of bug this
/// guard is for is "a blob of the canonical size that is not a description", and the
/// only way to be sure a rule catches it is to run the rule on the blobs themselves.
#[cfg(test)]
mod description_fixtures {
    use super::*;

    /// A reader over the dumped programs, keyed by the addresses the description holds.
    fn memory<'a>(files: &'a [(u64, &'a [u8])]) -> impl Fn(u64, &mut [u8]) -> bool + 'a {
        move |at: u64, out: &mut [u8]| {
            let Some((base, bytes)) = files
                .iter()
                .find(|(base, bytes)| at >= *base && at < *base + bytes.len() as u64)
            else {
                return false;
            };
            let offset = (at - base) as usize;
            let take = out.len().min(bytes.len() - offset);
            out[..take].copy_from_slice(&bytes[offset..offset + take]);
            true
        }
    }

    /// The fixtures are built here rather than checked in. A public tree ships no
    /// binary, so the asset policy needs no exception for one, and a reader can see
    /// exactly what each blob is meant to be: a 0x248-byte graphics description,
    /// two `DXBC` envelopes behind it, a blob that names none, and a 688-byte
    /// subobject stream that walks to a description.
    ///
    /// The addresses are ours, not a run's. An address captured from one dump tests
    /// that dump, not the parser, and it rots the moment the title moves.
    const VERTEX_AT: u64 = 0x1_0000_0000;
    const PIXEL_AT: u64 = 0x1_0000_4000;
    const UNNAMED_VERTEX_AT: u64 = 0x1_0000_8000;
    const UNNAMED_PIXEL_AT: u64 = 0x1_0000_C000;

    /// `DXBC` and a header of our own. `sniff` reads the envelope's first four
    /// bytes; the rest only has to be long enough to be read as a program.
    fn container(stage: u8) -> Vec<u8> {
        let mut bytes = b"DXBC".to_vec();
        bytes.extend_from_slice(&[stage, 0, 0, 0]);
        bytes.resize(64, 0);
        bytes
    }

    /// A blob that is not a container: the four bytes `sniff` rejects.
    fn unnamed(stage: u8) -> Vec<u8> {
        let mut bytes = vec![stage, 0, 0, 0];
        bytes.resize(64, 0);
        bytes
    }

    /// The canonical 0x248-byte graphics description: the vertex program pair at
    /// 0x08 and the pixel pair at 0x18, each `{address, bytes}`.
    fn description(vertex_at: u64, vertex_len: u64, pixel_at: u64, pixel_len: u64) -> Vec<u8> {
        let mut out = vec![0u8; 0x248];
        out[0x08..0x10].copy_from_slice(&vertex_at.to_le_bytes());
        out[0x10..0x18].copy_from_slice(&vertex_len.to_le_bytes());
        out[0x18..0x20].copy_from_slice(&pixel_at.to_le_bytes());
        out[0x20..0x28].copy_from_slice(&pixel_len.to_le_bytes());
        out
    }

    /// A blob of the canonical size that is not a description: its first word is
    /// not a subobject tag, which is what the run's own unnamed blob carried.
    fn not_a_description(vertex_at: u64, pixel_at: u64) -> Vec<u8> {
        let mut out = description(vertex_at, 64, pixel_at, 64);
        out[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
        out
    }

    /// A `{address, bytes}` program pair, the sixteen bytes a shader subobject
    /// carries.
    fn program(at: u64, bytes: u64) -> [u8; 16] {
        let mut pair = [0u8; 16];
        pair[0..8].copy_from_slice(&at.to_le_bytes());
        pair[8..16].copy_from_slice(&bytes.to_le_bytes());
        pair
    }

    /// One subobject of a `D3D12_PIPELINE_STATE_STREAM_DESC`: the tag, the padding
    /// its payload's alignment asks for, the payload, then eight-byte alignment.
    fn push(stream: &mut Vec<u8>, tag: u32, payload: &[u8]) {
        let (_, name, size, aligned8) = *subobject(tag).expect("a known tag");
        assert_eq!(payload.len(), size, "the {name} subobject's payload");
        stream.extend_from_slice(&tag.to_le_bytes());
        stream.resize(stream.len() + if aligned8 { 4 } else { 0 }, 0);
        stream.extend_from_slice(payload);
        while stream.len() % 8 != 0 {
            stream.push(0);
        }
    }

    /// A 688-byte stream carrying both program pairs and enough state that the walk
    /// has to follow the size table rather than one tag — the 688-byte shape the
    /// loader flagged as a stream. Its length lands on 688 exactly because the
    /// table's sizes and the eight-byte alignment are the ones the walk uses.
    fn stream() -> Vec<u8> {
        let mut stream = Vec::new();
        push(&mut stream, 1, &program(VERTEX_AT, 64));
        push(&mut stream, 2, &program(PIXEL_AT, 64));
        push(&mut stream, 8, &[0u8; 0x148]);
        push(&mut stream, 10, &[0u8; 0x2C]);
        push(&mut stream, 11, &[0u8; 0x34]);
        push(&mut stream, 21, &[0u8; 0x38]);
        push(&mut stream, 15, &[0u8; 36]);
        push(&mut stream, 17, &[0u8; 8]);
        push(&mut stream, 9, &[0u8; 4]);
        push(&mut stream, 20, &[0u8; 4]);
        push(&mut stream, 16, &[0u8; 4]);
        push(&mut stream, 18, &[0u8; 4]);
        push(&mut stream, 13, &[0u8; 4]);
        push(&mut stream, 14, &[0u8; 4]);
        push(&mut stream, 17, &[0u8; 8]);
        push(&mut stream, 0, &[0u8; 8]);
        stream
    }

    #[test]
    fn a_description_whose_pairs_name_containers_is_taken_canonically() {
        let vertex = container(1);
        let pixel = container(2);
        let description = description(
            VERTEX_AT,
            vertex.len() as u64,
            PIXEL_AT,
            pixel.len() as u64,
        );
        let files = [(VERTEX_AT, vertex.as_slice()), (PIXEL_AT, pixel.as_slice())];
        let read = memory(&files);
        assert_eq!(description.len(), 0x248);
        assert_eq!(sniff(&description, &read), Sniff::Containers);
    }

    #[test]
    fn exactly_one_container_is_half_and_is_neither_answer() {
        let vertex = container(1);
        let other = unnamed(1);
        let description = description(
            VERTEX_AT,
            vertex.len() as u64,
            UNNAMED_PIXEL_AT,
            other.len() as u64,
        );
        let files = [
            (VERTEX_AT, vertex.as_slice()),
            (UNNAMED_PIXEL_AT, other.as_slice()),
        ];
        let read = memory(&files);
        assert_eq!(sniff(&description, &read), Sniff::Half);
    }

    fn list_of(slots: Vec<u32>, args: Vec<[u64; 6]>) -> List {
        List {
            slots,
            args,
            from: Vec::new(),
            present: 0,
        }
    }

    #[test]
    fn a_wrapper_list_is_a_state_a_target_and_a_triangle() {
        let list = list_of(
            vec![25, 12, 50],
            vec![[0x72d3_c130_0000, 0, 0, 0, 0, 0], [3, 1, 0, 0, 0, 0], [0x72c1_e910_0000, 0, 0, 0, 0, 0]],
        );
        assert_eq!(wrapper_target(&list), Ok((0x72d3_c130_0000, 0x72c1_e910_0000)));
    }

    #[test]
    fn a_list_with_fewer_arguments_than_slots_is_refused_not_read() {
        // The state slot has no argument beside it: reading `args[at]` without the
        // check would be the out-of-bounds read this test exists for.
        let list = list_of(vec![25], Vec::new());
        assert!(wrapper_target(&list).is_err());
        let list = list_of(vec![25, 12, 50], vec![[7, 0, 0, 0, 0, 0]]);
        assert!(wrapper_target(&list).is_err());
    }

    #[test]
    fn any_other_shape_refuses_to_hold_the_list() {
        let target = [0x1000u64, 0, 0, 0, 0, 0];
        let state = [0x2000u64, 0, 0, 0, 0, 0];
        let draw = |vertices: u64| [vertices, 1, 0, 0, 0, 0];
        assert!(wrapper_target(&list_of(vec![25, 12, 50], vec![state, draw(300), target])).is_err());
        assert!(wrapper_target(&list_of(vec![25, 12, 50], vec![state, draw(3), target])).is_ok());
        assert!(wrapper_target(&list_of(vec![25, 13, 50], vec![state, draw(3), target])).is_err());
        assert!(wrapper_target(&list_of(vec![25, 50], vec![state, target])).is_err());
        assert!(wrapper_target(&list_of(vec![12, 50], vec![draw(3), target])).is_err());
        assert!(wrapper_target(&list_of(vec![25, 12], vec![state, draw(3)])).is_err());
        assert!(wrapper_target(&list_of(vec![25, 50, 12, 31], vec![state, target, draw(3), [0, 0, 0, 0, 0, 0]])).is_err());
        assert!(wrapper_target(&list_of(Vec::new(), Vec::new())).is_err());
    }

    /// Run with `XBOX_MODULE=<a dumped .spv>`: the walk against a real module, which
    /// is the check that the colour it reports is the colour the module writes.
    #[test]
    #[ignore]
    fn a_captured_module_says_its_fill() {
        let path = std::env::var("XBOX_MODULE").expect("XBOX_MODULE names a dumped module");
        let bytes = std::fs::read(&path).expect("the module");
        assert_eq!(bytes.len() % 4, 0, "a SPIR-V module is whole words");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
            .collect();
        match fill_colour(&words) {
            Some(colour) => println!(
                "fill: {} words, colour {:.6} {:.6} {:.6} {:.6}",
                words.len(),
                colour[0],
                colour[1],
                colour[2],
                colour[3]
            ),
            None => println!("not a fill: {} words", words.len()),
        }
        assert_eq!(
            fill_colour(&words).is_some(),
            std::env::var("XBOX_FILL").is_ok_and(|seen| seen == "1")
        );
    }

    #[test]
    fn a_description_that_names_no_container_is_said_so_rather_than_translated() {
        let vertex = unnamed(1);
        let pixel = unnamed(2);
        let description = description(
            UNNAMED_VERTEX_AT,
            vertex.len() as u64,
            UNNAMED_PIXEL_AT,
            pixel.len() as u64,
        );
        let files = [
            (UNNAMED_VERTEX_AT, vertex.as_slice()),
            (UNNAMED_PIXEL_AT, pixel.as_slice()),
        ];
        let read = memory(&files);
        assert_eq!(description.len(), 0x248);
        assert_eq!(sniff(&description, &read), Sniff::Unnamed);
        // And it is not the other shape either: a subobject stream starts with a tag,
        // and this blob's first word is not one, so no conversion rescues it.
        assert_eq!(greedy(&description), None);
    }

    #[test]
    fn the_two_descriptions_take_opposite_branches() {
        let vertex = container(1);
        let pixel = container(2);
        let one = description(
            VERTEX_AT,
            vertex.len() as u64,
            PIXEL_AT,
            pixel.len() as u64,
        );
        let two = not_a_description(UNNAMED_VERTEX_AT, UNNAMED_PIXEL_AT);
        let unnamed_vertex = unnamed(1);
        let unnamed_pixel = unnamed(2);
        let files = [
            (VERTEX_AT, vertex.as_slice()),
            (PIXEL_AT, pixel.as_slice()),
            (UNNAMED_VERTEX_AT, unnamed_vertex.as_slice()),
            (UNNAMED_PIXEL_AT, unnamed_pixel.as_slice()),
        ];
        let read = memory(&files);
        assert_ne!(sniff(&one, &read), sniff(&two, &read));
    }

    #[test]
    fn the_kind_decides_the_form_and_unknown_keeps_the_old_rule() {
        // A loader that says nothing behaves exactly as this host did before the
        // kind existed: the canonical size is read canonically, anything else is
        // walked as a stream.
        assert_eq!(shape(0x248, PipelineKind::Unknown), Shape::Description);
        assert_eq!(shape(688, PipelineKind::Unknown), Shape::Stream);
        // The loader's word beats the length in both directions: a stream can be
        // exactly the description's size, and a description can arrive truncated.
        assert_eq!(shape(0x248, PipelineKind::Stream), Shape::Stream);
        assert_eq!(shape(0x1F0, PipelineKind::Description), Shape::Description);
    }

    #[test]
    fn a_flagged_stream_is_walked_to_the_programs_it_carries() {
        let vertex = container(1);
        let pixel = container(2);
        let stream = stream();
        assert_eq!(stream.len(), 688);
        let files = [(VERTEX_AT, vertex.as_slice()), (PIXEL_AT, pixel.as_slice())];
        let read = memory(&files);
        assert_eq!(shape(stream.len(), PipelineKind::Stream), Shape::Stream);
        let walked = unsafe { stream_description(&stream, &read) }
            .expect("the 688-byte stream is a legal subobject walk");
        assert_eq!(walked.len(), 0x248);
        // And the description it produces names the two containers: the stream
        // path is the one that works.
        assert_eq!(sniff(&walked, &read), Sniff::Containers);
    }

    #[test]
    fn a_584_byte_blob_the_loader_calls_a_stream_has_no_walk() {
        let read = memory(&[]);
        // The blob the title also passes as a description: the loader's kind is the
        // only thing that distinguishes the two, and for this one the walk is not
        // the answer either. The test keeps both facts: the flag decides, and the
        // fixture really is not a subobject stream.
        let blob = not_a_description(UNNAMED_VERTEX_AT, UNNAMED_PIXEL_AT);
        assert_eq!(blob.len(), 0x248);
        assert_eq!(shape(blob.len(), PipelineKind::Stream), Shape::Stream);
        assert_eq!(sniff(&blob, &read), Sniff::Unnamed);
        assert!(unsafe { stream_description(&blob, &read) }.is_err());
    }
}

#[cfg(test)]
mod target_snapshot {
    use super::*;

    /// The block the loader writes for a snapshotted target array, read back
    /// through this host's own readers: eight copied handles, then one
    /// `{kind, resource}` per handle at `64 + 16 * index`. A change on either side
    /// of that contract lands here rather than in a window.
    #[test]
    fn a_snapshotted_target_array_reads_back_at_the_loader_offsets() {
        let mut block = vec![0u8; 192];
        block[0..8].copy_from_slice(&0x765d4e0000u64.to_le_bytes());
        block[8..16].copy_from_slice(&0x765d4e0020u64.to_le_bytes());
        block[64..68].copy_from_slice(&4u32.to_le_bytes());
        block[72..80].copy_from_slice(&0x7925178000u64.to_le_bytes());
        block[80..84].copy_from_slice(&4u32.to_le_bytes());
        block[88..96].copy_from_slice(&0x6749cf1000u64.to_le_bytes());
        let at = block.as_ptr() as u64;
        let read: Reader<'_> = &|address: u64, out: &mut [u8]| {
            let offset = address.wrapping_sub(at) as usize;
            match block.get(offset..offset + out.len()) {
                Some(bytes) => {
                    out.copy_from_slice(bytes);
                    true
                }
                None => false,
            }
        };
        assert_eq!(read_u64(read, at), Some(0x765d4e0000));
        assert_eq!(read_u64(read, at + 8), Some(0x765d4e0020));
        assert_eq!(
            read_u32(read, at + 64).zip(read_u64(read, at + 72)),
            Some((4, 0x7925178000))
        );
        assert_eq!(
            read_u32(read, at + 80).zip(read_u64(read, at + 88)),
            Some((4, 0x6749cf1000))
        );
        // The block is fixed at eight entries: a ninth index misses rather than
        // reading a neighbour's pair.
        assert_eq!(read_u32(read, at + 192), None);
        // And a zero address is a miss, never a read at the start of the process.
        assert_eq!(read_u64(read, 0), None);
    }

    /// Every class the depth counter can land in, against synthetic descriptors:
    /// the four answers a declined depth bind can have, decided offline so the
    /// window only has to count them.
    #[test]
    fn a_declined_depth_bind_is_classified_by_what_its_handle_holds() {
        let mut depth_view = vec![0u8; 32];
        depth_view[0..4].copy_from_slice(&5u32.to_le_bytes());
        depth_view[8..16].copy_from_slice(&0x6749cf1000u64.to_le_bytes());
        let handle = depth_view.as_ptr() as u64;
        let read: Reader<'_> = &|address: u64, out: &mut [u8]| {
            let offset = address.wrapping_sub(handle) as usize;
            match depth_view.get(offset..offset + out.len()) {
                Some(bytes) => {
                    out.copy_from_slice(bytes);
                    true
                }
                None => false,
            }
        };

        // A depth view of a resource this host recorded: the policy refusal.
        let mut resources: HashMap<u64, Resource> = HashMap::new();
        resources.insert(0x6749cf1000, Resource::default());
        assert_eq!(depth_class(read, &resources, handle), ("bindable", 5, 0x6749cf1000));

        // The same bytes with no such resource: a view naming what this host never
        // saw, which is not the policy's fault.
        resources.clear();
        assert_eq!(depth_class(read, &resources, handle), ("unrecorded", 5, 0x6749cf1000));

        // A descriptor of another kind is not a depth view at all.
        let mut colour_view = depth_view.clone();
        colour_view[0..4].copy_from_slice(&4u32.to_le_bytes());
        let colour_handle = colour_view.as_ptr() as u64;
        let colour_read: Reader<'_> = &|address: u64, out: &mut [u8]| {
            let offset = address.wrapping_sub(colour_handle) as usize;
            match colour_view.get(offset..offset + out.len()) {
                Some(bytes) => {
                    out.copy_from_slice(bytes);
                    true
                }
                None => false,
            }
        };
        assert_eq!(
            depth_class(colour_read, &resources, colour_handle),
            ("wrong_kind", 4, 0x6749cf1000)
        );

        // And a handle that is not readable is its own class.
        assert_eq!(depth_class(read, &resources, 0xdead_beef_0000), ("unreadable", 0, 0));
    }
}

/// The console's write-page registry, run here where it cannot race a window.
#[cfg(test)]
mod console_write_pages {
    use super::*;

    #[test]
    fn a_write_files_against_its_own_page_in_first_appearance_order() {
        let mut pages: Vec<ConsolePage> = Vec::new();
        file_console_write(&mut pages, 0x72b_dcc_0000, 0x72b_dcc_0008, 71, 0x1400_1234, 0x72a0_0000);
        file_console_write(&mut pages, 0x62f_486_0000, 0x62f_486_6218, 72, 0x1400_5678, 0x72a0_0000);
        file_console_write(&mut pages, 0x72b_dcc_0000, 0x72b_dcc_000c, 71, 0x1400_9abc, 0x72a0_0000);
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[0].page, 0x72b_dcc_0000);
        assert_eq!(pages[0].writes, 2);
        // The seeding write is the first one, and a later write does not replace it.
        assert_eq!(pages[0].first, 0x72b_dcc_0008);
        assert_eq!(pages[0].slot, 71);
        assert_eq!(pages[0].from, 0x1400_1234);
        assert_eq!(pages[1].page, 0x62f_486_0000);
        assert_eq!(pages[1].writes, 1);
        assert_eq!(pages[1].slot, 72);
        assert_eq!(pages[1].first, 0x62f_486_6218);
    }

    #[test]
    fn a_dump_reads_its_words_as_the_numbers_they_are_in_memory() {
        // The word the console's own write put at 0x72b841000c in the 04:43 window, as memory holds it.
        assert_eq!(hex_dwords(&[0x15, 0xee, 0xa5, 0x29]), "29a5ee15");
        assert_eq!(
            hex_dwords(&[0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
            "0000000800000000"
        );
        assert_eq!(hex_dwords(&[]), "");
    }
}


/// The arithmetic that puts a window's page inside a resource object, and keeps it there.
#[cfg(test)]
mod resource_storage_range {
    use super::*;

    #[test]
    fn a_page_at_the_base_takes_the_whole_window_from_offset_zero() {
        assert_eq!(storage_range(0x608e_d50000, 0x608e_d50000, 0x1000_0000, 0x10000), Some((0, 0x10000)));
    }

    #[test]
    fn a_page_further_in_keeps_its_offset_and_its_size() {
        // The table's page inside the 182 MiB placement: same window, same base for the shader, different storage.
        assert_eq!(storage_range(0x608e_da0000, 0x608e_d50000, 0x1000_0000, 0x10000), Some((0x50000, 0x10000)));
    }

    #[test]
    fn the_tail_of_a_resource_takes_only_what_is_left() {
        assert_eq!(storage_range(0x608e_d50000 + 0xff000, 0x608e_d50000, 0x100000, 0x10000), Some((0xff000, 0x1000)));
    }

    #[test]
    fn a_page_outside_the_resource_is_not_its_business() {
        assert_eq!(storage_range(0x6000_0000_0000, 0x608e_d50000, 0x1000_0000, 0x10000), None);
        assert_eq!(storage_range(0x608e_d50000 + 0x1000_0000, 0x608e_d50000, 0x1000_0000, 0x10000), None);
        assert_eq!(storage_range(0x608e_d50000, 0x608e_d50000, 0, 0x10000), None);
    }
}

#[cfg(test)]
mod vertex_census {
    use super::*;

    #[test]
    fn a_stream_of_zeroes_is_not_a_stream_of_one_point() {
        assert_eq!(vertex_census(&[0u8; 32], true), "zero[00000000,00000000,00000000,00000000,00000000,00000000,00000000,00000000]");
        let mut one = Vec::new();
        for _ in 0..8 {
            one.extend_from_slice(&1u32.to_le_bytes());
        }
        assert!(vertex_census(&one, true).starts_with("identical[00000001"));
        let mut varied = Vec::new();
        for value in 0..8u32 {
            varied.extend_from_slice(&value.to_le_bytes());
        }
        assert!(vertex_census(&varied, true).starts_with("varies[00000000,00000001"));
        assert_eq!(vertex_census(&[0u8; 4], false), "unreadable");
        assert_eq!(vertex_census(&[], true), "empty");
    }
}

#[cfg(test)]
mod resource_desc {
    use super::*;

    /// `D3D12_RESOURCE_DESC` as the title writes it: Dimension at 0, Alignment at 8,
    /// Width at 0x10, Height at 0x18, DepthOrArraySize at 0x1C, MipLevels at 0x1E,
    /// Format at 0x20. The line this checks once read a 3840x2160 RGBA8 texture as
    /// `dim=16492674416640x0x2160 format=65537`, which is a width's low word shifted
    /// up and the array and mip counts read as a format.
    #[test]
    fn the_resource_line_reads_the_description_at_the_offsets_it_lives_at() {
        let mut description = [0u8; 56];
        description[0..4].copy_from_slice(&3u32.to_le_bytes());
        description[0x10..0x18].copy_from_slice(&3840u64.to_le_bytes());
        description[0x18..0x1C].copy_from_slice(&2160u32.to_le_bytes());
        description[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
        description[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
        description[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
        let resource = Resource {
            description,
            address: 0x6e9cca1000,
            bytes: 33_177_600,
        };
        let line = describe_resource(&resource);
        assert!(
            line.contains("kind=3 dim=3840x2160 array=1 mips=1 format=28"),
            "{line}"
        );
        assert!(line.contains("address=0x6e9cca1000 bytes=33177600"), "{line}");
    }
}

#[cfg(test)]
mod draw_trace_decode {
    use super::trace_position;
    use ash::vk;

    /// A position in the console's own vertex format, decoded from the bytes the GPU
    /// would read: `R32G32B32_SFLOAT` at offset 0 of a 24-byte vertex. The trace prints
    /// this beside the raw bytes, so the two must be the same three numbers.
    #[test]
    fn a_float3_position_decodes_to_its_three_numbers() {
        let mut vertex = [0u8; 16];
        for (at, value) in [1.5f32, -2.0, 0.25].iter().enumerate() {
            vertex[at * 4..at * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        assert_eq!(
            trace_position(vk::Format::R32G32B32_SFLOAT, &vertex).as_deref(),
            Some("(1.500,-2.000,0.250)")
        );
        assert_eq!(
            trace_position(vk::Format::R32G32B32A32_SFLOAT, &vertex).as_deref(),
            Some("(1.500,-2.000,0.250,0.000)")
        );
    }

    /// A format this decoder does not read decodes to nothing rather than to a wrong
    /// number: the bytes stay on the line either way, so a partial decode costs the
    /// reading and not the evidence.
    #[test]
    fn a_format_it_does_not_read_decodes_to_nothing() {
        let vertex = [0u8; 16];
        assert!(trace_position(vk::Format::R16G16B16A16_SFLOAT, &vertex).is_none());
        assert!(trace_position(vk::Format::R8G8B8A8_UNORM, &vertex).is_none());
        // Eight bytes are all a two-component float needs: the cap is per vertex, not per format.
        let short = [0u8; 8];
        assert_eq!(
            trace_position(vk::Format::R32G32_SFLOAT, &short).as_deref(),
            Some("(0.000,0.000)")
        );
    }
}

#[cfg(test)]
mod draw_state_mapping {
    use super::{
        RecordedState, TitleRect, TitleViewport, console_topology, topology_class, topology_used,
        vulkan_scissor,
    };
    use ash::vk;

    fn extent() -> vk::Extent2D {
        vk::Extent2D {
            width: 3840,
            height: 2160,
        }
    }

    /// The full-extent viewport this host has always used, written out: the flip is one
    /// negative height with the origin on the rect's bottom edge, and a title's rect takes
    /// the same shape so the two are the same geometry, not two conventions.
    #[test]
    fn a_title_viewport_is_flipped_the_way_the_full_extent_is() {
        let full = TitleViewport {
            x: 0.0,
            y: 0.0,
            width: 3840.0,
            height: 2160.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }
        .vulkan();
        assert_eq!(full.x, 0.0);
        assert_eq!(full.y, 2160.0);
        assert_eq!(full.width, 3840.0);
        assert_eq!(full.height, -2160.0);

        // A sub-rect keeps its own origin and size, moved to its bottom edge.
        let small = TitleViewport {
            x: 100.0,
            y: 50.0,
            width: 640.0,
            height: 360.0,
            min_depth: 0.5,
            max_depth: 1.0,
        }
        .vulkan();
        assert_eq!((small.x, small.y, small.width, small.height), (100.0, 410.0, 640.0, -360.0));
        assert_eq!((small.min_depth, small.max_depth), (0.5, 1.0));

        // A negative height the title wrote itself is preserved rather than clamped.
        let flipped = TitleViewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: -50.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }
        .vulkan();
        assert_eq!((flipped.y, flipped.height), (-50.0, 50.0));
    }

    /// A scissor is clamped into the target: Vulkan refuses an inverted rect, and an empty
    /// one is a draw that paints nothing, so neither may be produced from a title's garbage.
    #[test]
    fn a_scissor_is_clamped_to_the_target() {
        let inside: TitleRect = (100, 50, 300, 200);
        let rect = vulkan_scissor(inside, extent());
        assert_eq!((rect.offset.x, rect.offset.y), (100, 50));
        assert_eq!((rect.extent.width, rect.extent.height), (200, 150));

        let oversized: TitleRect = (-10, -10, 4000, 3000);
        let rect = vulkan_scissor(oversized, extent());
        assert_eq!((rect.offset.x, rect.offset.y), (0, 0));
        assert_eq!((rect.extent.width, rect.extent.height), (3840, 2160));

        let inverted: TitleRect = (300, 200, 100, 50);
        let rect = vulkan_scissor(inverted, extent());
        assert_eq!((rect.offset.x, rect.offset.y), (300, 200));
        assert_eq!((rect.extent.width, rect.extent.height), (0, 0));
    }

    /// The console's numbering as a Vulkan topology. Adjacency is 10..13, patch lists are
    /// 33..64 and need stages this host does not build, and everything else -- including the
    /// 17 this title was seen passing at boot -- is refused rather than mapped to a guess.
    #[test]
    fn the_topology_table_names_the_forms_it_draws() {
        assert_eq!(console_topology(1), Some(vk::PrimitiveTopology::POINT_LIST));
        assert_eq!(console_topology(4), Some(vk::PrimitiveTopology::TRIANGLE_LIST));
        assert_eq!(console_topology(5), Some(vk::PrimitiveTopology::TRIANGLE_STRIP));
        assert_eq!(
            console_topology(13),
            Some(vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY)
        );
        assert_eq!(console_topology(0), None);
        assert_eq!(console_topology(17), None);
        assert_eq!(console_topology(33), None);
    }

    /// A recorded topology may replace the pipeline's form only inside the class the
    /// pipeline declared; the switch off is the behaviour of every build before this one.
    #[test]
    fn a_topology_outside_the_declared_class_is_refused() {
        assert_eq!(
            topology_used(vk::PrimitiveTopology::TRIANGLE_LIST, Some(5), true),
            vk::PrimitiveTopology::TRIANGLE_STRIP
        );
        assert_eq!(
            topology_used(vk::PrimitiveTopology::TRIANGLE_LIST, Some(2), true),
            vk::PrimitiveTopology::TRIANGLE_LIST
        );
        assert_eq!(
            topology_used(vk::PrimitiveTopology::TRIANGLE_LIST, Some(17), true),
            vk::PrimitiveTopology::TRIANGLE_LIST
        );
        assert_eq!(
            topology_used(vk::PrimitiveTopology::TRIANGLE_LIST, Some(5), false),
            vk::PrimitiveTopology::TRIANGLE_LIST
        );
        assert_eq!(topology_class(vk::PrimitiveTopology::TRIANGLE_STRIP), 2);
        assert_eq!(topology_class(vk::PrimitiveTopology::LINE_STRIP), 1);
    }

    /// The whole A/B in one test: a recorded viewport and scissor reach the pair the draw is
    /// issued with, and the switch off is byte-for-byte the pair this host used before.
    #[test]
    fn the_recorded_viewport_reaches_the_drawn_state() {
        let recorded = RecordedState {
            topology: Some(4),
            viewports: vec![TitleViewport {
                x: 0.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
                min_depth: 0.0,
                max_depth: 1.0,
            }],
            scissors: vec![(0, 0, 1920, 1080)],
        };
        let (viewport, scissor) = recorded.applied(extent(), true);
        assert_eq!(
            (viewport.x, viewport.y, viewport.width, viewport.height),
            (0.0, 1080.0, 1920.0, -1080.0)
        );
        assert_eq!((scissor.extent.width, scissor.extent.height), (1920, 1080));

        let (off_viewport, off_scissor) = recorded.applied(extent(), false);
        assert_eq!(
            (
                off_viewport.x,
                off_viewport.y,
                off_viewport.width,
                off_viewport.height
            ),
            (0.0, 2160.0, 3840.0, -2160.0)
        );
        assert_eq!((off_scissor.extent.width, off_scissor.extent.height), (3840, 2160));

        // A list that set nothing is the full extent even with the switch on.
        let empty = RecordedState::default();
        let (same_viewport, same_scissor) = empty.applied(extent(), true);
        assert_eq!((same_viewport.width, same_viewport.height), (3840.0, -2160.0));
        assert_eq!((same_scissor.extent.width, same_scissor.extent.height), (3840, 2160));
    }
}

#[cfg(test)]
mod draw_cover_mapping {
    use super::{TitleViewport, cover_voids};
    use ash::vk;

    fn extent() -> vk::Extent2D {
        vk::Extent2D {
            width: 3840,
            height: 2160,
        }
    }

    fn viewport(x: f32, y: f32, width: f32, height: f32) -> Option<TitleViewport> {
        Some(TitleViewport {
            x,
            y,
            width,
            height,
            min_depth: 0.0,
            max_depth: 1.0,
        })
    }

    /// `voids` is the one judgement that can invalidate a coverage reading, so it is pinned
    /// here: a full-extent and an in-bounds rect do not void it, an empty rect, an off-target
    /// rect and a rect entirely above or left of the target do, and a list that set no viewport
    /// is `n-a` -- unsupported, never a pass.
    #[test]
    fn a_viewport_that_encloses_no_pixels_voids_the_reading() {
        assert_eq!(cover_voids(None, extent()), "n-a");
        assert_eq!(cover_voids(viewport(0.0, 0.0, 3840.0, 2160.0), extent()), "no");
        assert_eq!(cover_voids(viewport(100.0, 50.0, 640.0, 360.0), extent()), "no");
        assert_eq!(cover_voids(viewport(0.0, 0.0, 0.0, 100.0), extent()), "yes");
        assert_eq!(cover_voids(viewport(0.0, 0.0, 100.0, 0.0), extent()), "yes");
        assert_eq!(cover_voids(viewport(5000.0, 0.0, 100.0, 100.0), extent()), "yes");
        assert_eq!(cover_voids(viewport(0.0, -200.0, 100.0, 100.0), extent()), "yes");
        assert_eq!(cover_voids(viewport(-400.0, 0.0, 100.0, 100.0), extent()), "yes");
    }
}

