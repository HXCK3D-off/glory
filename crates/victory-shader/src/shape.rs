//! What a container's own part table says about its programs.
//!
//! A state's program arrives as either of two things: LLVM bitcode the converter
//! can read, or console machine code that the console compiler shipped in place of
//! it. The difference is in the container and not in a byte pattern somewhere
//! inside it — the `DXIL` part's program header declares where the bitcode starts
//! and how long it is, and a program whose declared bitcode is the four bytes
//! `NOBC` has none.
//!
//! That matters twice. It decides whether a program has to be lifted before it can
//! be converted, and it makes a refusal legible: `dxil_spv_parse_dxil_blob` answers
//! one code for six different checks, so the container has to describe itself for a
//! log to say which one fired.

use crate::dxbc::{Container, FourCC, u32_at};

/// Where a `DXIL` part's program header says its code is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DxilShape {
    /// `kind << 16 | major << 4 | minor`, as the container writes it.
    pub program_version: u32,
    pub dxil_version: u32,
    pub bitcode_offset: u32,
    pub bitcode_size: u32,
    /// What the declared bitcode actually holds.
    pub payload: Payload,
    /// `XDAT` table entries, when the part's payload is the table.
    pub xdat: Option<u32>,
}

/// The bytes a `DXIL` part's program header points its bitcode at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Payload {
    /// LLVM bitcode: what `dxc` writes, and what the converter reads.
    Bitcode,
    /// `NOBC`, the DXIL validator's "code removed" marker: the console compiler
    /// emitted ISA and stripped the bitcode.
    Nobc,
    /// Declared, and nothing there.
    Empty,
    /// Something other than bitcode or the marker.
    Other,
}

impl Payload {
    pub fn as_str(self) -> &'static str {
        match self {
            Payload::Bitcode => "bitcode",
            Payload::Nobc => "nobc",
            Payload::Empty => "none",
            Payload::Other => "other",
        }
    }
}

impl DxilShape {
    /// True when this part carries console machine code rather than bitcode.
    ///
    /// Two signals, either of which is enough: the declared bitcode is the `NOBC`
    /// marker, or the part's payload is an `XDAT` table indexing console blobs.
    pub fn is_console_code(&self) -> bool {
        self.payload == Payload::Nobc || self.xdat.is_some()
    }
}

/// A container's shape: its header, its part table, and its `DXIL` part read as
/// the part declares itself.
#[derive(Debug, Clone)]
pub struct ContainerShape {
    pub digest: [u8; 16],
    /// The container's own declared size.
    pub bytes: usize,
    pub version: (u16, u16),
    /// Each part: fourcc, header offset, data length.
    pub parts: Vec<(FourCC, usize, usize)>,
    pub dxil: Option<DxilShape>,
}

const DXIL_HEADER: usize = 24;
const XDAT_OFFSET: usize = 0x18;
const LLVM_BITCODE_MAGIC: [u8; 4] = [0x42, 0x43, 0xC0, 0xDE];

/// The shape of `data`, or `None` when it is not a DXBC container at all (the
/// program slices of a cached pipeline record are not).
pub fn shape(data: &[u8]) -> Option<ContainerShape> {
    let container = Container::parse(data).ok()?;
    let bytes = u32_at(data, 0x18).ok()? as usize;
    let parts: Vec<(FourCC, usize, usize)> = container
        .parts
        .iter()
        .map(|part| (part.fourcc, part.offset, part.data.len()))
        .collect();
    let dxil = container
        .parts
        .iter()
        .find(|part| part.fourcc == FourCC::DXIL)
        .and_then(|part| dxil_shape(part.data));
    Some(ContainerShape {
        digest: container.digest,
        bytes,
        version: container.version,
        parts,
        dxil,
    })
}

/// The program header of one `DXIL` part.
fn dxil_shape(part: &[u8]) -> Option<DxilShape> {
    if part.len() < DXIL_HEADER || part.get(8..12) != Some(b"DXIL") {
        return None;
    }
    let program_version = u32_at(part, 0).ok()?;
    let dxil_version = u32_at(part, 12).ok()?;
    let bitcode_offset = u32_at(part, 16).ok()?;
    let bitcode_size = u32_at(part, 20).ok()?;
    let start = 8usize.checked_add(bitcode_offset as usize)?;
    let declared = start
        .checked_add(bitcode_size as usize)
        .and_then(|end| part.get(start..end));
    let payload = match declared {
        None | Some([]) => Payload::Empty,
        Some(bytes) if bytes == b"NOBC" => Payload::Nobc,
        Some(bytes) if bytes.starts_with(&LLVM_BITCODE_MAGIC) => Payload::Bitcode,
        Some(_) => Payload::Other,
    };
    let xdat = if part.get(XDAT_OFFSET..XDAT_OFFSET + 4) == Some(b"XDAT") {
        u32_at(part, XDAT_OFFSET + 4).ok()
    } else {
        None
    };
    Some(DxilShape {
        program_version,
        dxil_version,
        bitcode_offset,
        bitcode_size,
        payload,
        xdat,
    })
}

/// Whether this container carries console machine code instead of bitcode.
///
/// True when its `DXIL` part declares `NOBC` or an `XDAT` table, and true for an
/// `ACCC` part, which is native code another compiler made. A container whose
/// `DXIL` part is real bitcode is false and goes straight to the converter.
pub fn carries_console_code(data: &[u8]) -> bool {
    if container_shape(data).is_some_and(|part| part.is_console_code()) {
        return true;
    }
    Container::parse(data)
        .map(|container| {
            container
                .parts
                .iter()
                .any(|part| part.fourcc == FourCC::ACCC)
        })
        .unwrap_or(false)
}

/// The container's input signature, as the row count it declares and the head of its
/// own bytes: `ISG1` is the part a vertex container's attribute rows live in, and a
/// pipeline that is handed no element has to be read beside it.
pub fn signature_head(data: &[u8]) -> String {
    let Ok(container) = Container::parse(data) else {
        return "no container".to_owned();
    };
    let Some(part) = container
        .parts
        .iter()
        .find(|part| part.fourcc == FourCC::ISG1)
    else {
        return "no ISG1".to_owned();
    };
    let body = part.data;
    let size = body.len();
    let offset = part.offset;
    let rows = body
        .get(0..4)
        .map(|four| u32::from_le_bytes(four.try_into().expect("four bytes")))
        .unwrap_or(0);
    let head = body
        .iter()
        .take(48)
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    format!(
        "{}@{offset}+{size} rows={rows} head={head}",
        String::from_utf8_lossy(b"ISG1")
    )
}

/// The shader kind a container declares: `program_version >> 16`, the field
/// `DxilProgramVersion` puts the stage in. 0 is a pixel shader and 1 a vertex shader,
/// which is all this host needs to file a program the record hands it out of order.
pub fn program_kind(data: &[u8]) -> Option<u32> {
    container_shape(data).map(|shape| shape.program_version >> 16)
}

fn container_shape(data: &[u8]) -> Option<DxilShape> {
    shape(data).and_then(|shape| shape.dxil)
}

/// The container's own digest, the identity a log names it by.
pub fn container_digest(data: &[u8]) -> Option<[u8; 16]> {
    Container::parse(data).ok().map(|container| container.digest)
}

/// One line describing what a container declares, in the form a log reads.
///
/// Inert on anything that is not a DXBC container, which is what a program slice
/// is: those are described by their identity block instead.
pub fn describe_container(data: &[u8]) -> Option<String> {
    let shape = shape(data)?;
    let digest: String = shape
        .digest
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let listed: Vec<String> = shape
        .parts
        .iter()
        .map(|(fourcc, offset, size)| format!("{fourcc}@{offset}+{size}"))
        .collect();
    let mut line = format!(
        "dxil: parsed container digest={digest} bytes={} version={}.{} parts={} [{}]",
        shape.bytes,
        shape.version.0,
        shape.version.1,
        shape.parts.len(),
        listed.join(" ")
    );
    let dxil_len = shape
        .parts
        .iter()
        .find(|(fourcc, ..)| *fourcc == FourCC::DXIL)
        .map(|(_, _, size)| *size);
    match (shape.dxil, dxil_len) {
        (Some(dxil), Some(size)) => {
            line.push_str(&format!(
                " dxil={size} program_version=0x{:08x} dxil_version={:#x} bitcode_offset={} \
                 bitcode_size={} payload={}",
                dxil.program_version,
                dxil.dxil_version,
                dxil.bitcode_offset,
                dxil.bitcode_size,
                dxil.payload.as_str()
            ));
            if let Some(entries) = dxil.xdat {
                line.push_str(&format!(" xdat={entries}"));
            }
        }
        (None, Some(size)) => line.push_str(&format!(" dxil={size} payload=unreadable")),
        (_, None) => {
            let accc = shape
                .parts
                .iter()
                .find(|(fourcc, ..)| *fourcc == FourCC::ACCC)
                .map(|(_, _, size)| *size);
            match accc {
                Some(size) => line.push_str(&format!(" dxil=none accc={size}")),
                None => line.push_str(" dxil=none"),
            }
        }
    }
    Some(line)
}

/// A DXBC container around one `DXIL` part, for tests.
#[cfg(test)]
fn container_with(part: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"DXBC");
    out.extend(0u8..16);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    let total = 0x24 + 8 + part.len();
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0x24u32.to_le_bytes());
    out.extend_from_slice(b"DXIL");
    out.extend_from_slice(&(part.len() as u32).to_le_bytes());
    out.extend_from_slice(part);
    out
}

#[cfg(test)]
fn part_with_payload(payload: &[u8], xdat: bool) -> Vec<u8> {
    let mut part = vec![0u8; DXIL_HEADER];
    part[0..4].copy_from_slice(&0x0001_0066u32.to_le_bytes());
    part[4..8].copy_from_slice(&(((DXIL_HEADER + 16) / 4) as u32).to_le_bytes());
    part[8..12].copy_from_slice(b"DXIL");
    part[12..16].copy_from_slice(&0x106u32.to_le_bytes());
    let prefix = if xdat { b"XDAT\x03\x00\x00\x00".to_vec() } else { Vec::new() };
    // The offset is relative to the program header's own +8: `dxil.rs` reads the
    // bitcode at `8 + offset`, so a payload that begins at the header's end declares
    // `header + prefix - 8`.
    part[16..20].copy_from_slice(&((DXIL_HEADER + prefix.len() - 8) as u32).to_le_bytes());
    part[20..24].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    part.extend_from_slice(&prefix);
    part.extend_from_slice(payload);
    part
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_console_marker_is_console_code() {
        let data = container_with(&part_with_payload(b"NOBC", false));
        assert!(carries_console_code(&data));
        let line = describe_container(&data).expect("a description");
        assert!(line.contains("payload=nobc"), "{line}");
        assert!(line.contains("bitcode_size=4"), "{line}");
    }

    #[test]
    fn an_xdat_table_is_console_code_even_before_the_marker_is_read() {
        let data = container_with(&part_with_payload(b"NOBC", true));
        let line = describe_container(&data).expect("a description");
        assert!(line.contains("payload=nobc"), "{line}");
        assert!(line.contains("xdat=3"), "{line}");
        assert!(carries_console_code(&data));
    }

    #[test]
    fn real_bitcode_is_not_console_code() {
        let mut payload = LLVM_BITCODE_MAGIC.to_vec();
        payload.extend_from_slice(&[0xAA; 12]);
        let data = container_with(&part_with_payload(&payload, false));
        let line = describe_container(&data).expect("a description");
        assert!(line.contains("payload=bitcode"), "{line}");
        assert!(!carries_console_code(&data));
    }

    #[test]
    fn a_program_slice_is_not_a_container() {
        assert!(!carries_console_code(&[0x08, 0xd8, 0x05, 0x40, 0, 0, 0, 0]));
        assert!(describe_container(&[0x08, 0xd8, 0x05, 0x40, 0, 0, 0, 0]).is_none());
    }

    /// Run with `XBOX_CONTAINER=<captured bytes>` against a real one: the line is
    /// the check that the header it prints is the header the bytes have, and
    /// `XBOX_CONSOLE=1` says those bytes are a console container. A program slice
    /// has no description at all, so a slice is checked by the other side.
    #[test]
    #[ignore]
    fn a_captured_container_describes_itself() {
        let path = std::env::var("XBOX_CONTAINER").expect("XBOX_CONTAINER names captured bytes");
        let bytes = std::fs::read(&path).expect("the captured bytes");
        let console = std::env::var("XBOX_CONSOLE").is_ok_and(|seen| seen == "1");
        match describe_container(&bytes) {
            Some(line) => {
                println!("{line}");
                assert_eq!(carries_console_code(&bytes), console);
            }
            None => {
                println!("not a container: {} bytes", bytes.len());
                assert!(!console, "a console container is a container");
            }
        }
    }
}
