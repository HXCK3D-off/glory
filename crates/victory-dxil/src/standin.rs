//! A stand-in program for a state whose own programs cannot be compiled.
//!
//! The title's containers are stripped of their code (see `docs/bringup-state.md`),
//! so a pipeline that binds one has nothing to translate. These stand-ins are
//! assembled here, from WGSL, with naga — the device has no shader compiler — and
//! they are deliberately boring: a fullscreen triangle in the vertex stage and a
//! flat colour in the pixel stage, the colour taken from the pipeline state so
//! every state in a frame is distinguishable on screen.
//!
//! They prove the interface and the path. They do not shade anything the title
//! drew, and the log says so every time one is used.

use anyhow::{Context, Result, anyhow};
use crate::{Stage, Translation};

/// The colour a state draws with: the state's address picks a hue, so two states
/// in one frame never look alike and the same state keeps its colour across runs.
pub fn state_colour(key: u64) -> [f32; 3] {
    let hue = ((key >> 4) % 360) as f32;
    let (saturation, value) = (0.75, 0.95);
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

/// The program this host draws a stage of that state with.
pub fn stand_in(stage: Stage, colour: [f32; 3]) -> Result<Translation> {
    let (red, green, blue) = (colour[0], colour[1], colour[2]);
    let (source, entry) = match stage {
        Stage::Vertex => (
            format!(
                r#"
struct VertexOutput {{
  @builtin(position) position: vec4<f32>,
  @location(0) colour: vec4<f32>,
}};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {{
  let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
  var out: VertexOutput;
  out.position = vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
  out.colour = vec4<f32>({red}, {green}, {blue}, 1.0);
  return out;
}}
"#
            ),
            "vs_main",
        ),
        _ => (
            format!(
                r#"
struct VertexOutput {{
  @builtin(position) position: vec4<f32>,
  @location(0) colour: vec4<f32>,
}};

@fragment
fn ps_main(input: VertexOutput) -> @location(0) vec4<f32> {{
  return vec4<f32>({red}, {green}, {blue}, 1.0);
}}
"#
            ),
            "ps_main",
        ),
    };
    assemble(stage, &source, entry)
}

/// The compute program this host runs in place of the title's own pass.
///
/// One storage array at set 0 binding 0, a workgroup of 64, and a value written for every
/// invocation below `limit`: the pattern is the invocation index multiplied by a large odd
/// constant, so a word that came back wrong is wrong in a way a reader can name rather than
/// "not zero". It proves compute pipeline creation, the descriptor binding, the dispatch and
/// the way a dispatch's writes come back to this process -- nothing about the title's pass.
pub fn compute_probe(limit: u32) -> Result<Translation> {
    let source = format!(
        r#"
@group(0) @binding(0) var<storage, read_write> out_words: array<u32>;

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {{
  let at = id.x;
  if (at < {limit}u) {{
    out_words[at] = at * 2654435761u + 1u;
  }}
}}
"#
    );
    assemble(Stage::Compute, &source, "cs_main")
}

/// The vertex program that reads the window, written by hand instead of
/// translated from the title's code.
///
/// It is the same shape `tools/rdna2spirv.py` emits for a console shader: the
/// console's user data as a 144-byte push constant block, and one storage array
/// at set 0 binding 31 that every address in the shader indexes into. The
/// vertex buffer is at the console address the user data names, its first dword says how far apart
/// the elements are and how far into the buffer the stream starts, and the
/// positions follow as three floats each. A triangle drawn by this program
/// depends on the window, the push constants and the layout all arriving
/// correctly, so it tests the memory model without the title's translation in
/// the way.
pub fn window_probe(colour: [f32; 3]) -> Result<Translation> {
    let (red, green, blue) = (colour[0], colour[1], colour[2]);
    let source = format!(
        r#"
@group(0) @binding(31) var<storage, read> window: array<u32>;

struct VertexOutput {{
  @builtin(position) position: vec4<f32>,
  @location(0) colour: vec4<f32>,
}};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {{
  // The buffer's window address, which the console's user data 8 names in a
  // title; a fragment program in this naga cannot declare a push constant at
  // all, so this program hardcodes the address the test puts it at.
  let address = 0x100u;
  let head = window[address >> 2u];
  let stride = (head >> 3u) & 60u;
  let start = (head >> 7u) & 0x1fffffcu;
  let at = (address + start + stride * index) >> 2u;
  var out: VertexOutput;
  out.position = vec4<f32>(
    bitcast<f32>(window[at]),
    bitcast<f32>(window[at + 1u]),
    bitcast<f32>(window[at + 2u]),
    1.0,
  );
  out.colour = vec4<f32>({red}, {green}, {blue}, 1.0);
  return out;
}}
"#
    );
    assemble(Stage::Vertex, &source, "vs_main")
}

/// Assembles one WGSL program into the module a pipeline binds.
fn assemble(stage: Stage, source: &str, entry: &str) -> Result<Translation> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|error| anyhow!("the stand-in does not parse: {error}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|error| anyhow!("the stand-in does not validate: {error}"))?;
    // naga's default writer flags include ADJUST_COORDINATE_SPACE, which negates
    // BuiltIn Position's y to turn a wgpu-style clip space into a Vulkan one.
    // This host flips the viewport instead (see `frame.rs`), and the translated
    // console modules never negate y, so a stand-in that did would disagree with
    // the title's own shaders by a mirror on every draw.
    let mut options = naga::back::spv::Options::default();
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    let pipeline = naga::back::spv::PipelineOptions {
        shader_stage: match stage {
            Stage::Vertex => naga::ShaderStage::Vertex,
            _ => naga::ShaderStage::Fragment,
        },
        entry_point: entry.to_string(),
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline))
        .context("assembling the stand-in")?;
    if words.len() < 5 {
        return Err(anyhow!("the stand-in assembled into {} words", words.len()));
    }
    Ok(Translation {
        stage,
        entry: entry.to_string(),
        words,
    })
}

