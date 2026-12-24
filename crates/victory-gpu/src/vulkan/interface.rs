//! What a module declares across the stage boundary.
//!
//! Vulkan links a vertex stage to a fragment stage by location: a fragment
//! input at a location the vertex stage does not write is an interface the
//! driver refuses outright, and Adreno reports that refusal as
//! `VK_ERROR_UNKNOWN` at pipeline creation — the same error a broken module
//! gets, with nothing to say which of the two it was. The locations are in the
//! module itself, so they are read out of it instead of assumed: the console's
//! own signatures put `SV_Position` first and number the user varyings after
//! it, which leaves a state whose vertex module writes Locations 1 and 2 and a
//! stand-in pixel shader reading Location 0.

use std::collections::HashMap;

const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_IMAGE: u32 = 25;
const OP_LOAD: u32 = 61;
const OP_SAMPLED_IMAGE: u32 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u32 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
const OP_IMAGE_FETCH: u32 = 95;
const OP_IMAGE_READ: u32 = 98;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_STORE: u32 = 62;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const DECORATION_BUILTIN: u32 = 11;
const DECORATION_DESCRIPTORSET: u32 = 34;
const DECORATION_BINDING: u32 = 33;
const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_STORAGE_BUFFER: u32 = 12;
const DECORATION_LOCATION: u32 = 30;
const STORAGE_INPUT: u32 = 1;
const STORAGE_OUTPUT: u32 = 3;
const HEADER: usize = 5;

/// The user varyings a vertex module writes, as `(location, components)`,
/// ascending by location.
pub fn outputs(words: &[u32]) -> Vec<(u32, u32)> {
    plain(varyings(words, STORAGE_OUTPUT))
}

/// The same varyings with the type each declares (`vec4<f32>`, `vec4<u32>`): a component count
/// cannot tell a float lane from an integer one, and a vertex stage writing one kind into a
/// fragment stage reading the other is invalid usage a driver may accept and fill with zeros.
pub fn outputs_typed(words: &[u32]) -> Vec<(u32, String)> {
    typed(varyings(words, STORAGE_OUTPUT))
}

/// The varyings a module reads, with their declared types.
pub fn inputs_typed(words: &[u32]) -> Vec<(u32, String)> {
    typed(varyings(words, STORAGE_INPUT))
}

fn plain(found: Vec<(u32, u32, String)>) -> Vec<(u32, u32)> {
    found.into_iter().map(|(location, components, _)| (location, components)).collect()
}

fn typed(found: Vec<(u32, u32, String)>) -> Vec<(u32, String)> {
    found.into_iter().map(|(location, _, name)| (location, name)).collect()
}

/// The user varyings a module reads, as `(location, components)`, ascending by
/// location. Empty means the module declares no input at all, which a state
/// whose layout declares attributes cannot be paired with.
/// The SPIR-V builtins a module reads, by their `BuiltIn` operand: `OpDecorate <id> BuiltIn <n>`.
/// A draw with no vertex input is only meaningful when the module computes its position from
/// `VertexIndex` (42), so the number is read here rather than inferred from the absence of a layout:
/// "no elements" is a fact about the layout, and "reads VertexIndex" is a fact about the module.
pub fn builtins(words: &[u32]) -> Vec<u32> {
    let mut found: Vec<u32> = Vec::new();
    let mut at = 5usize;
    while at < words.len() {
        let word = words[at];
        let opcode = word & 0xffff;
        let length = (word >> 16) as usize;
        if length == 0 {
            break;
        }
        if opcode == 71 && length >= 4 && at + 3 < words.len() && words[at + 2] == 11 {
            let builtin = words[at + 3];
            if !found.contains(&builtin) {
                found.push(builtin);
            }
        }
        at += length;
    }
    found
}

/// Where a vertex module's position chain bottoms out: the storage class of the variable behind its
/// `BuiltIn Position` output, the location the position lands in, and how much work the module does to
/// get there. `analytic` is true only when the module reads `VertexIndex` and no variable storage at
/// all, which is the full-screen triangle that needs nothing but the vertex count.
pub struct PositionReport {
    pub access_chains: usize,
    pub index_range: (u32, u32),
    pub storage: &'static str,
    pub location: String,
    pub loads: usize,
    pub stores: usize,
    pub analytic: bool,
    pub reads_vertex_index: bool,
}

/// The offsets a module's push-constant access chains index, resolved through the pointers the chains actually use.
/// A chain's base is usually not the `OpVariable` itself but a pointer that came out of an `OpLoad`, a copy, or an
/// earlier chain, so the base is followed back to a variable whose storage class is `PushConstant`; a chain that does
/// not resolve there is not the block and is not counted. Every index operand is collected, and any index that is not
/// a constant is counted as runtime rather than guessed at. The returned chain count is the instrument's own
/// acceptance test: it has to match the number of chains the `vertex-table` line already reports, or the scan is
/// still blind and its silence proves nothing.
pub fn pc_indices(words: &[u32]) -> (Vec<u32>, usize, usize) {
    if words.len() < HEADER || words[0] != 0x0723_0203 {
        return (Vec::new(), 0, 0);
    }
    let mut variables: HashMap<u32, u32> = HashMap::new();
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    let mut constants: HashMap<u32, u32> = HashMap::new();
    let mut chains: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut at = 5usize;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        let operands = &words[at..(at + length).min(words.len())];
        match opcode {
            // OpVariable: result type, result id, storage class
            59 if operands.len() >= 4 => {
                variables.insert(operands[2], operands[3]);
            }
            // OpConstant: result type, result id, value
            43 if operands.len() >= 4 => {
                constants.insert(operands[2], operands[3]);
            }
            // OpLoad: result type, result id, pointer
            61 if operands.len() >= 4 => {
                pointers.insert(operands[2], operands[3]);
            }
            // OpCopyObject: result type, result id, operand
            83 if operands.len() >= 4 => {
                pointers.insert(operands[2], operands[3]);
            }
            // OpAccessChain and OpInBoundsAccessChain: result type, result id, base, indices
            65 | 66 if operands.len() >= 4 => {
                chains.push((operands[2], operands[3..].to_vec()));
            }
            _ => {}
        }
        at += length;
    }
    let chain_bases: HashMap<u32, u32> = chains.iter().map(|(result, indices)| (*result, indices[0])).collect();
    let resolve = |mut id: u32| -> Option<u32> {
        for _ in 0..8 {
            if let Some(storage) = variables.get(&id) {
                return Some(*storage);
            }
            if let Some(next) = pointers.get(&id).or_else(|| chain_bases.get(&id)) {
                id = *next;
                continue;
            }
            return None;
        }
        None
    };
    let mut out: Vec<u32> = Vec::new();
    let mut runtime = 0usize;
    let mut found = 0usize;
    for (base, indices) in chains {
        if resolve(base) != Some(9) {
            continue;
        }
        found += 1;
        for index in indices.iter().skip(1) {
            match constants.get(index) {
                Some(value) => out.push(*value),
                None => {
                    runtime += 1;
                    break;
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    (out, runtime, found)
}

pub fn position_report(words: &[u32]) -> PositionReport {
    let mut variables: Vec<(u32, u32)> = Vec::new();
    let mut push: Vec<u32> = Vec::new();
    let mut constants: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut position_var: Option<u32> = None;
    let mut position_location: Option<u32> = None;
    let mut loads = 0usize;
    let mut stores = 0usize;
    let mut at = 5usize;
    while at < words.len() {
        let word = words[at];
        let opcode = word & 0xffff;
        let length = (word >> 16) as usize;
        if length == 0 {
            break;
        }
        let operands = &words[at..(at + length).min(words.len())];
        match opcode {
            // OpVariable: result type, result id, storage class
            59 if operands.len() >= 4 => {
                if operands[3] == 9 {
                    push.push(operands[2]);
                }
                variables.push((operands[2], operands[3]));
            }
            // OpConstant: result type, result id, value
            43 if operands.len() >= 4 => {
                constants.insert(operands[2], operands[3]);
            }
            // OpDecorate: target, decoration, values
            71 if operands.len() >= 4 && operands[2] == 11 && operands[3] == 0 => {
                position_var = Some(operands[1]);
            }
            71 if operands.len() >= 4 && operands[2] == 30 => {
                if Some(operands[1]) == position_var {
                    position_location = Some(operands[3]);
                }
            }
            61 => loads += 1,
            62 => stores += 1,
            _ => {}
        }
        at += length;
    }
    let has = |class: u32| variables.iter().any(|(_, storage)| *storage == class);
    let storage = if has(9) {
        "PushConstant"
    } else if has(0) {
        "UniformConstant"
    } else if has(1) {
        "Input"
    } else {
        "none"
    };
    let reads_vertex_index = builtins(words).contains(&42);
    let mut chains = 0usize;
    let mut low = u32::MAX;
    let mut high = 0u32;
    let mut walk = 5usize;
    while walk < words.len() {
        let word = words[walk];
        let opcode = word & 0xffff;
        let length = (word >> 16) as usize;
        if length == 0 {
            break;
        }
        let operands = &words[walk..(walk + length).min(words.len())];
        if (opcode == 65 || opcode == 66) && operands.len() >= 4 && push.contains(&operands[3]) {
            chains += 1;
            for index in &operands[4..] {
                if let Some(value) = constants.get(index) {
                    low = low.min(*value);
                    high = high.max(*value);
                }
            }
        }
        walk += length;
    }
    let index_range = if chains == 0 { (0, 0) } else { (low, high) };
    PositionReport {
        access_chains: chains,
        index_range,
        storage,
        location: position_location
            .map(|location| location.to_string())
            .unwrap_or_else(|| "unknown".to_owned()),
        loads,
        stores,
        analytic: reads_vertex_index && storage == "none",
        reads_vertex_index,
    }
}

/// Whether a module reads `BuiltIn VertexIndex` (42).
pub fn reads_vertex_index(words: &[u32]) -> bool {
    builtins(words).contains(&42)
}

/// Every descriptor variable a module declares, as `(set, binding, storage_class)`: the module's own statement of
/// what it will index, which is the only thing that can answer whether our layout contains it. An `OpVariable` with
/// no `DescriptorSet` or no `Binding` decoration is not a descriptor and is left out rather than reported at zero.
pub fn descriptors(words: &[u32]) -> Vec<(u32, u32, u32)> {
    if words.len() < HEADER || words[0] != 0x0723_0203 {
        return Vec::new();
    }
    let mut variables: Vec<(u32, u32)> = Vec::new();
    let mut sets: HashMap<u32, u32> = HashMap::new();
    let mut bindings: HashMap<u32, u32> = HashMap::new();
    let mut at = HEADER;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        let operands = &words[at + 1..at + length];
        match opcode {
            // OpVariable: result type, result id, storage class
            59 if operands.len() >= 3 => variables.push((operands[1], operands[2])),
            // OpDecorate: target, decoration, value
            71 if operands.len() >= 3 => match operands[1] {
                34 => {
                    sets.insert(operands[0], operands[2]);
                }
                33 => {
                    bindings.insert(operands[0], operands[2]);
                }
                _ => {}
            },
            _ => {}
        }
        at += length;
    }
    let mut out: Vec<(u32, u32, u32)> = variables
        .iter()
        .filter_map(|(id, storage)| {
            let set = sets.get(id)?;
            let binding = bindings.get(id)?;
            Some((*set, *binding, *storage))
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

pub fn inputs(words: &[u32]) -> Vec<(u32, u32)> {
    plain(varyings(words, STORAGE_INPUT))
}

fn varyings(words: &[u32], storage: u32) -> Vec<(u32, u32, String)> {
    if words.len() < HEADER || words[0] != 0x0723_0203 {
        return Vec::new();
    }
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    let mut vectors: HashMap<u32, u32> = HashMap::new();
    let mut vector_scalar: HashMap<u32, u32> = HashMap::new();
    let mut scalars: HashMap<u32, (u32, &'static str)> = HashMap::new();
    let mut structs: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut locations: HashMap<u32, u32> = HashMap::new();
    let mut members: HashMap<(u32, u32), u32> = HashMap::new();
    let mut variables: Vec<(u32, u32)> = Vec::new();
    let mut at = HEADER;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        let operands = &words[at + 1..at + length];
        match opcode {
            OP_TYPE_VECTOR if operands.len() >= 3 => {
                vectors.insert(operands[0], operands[2]);
                vector_scalar.insert(operands[0], operands[1]);
            }
            OP_TYPE_FLOAT if operands.len() >= 2 => {
                scalars.insert(operands[0], (operands[1], "f"));
            }
            OP_TYPE_INT if operands.len() >= 3 => {
                scalars.insert(operands[0], (operands[1], if operands[2] == 1 { "i" } else { "u" }));
            }
            OP_TYPE_STRUCT if !operands.is_empty() => {
                structs.insert(operands[0], operands[1..].to_vec());
            }
            OP_TYPE_POINTER if operands.len() >= 3 => {
                pointers.insert(operands[0], operands[2]);
            }
            OP_VARIABLE if operands.len() >= 3 => {
                if operands[2] == storage {
                    variables.push((operands[1], operands[0]));
                }
            }
            OP_DECORATE if operands.len() >= 3 => {
                if operands[1] == DECORATION_LOCATION {
                    locations.insert(operands[0], operands[2]);
                }
            }
            OP_MEMBER_DECORATE if operands.len() >= 4 => {
                if operands[2] == DECORATION_LOCATION {
                    members.insert((operands[0], operands[1]), operands[3]);
                }
            }
            _ => {}
        }
        at += length;
    }
    let components = |ty: u32| -> u32 {
        match vectors.get(&ty) {
            Some(&count) if (1..=4).contains(&count) => count,
            _ => 1,
        }
    };
    let scalar = |ty: u32| -> String {
        match scalars.get(&ty) {
            Some(&(width, kind)) => format!("{kind}{width}"),
            None => "?".to_owned(),
        }
    };
    let type_name = |ty: u32| -> String {
        match vectors.get(&ty) {
            Some(&count) => {
                let component = vector_scalar.get(&ty).copied().unwrap_or(ty);
                format!("vec{count}<{}>", scalar(component))
            }
            None => scalar(ty),
        }
    };
    let mut found: Vec<(u32, u32, String)> = Vec::new();
    for (id, pointer) in variables {
        let Some(&pointee) = pointers.get(&pointer) else {
            continue;
        };
        match (locations.get(&id), structs.get(&pointee)) {
            // One variable per varying, as a translated module declares them.
            (Some(&location), _) => found.push((location, components(pointee), type_name(pointee))),
            // One variable naming a struct whose members carry the locations.
            (None, Some(field)) => {
                for (index, &ty) in field.iter().enumerate() {
                    if let Some(&location) = members.get(&(pointee, index as u32)) {
                        found.push((location, components(ty), type_name(ty)));
                    }
                }
            }
            (None, None) => {}
        }
    }
    found.sort_unstable();
    found.dedup_by_key(|entry| entry.0);
    found
}

/// A pixel stand-in whose inputs are the varyings the vertex module actually
/// writes.
///
/// The flat colour is the same one `victory-dxil` assembles; only the input
/// interface differs, and it differs because a fragment input no vertex stage
/// writes is the one thing the driver refuses before it looks at the shader.
pub fn stand_in_pixel(colour: [f32; 3], interface: &[(u32, u32)]) -> Option<(Vec<u32>, String)> {
    let (red, green, blue) = (colour[0], colour[1], colour[2]);
    let fields: String = interface
        .iter()
        .map(|&(location, components)| {
            let ty = match components {
                1 => "f32".to_owned(),
                count => format!("vec{count}<f32>"),
            };
            format!("  @location({location}) v{location}: {ty},\n")
        })
        .collect();
    let source = format!(
        r#"
struct Input {{
  @builtin(position) position: vec4<f32>,
{fields}}};

@fragment
fn ps_main(input: Input) -> @location(0) vec4<f32> {{
  return vec4<f32>({red}, {green}, {blue}, 1.0);
}}
"#
    );
    let module = naga::front::wgsl::parse_str(&source).ok()?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .ok()?;
    let mut options = naga::back::spv::Options::default();
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    let pipeline = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Fragment,
        entry_point: "ps_main".to_owned(),
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline)).ok()?;
    if words.len() < HEADER {
        return None;
    }
    Some((words, "ps_main".to_owned()))
}

/// The fullscreen triangle this host draws with when it wants to prove that recording into
/// a target works at all: three vertices from `vertex_index`, position only.
pub fn stand_in_vertex() -> Option<(Vec<u32>, String)> {
    stand_in_vertex_with(&[], &[])
}

/// The same triangle, declaring the input attributes `inputs` and writing the varyings
/// `varyings` (each `(location, components)`), so it is a drop-in replacement for the stage it
/// replaces.
///
/// A Vulkan pipeline's vertex input layout has to match the module's declared inputs, and its
/// fragment inputs have to be written by the vertex stage. A stand-in that declares neither leaves
/// every state it is bound into unpiped — which is what the first two `VICTORY_DEBUG_VS_TRI`
/// windows measured: `unpiped=3`, `with_draws=0`, nothing drawn, and the refusal
/// `creating the graphics pipeline: ... (VkResult -13)` with `vertex_in_module=in:i@builtin,
/// out:f4@Position` beside `pixel_in_module=in:f4@loc0,in:f4@loc1`.
///
/// The control is only a control when it is a drop-in replacement: it declares the interface the
/// guessed pipeline expects — the same locations, the same types, the same count — and writes every
/// varying the fragment stage reads. The positions are still ours, from `vertex_index`; a varying
/// whose location is also an attribute forwards that attribute, and one that is not is written as
/// `1.0`, which is what a control that is not measuring the varyings should write.
pub fn stand_in_vertex_with(
    inputs: &[(u32, u32)],
    varyings: &[(u32, u32)],
) -> Option<(Vec<u32>, String)> {
    let ty = |components: u32| match components {
        2 => "vec2<f32>",
        3 => "vec3<f32>",
        _ => "vec4<f32>",
    };
    let mut parameters = String::new();
    for (location, components) in inputs {
        parameters.push_str(&format!(
            ",
  @location({location}) a{location}: {}",
            ty(*components)
        ));
    }
    let mut fields = String::new();
    let mut assignments = String::new();
    for (location, components) in varyings {
        fields.push_str(&format!(
            "  @location({location}) v{location}: {},
",
            ty(*components)
        ));
        let source = match inputs.iter().find(|(at, _)| at == location) {
            Some((_, have)) if have == components => format!("a{location}"),
            _ => format!("{}(1.0)", ty(*components)),
        };
        assignments.push_str(&format!("  out.v{location} = {source};
"));
    }
    let source = format!(
        r#"
struct VertexOutput {{
  @builtin(position) position: vec4<f32>,
{fields}}};

@vertex
fn vs_main(@builtin(vertex_index) index: u32{parameters}) -> VertexOutput {{
  let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
  var out: VertexOutput;
  out.position = vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
{assignments}  return out;
}}
"#,
        fields = fields,
        parameters = parameters,
        assignments = assignments,
    );
    let source = source.as_str();
    let module = naga::front::wgsl::parse_str(source).ok()?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .ok()?;
    let mut options = naga::back::spv::Options::default();
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    let pipeline = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Vertex,
        entry_point: "vs_main".to_owned(),
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline)).ok()?;
    if words.len() < HEADER {
        return None;
    }
    Some((words, "vs_main".to_owned()))
}

/// A vertex stage that takes the title's own attribute stream and maps it to clip space.
///
/// `VICTORY_VS_PIXEL=1`: the title's own draw reads its positions as the surface's own pixel
/// coordinates — `(0,0) (0,2160) (3840,2160)` — and its own vertex module passes them to
/// `gl_Position` unchanged, which puts the whole triangle outside the clip volume. This stage is the
/// control that decides whether that missing transform is the whole fault: the position is
/// `x*2/W-1, 1-y*2/H` from `location(0)`, every other varying the pixel stage reads is passed through
/// from the same location, and the title's own fragment stage and target are kept. `CONTROL=yes` on
/// every line it prints, because the positions are then ours and not the title's.
pub fn stand_in_pixel_vertex(
    width: f32,
    height: f32,
    vertex_inputs: &[(u32, u32)],
    vertex_outputs: &[(u32, u32)],
    pixel_inputs: &[(u32, u32)],
) -> Result<(Vec<u32>, String), String> {
    let ty = |components: u32| match components {
        2 => "vec2<f32>",
        3 => "vec3<f32>",
        _ => "vec4<f32>",
    };
    let position_components = vertex_inputs
        .iter()
        .find(|(location, _)| *location == 0)
        .map(|(_, components)| *components)
        .unwrap_or(4);
    let mut parameters = String::new();
    // The varyings the fragment reads are the parameters this stage forwards, whatever the vertex module
    // takes as attributes: a vertex stage that fetches its data from a texel buffer declares no input
    // attribute at all and still writes the varying the fragment stage reads.
    for (location, components) in pixel_inputs.iter().filter(|(location, _)| *location != 0) {
        parameters.push_str(&format!(
            ",\n  @location({location}) a{location}: {}",
            ty(*components)
        ));
    }
    // `VICTORY_VS_PIXEL=const`: the interface is declared the way the fragment stage consumes it - packed `f16`
    // pairs in `u32` words - because a float `1.0` written where a half pair is read decodes as zero.
    let constant = std::env::var("VICTORY_VS_PIXEL").ok().as_deref() == Some("const");
    let ty_u = |components: u32| match components {
        2 => "vec2<u32>",
        3 => "vec3<u32>",
        _ => "vec4<u32>",
    };
    let mut fields = String::new();
    let mut assignments = String::new();
    for (location, components) in pixel_inputs.iter() {
        fields.push_str(&format!(
            "  @location({location}) v{location}: {},\n",
            if constant { ty_u(*components) } else { ty(*components) }
        ));
        // `VICTORY_VS_PIXEL=const`: the same transform with the varyings held at one constant, so the arm differs
        // from the stand-in that painted only in the transform. A half-round-trip in the fragment stage decodes a
        // float `1.0` as something else entirely, which is why the constant is written as halves here.
        let decoded = |components: u32| {
            let words = vec!["0x3C003C00u"; components as usize].join(", ");
            format!("{}({words})", ty_u(components))
        };
        let source = if constant {
            decoded(*components)
        } else if *location == 0 {
            format!("vec4<f32>(p0.xyz, 1.0)")
        } else if vertex_inputs.iter().any(|(at, _)| at == location)
            || vertex_outputs.iter().any(|(at, _)| at == location)
        {
            format!("a{location}")
        } else {
            // A varying the fragment stage reads and this control cannot supply is refused by name rather than filled
            // with zero: a zero varying and a fragment stage that writes nothing look identical in the image, and a
            // control that starves the stage it is meant to test proves nothing about it. The vertex module's
            // outputs are checked beside its inputs: a stage that fetches its data from a texel buffer declares no
            // input attribute and still writes the varying the fragment reads.
            return Err(format!(
                "varying=missing location={location} (fragment declares {location}:{components}, the state's vertex module declares inputs {} outputs {})",
                vertex_inputs
                    .iter()
                    .map(|(at, count)| format!("{at}:{count}"))
                    .collect::<Vec<_>>()
                    .join(","),
                vertex_outputs
                    .iter()
                    .map(|(at, count)| format!("{at}:{count}"))
                    .collect::<Vec<_>>()
                    .join(",")
            ));
        };
        assignments.push_str(&format!("  out.v{location} = {source};\n"));
    }
    let position = if position_components >= 3 {
        "(p0.x * 2.0 / W - 1.0, 1.0 - p0.y * 2.0 / H, p0.z, 1.0)"
    } else {
        "(p0.x * 2.0 / W - 1.0, 1.0 - p0.y * 2.0 / H, 0.0, 1.0)"
    };
    let source = format!(
        "const W: f32 = {width};\nconst H: f32 = {height};\n\nstruct VertexOutput {{\n  @builtin(position) position: vec4<f32>,\n{fields}}};\n\n@vertex\nfn vs_main(@location(0) p0: {position_type}{parameters}) -> VertexOutput {{\n  var out: VertexOutput;\n  out.position = vec4<f32>{position};\n{assignments}  return out;\n}}\n",
        width = width,
        height = height,
        fields = fields,
        position_type = ty(position_components.max(3)),
        parameters = parameters,
        position = position,
        assignments = assignments,
    );
    let module = naga::front::wgsl::parse_str(&source)
        .map_err(|error| format!("parse: {error:?}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|error| format!("validate: {error:?}"))?;
    let mut options = naga::back::spv::Options::default();
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    let pipeline = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Vertex,
        entry_point: "vs_main".to_owned(),
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline))
        .map_err(|error| format!("write: {error}"))?;
    if words.len() < HEADER {
        return Err(format!("{} words is not a module", words.len()));
    }
    Ok((words, "vs_main".to_owned()))
}

/// A pixel stand-in that shows the picture instead of a flat colour.
///
/// A pass whose own container did not convert is often a blit: it samples what the
/// frame drew and writes it out. Painting a hue over that is what puts a flat colour on
/// screen after the content landed. This one samples the bound image at the uv the
/// vertex stage writes, through `textureLoad` rather than a sampler, because the host
/// binds a view and the module's own descriptor set is what the pipeline layout is
/// built from.
pub fn stand_in_blit(
    uv: u32,
    sampled: (u32, u32),
    interface: &[(u32, u32)],
) -> Option<(Vec<u32>, String)> {
    if !interface.iter().any(|(location, components)| *location == uv && *components >= 2) {
        return None;
    }
    let (set, binding) = sampled;
    let source = format!(
        r#"
@group({set}) @binding({binding}) var picture: texture_2d<f32>;

struct Input {{
  @builtin(position) position: vec4<f32>,
  @location({uv}) uv: vec2<f32>,
}};

@fragment
fn ps_main(input: Input) -> @location(0) vec4<f32> {{
  let size = vec2<i32>(textureDimensions(picture));
  let at = vec2<i32>(clamp(input.uv, vec2<f32>(0.0), vec2<f32>(0.999999)) * vec2<f32>(size));
  return textureLoad(picture, at, 0);
}}
"#
    );
    let module = naga::front::wgsl::parse_str(&source).ok()?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .ok()?;
    let mut options = naga::back::spv::Options::default();
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    let pipeline = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Fragment,
        entry_point: "ps_main".to_owned(),
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline)).ok()?;
    if words.len() < HEADER {
        return None;
    }
    Some((words, "ps_main".to_owned()))
}

/// How a module fetches from the texel buffer at `(set, binding)`: the component
/// count its fetch produces, and the image's sampled type (0 float, 1 signed,
/// 2 unsigned).
///
/// A texel buffer view's format is not free: a scalar `OpImageFetch` out of an
/// `R32G32B32A32_UINT` view is a different read, and Vulkan rejects the pair. The
/// console container's own `ImageFormat` is often undeclared (`0`, no format), so
/// the shape is read from the fetch rather than assumed.
/// One image sample's index, as far as one module can be read without executing it.
#[derive(Clone, Debug)]
pub struct SampleIndex {
    /// The image operand's result id and the binding it is declared at, when the module declares one.
    pub image: u32,
    pub image_binding: Option<u32>,
    pub sampler: u32,
    pub sampler_binding: Option<u32>,
    /// `constant(N)`, `runtime`, `runtime(opN)` or `unknown`: what the index operand's defining
    /// instruction was.
    pub formed: String,
    /// The constant, when the index is one.
    pub constant: Option<u32>,
    /// `b31`, `b<k>`, `push`, `input`, `uniform` or `unknown`: the region the index was loaded from, by
    /// a walk capped at six hops. `unknown` means this walk did not get there, not that the index has no
    /// source.
    pub source: String,
}

const OP_IMAGE_SAMPLE_IMPLICIT: u32 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT: u32 = 88;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_PTR_ACCESS_CHAIN: u32 = 67;

/// The index each image sample reads, and where it comes from. Static and bounded: the sample's image
/// operand, the `OpSampledImage` that defines it (if any), then the last operand of the access chain the
/// image was loaded through. A runtime index cannot be evaluated here, and the caller prints `unknown`
/// rather than a zero — an unread index is not index 0.
pub fn sample_indices(words: &[u32]) -> Vec<SampleIndex> {
    if words.len() < HEADER || words[0] != 0x0723_0203 {
        return Vec::new();
    }
    let mut defined: HashMap<u32, u32> = HashMap::new();
    let mut operands_of: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut variables: HashMap<u32, u32> = HashMap::new();
    let mut descriptors: HashMap<u32, u32> = HashMap::new();
    let mut pairs: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut samples: Vec<(u32, u32)> = Vec::new();
    let mut at = HEADER;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        let operands = &words[at + 1..at + length];
        if let Some(result) = sample_result(opcode, operands) {
            defined.insert(result, opcode);
            operands_of.insert(result, operands.to_vec());
        }
        match opcode {
            OP_VARIABLE if operands.len() >= 3 => {
                variables.insert(operands[1], operands[2]);
            }
            OP_DECORATE if operands.len() >= 3 && operands[1] == DECORATION_BINDING => {
                descriptors.insert(operands[0], operands[2]);
            }
            OP_SAMPLED_IMAGE if operands.len() >= 4 => {
                pairs.insert(operands[1], (operands[2], operands[3]));
            }
            OP_IMAGE_FETCH | OP_IMAGE_READ | OP_IMAGE_SAMPLE_IMPLICIT
            | OP_IMAGE_SAMPLE_EXPLICIT if operands.len() >= 3 => {
                samples.push((operands[0], operands[2]));
            }
            _ => {}
        }
        at += length;
    }
    let walk_pointer = |mut current: u32| {
        for _ in 0..6 {
            match defined.get(&current).copied() {
                Some(OP_LOAD) => {
                    let Some(operands) = operands_of.get(&current) else {
                        return current;
                    };
                    if operands.len() < 3 {
                        return current;
                    }
                    current = operands[2];
                }
                Some(OP_ACCESS_CHAIN) | Some(OP_IN_BOUNDS_ACCESS_CHAIN)
                | Some(OP_PTR_ACCESS_CHAIN) => {
                    let Some(operands) = operands_of.get(&current) else {
                        return current;
                    };
                    if operands.len() < 3 {
                        return current;
                    }
                    current = operands[2];
                }
                _ => return current,
            }
        }
        current
    };
    let binding_of = |id: u32| descriptors.get(&walk_pointer(id)).copied();
    let source_of = |index: u32| -> String {
        let pointer = walk_pointer(index);
        match descriptors.get(&pointer) {
            Some(binding) => format!("b{binding}"),
            None => match variables.get(&pointer) {
                Some(9) => "push".to_owned(),
                Some(1) => "input".to_owned(),
                Some(2) => "uniform".to_owned(),
                _ => "unknown".to_owned(),
            },
        }
    };
    let mut out = Vec::new();
    for (_, image_operand) in samples {
        let (image, sampler) = pairs
            .get(&image_operand)
            .copied()
            .unwrap_or((image_operand, 0));
        // The index: the image is loaded through an access chain whose last operand is the index.
        let mut index = None;
        let mut current = image;
        for _ in 0..6 {
            match defined.get(&current).copied() {
                Some(OP_LOAD) => {
                    let Some(operands) = operands_of.get(&current) else { break };
                    if operands.len() < 3 {
                        break;
                    }
                    current = operands[2];
                }
                Some(OP_ACCESS_CHAIN) | Some(OP_IN_BOUNDS_ACCESS_CHAIN)
                | Some(OP_PTR_ACCESS_CHAIN) => {
                    let Some(operands) = operands_of.get(&current) else { break };
                    if operands.len() < 3 {
                        break;
                    }
                    index = operands.last().copied();
                    current = operands[2];
                }
                _ => break,
            }
        }
        let (formed, constant) = match index {
            Some(index) => match (defined.get(&index).copied(), operands_of.get(&index)) {
                (Some(OP_CONSTANT), Some(operands)) if operands.len() >= 3 => {
                    (format!("constant({})", operands[2]), Some(operands[2]))
                }
                (Some(OP_LOAD), _) | (Some(OP_COMPOSITE_EXTRACT), _) => ("runtime".to_owned(), None),
                (Some(opcode), _) => (format!("runtime(op{opcode})"), None),
                (None, _) => ("unknown".to_owned(), None),
            },
            None => ("unknown".to_owned(), None),
        };
        out.push(SampleIndex {
            image,
            image_binding: binding_of(image),
            sampler,
            sampler_binding: if sampler != 0 { binding_of(sampler) } else { None },
            formed,
            constant,
            source: index.map(source_of).unwrap_or_else(|| "unknown".to_owned()),
        });
    }
    out
}

/// The result id of the instructions this scan cares about, `None` for the rest.
fn sample_result(opcode: u32, operands: &[u32]) -> Option<u32> {
    match opcode {
        OP_LOAD | OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_PTR_ACCESS_CHAIN
        | OP_CONSTANT | OP_COMPOSITE_EXTRACT | OP_VARIABLE => operands.get(1).copied(),
        _ => None,
    }
}

pub fn texel_fetch(words: &[u32], set: u32, binding: u32) -> Option<(u32, u32)> {
    if words.len() < HEADER || words[0] != 0x0723_0203 {
        return None;
    }
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    let mut vectors: HashMap<u32, u32> = HashMap::new();
    let mut images: HashMap<u32, u32> = HashMap::new();
    let mut floats: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut signed: HashMap<u32, bool> = HashMap::new();
    let mut variables: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut descriptors: HashMap<u32, (Option<u32>, Option<u32>)> = HashMap::new();
    let mut loads: HashMap<u32, u32> = HashMap::new();
    let mut pairs: HashMap<u32, u32> = HashMap::new();
    let mut fetches: Vec<(u32, u32, u32)> = Vec::new();
    let mut extracts: Vec<(u32, u32)> = Vec::new();
    let mut at = HEADER;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        let operands = &words[at + 1..at + length];
        match opcode {
            OP_TYPE_INT if operands.len() >= 3 => {
                signed.insert(operands[0], operands[2] != 0);
            }
            OP_TYPE_FLOAT if !operands.is_empty() => {
                floats.insert(operands[0]);
            }
            OP_TYPE_VECTOR if operands.len() >= 3 => {
                vectors.insert(operands[0], operands[2]);
            }
            OP_TYPE_POINTER if operands.len() >= 3 => {
                pointers.insert(operands[0], operands[2]);
            }
            OP_TYPE_IMAGE if operands.len() >= 2 => {
                images.insert(operands[0], operands[1]);
            }
            OP_VARIABLE if operands.len() >= 3 => {
                variables.insert(operands[1], (operands[0], operands[2]));
            }
            OP_DECORATE if operands.len() >= 3 => {
                let entry = descriptors.entry(operands[0]).or_default();
                match operands[1] {
                    DECORATION_DESCRIPTORSET => entry.0 = Some(operands[2]),
                    DECORATION_BINDING => entry.1 = Some(operands[2]),
                    _ => {}
                }
            }
            // A load names the variable itself: a variable's result id is the
            // pointer every load of it names.
            OP_LOAD if operands.len() >= 3 => {
                loads.insert(operands[1], operands[2]);
            }
            OP_SAMPLED_IMAGE if operands.len() >= 4 => {
                pairs.insert(operands[1], operands[2]);
            }
            // A sampled image is read by a fetch, a read, or a sample. Scanning only the first two
            // reported "this module never fetches or reads an image" about a module whose whole body
            // is `OpImageSampleExplicitLod` -- a false absence, and the one that left binding 0 of the
            // 4654-word fragment with no format to bind. `OpImageSample*` carries the same operand
            // shape as `OpImageFetch`: result type, result id, then the image or sampled image.
            OP_IMAGE_FETCH
            | OP_IMAGE_READ
            | OP_IMAGE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_EXPLICIT_LOD
                if operands.len() >= 3 =>
            {
                fetches.push((operands[1], operands[0], operands[2]));
            }
            OP_COMPOSITE_EXTRACT if operands.len() >= 4 => {
                extracts.push((operands[2], operands[3]));
            }
            _ => {}
        }
        at += length;
    }
    for (result_id, result_type, mut image) in fetches {
        if let Some(&half) = pairs.get(&image) {
            image = half;
        }
        let Some(&variable) = loads.get(&image) else {
            continue;
        };
        let Some(&(pointer, storage)) = variables.get(&variable) else {
            continue;
        };
        if storage != STORAGE_UNIFORM_CONSTANT {
            continue;
        }
        if descriptors.get(&variable) != Some(&(Some(set), Some(binding))) {
            continue;
        }
        let Some(&pointee) = pointers.get(&pointer) else {
            continue;
        };
        let Some(&sampled_type) = images.get(&pointee) else {
            continue;
        };
        let used = extracts
            .iter()
            .filter(|(composite, _)| *composite == result_id)
            .map(|(_, index)| *index + 1)
            .max();
        let components = used.unwrap_or_else(|| vectors.get(&result_type).copied().unwrap_or(1));
        let kind = if floats.contains(&sampled_type) {
            0
        } else if signed.get(&sampled_type).copied().unwrap_or(false) {
            1
        } else {
            2
        };
        return Some((components, kind));
    }
    None
}

/// The constant coordinate the module fetches at, for a typed buffer read on `set`/`binding`, when
/// that coordinate is a literal. `None` means the coordinate is computed at run time, which this
/// reflection cannot evaluate: the caller must say `cannot compute`, not print a zero.
pub fn texel_index_constant(words: &[u32], set: u32, binding: u32) -> Option<u32> {
    if words.len() < HEADER || words[0] != 0x0723_0203 {
        return None;
    }
    let mut pointers: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut images: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut variables: std::collections::HashMap<u32, (u32, u32)> = std::collections::HashMap::new();
    let mut descriptors: std::collections::HashMap<u32, (Option<u32>, Option<u32>)> =
        std::collections::HashMap::new();
    let mut loads: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut pairs: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut constants: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut fetches: Vec<(u32, u32)> = Vec::new();
    let mut at = HEADER;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        let operands = &words[at + 1..at + length];
        match opcode {
            OP_TYPE_POINTER if operands.len() >= 3 => {
                pointers.insert(operands[0], operands[2]);
            }
            OP_TYPE_IMAGE if operands.len() >= 2 => {
                images.insert(operands[0], operands[1]);
            }
            OP_VARIABLE if operands.len() >= 3 => {
                variables.insert(operands[1], (operands[0], operands[2]));
            }
            OP_DECORATE if operands.len() >= 3 => {
                let entry = descriptors.entry(operands[0]).or_default();
                match operands[1] {
                    DECORATION_DESCRIPTORSET => entry.0 = Some(operands[2]),
                    DECORATION_BINDING => entry.1 = Some(operands[2]),
                    _ => {}
                }
            }
            OP_LOAD if operands.len() >= 3 => {
                loads.insert(operands[1], operands[2]);
            }
            OP_SAMPLED_IMAGE if operands.len() >= 4 => {
                pairs.insert(operands[1], operands[2]);
            }
            OP_CONSTANT if operands.len() >= 3 => {
                constants.insert(operands[1], operands[2]);
            }
            OP_IMAGE_FETCH | OP_IMAGE_READ if operands.len() >= 4 => {
                fetches.push((operands[2], operands[3]));
            }
            _ => {}
        }
        at += length;
    }
    for (mut image, coordinate) in fetches {
        if let Some(&half) = pairs.get(&image) {
            image = half;
        }
        let Some(&variable) = loads.get(&image) else {
            continue;
        };
        let Some(&(pointer, storage)) = variables.get(&variable) else {
            continue;
        };
        if storage != STORAGE_UNIFORM_CONSTANT {
            continue;
        }
        if descriptors.get(&variable) != Some(&(Some(set), Some(binding))) {
            continue;
        }
        let Some(&pointee) = pointers.get(&pointer) else {
            continue;
        };
        if !images.contains_key(&pointee) {
            continue;
        }
        return constants.get(&coordinate).copied();
    }
    None
}

/// Why `texel_fetch` answered `None`, in the module's own terms: which of the facts a typed buffer
/// fetch needs is missing, or whether the fetch happens through a function parameter this reflection
/// does not follow. A refusal that names its cause is worth more than a zero that looks like data.
pub fn texel_fetch_why(words: &[u32], set: u32, binding: u32) -> &'static str {
    if words.len() < HEADER || words[0] != 0x0723_0203 {
        return "no-spirv";
    }
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    let mut images: HashMap<u32, u32> = HashMap::new();
    let mut variables: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut descriptors: HashMap<u32, (Option<u32>, Option<u32>)> = HashMap::new();
    let mut loads: HashMap<u32, u32> = HashMap::new();
    let mut pairs: HashMap<u32, u32> = HashMap::new();
    let mut fetches: Vec<u32> = Vec::new();
    let mut at = HEADER;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        let operands = &words[at + 1..at + length];
        match opcode {
            OP_TYPE_POINTER if operands.len() >= 3 => {
                pointers.insert(operands[0], operands[2]);
            }
            OP_TYPE_IMAGE if operands.len() >= 2 => {
                images.insert(operands[0], operands[1]);
            }
            OP_VARIABLE if operands.len() >= 3 => {
                variables.insert(operands[1], (operands[0], operands[2]));
            }
            OP_DECORATE if operands.len() >= 3 => {
                let entry = descriptors.entry(operands[0]).or_default();
                match operands[1] {
                    DECORATION_DESCRIPTORSET => entry.0 = Some(operands[2]),
                    DECORATION_BINDING => entry.1 = Some(operands[2]),
                    _ => {}
                }
            }
            OP_LOAD if operands.len() >= 3 => {
                loads.insert(operands[1], operands[2]);
            }
            OP_SAMPLED_IMAGE if operands.len() >= 4 => {
                pairs.insert(operands[1], operands[2]);
            }
            OP_IMAGE_FETCH
            | OP_IMAGE_READ
            | OP_IMAGE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_EXPLICIT_LOD
                if operands.len() >= 3 =>
            {
                fetches.push(operands[2]);
            }
            _ => {}
        }
        at += length;
    }
    if fetches.is_empty() {
        return "no-load: this module never fetches, reads or samples an image";
    }
    let mut reached = 0;
    let mut wrong_binding = 0;
    let mut not_uniform = 0;
    let mut no_image = 0;
    for mut image in fetches {
        if let Some(&half) = pairs.get(&image) {
            image = half;
        }
        let Some(&variable) = loads.get(&image) else {
            continue;
        };
        reached += 1;
        let Some(&(pointer, storage)) = variables.get(&variable) else {
            continue;
        };
        if storage != STORAGE_UNIFORM_CONSTANT {
            not_uniform += 1;
            continue;
        }
        if descriptors.get(&variable) != Some(&(Some(set), Some(binding))) {
            wrong_binding += 1;
            continue;
        }
        let Some(&pointee) = pointers.get(&pointer) else {
            continue;
        };
        if !images.contains_key(&pointee) {
            no_image += 1;
        }
    }
    if reached == 0 {
        return "sampled-through-a-function: no fetch names a loaded variable";
    }
    if wrong_binding > 0 && reached == wrong_binding {
        return "another-binding: every fetch names a variable decorated for a different set or binding";
    }
    if not_uniform > 0 {
        return "not-uniform: the image variable is not in the uniform-constant storage class";
    }
    if no_image > 0 {
        return "no-image-type: the loaded variable's pointee has no OpTypeImage";
    }
    "unresolved: the fetch reached the variable but not its type"
}

/// The value a fragment module writes into its colour output, when that value
/// is a constant.
///
/// A frame that comes back black has two possible authors -- the geometry, or
/// the module painting over it -- and a module whose output is a literal is the
/// module's doing whatever the geometry did. `None` means the value is computed,
/// so it is not the module's own word.
pub fn constant_colour(words: &[u32]) -> Option<[f32; 4]> {
    if words.len() < HEADER || words[0] != 0x0723_0203 {
        return None;
    }
    let mut locations: HashMap<u32, u32> = HashMap::new();
    let mut outputs: Vec<u32> = Vec::new();
    let mut constants: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut composites: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut stored: HashMap<u32, u32> = HashMap::new();
    let mut at = HEADER;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        let operands = &words[at + 1..at + length];
        match opcode {
            OP_VARIABLE if operands.len() >= 3 => {
                if operands[2] == STORAGE_OUTPUT {
                    outputs.push(operands[1]);
                }
            }
            OP_DECORATE if operands.len() >= 3 => {
                if operands[1] == DECORATION_LOCATION {
                    locations.insert(operands[0], operands[2]);
                }
            }
            OP_CONSTANT if operands.len() >= 3 => {
                constants.insert(operands[1], operands[2..].to_vec());
            }
            OP_CONSTANT_COMPOSITE | OP_COMPOSITE_CONSTRUCT if operands.len() >= 3 => {
                composites.insert(operands[1], operands[2..].to_vec());
            }
            OP_STORE if operands.len() >= 2 => {
                stored.insert(operands[0], operands[1]);
            }
            _ => {}
        }
        at += length;
    }
    let target = outputs.iter().find(|id| locations.get(id) == Some(&0))?;
    let value = stored.get(target)?;
    let parts = composites.get(value)?;
    let mut floats = [0f32; 4];
    for (slot, part) in floats.iter_mut().zip(parts) {
        let words = constants.get(part)?;
        *slot = f32::from_bits(*words.first()?);
    }
    Some(floats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_matched_stand_in_reads_the_locations_it_was_given() {
        let (words, entry) = stand_in_pixel([0.1, 0.2, 0.3], &[(1, 4), (2, 2)]).expect("a stand-in");
        assert_eq!(entry, "ps_main");
        assert_eq!(inputs(&words), vec![(1, 4), (2, 2)]);
        assert_eq!(outputs(&words), vec![(0, 4)]);
    }

    #[test]
    fn a_stand_in_paints_a_constant_that_can_be_read_back() {
        let (words, _) = stand_in_pixel([0.5, 0.25, 0.125], &[(1, 4)]).expect("a stand-in");
        let colour = constant_colour(&words).expect("a constant colour");
        assert_eq!(colour, [0.5, 0.25, 0.125, 1.0]);
    }

    #[test]
    fn the_probe_triangle_pairs_with_the_flat_pixel() {
        let (vertex, vertex_entry) = stand_in_vertex().expect("a probe triangle");
        assert_eq!(vertex_entry, "vs_main");
        assert!(inputs(&vertex).is_empty());
        // The same triangle declaring the interface a guessed pipeline provides: the locations and
        // the component counts are the pipeline's, so the module can be bound into it. Without
        // this the first `VICTORY_DEBUG_VS_TRI` window measured `unpiped=3` and drew nothing.
        let (declaring, _) =
            stand_in_vertex_with(&[(2, 3), (3, 4), (4, 2)], &[(0, 4), (1, 4)]).expect("a declared triangle");
        assert_eq!(inputs(&declaring), vec![(2, 3), (3, 4), (4, 2)]);
        // And it writes every varying the fragment stage reads, or the pipeline is refused with
        // `VkResult -13`: a fragment input no vertex output writes is not a pipeline.
        assert_eq!(outputs(&declaring), vec![(0, 4), (1, 4)]);
        let (pixel, _) = stand_in_pixel([1.0, 0.0, 1.0], &outputs(&vertex)).expect("a pixel");
        // The probe's two stages share one interface with nothing in it but the position.
        assert!(inputs(&pixel).is_empty());
        assert_eq!(outputs(&pixel), vec![(0, 4)]);
        assert_eq!(constant_colour(&pixel), Some([1.0, 0.0, 1.0, 1.0]));
    }

    #[test]
    fn a_blit_stand_in_reads_the_picture_at_the_uv_it_was_given() {
        let (words, entry) =
            stand_in_blit(2, (0, 0), &[(1, 4), (2, 2)]).expect("a blit stand-in");
        assert_eq!(entry, "ps_main");
        assert_eq!(inputs(&words), vec![(2, 2)]);
        assert_eq!(outputs(&words), vec![(0, 4)]);
        assert_eq!(constant_colour(&words), None);
        // The pipeline layout is built from this reflection, so the sampled slot the
        // host fills has to be in it.
        let module = super::super::reflect::module(&words).expect("a module");
        assert_eq!(module.bindings.len(), 1);
        assert_eq!((module.bindings[0].set, module.bindings[0].binding), (0, 0));
    }

    #[test]
    fn a_blit_stand_in_needs_a_uv_and_a_bound_image() {
        assert!(stand_in_blit(2, (0, 0), &[(1, 4)]).is_none());
    }

    #[test]
    fn a_stand_in_fetches_no_texels() {
        let (words, _) = stand_in_pixel([0.5, 0.25, 0.125], &[(1, 4)]).expect("a stand-in");
        assert_eq!(texel_fetch(&words, 0, 0), None);
    }

    #[test]
    fn a_stand_in_with_no_varyings_still_assembles() {
        let (words, _) = stand_in_pixel([0.4, 0.5, 0.6], &[]).expect("a stand-in");
        assert!(inputs(&words).is_empty());
        assert_eq!(outputs(&words), vec![(0, 4)]);
    }

    #[test]
    fn the_pixel_vertex_control_reads_the_vertex_modules_outputs() {
        // The own state's vertex module declares no input attribute and writes TEXCOORD at location 1; the
        // fragment reads location 1. The control must build for that interface, not refuse it as missing.
        let (words, entry) = stand_in_pixel_vertex(3840.0, 2160.0, &[], &[(1, 4)], &[(1, 4)])
            .expect("the control refused a varying the vertex module writes");
        assert_eq!(entry, "vs_main");
        assert_eq!(inputs(&words), vec![(0, 4), (1, 4)]);
        assert_eq!(outputs(&words), vec![(1, 4)]);
        let refused = stand_in_pixel_vertex(3840.0, 2160.0, &[], &[], &[(1, 4)]);
        assert!(refused.is_err(), "a varying neither declared nor written must still be refused");
    }
}

#[cfg(test)]
mod texel_offline {
    #[test]
    fn real_vertex_fetch() {
        for (name, set, binding) in [
            ("I:/tmp/modules/vertex-0000007edd9ea000.spv", 1u32, 0u32),
            ("I:/tmp/modules/vertex-0000006a928af000.spv", 0, 0),
        ] {
            let Ok(bytes) = std::fs::read(name) else { continue };
            let words: Vec<u32> = bytes.chunks_exact(4).map(|q| u32::from_le_bytes(q.try_into().unwrap())).collect();
            println!("{name} ({set}:{binding}) => {:?}", super::texel_fetch(&words, set, binding));
        }
    }
}
