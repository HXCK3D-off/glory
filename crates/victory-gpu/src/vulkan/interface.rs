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
    varyings(words, STORAGE_OUTPUT)
}

/// The user varyings a module reads, as `(location, components)`, ascending by
/// location. Empty means the module declares no input at all, which a state
/// whose layout declares attributes cannot be paired with.
pub fn inputs(words: &[u32]) -> Vec<(u32, u32)> {
    varyings(words, STORAGE_INPUT)
}

fn varyings(words: &[u32], storage: u32) -> Vec<(u32, u32)> {
    if words.len() < HEADER || words[0] != 0x0723_0203 {
        return Vec::new();
    }
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    let mut vectors: HashMap<u32, u32> = HashMap::new();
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
    let mut found: Vec<(u32, u32)> = Vec::new();
    for (id, pointer) in variables {
        let Some(&pointee) = pointers.get(&pointer) else {
            continue;
        };
        match (locations.get(&id), structs.get(&pointee)) {
            // One variable per varying, as a translated module declares them.
            (Some(&location), _) => found.push((location, components(pointee))),
            // One variable naming a struct whose members carry the locations.
            (None, Some(field)) => {
                for (index, &ty) in field.iter().enumerate() {
                    if let Some(&location) = members.get(&(pointee, index as u32)) {
                        found.push((location, components(ty)));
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
    let source = r#"
struct VertexOutput {
  @builtin(position) position: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
  let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
  var out: VertexOutput;
  out.position = vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
  return out;
}
"#;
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
            OP_IMAGE_FETCH | OP_IMAGE_READ if operands.len() >= 3 => {
                fetches.push((operands[0], operands[2]));
            }
            _ => {}
        }
        at += length;
    }
    for (result_type, mut image) in fetches {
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
        let components = vectors.get(&result_type).copied().unwrap_or(1);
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
            OP_IMAGE_FETCH | OP_IMAGE_READ if operands.len() >= 3 => {
                fetches.push(operands[2]);
            }
            _ => {}
        }
        at += length;
    }
    if fetches.is_empty() {
        return "no-load: this module never fetches or reads an image";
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
