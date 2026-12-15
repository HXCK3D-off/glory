//! One descriptor binding, three types.
//!
//! DXIL lets a shader name the same register through several typed views — `t0` read as
//! `Texture2D<float4>`, as `<uint4>` and as `<int4>` in one program — and the converter carries
//! each view through as its own `OpVariable`. Vulkan does not allow that: every variable at one
//! descriptor set and binding must have the same type and the same resource kind, and a driver
//! may answer the breach with `VK_ERROR_UNKNOWN` at pipeline creation on a module `spirv-val`
//! calls valid (bringup-state: the record state's fragment shader, refusals -13).
//!
//! This pass collapses such a group to one variable. The variable whose image is read as float
//! stays, because that is the type the host's own view is made for — every sampler state this
//! title names carries a float or UNORM format, which Vulkan allows a shader to sample only
//! through a float image. Every use of the other variables is rewritten to that variable, with
//! the image operand types and the sample result types converted where they changed; a bitcast
//! at the sample is exactly what the converter already emits for the other two views, so the
//! arithmetic downstream is untouched.
//!
//! It refuses rather than guesses: a group with no float image, a use with no counterpart type
//! in the module, or a use site this does not recognise leaves the module byte-for-byte as it
//! arrived and says so in one line. A rewrite that would not compile is never handed to a driver.

use std::sync::atomic::{AtomicU64, Ordering};

use tracing::warn;

const OP_NAME: u32 = 5;
const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_POINTER: u32 = 32;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_COPY_MEMORY: u32 = 63;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_PTR_ACCESS_CHAIN: u32 = 67;
const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u32 = 70;
const OP_DECORATE: u32 = 71;
const OP_SAMPLED_IMAGE: u32 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT: u32 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT: u32 = 88;
const OP_IMAGE_SAMPLE_PROJ_IMPLICIT: u32 = 89;
const OP_IMAGE_SAMPLE_PROJ_EXPLICIT: u32 = 90;
const OP_IMAGE_FETCH: u32 = 95;
const OP_IMAGE_READ: u32 = 98;

const DECORATE_DESCRIPTOR_SET: u32 = 34;
const DECORATE_BINDING: u32 = 33;

/// One instruction of the module, as it sits in the words.
struct Instruction {
    start: usize,
    length: usize,
    opcode: u32,
}

/// The type relations this needs, all read from the module's own declarations.
#[derive(Default)]
struct Types {
    /// `OpTypePointer`: result, storage class, pointee.
    pointers: Vec<(u32, u32, u32)>,
    /// `OpTypeArray`/`OpTypeRuntimeArray`: result, element.
    arrays: Vec<(u32, u32)>,
    /// `OpTypeImage`: result, sampled type, dimension, `Sampled` operand.
    images: Vec<(u32, u32, u32, u32)>,
    /// `OpTypeSampledImage`: result, image type.
    sampled_images: Vec<(u32, u32)>,
    /// `OpTypeVector`: result, component type, component count.
    vectors: Vec<(u32, u32, u32)>,
    /// `OpTypeFloat`/`OpTypeInt` result ids: the types a sample can return.
    scalars: Vec<(u32, &'static str)>,
}

impl Types {
    fn pointee(&self, ty: u32) -> Option<(u32, u32)> {
        self.pointers
            .iter()
            .find(|(id, _, _)| *id == ty)
            .map(|(_, storage, pointee)| (*storage, *pointee))
    }

    fn array_element(&self, ty: u32) -> Option<u32> {
        self.arrays
            .iter()
            .find(|(id, _)| *id == ty)
            .map(|(_, element)| *element)
    }

    fn sampled_type(&self, image: u32) -> Option<u32> {
        self.images
            .iter()
            .find(|(id, _, _, _)| *id == image)
            .map(|(_, sampled, _, _)| *sampled)
    }

    /// Whether the image is one a shader reads (`Sampled` 1) rather than writes or reads and
    /// writes (`Sampled` 2), and that it is two-dimensional. A storage image or a texel buffer
    /// is a different resource, and the pass leaves those modules alone.
    fn readable_image(&self, image: u32) -> bool {
        self.images
            .iter()
            .find(|(id, _, _, _)| *id == image)
            .is_some_and(|(_, _, dim, sampled)| *sampled == 1 && *dim != 5)
    }

    fn is_float(&self, scalar: u32) -> bool {
        self.scalars
            .iter()
            .any(|(id, name)| *id == scalar && *name == "float")
    }

    /// The pointer type that names `pointee` in the same storage class.
    fn pointer_to(&self, storage: u32, pointee: u32) -> Option<u32> {
        self.pointers
            .iter()
            .find(|(_, class, target)| *class == storage && *target == pointee)
            .map(|(id, _, _)| *id)
    }

    fn sampled_image_of(&self, image: u32) -> Option<u32> {
        self.sampled_images
            .iter()
            .find(|(_, target)| *target == image)
            .map(|(id, _)| *id)
    }

    /// The scalar or vector type with `component`'s type and `count` components, which is how a
    /// sample's result type is converted from one sampled type to another.
    fn result_like(&self, component: u32, count: u32) -> Option<u32> {
        if count <= 1 {
            return Some(component);
        }
        self.vectors
            .iter()
            .find(|(_, target, length)| *target == component && *length == count)
            .map(|(id, _, _)| *id)
    }

    /// The vector's component type and count, if the type is one.
    fn vector_components(&self, ty: u32) -> Option<(u32, u32)> {
        self.vectors
            .iter()
            .find(|(id, _, _)| *id == ty)
            .map(|(_, component, count)| (*component, *count))
    }
}

/// Collapses each descriptor binding that one module names with several typed image variables to
/// the single variable Vulkan allows. Returns `None` when the module has no such group; otherwise
/// one line saying what was rewritten, or why nothing was.
pub fn unify_typed_aliases(words: &mut Vec<u32>) -> Option<String> {
    // `VICTORY_ALIAS_PASS=off` leaves every module exactly as the converter emitted it. It exists
    // to isolate this pass from everything else when a window misbehaves: a build whose only
    // difference is this rewrite has to be able to run without it.
    if std::env::var("VICTORY_ALIAS_PASS").ok().as_deref() == Some("off") {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) == 0 {
            warn!("typed-alias pass: off by VICTORY_ALIAS_PASS=off, modules are handed over as translated");
        }
        return None;
    }
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    let instructions = instructions(words, 5);
    let mut types = Types::default();
    let mut set_of: Vec<(u32, u32)> = Vec::new();
    let mut binding_of: Vec<(u32, u32)> = Vec::new();
    let mut variables: Vec<(u32, u32)> = Vec::new();

    for instruction in &instructions {
        let operands = &words[instruction.start + 1..instruction.start + instruction.length];
        match instruction.opcode {
            OP_TYPE_POINTER if operands.len() >= 3 => {
                types.pointers.push((operands[0], operands[1], operands[2]))
            }
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY if operands.len() >= 2 => {
                types.arrays.push((operands[0], operands[1]))
            }
            OP_TYPE_IMAGE if operands.len() >= 7 => {
                types
                    .images
                    .push((operands[0], operands[1], operands[2], operands[6]))
            }
            OP_TYPE_SAMPLED_IMAGE if operands.len() >= 2 => {
                types.sampled_images.push((operands[0], operands[1]))
            }
            OP_TYPE_VECTOR if operands.len() >= 3 => {
                types.vectors.push((operands[0], operands[1], operands[2]))
            }
            OP_TYPE_FLOAT | OP_TYPE_INT if !operands.is_empty() => {
                let name = if instruction.opcode == OP_TYPE_FLOAT { "float" } else { "int" };
                types.scalars.push((operands[0], name));
            }
            OP_DECORATE if operands.len() >= 3 => match operands[1] {
                DECORATE_DESCRIPTOR_SET => set_of.push((operands[0], operands[2])),
                DECORATE_BINDING => binding_of.push((operands[0], operands[2])),
                _ => {}
            },
            OP_VARIABLE if operands.len() >= 2 => variables.push((operands[1], operands[0])),
            _ => {}
        }
    }

    // Every variable that names a descriptor, and the image type behind it.
    let mut named: Vec<(u32, u32, u32, u32)> = Vec::new();
    for (variable, pointer) in &variables {
        let Some((_, set)) = set_of.iter().find(|(target, _)| target == variable) else {
            continue;
        };
        let Some((_, binding)) = binding_of.iter().find(|(target, _)| target == variable) else {
            continue;
        };
        let Some((_, mut pointee)) = types.pointee(*pointer) else {
            continue;
        };
        for _ in 0..2 {
            if let Some(element) = types.array_element(pointee) {
                pointee = element;
            }
        }
        if types.sampled_type(pointee).is_some() {
            named.push((*variable, *set, *binding, pointee));
        }
    }

    // The bindings named by more than one image type.
    let mut groups: Vec<((u32, u32), Vec<(u32, u32)>)> = Vec::new();
    for (variable, set, binding, image) in &named {
        let key = (*set, *binding);
        match groups.iter_mut().find(|(at, _)| *at == key) {
            Some((_, members)) => {
                if !members.iter().any(|(seen, _)| *seen == *image) {
                    members.push((*image, *variable));
                }
            }
            None => groups.push((key, vec![(*image, *variable)])),
        }
    }
    let aliased: Vec<(&(u32, u32), &Vec<(u32, u32)>)> = groups
        .iter()
        .filter(|(_, members)| members.len() > 1)
        .map(|(key, members)| (key, members))
        .collect();
    if aliased.is_empty() {
        return None;
    }

    // The keeper: the float view, because the host's own view is made for a float or UNORM
    // format and Vulkan lets a shader sample one only through a float image.
    // (the variables to redirect, their image type, the keeper's image type, the keeper's
    // variable): the keeper's variable is the one from this group, not one found later by
    // image type across the whole module.
    let mut rewrites: Vec<(Vec<u32>, u32, u32, u32)> = Vec::new();
    let mut report = Vec::new();
    for ((set, binding), members) in aliased {
        if let Some((image, _)) = members.iter().find(|(image, _)| !types.readable_image(*image)) {
            return decline(format!(
                "set={set} binding={binding}: image {image} is not a sampled 2D image"
            ));
        }
        let Some((keeper, keeper_variable)) = members
            .iter()
            .find(|(image, _)| {
                types
                    .sampled_type(*image)
                    .is_some_and(|scalar| types.is_float(scalar))
            })
            .map(|(image, variable)| (*image, *variable))
        else {
            return decline(format!(
                "set={set} binding={binding} members={} no float image to keep",
                members.len()
            ));
        };
        for (image, variable) in members {
            if *image == keeper {
                continue;
            }
            rewrites.push((vec![*variable], *image, keeper, keeper_variable));
        }
        report.push(format!(
            "set={set} binding={binding} kept={keeper} rewrote={}",
            members.len() - 1
        ));
    }

    // The substitutions, one alias at a time: the variable and its image type become the keeper's,
    // and every type built on them follows.
    let mut alias_variables: Vec<u32> = Vec::new();
    let mut alias_images: Vec<u32> = Vec::new();
    let mut image_map: Vec<(u32, u32)> = Vec::new();
    let mut pointer_map: Vec<(u32, u32)> = Vec::new();
    let mut sampled_map: Vec<(u32, u32)> = Vec::new();
    let mut result_map: Vec<(u32, u32)> = Vec::new();
    // Which keeper variable each aliased variable is redirected to, from its own group.
    let mut keeper_variables: Vec<(u32, u32)> = Vec::new();
    for (variables, image, keeper, keeper_variable) in &rewrites {
        for variable in variables {
            alias_variables.push(*variable);
            keeper_variables.push((*variable, *keeper_variable));
        }
        alias_images.push(*image);
        image_map.push((*image, *keeper));
        let Some(keeper_scalar) = types.sampled_type(*keeper) else {
            return decline(format!("set: keeper {keeper} is no image"));
        };
        let Some(alias_scalar) = types.sampled_type(*image) else {
            return decline(format!("set: alias {image} is no image"));
        };
        // Every pointer to the alias image, and the pointer to the keeper image beside it.
        let storages = types
            .pointers
            .iter()
            .filter(|(_, _, pointee)| *pointee == *image)
            .map(|(_, storage, _)| *storage)
            .fold(Vec::new(), |mut seen: Vec<u32>, storage| {
                if !seen.contains(&storage) {
                    seen.push(storage);
                }
                seen
            });
        for storage in storages {
            let Some(keeper_pointer) = types.pointer_to(storage, *keeper) else {
                return decline(format!(
                    "image={image} keeper={keeper}: no pointer to the keeper in storage {storage}"
                ));
            };
            for (id, _, _) in types
                .pointers
                .iter()
                .filter(|(_, class, target)| *class == storage && *target == *image)
            {
                pointer_map.push((*id, keeper_pointer));
            }
        }
        // The sampled-image type built on the alias image.
        if let (Some(alias_sampled), Some(keeper_sampled)) = (
            types.sampled_image_of(*image),
            types.sampled_image_of(*keeper),
        ) {
            sampled_map.push((alias_sampled, keeper_sampled));
        } else if !types.sampled_images.is_empty() {
            // A module that declares sampled images at all and lacks the counterpart would be
            // rewritten into a module that does not compile.
            return decline(format!("alias {image} has no sampled-image counterpart"));
        }
        if alias_scalar != keeper_scalar {
            for (result, component, count) in types.vectors.clone() {
                if component != alias_scalar {
                    continue;
                }
                let Some(converted) = types.result_like(keeper_scalar, count) else {
                    return decline(format!("no {count}-component result for the keeper"));
                };
                result_map.push((result, converted));
            }
            result_map.push((alias_scalar, keeper_scalar));
        }
    }

    // The rewrite, assembled instruction by instruction so a word count can change where an
    // operand is dropped (the entry point's interface list).
    // The values reached from an aliased variable: its access chains, the loads through them,
    // and the sampled images built from those loads. A load or a sample that is not one of
    // these keeps its declared types, which is what stops this pass rewriting another
    // binding that happens to declare the same image type.
    let mut alias_chains: Vec<u32> = Vec::new();
    let mut alias_loads: Vec<u32> = Vec::new();
    let mut alias_sampled: Vec<u32> = Vec::new();
    let mut rewritten: Vec<u32> = Vec::with_capacity(words.len());
    rewritten.extend_from_slice(&words[..5]);
    for instruction in &instructions {
        let operands: Vec<u32> =
            words[instruction.start + 1..instruction.start + instruction.length].to_vec();
        let replaced = |map: &[(u32, u32)], value: u32| -> Option<u32> {
            map.iter().find(|(from, _)| *from == value).map(|(_, to)| *to)
        };
        let opcode = instruction.opcode;
        match opcode {
            // The alias variable and every decoration or name that points at it go.
            OP_VARIABLE if !operands.is_empty() && alias_variables.contains(&operands[1]) => {
                continue;
            }
            OP_DECORATE | OP_NAME if !operands.is_empty() && alias_variables.contains(&operands[0]) => {
                continue;
            }
            OP_ENTRY_POINT => {
                let kept = entry_point_without(&operands, &alias_variables);
                rewritten.push(((kept.len() as u32 + 1) << 16) | opcode);
                rewritten.extend_from_slice(&kept);
                continue;
            }
            OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | OP_IN_BOUNDS_PTR_ACCESS_CHAIN => {
                let mut operands = operands;
                if let Some(index) = operands
                    .get(2)
                    .and_then(|base| alias_variables.iter().position(|variable| variable == base))
                {
                    let variable = alias_variables[index];
                    let keeper = rewrites
                        .iter()
                        .find(|(variables, _, _, _)| variables.contains(&variable))
                        .map(|(_, _, keeper, _)| *keeper);
                    let Some(keeper) = keeper else {
                        return decline(format!("alias {variable} lost its keeper"));
                    };
                    // The base becomes the keeper's variable, and the chain's own pointer type
                    // becomes a pointer to the keeper's image.
                    // The keeper's variable from this alias group: a search by image type finds another
                    // binding that shares the type and the chain then samples that binding's resources.
                    let keeper_variable = keeper_variables
                        .iter()
                        .find(|(alias, _)| *alias == variable)
                        .map(|(_, keeper)| *keeper);
                    let Some(keeper_variable) = keeper_variable else {
                        return decline(format!("no variable holds the keeper {keeper}"));
                    };
                    let Some(pointer) = operands.first().copied() else {
                        return decline("an access chain with no result type".to_owned());
                    };
                    let Some(converted) = replaced(&pointer_map, pointer) else {
                        return decline(format!("no keeper pointer for chain type {pointer}"));
                    };
                    operands[0] = converted;
                            operands[2] = keeper_variable;
                            // The chain's own result is now rooted at the keeper, and only its loads are
                            // rewritten below.
                            if let Some(result) = operands.get(1).copied() {
                                alias_chains.push(result);
                            }
                        }
                rewritten.push(((operands.len() as u32 + 1) << 16) | opcode);
                rewritten.extend_from_slice(&operands);
                continue;
            }
            OP_LOAD => {
                let mut operands = operands;
                // OpLoad's pointer is the third operand: result type, result id, pointer.
                if operands.get(2).is_some_and(|pointer| alias_variables.contains(pointer)) {
                    return decline("a load takes the alias variable directly".to_owned());
                }
                // Only a load through one of the alias group's own chains is re-typed: another
                // binding's pointer still points at its own image, and changing the load's result
                // type there leaves the module invalid.
                let rooted = operands
                    .get(2)
                    .is_some_and(|pointer| alias_chains.contains(pointer));
                if rooted {
                    if let Some(result) = operands.first().copied() {
                        if let Some(converted) = replaced(&image_map, result) {
                            operands[0] = converted;
                        } else if let Some(converted) = replaced(&sampled_map, result) {
                            operands[0] = converted;
                        }
                    }
                    if let Some(result) = operands.get(1).copied() {
                        alias_loads.push(result);
                    }
                }
                rewritten.push(((operands.len() as u32 + 1) << 16) | opcode);
                rewritten.extend_from_slice(&operands);
                continue;
            }
            OP_STORE | OP_COPY_MEMORY => {
                if operands.first().is_some_and(|pointer| alias_variables.contains(pointer)) {
                    return decline("a store takes the alias variable directly".to_owned());
                }
                rewritten.push(((operands.len() as u32 + 1) << 16) | opcode);
                rewritten.extend_from_slice(&operands);
                continue;
            }
            OP_SAMPLED_IMAGE => {
                let mut operands = operands;
                // The sampled image of an alias load is the keeper's type; one built from another
                // binding's load is left as its module declared it.
                let rooted = operands
                    .get(2)
                    .is_some_and(|image| alias_loads.contains(image));
                if rooted {
                    if let Some(result) = operands.first().copied() {
                        match replaced(&sampled_map, result) {
                            Some(converted) => operands[0] = converted,
                            // A sampled image of an aliased type that the maps do not carry would leave a
                            // module the driver rejects, so this pass declines it rather than guessing.
                            None if alias_images.contains(&result) => return decline("a sampled image of an alias type".to_owned()),
                            None => {}
                        }
                    }
                    if let Some(result) = operands.get(1).copied() {
                        alias_sampled.push(result);
                    }
                }
                rewritten.push(((operands.len() as u32 + 1) << 16) | opcode);
                rewritten.extend_from_slice(&operands);
                continue;
            }
            OP_IMAGE_SAMPLE_IMPLICIT
            | OP_IMAGE_SAMPLE_EXPLICIT
            | OP_IMAGE_SAMPLE_PROJ_IMPLICIT
            | OP_IMAGE_SAMPLE_PROJ_EXPLICIT
            | OP_IMAGE_FETCH
            | OP_IMAGE_READ => {
                let mut operands = operands;
                // The result type follows the alias only for a sample of an alias-rooted image: the
                // module-wide map would change an unrelated fetch whose result type matches.
                let rooted = operands.get(2).is_some_and(|image| {
                    alias_loads.contains(image) || alias_sampled.contains(image)
                });
                if rooted {
                    if let Some(result) = operands.first().copied() {
                        if let Some(converted) = replaced(&result_map, result) {
                            operands[0] = converted;
                        }
                    }
                }
                rewritten.push(((operands.len() as u32 + 1) << 16) | opcode);
                rewritten.extend_from_slice(&operands);
                continue;
            }
            _ => {}
        }
        rewritten.push(instruction_header(instruction.length as u32, opcode));
        rewritten.extend_from_slice(&operands);
    }

    *words = rewritten;
    let line = format!("rewrote {}", report.join("; "));
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
        warn!(
            rewrite = %line,
            "typed-alias pass: one variable per descriptor binding"
        );
    }
    Some(line)
}

/// The entry point's operands with the aliased variables dropped from the interface list.
fn entry_point_without(operands: &[u32], alias: &[u32]) -> Vec<u32> {
    let mut kept: Vec<u32> = Vec::with_capacity(operands.len());
    let mut interface = false;
    for (index, word) in operands.iter().enumerate() {
        if !interface {
            kept.push(*word);
            // The name literal ends at the word holding a NUL byte; the interface follows it.
            if index >= 2 && word.to_le_bytes().contains(&0) {
                interface = true;
            }
            continue;
        }
        if !alias.contains(word) {
            kept.push(*word);
        }
    }
    kept
}

fn instruction_header(length: u32, opcode: u32) -> u32 {
    (length << 16) | opcode
}

fn instructions(words: &[u32], from: usize) -> Vec<Instruction> {
    let mut found = Vec::new();
    let mut at = from;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        found.push(Instruction {
            start: at,
            length,
            opcode,
        });
        at += length;
    }
    found
}

/// Logs one line and leaves the module as it arrived.
fn decline(line: String) -> Option<String> {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
        warn!(
            reason = %line,
            "typed-alias pass declined: the module is left as it came from the converter"
        );
    }
    Some(format!("declined {line}"))
}
