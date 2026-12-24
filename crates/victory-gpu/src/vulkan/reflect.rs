//! What a translated module needs bound.
//!
//! The title's shaders arrive as DXIL and leave `victory-dxil` as SPIR-V, and
//! the bindings in that module are the only description of the descriptor sets,
//! layouts and push constants a draw needs. This module reads them back out:
//! variable, then pointer, then the type behind it, with the `DescriptorSet`
//! and `Binding` decorations on the variable itself.
//!
//! It is the front half of the descriptor layer; the back half turns a
//! [`Binding`] list into a `VkDescriptorSetLayout`. Both exist so a shader the
//! title ships works without anyone writing its bindings out by hand, which is
//! the difference between one demo pipeline and a backend.

/// What a binding is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A constant buffer.
    UniformBuffer,
    /// A structured or typed buffer the shader writes.
    StorageBuffer,
    /// An image the shader samples.
    SampledImage,
    /// A sampler on its own.
    Sampler,
    /// A buffer the shader reads as texels, which is what a `Buffer` SRV
    /// becomes: a vertex stage fetching its vertices, or any shader reading a
    /// typed buffer.
    SampledTexelBuffer,
    /// A buffer the shader writes as texels.
    StorageTexelBuffer,
    /// An image and its sampler in one binding, which is what DXIL's `t#` and
    /// `s#` pairs become by default.
    CombinedImageSampler,
    /// An image the shader reads and writes.
    StorageImage,
}

impl Kind {
    /// The Vulkan descriptor type for this kind.
    pub fn descriptor_type(self) -> ash::vk::DescriptorType {
        use ash::vk::DescriptorType;
        match self {
            Kind::UniformBuffer => DescriptorType::UNIFORM_BUFFER,
            Kind::StorageBuffer => DescriptorType::STORAGE_BUFFER,
            Kind::SampledImage => DescriptorType::SAMPLED_IMAGE,
            Kind::Sampler => DescriptorType::SAMPLER,
            Kind::SampledTexelBuffer => DescriptorType::UNIFORM_TEXEL_BUFFER,
            Kind::StorageTexelBuffer => DescriptorType::STORAGE_TEXEL_BUFFER,
            Kind::CombinedImageSampler => DescriptorType::COMBINED_IMAGE_SAMPLER,
            Kind::StorageImage => DescriptorType::STORAGE_IMAGE,
        }
    }
}

/// How many descriptors an unbounded array reserves, since a layout has to
/// name a number. A title's descriptor heap is a runtime array with no length
/// in the module at all, and a phone cannot reserve a million descriptors, so
/// the layout reserves this many and the writer fills them.
///
/// A partially bound set may leave a reserved slot unwritten, so a small
/// reserve only costs indices the shader generates past it. Two such bindings
/// at 64 apiece is 128 sampled images and 128 samplers in one stage, which is
/// over the per-stage limits on this phone and is a candidate for the driver's
/// `VK_ERROR_UNKNOWN` on the record states' pipelines; 8 keeps the layout
/// inside them while the writer is being brought up.
pub const UNBOUNDED_CAP: u32 = 8;

/// The set and binding the bindless heap's runtime array is bound at, which is
/// where `victory-dxil`'s remapper puts a global-heap reference
/// (`bindless::HEAP_SET` and `bindless::HEAP_BINDING` there; the two crates do
/// not depend on each other, so the numbers are named twice and the tests on
/// both sides pin them).
pub const HEAP_SET: u32 = 2;
/// The resource heap, split by descriptor type. A Vulkan descriptor array holds one type and a
/// D3D12 heap holds whatever type each range declared, so one array cannot express it: every
/// global-heap reference used to map to one binding, and the layout could only give that slot the
/// first type it saw. The state that writes the frame declares its vertex fetch stream as a texel
/// buffer and its UI atlas as a sampled image, both through the heap, so the atlas was never bound.
///
/// These are `victory_dxil::bindless::HEAP_*`, named again because the two crates do not depend on
/// each other; the tests on both sides pin them.
pub const HEAP_CONSTANTS: u32 = 0;
pub const HEAP_SAMPLERS: u32 = 1;
pub const HEAP_IMAGES: u32 = 2;
pub const HEAP_BUFFERS: u32 = 3;
pub const HEAP_TEXELS: u32 = 4;
/// The binding of the resource heap's constant buffers, which is the one every module that reads
/// the heap declares today.
pub const HEAP_BINDING: u32 = HEAP_CONSTANTS;
/// Every binding the heap occupies, in the order the host binds them.
pub const HEAP_BINDINGS: [u32; 5] = [
    HEAP_CONSTANTS,
    HEAP_SAMPLERS,
    HEAP_IMAGES,
    HEAP_BUFFERS,
    HEAP_TEXELS,
];

/// How many descriptors the heap binding reserves.
///
/// A runtime array with no declared length is a table of the module's own and
/// reserves [`UNBOUNDED_CAP`]. The heap is not that: the shader indexes it with
/// the title's own heap index, which for the state that reads it is 372469, and
/// a layout that names eight entries is a layout the shader indexes past. The
/// frame sets this from the heap the loader reported and the index the state's
/// table sits at, before any layout is built; zero means nothing has said, and
/// the binding falls back to [`UNBOUNDED_CAP`].
static HEAP_CAP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Says how many descriptors the heap binding reserves, for the layouts built
/// from here until the next call. The frame builds one state's layouts at a
/// time on one thread, which is what makes one number enough.
pub fn set_heap_cap(cap: u32) {
    HEAP_CAP.store(cap, std::sync::atomic::Ordering::Relaxed);
}

/// The number [`set_heap_cap`] was last given (0: none).
pub fn heap_cap() -> u32 {
    HEAP_CAP.load(std::sync::atomic::Ordering::Relaxed)
}

/// One resource the module reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub set: u32,
    pub binding: u32,
    pub kind: Kind,
    /// How many descriptors the binding holds: 1 for a plain binding, the
    /// array's declared length for a bounded array, and 0 for a runtime array,
    /// which declares none. [`Binding::reserve`] turns that into the number a
    /// layout can be built with.
    pub count: u32,
    /// The `ImageFormat` the module declares for this binding, straight out of `OpTypeImage`'s eighth operand: 0 for
    /// an image, and a typed-buffer format for a texel buffer. A typed UAV's buffer view has to be made at exactly this
    /// format, so it is carried rather than guessed, and it is printed before anything is bound.
    pub format: u32,
}

impl Binding {
    /// How many descriptors the layout reserves, which is [`UNBOUNDED_CAP`]
    /// when the module declared no length, and the heap's own size when this is
    /// the bindless heap.
    pub fn reserve(self) -> u32 {
        if self.heap() {
            let cap = heap_cap();
            if cap > 0 {
                return cap;
            }
        }
        if self.count == 0 {
            UNBOUNDED_CAP
        } else {
            self.count
        }
    }

    /// Whether this is the bindless heap's runtime array rather than a table of
    /// the module's own: the remapper's set and binding, with no length
    /// declared, which is the shape `dx.op.createHandleFromHeap` leaves behind.
    pub fn heap(self) -> bool {
        self.set == HEAP_SET && HEAP_BINDINGS.contains(&self.binding) && self.count == 0
    }

    /// Whether this binding is an array rather than one descriptor.
    pub fn array(self) -> bool {
        self.count != 1
    }
}

/// A module's interface to the outside world.
#[derive(Default, Debug)]
pub struct Module {
    pub bindings: Vec<Binding>,
    /// The size of the push-constant block the module declares, in bytes.
    pub push_constants: u32,
}

impl Module {
    /// The bindings in `set`, ascending by binding.
    pub fn set(&self, set: u32) -> Vec<Binding> {
        let mut bindings: Vec<Binding> = self
            .bindings
            .iter()
            .copied()
            .filter(|binding| binding.set == set)
            .collect();
        bindings.sort_by_key(|binding| binding.binding);
        bindings
    }

    /// How many sets the module binds.
    pub fn sets(&self) -> u32 {
        self.bindings
            .iter()
            .map(|binding| binding.set + 1)
            .max()
            .unwrap_or(0)
    }

    /// The bindless array in this module, if it declared one: bounded or not.
    pub fn bindless(&self) -> Option<Binding> {
        self.bindings
            .iter()
            .copied()
            .find(|binding| binding.array())
    }
}

// The opcodes this reads, at the numbers the SPIR-V grammar gives them.
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_CONSTANT: u32 = 43;
const OP_TYPE_POINTER: u32 = 32;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;

const DECORATION_BLOCK: u32 = 2;
const DECORATION_BUFFER_BLOCK: u32 = 3;
const DECORATION_BINDING: u32 = 33;
const DECORATION_OFFSET: u32 = 35;
const DECORATION_DESCRIPTOR_SET: u32 = 34;

const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const STORAGE_STORAGE_BUFFER: u32 = 12;

/// The length operand a runtime array has not got. Result ids start at one, so
/// zero is no constant's id and no length either.
const RUNTIME: u32 = 0;

/// `OpTypeImage`'s `Sampled` operand: 1 reads through a sampler, 2 writes.
const SAMPLED_IMAGE_FLAG: u32 = 1;
const STORAGE_IMAGE_FLAG: u32 = 2;

/// `OpTypeImage`'s `Dim` operand for a buffer, which Vulkan binds as a texel
/// buffer rather than an image. A title's vertex stage reads its vertices this
/// way, so the distinction is not academic.
const DIM_BUFFER: u32 = 5;

/// Reads the bindings out of a SPIR-V module.
/// Whether a module reaches memory through physical storage buffers.
///
/// That is a capability (`PhysicalStorageBufferAddresses`) with its own memory
/// model, and a device created without the feature fails the pipeline that
/// declares it with no hint which feature was missing. Nothing this host stages
/// uses it today, so the question is asked of the module rather than assumed.
pub fn uses_physical_storage(words: &[u32]) -> bool {
    const OP_MEMORY_MODEL: u32 = 14;
    const OP_CAPABILITY: u32 = 17;
    const ADDRESSES_PHYSICAL_STORAGE_BUFFER: u32 = 5348;
    const CAPABILITY_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
    const HEADER: usize = 5;

    let mut at = HEADER;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        if opcode == OP_MEMORY_MODEL
            && length >= 3
            && words[at + 1] == ADDRESSES_PHYSICAL_STORAGE_BUFFER
        {
            return true;
        }
        if opcode == OP_CAPABILITY
            && length >= 2
            && words[at + 1] == CAPABILITY_PHYSICAL_STORAGE_BUFFER_ADDRESSES
        {
            return true;
        }
        at += length;
    }
    false
}

/// The execution model of the module's first `OpEntryPoint`, at the number the grammar gives it:
/// 0 is a vertex shader and 4 a fragment shader.
///
/// A stage built from an entry point of the wrong model is refused with no hint which stage was
/// wrong, and the binding scan never looks at the model, so it is asked of the module instead.
/// The workgroup size a compute module declares, from its own `OpExecutionMode LocalSize`.
///
/// A compute pipeline has no other place to state it, and a module without the execution mode
/// is refused by the driver at creation rather than at dispatch -- so reading it here is what
/// lets the dispatch arithmetic say what it will cover.
pub fn local_size(words: &[u32]) -> Option<u32> {
    let mut at = 5;
    while at < words.len() {
        let word = words[at];
        let count = (word >> 16) as usize;
        let opcode = word & 0xffff;
        // OpExecutionMode, mode LocalSize (17), then x, y, z. The word count includes the
        // instruction's own first word: adding one to it walks one instruction past the next.
        if opcode == 16 && words.get(at + 2).copied() == Some(17) {
            return words.get(at + 3).copied();
        }
        at += count;
    }
    None
}

pub fn entry_point_model(words: &[u32]) -> Option<u32> {
    const OP_ENTRY_POINT: u32 = 15;
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        if opcode == OP_ENTRY_POINT && length >= 4 {
            return Some(words[at + 1]);
        }
        at += length;
    }
    None
}

/// The opcode of the `OpType*` instruction that declared `id`, which is what names a type the
/// binding scan could not classify without keeping every type's opcode during the scan.
fn type_opcode(words: &[u32], id: u32) -> Option<u32> {
    const FIRST_TYPE: u32 = 19;
    const LAST_TYPE: u32 = 39;
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        if (FIRST_TYPE..=LAST_TYPE).contains(&opcode) && length >= 2 && words[at + 1] == id {
            return Some(opcode);
        }
        at += length;
    }
    None
}

/// The name of a type opcode, for the one line that says which type a variable was dropped for.
fn type_opcode_name(opcode: u32) -> &'static str {
    match opcode {
        19 => "OpTypeVoid",
        20 => "OpTypeBool",
        21 => "OpTypeInt",
        22 => "OpTypeFloat",
        23 => "OpTypeVector",
        24 => "OpTypeMatrix",
        25 => "OpTypeImage",
        26 => "OpTypeSampler",
        27 => "OpTypeSampledImage",
        28 => "OpTypeArray",
        29 => "OpTypeRuntimeArray",
        30 => "OpTypeStruct",
        31 => "OpTypeOpaque",
        32 => "OpTypePointer",
        33 => "OpTypeFunction",
        39 => "OpTypeForwardPointer",
        _ => "OpType?",
    }
}

pub fn module(words: &[u32]) -> anyhow::Result<Module> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        anyhow::bail!("not a SPIR-V module");
    }

    let mut images: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut samplers = Vec::new();
    let mut sampled_images = Vec::new();
    let mut arrays: Vec<(u32, u32, u32)> = Vec::new();
    let mut constants: Vec<(u32, u32)> = Vec::new();
    let mut structs: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut scalars: Vec<(u32, u32)> = Vec::new();
    let mut vectors: Vec<(u32, u32, u32)> = Vec::new();
    let mut offsets: Vec<(u32, u32, u32)> = Vec::new();
    let mut pointers = Vec::new();
    let mut variables = Vec::new();
    let mut sets = Vec::new();
    let mut slots = Vec::new();
    let mut buffer_blocks = Vec::new();
    let mut blocks = 0usize;
    let mut push_constants = 0u32;

    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        let operands = &words[at + 1..at + length];
        match opcode {
            OP_TYPE_IMAGE if operands.len() >= 7 => {
                // The eighth operand is the `ImageFormat`, and it is the only description of a typed buffer's element
                // type the module carries: 0 says the image has none, which is every texture this title samples.
                images.push((operands[0], operands[6], operands[2], operands.get(7).copied().unwrap_or(0)))
            }
            OP_TYPE_SAMPLER if !operands.is_empty() => samplers.push(operands[0]),
            OP_TYPE_SAMPLED_IMAGE if !operands.is_empty() => sampled_images.push(operands[0]),
            OP_TYPE_INT | OP_TYPE_FLOAT if operands.len() >= 2 => {
                scalars.push((operands[0], operands[1]));
            }
            OP_TYPE_VECTOR if operands.len() >= 3 => {
                vectors.push((operands[0], operands[1], operands[2]));
            }
            OP_TYPE_ARRAY if operands.len() >= 3 => {
                arrays.push((operands[0], operands[1], operands[2]));
            }
            OP_TYPE_RUNTIME_ARRAY if operands.len() >= 2 => {
                arrays.push((operands[0], operands[1], RUNTIME));
            }
            OP_CONSTANT if operands.len() >= 3 => constants.push((operands[1], operands[2])),
            OP_TYPE_STRUCT if !operands.is_empty() => {
                structs.push((operands[0], operands[1..].to_vec()));
            }
            OP_TYPE_POINTER if operands.len() >= 3 => {
                pointers.push((operands[0], operands[1], operands[2]));
            }
            OP_VARIABLE if operands.len() >= 3 => {
                variables.push((operands[1], operands[2], operands[0]))
            }
            OP_DECORATE if operands.len() >= 2 => match operands[1] {
                DECORATION_DESCRIPTOR_SET if operands.len() >= 3 => {
                    sets.push((operands[0], operands[2]));
                }
                DECORATION_BINDING if operands.len() >= 3 => slots.push((operands[0], operands[2])),
                DECORATION_BLOCK => blocks += 1,
                DECORATION_BUFFER_BLOCK => buffer_blocks.push(operands[0]),
                _ => {}
            },
            // `OpMemberDecorate %struct <member> <decoration> <operands...>`:
            // the member index is the second operand and the decoration the
            // third, so a scan that reads the decoration out of the second
            // finds a decoration only for the struct's 35th member.
            OP_MEMBER_DECORATE if operands.len() >= 4 => match operands[2] {
                DECORATION_OFFSET => offsets.push((operands[0], operands[1], operands[3])),
                DECORATION_BUFFER_BLOCK => buffer_blocks.push(operands[0]),
                DECORATION_BLOCK => blocks += 1,
                _ => {}
            },
            OP_MEMBER_DECORATE if operands.len() >= 3 => match operands[2] {
                DECORATION_BUFFER_BLOCK => buffer_blocks.push(operands[0]),
                DECORATION_BLOCK => blocks += 1,
                _ => {}
            },
            _ => {}
        }
        at += length;
    }

    // The type behind a variable's pointer, and how many of it a binding
    // holds. An array is one level deep, which is the depth a title's
    // descriptors actually use.
    let types = Types {
        images: &images,
        samplers: &samplers,
        sampled_images: &sampled_images,
        arrays: &arrays,
        constants: &constants,
        buffer_blocks: &buffer_blocks,
    };

    let mut module = Module::default();
    for (variable, storage, ty) in &variables {
        let Some((_, _, pointee)) = pointers
            .iter()
            .find(|(result, _, _)| result == ty)
            .map(|(result, storage_class, pointee)| (*result, *storage_class, *pointee))
        else {
            continue;
        };

        if *storage == STORAGE_PUSH_CONSTANT {
            // The block's size, from its own member offsets and member sizes:
            // the console's translated modules declare 32 user-data dwords and
            // then a tail (the window base), and a host that guessed one array's
            // length would pass 128 bytes of a 144-byte block and leave the
            // shader reading whatever followed in memory.
            push_constants = Block {
                scalars: &scalars,
                vectors: &vectors,
                arrays: &arrays,
                structs: &structs,
                offsets: &offsets,
                constants: &constants,
            }
            .size(pointee, 0);
            continue;
        }
        if *storage != STORAGE_UNIFORM_CONSTANT
            && *storage != STORAGE_UNIFORM
            && *storage != STORAGE_STORAGE_BUFFER
        {
            continue;
        }
        let Some((kind, count)) = types.classify(*storage, pointee) else {
            // Vulkan requires every descriptor an entry point reaches to be in the pipeline
            // layout and answers a breach with `VK_ERROR_UNKNOWN` -- this title's -13 on valid
            // SPIR-V. A variable this scan drops is one no layout built here can hold, so it is
            // named once per (set, binding, type); silence from this line exonerates the scan,
            // which is itself the answer. A refusal path only: nothing is held while it never
            // fires.
            {
                static DROPPED: std::sync::Mutex<Vec<(u32, u32, u32)>> =
                    std::sync::Mutex::new(Vec::new());
                let set = sets
                    .iter()
                    .find(|(target, _)| target == variable)
                    .map_or(0, |(_, set)| *set);
                let binding = slots
                    .iter()
                    .find(|(target, _)| target == variable)
                    .map_or(0, |(_, slot)| *slot);
                let entry = (set, binding, pointee);
                let fresh = {
                    let mut seen = DROPPED.lock().expect("the dropped-variable budget");
                    if seen.contains(&entry) || seen.len() >= 16 {
                        false
                    } else {
                        seen.push(entry);
                        true
                    }
                };
                if fresh {
                    let named = type_opcode(words, pointee).map(|opcode| {
                        format!("{}({opcode})", type_opcode_name(opcode))
                    });
                    tracing::warn!(
                        set,
                        binding,
                        storage = *storage,
                        pointee,
                        kind = %named.unwrap_or_else(|| "none".to_owned()),
                        "reflect: dropped variable: this scan could not classify it, so the layout omits a descriptor the entry point uses"
                    );
                }
            }
            continue;
        };
        // The format of the image a binding names, found through the same array unwrap the classification did.
        let image_of = |ty: u32| -> u32 {
            let mut ty = ty;
            while let Some((_, element, _)) = types.arrays.iter().find(|(result, _, _)| *result == ty) {
                if *element == ty {
                    break;
                }
                ty = *element;
            }
            types
                .images
                .iter()
                .find(|(result, _, _, _)| *result == ty)
                .map_or(0, |(_, _, _, format)| *format)
        };
        let format = image_of(pointee);
        let set = sets
            .iter()
            .find(|(target, _)| target == variable)
            .map_or(0, |(_, set)| *set);
        let binding = slots
            .iter()
            .find(|(target, _)| target == variable)
            .map_or(0, |(_, slot)| *slot);
        module.bindings.push(Binding {
            set,
            binding,
            kind,
            count,
            format,
        });
    }

    // One slot, one entry: a module that splits an image and its sampler still
    // has one descriptor to bind.
    module
        .bindings
        .sort_by_key(|binding| (binding.set, binding.binding));
    module
        .bindings
        .dedup_by(|a, b| a.set == b.set && a.binding == b.binding);
    let _ = (structs.len(), blocks);
    module.push_constants = push_constants;
    Ok(module)
}

/// The size of a declared type, which is what a push-constant block needs: the
/// members' own offsets and the sizes they name, not a guess from the first
/// array in the module.
struct Block<'a> {
    /// `OpTypeInt`/`OpTypeFloat`: result id and width in bits.
    scalars: &'a [(u32, u32)],
    /// `OpTypeVector`: result id, component type, component count.
    vectors: &'a [(u32, u32, u32)],
    /// `OpTypeArray`/`OpTypeRuntimeArray`: result id, element type, length id.
    arrays: &'a [(u32, u32, u32)],
    /// `OpTypeStruct`: result id and its member type ids.
    structs: &'a [(u32, Vec<u32>)],
    /// `OpMemberDecorate Offset`: structure id, member index, byte offset.
    offsets: &'a [(u32, u32, u32)],
    /// `OpConstant`: result id and value, which is how an array's length is read.
    constants: &'a [(u32, u32)],
}

impl Block<'_> {
    /// The size of `ty` in bytes, or zero for a type the module never declared
    /// and for a cycle (a structure that contains itself by pointer).
    fn size(&self, ty: u32, depth: usize) -> u32 {
        if depth > 8 {
            return 0;
        }
        if let Some((_, width)) = self.scalars.iter().find(|(id, _)| *id == ty) {
            return (*width / 8).max(1);
        }
        if let Some((_, component, count)) = self.vectors.iter().find(|(id, _, _)| *id == ty) {
            return self.size(*component, depth + 1).saturating_mul(*count);
        }
        if let Some((_, element, length)) = self.arrays.iter().find(|(id, _, _)| *id == ty) {
            let length = self
                .constants
                .iter()
                .find(|(id, _)| id == length)
                .map_or(0, |(_, value)| *value);
            return self.size(*element, depth + 1).saturating_mul(length);
        }
        if let Some((_, members)) = self.structs.iter().find(|(id, _)| *id == ty) {
            let mut end = 0;
            for (index, member) in members.iter().enumerate() {
                let offset = self
                    .offsets
                    .iter()
                    .find(|(id, at, _)| *id == ty && *at == index as u32)
                    .map_or(0, |(_, _, offset)| *offset);
                end = end.max(offset + self.size(*member, depth + 1));
            }
            return end;
        }
        0
    }
}

/// The types the scan found, so classification can recurse through arrays.
struct Types<'a> {
    /// Result id, its `Sampled` operand, its `Dim` operand, and its `ImageFormat`.
    images: &'a [(u32, u32, u32, u32)],
    samplers: &'a [u32],
    sampled_images: &'a [u32],
    arrays: &'a [(u32, u32, u32)],
    /// `OpConstant`'s result id and its value, which is how an array's length
    /// operand is read back.
    constants: &'a [(u32, u32)],
    buffer_blocks: &'a [u32],
}

impl Types<'_> {
    /// How many elements an array holds. The operand is the id of a constant
    /// rather than the number itself, and a constant this does not find leaves
    /// the array unbounded, which is what a runtime array is anyway.
    fn length(&self, operand: u32) -> u32 {
        if operand == RUNTIME {
            return 0;
        }
        self.constants
            .iter()
            .find(|(result, _)| *result == operand)
            .map_or(0, |(_, value)| *value)
    }

    fn classify(&self, storage: u32, ty: u32) -> Option<(Kind, u32)> {
        let (kind, count) = self.classify_at(storage, ty)?;
        Some((kind, count))
    }

    /// The same walk, with the declared format of whatever image the binding finally names.
    fn classify_at(&self, storage: u32, ty: u32) -> Option<(Kind, u32)> {
        if let Some((_, element, length)) = self.arrays.iter().find(|(result, _, _)| *result == ty)
        {
            let (kind, _) = self.classify_at(storage, *element)?;
            return Some((kind, self.length(*length)));
        }
        if storage == STORAGE_STORAGE_BUFFER {
            return Some((Kind::StorageBuffer, 1));
        }
        if storage == STORAGE_UNIFORM {
            return Some((Kind::UniformBuffer, 1));
        }
        if self.sampled_images.contains(&ty) {
            return Some((Kind::CombinedImageSampler, 1));
        }
        if self.samplers.contains(&ty) {
            return Some((Kind::Sampler, 1));
        }
        if let Some((_, sampled, dim, _)) = self.images.iter().find(|(result, _, _, _)| *result == ty) {
            return Some((
                match (*sampled, *dim == DIM_BUFFER) {
                    (_, true) if *sampled == STORAGE_IMAGE_FLAG => Kind::StorageTexelBuffer,
                    (_, true) => Kind::SampledTexelBuffer,
                    (STORAGE_IMAGE_FLAG, false) => Kind::StorageImage,
                    (SAMPLED_IMAGE_FLAG, false) => Kind::SampledImage,
                    _ => Kind::CombinedImageSampler,
                },
                1,
            ));
        }
        if self.buffer_blocks.contains(&ty) {
            return Some((Kind::StorageBuffer, 1));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compiles `wgsl` to SPIR-V and reflects it.
    fn reflected(wgsl: &str) -> Module {
        let module = naga::front::wgsl::parse_str(wgsl).expect("the test shader parses");
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            // The descriptions below use whatever the title's own shaders use,
            // bindless sampler arrays included.
            naga::valid::Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY,
        )
        .validate(&module)
        .expect("the test shader validates");
        let words =
            naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
                .expect("the test shader writes as SPIR-V");
        module_of(&words)
    }

    const TEXTURED: &str = r#"
        struct Uniforms { tint: vec4<f32> };
        @group(0) @binding(0) var<uniform> u: Uniforms;
        @group(0) @binding(1) var texture: texture_2d<f32>;
        @group(0) @binding(2) var samp: sampler;

        @fragment
        fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
            return textureSample(texture, samp, uv) * u.tint;
        }
    "#;

    #[test]
    fn a_constant_buffer_is_a_uniform_buffer() {
        let module = reflected(TEXTURED);
        let binding = module.set(0)[0];
        assert_eq!(binding.binding, 0);
        assert_eq!(binding.kind, Kind::UniformBuffer);
        assert_eq!(binding.count, 1);
    }

    #[test]
    fn an_image_and_its_sampler_are_two_bindings() {
        let module = reflected(TEXTURED);
        let bindings = module.set(0);
        assert_eq!(bindings.len(), 3, "{bindings:?}");
        assert_eq!(bindings[1].kind, Kind::SampledImage);
        assert_eq!(bindings[2].kind, Kind::Sampler);
    }

    #[test]
    fn a_bindless_array_reports_its_length() {
        let module = reflected(
            r#"
            enable wgpu_binding_array;
            @group(0) @binding(0) var textures: binding_array<texture_2d<f32>, 16>;
            @group(0) @binding(1) var samp: sampler;

            @fragment
            fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
                return textureSample(textures[3], samp, uv);
            }
            "#,
        );
        let bindless = module.bindless().expect("the array is bindless");
        assert_eq!(bindless.binding, 0);
        assert_eq!(bindless.count, 16);
    }

    #[test]
    fn sets_are_counted_from_what_the_module_binds() {
        let module = reflected(
            r#"
            @group(1) @binding(0) var<uniform> u: vec4<f32>;

            @fragment
            fn fs_main() -> @location(0) vec4<f32> {
                return u;
            }
            "#,
        );
        assert_eq!(module.sets(), 2);
        assert!(module.set(0).is_empty());
        assert_eq!(module.set(1)[0].kind, Kind::UniformBuffer);
    }

    #[test]
    fn a_buffer_image_is_a_texel_buffer() {
        // `naga`'s SPIR-V front end cannot read a buffer-dimension image, so
        // this fixture is written by hand: `%1 = OpTypeInt 32 1`,
        // `%2 = OpTypeImage %1 Buffer ... sampled`,
        // `%3 = OpTypePointer UniformConstant %2`, `%4 = OpVariable %3 ...`
        // decorated set 1 binding 0. It is the shape the title's vertex stage
        // arrives in, and the difference between a texel buffer and an image.
        const OP_CAPABILITY: u32 = 17;
        const OP_MEMORY_MODEL: u32 = 14;
        const OP_TYPE_INT: u32 = 21;
        const fn head(opcode: u32, words: u32) -> u32 {
            (words << 16) | opcode
        }
        let module_words: Vec<u32> = vec![
            0x0723_0203,
            0x0001_0000,
            0,
            20,
            0,
            head(OP_CAPABILITY, 2),
            1,
            head(OP_MEMORY_MODEL, 3),
            0,
            1,
            head(OP_TYPE_INT, 4),
            1,
            32,
            1,
            head(OP_TYPE_IMAGE, 9),
            2,
            1,
            5,
            0,
            0,
            0,
            1,
            0,
            head(32, 4),
            3,
            0,
            2,
            head(59, 4),
            3,
            4,
            0,
            head(71, 4),
            4,
            34,
            1,
            head(71, 4),
            4,
            33,
            0,
        ];
        let module = module_of(&module_words);
        let bindings = module.set(1);
        assert_eq!(bindings.len(), 1, "{bindings:?}");
        assert_eq!(bindings[0].binding, 0);
        assert_eq!(bindings[0].kind, Kind::SampledTexelBuffer);
        assert_eq!(
            bindings[0].kind.descriptor_type(),
            ash::vk::DescriptorType::UNIFORM_TEXEL_BUFFER
        );
    }

    #[test]
    fn an_array_without_a_length_reserves_the_cap() {
        let array = Binding {
            set: 0,
            binding: 0,
            kind: Kind::SampledImage,
            count: 16,
            format: 0,
        };
        assert_eq!(array.reserve(), 16);
        assert!(array.array());
        let unbounded = Binding { count: 0, ..array };
        assert_eq!(unbounded.reserve(), UNBOUNDED_CAP);
        assert!(unbounded.array());
        let single = Binding { count: 1, ..array };
        assert_eq!(single.reserve(), 1);
        assert!(!single.array());
    }

    #[test]
    fn the_heap_reserves_what_the_frame_says_and_not_the_cap() {
        let heap = Binding {
            set: HEAP_SET,
            binding: HEAP_BINDING,
            kind: Kind::UniformBuffer,
            count: 0,
            format: 0,
        };
        assert!(heap.heap());
        // Nothing has said how big the heap is: the cap is the fallback.
        super::set_heap_cap(0);
        assert_eq!(heap.reserve(), UNBOUNDED_CAP);
        super::set_heap_cap(372_470);
        assert_eq!(heap.reserve(), 372_470);
        // Every array the heap occupies is the heap: one per descriptor type, because a Vulkan
        // descriptor array holds one type and the heap holds several.
        for binding in HEAP_BINDINGS {
            assert!(Binding { binding, ..heap }.heap(), "binding {binding} is a heap array");
        }
        // A table of the module's own at another position is not the heap.
        let table = Binding { binding: 5, ..heap };
        assert!(!table.heap());
        assert_eq!(table.reserve(), UNBOUNDED_CAP);
        super::set_heap_cap(0);
    }

    /// The module half of [`super::module`] under a name the tests can call.
    fn module_of(words: &[u32]) -> Module {
        module(words).expect("the compiled module reflects")
    }

    /// The console's translated modules declare their push constant as a
    /// structure of 32 user-data dwords and then a tail at offsets 128..143: 144
    /// bytes. The member offsets are `OpMemberDecorate`'s third operand, and a
    /// scan that reads them out of the second (the member index) sees a block of
    /// one array and passes 128 bytes of 144.
    #[test]
    fn a_push_constant_block_is_as_big_as_its_last_member_ends() {
        const fn head(opcode: u32, words: u32) -> u32 {
            (words << 16) | opcode
        }
        const OP_CAPABILITY: u32 = 17;
        const OP_MEMORY_MODEL: u32 = 14;
        const OP_TYPE_INT: u32 = 21;
        const OP_TYPE_ARRAY: u32 = 28;
        const OP_TYPE_STRUCT: u32 = 30;
        const OP_TYPE_POINTER: u32 = 32;
        const OP_CONSTANT: u32 = 43;
        const OP_VARIABLE: u32 = 59;
        const OP_MEMBER_DECORATE: u32 = 72;
        const OP_OFFSET: u32 = 35;
        const OP_PUSH_CONSTANT: u32 = 9;
        let mut words: Vec<u32> = vec![
            0x0723_0203,
            0x0001_0000,
            0,
            128,
            0,
            head(OP_CAPABILITY, 2),
            1,
            head(OP_MEMORY_MODEL, 3),
            0,
            1,
            // %19 = uint, %20 = 32, %14 = array of 32 uint, %15 = the block
            head(OP_TYPE_INT, 4),
            19,
            32,
            0,
            head(OP_CONSTANT, 4),
            19,
            20,
            32,
            head(OP_TYPE_ARRAY, 4),
            14,
            19,
            20,
            head(OP_TYPE_STRUCT, 7),
            15,
            14,
            19,
            19,
            19,
            19,
        ];
        for (member, offset) in [(0u32, 0u32), (1, 128), (2, 132), (3, 136), (4, 140)] {
            words.extend([head(OP_MEMBER_DECORATE, 5), 15, member, OP_OFFSET, offset]);
        }
        // The pointer a push-constant variable holds, and the variable itself.
        words.extend([head(OP_TYPE_POINTER, 4), 10, OP_PUSH_CONSTANT, 15]);
        words.extend([head(OP_VARIABLE, 4), 10, 97, OP_PUSH_CONSTANT]);

        let module = module_of(&words);
        assert_eq!(module.push_constants, 144);
    }

    /// The size table the scan feeds, member by member.
    #[test]
    fn the_size_table_adds_every_member_up() {
        let scalars = [(1u32, 32u32)];
        let arrays = [(2u32, 1u32, 3u32)];
        let constants = [(3u32, 32u32)];
        let structs = [(4u32, vec![2, 1, 1, 1, 1])];
        let offsets = [(4u32, 0u32, 0u32), (4, 1, 128), (4, 2, 132), (4, 3, 136), (4, 4, 140)];
        let block = Block {
            scalars: &scalars,
            vectors: &[],
            arrays: &arrays,
            structs: &structs,
            offsets: &offsets,
            constants: &constants,
        };
        assert_eq!(block.size(4, 0), 144);
        assert_eq!(block.size(2, 0), 128);
        assert_eq!(block.size(1, 0), 4);
    }

    /// The module a run dumped, reflected with no device at all: `VICTORY_TEST_SPV=<path>` names the
    /// file. The defect this asserts against is a runtime array read as an empty one -- `4654`, the
    /// composite pass, declares its sampled images with no length, `count = 0` is the encoding of
    /// "unbounded", and a binding whose `reserve()` were 0 would have no slot to write at all.
    /// Run against the dump's own md5-checked bytes, so the answer is the title's module and not a
    /// fixture written to agree with the code.
    #[test]
    fn a_runtime_sampled_image_array_reserves_eight() {
        let Some(path) = std::env::var_os("VICTORY_TEST_SPV") else {
            eprintln!("VICTORY_TEST_SPV is unset: no module named, nothing asserted");
            return;
        };
        let bytes = std::fs::read(&path).expect("the module reads");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
            .collect();
        let module = module_of(&words);
        let bindings = module.set(0);
        eprintln!(
            "{path:?} words={} set0={bindings:?}",
            words.len()
        );
        let samples = crate::vulkan::interface::sample_indices(&words);
        eprintln!(
            "samples: {:?}",
            samples
                .iter()
                .map(|sample| (
                    sample.image,
                    sample.image_binding,
                    sample.sampler,
                    sample.sampler_binding,
                    sample.formed.clone(),
                    sample.constant,
                    sample.source.clone()
                ))
                .collect::<Vec<_>>()
        );
        assert!(
            !samples.is_empty(),
            "the module's three samples were not found at all"
        );
        // What the scan does resolve: the image at set 0 binding 0 and the sampler at binding 1, for every
        // sample. What it does not: the index operand itself, whose `formed` is `unknown` on this module —
        // that is the scanner's limit, and `array-index:` prints the word rather than a zero. The assertion
        // is therefore on the bindings, and the index is reported as what it is.
        for sample in &samples {
            assert_eq!(
                sample.image_binding,
                Some(0),
                "a sample's image is not the set-0 binding 0 the reflection records"
            );
            assert_eq!(
                sample.sampler_binding,
                Some(1),
                "a sample's sampler is not the set-0 binding 1 the reflection records"
            );
            eprintln!(
                "sample image={} binding={:?} sampler={} binding={:?} index_formed={} source={}",
                sample.image,
                sample.image_binding,
                sample.sampler,
                sample.sampler_binding,
                sample.formed,
                sample.source
            );
        }
        let images: Vec<&Binding> = bindings
            .iter()
            .filter(|binding| {
                matches!(
                    binding.kind,
                    Kind::CombinedImageSampler | Kind::SampledImage
                )
            })
            .collect();
        eprintln!(
            "sampled images at set 0: {:?}",
            images
                .iter()
                .map(|binding| (
                    binding.binding,
                    binding.kind,
                    binding.count,
                    binding.reserve()
                ))
                .collect::<Vec<_>>()
        );
        assert!(!images.is_empty(), "set 0 declares no sampled image");
        // The sampler beside them: a separate `OpTypeSampler` array with no length, which the fill has to
        // arm at every reserved element or an image slot samples through an undefined sampler.
        let samplers: Vec<&Binding> = bindings
            .iter()
            .filter(|binding| matches!(binding.kind, Kind::Sampler))
            .collect();
        eprintln!(
            "samplers at set 0: {:?}",
            samplers
                .iter()
                .map(|binding| (binding.binding, binding.count, binding.reserve()))
                .collect::<Vec<_>>()
        );
        for sampler in samplers.iter().filter(|binding| binding.count == 0) {
            assert_eq!(
                sampler.reserve(),
                UNBOUNDED_CAP,
                "s0/b{} sampler array reserves {} slot(s)",
                sampler.binding,
                sampler.reserve()
            );
        }
        let unbounded: Vec<&&Binding> = images
            .iter()
            .filter(|binding| binding.count == 0)
            .collect();
        assert!(
            !unbounded.is_empty(),
            "no sampled image at set 0 is a runtime array"
        );
        for binding in unbounded {
            assert_eq!(
                binding.reserve(),
                UNBOUNDED_CAP,
                "s0/b{} reserves {} slot(s)",
                binding.binding,
                binding.reserve()
            );
            assert_ne!(
                binding.reserve(),
                0,
                "s0/b{} reserves nothing, which is the empty array this switch is about",
                binding.binding
            );
        }
    }
}

/// What this device's stages support for subgroup operations, as `VkPhysicalDeviceSubgroupProperties`
/// reported it at device creation: the stage mask and the operation mask, both raw bits.
///
/// Held here because the pipeline that is refused lives in this crate and the creation that asked
/// the device lives in the app: a module can declare a subgroup capability the device does not
/// offer for its stage, and the driver answers that with the same generic error as everything else.
static SUBGROUP_STAGES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static SUBGROUP_OPERATIONS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Records what the device reported. Called once, at device creation.
pub fn set_subgroup(stages: u32, operations: u32) {
    SUBGROUP_STAGES.store(stages, std::sync::atomic::Ordering::Relaxed);
    SUBGROUP_OPERATIONS.store(operations, std::sync::atomic::Ordering::Relaxed);
}

/// The stage mask and the operation mask the device reported.
pub fn subgroup_properties() -> (u32, u32) {
    (
        SUBGROUP_STAGES.load(std::sync::atomic::Ordering::Relaxed),
        SUBGROUP_OPERATIONS.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// The subgroup capabilities a module declares, as the names Vulkan uses for the corresponding
/// `VkSubgroupFeatureFlagBits`, with the bit each one needs.
///
/// SPIR-V's `OpCapability GroupNonUniform*` is the module saying it uses that class of operation;
/// Vulkan requires the stage to support the bit, and nothing so far has compared the two.
pub fn subgroup_needs(words: &[u32]) -> Vec<(&'static str, u32)> {
    const OP_CAPABILITY: u32 = 17;
    const GROUP_CAPABILITIES: [(u32, &str, u32); 8] = [
        (61, "BASIC", 0x1),
        (62, "VOTE", 0x2),
        (63, "ARITHMETIC", 0x4),
        (64, "BALLOT", 0x8),
        (65, "SHUFFLE", 0x10),
        (66, "SHUFFLE_RELATIVE", 0x20),
        (67, "CLUSTERED", 0x40),
        (68, "QUAD", 0x80),
    ];
    let mut needs: Vec<(&'static str, u32)> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        if opcode == OP_CAPABILITY && length >= 2 {
            if let Some((_, name, bit)) = GROUP_CAPABILITIES
                .iter()
                .find(|(capability, _, _)| *capability == words[at + 1])
            {
                if !needs.iter().any(|(seen, _)| seen == name) {
                    needs.push((name, *bit));
                }
            }
        }
        at += length;
    }
    needs
}

/// The stage names a stage mask holds, as the names Vulkan uses.
pub fn stage_names(mask: u32) -> String {
    const STAGES: [(u32, &str); 14] = [
        (0x1, "VERTEX"),
        (0x2, "TESSELLATION_CONTROL"),
        (0x4, "TESSELLATION_EVALUATION"),
        (0x8, "GEOMETRY"),
        (0x10, "FRAGMENT"),
        (0x20, "COMPUTE"),
        (0x40, "RAYGEN"),
        (0x80, "ANY_HIT"),
        (0x100, "CLOSEST_HIT"),
        (0x200, "MISS"),
        (0x400, "INTERSECTION"),
        (0x800, "CALLABLE"),
        (0x1000, "TASK"),
        (0x2000, "MESH"),
    ];
    // A name list alone cannot be checked: a bit this table does not know is dropped silently and
    // then reads exactly like a bit the device did not set. The remainder is printed by value, so
    // the list and the mask beside it can be reconciled without trusting the table.
    let known = STAGES.iter().fold(0u32, |bits, (bit, _)| bits | *bit);
    let mut names: Vec<String> = STAGES
        .iter()
        .filter(|(bit, _)| mask & *bit != 0)
        .map(|(_, name)| (*name).to_owned())
        .collect();
    if mask & !known != 0 {
        names.push(format!("UNKNOWN(0x{:08x})", mask & !known));
    }
    names.join("|")
}

/// The operation names an operation mask holds.
pub fn operation_names(mask: u32) -> String {
    const OPERATIONS: [(u32, &str); 8] = [
        (0x1, "BASIC"),
        (0x2, "VOTE"),
        (0x4, "ARITHMETIC"),
        (0x8, "BALLOT"),
        (0x10, "SHUFFLE"),
        (0x20, "SHUFFLE_RELATIVE"),
        (0x40, "CLUSTERED"),
        (0x80, "QUAD"),
    ];
    let known = OPERATIONS.iter().fold(0u32, |bits, (bit, _)| bits | *bit);
    let mut names: Vec<String> = OPERATIONS
        .iter()
        .filter(|(bit, _)| mask & *bit != 0)
        .map(|(_, name)| (*name).to_owned())
        .collect();
    if mask & !known != 0 {
        names.push(format!("UNKNOWN(0x{:08x})", mask & !known));
    }
    names.join(",")
}

/// Whether a stage may use the subgroup capabilities a module declares, and the numbers it was
/// decided from, as one field string for the caller's line.
///
/// The two rules are Vulkan's own: the stage must be in `supportedStages`, and every operation the
/// module's capabilities name must be in `supportedOperations`.
pub fn subgroup_verdict(stage: u32, words: &[u32]) -> String {
    let (stages, operations) = subgroup_properties();
    let mut needs = subgroup_needs(words);
    // The subgroup built-ins the module uses: every one of them is a BASIC operation, and
    //  in particular is what a per-lane shader reads first. A module
    // can use them without declaring a single  capability, so they are asked
    // for separately rather than assumed from the capability list.
    let builtins = subgroup_builtins(words);
    if !builtins.is_empty() && !needs.iter().any(|(name, _)| *name == "BASIC") {
        needs.push(("BASIC", 0x1));
    }
    if needs.is_empty() {
        return "needs=none".to_owned();
    }
    let names = needs.iter().map(|(name, _)| *name).collect::<Vec<_>>().join(",");
    let required = needs.iter().fold(0u32, |mask, (_, bit)| mask | bit);
    let stage_supported = stages & stage != 0;
    let operations_supported = required & !operations == 0;
    let missing = required & !operations;
    format!(
        "needs={names} builtins={builtins} supported_stages={} supported_ops={} stage_ok={stage_supported} operations_ok={operations_supported} missing={missing:#04x}",
        stage_names(stages),
        operation_names(operations)
    )
}

/// The subgroup built-ins a module declares, by the names Vulkan uses.
///
/// `OpDecorate %id BuiltIn <value>`: 36 SubgroupSize, 38 NumSubgroups, 40 SubgroupId,
/// 41 SubgroupLocalInvocationId. A shader can read any of them without declaring a single
/// group-operation capability, so they are not visible in the capability scan.
pub fn subgroup_builtins(words: &[u32]) -> String {
    const OP_DECORATE: u32 = 71;
    const DECORATION_BUILTIN: u32 = 11;
    const BUILTINS: [(u32, &str); 4] = [
        (36, "SUBGROUP_SIZE"),
        (38, "NUM_SUBGROUPS"),
        (40, "SUBGROUP_ID"),
        (41, "LOCAL_INVOCATION_ID"),
    ];
    let mut found: Vec<&str> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        if opcode == OP_DECORATE && length >= 4 && words[at + 2] == DECORATION_BUILTIN {
            if let Some((_, name)) = BUILTINS.iter().find(|(value, _)| *value == words[at + 3]) {
                if !found.contains(name) {
                    found.push(name);
                }
            }
        }
        at += length;
    }
    if found.is_empty() {
        "none".to_owned()
    } else {
        found.join(",")
    }
}

/// The interface a module declares, one entry per `OpVariable`: its location or built-in, its
/// storage class, and its type named the way a pipeline state describes it.
///
/// The comparison that matters is between this and the layout the record describes: a shader that
/// reads an input location the pipeline does not provide is invalid usage, and a driver answers it
/// with the same generic error as everything else. Nothing compared the two until now.
pub fn interface(words: &[u32]) -> String {
    const OP_DECORATE: u32 = 71;
    const OP_VARIABLE: u32 = 59;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_MATRIX: u32 = 24;
    const OP_TYPE_POINTER: u32 = 32;
    const DECORATION_BUILTIN: u32 = 11;
    const DECORATION_LOCATION: u32 = 30;
    const STORAGE_INPUT: u32 = 1;

    let mut pointers: Vec<(u32, u32)> = Vec::new();
    let mut variables: Vec<(u32, u32, u32)> = Vec::new();
    let mut scalars: Vec<(u32, &'static str)> = Vec::new();
    let mut vectors: Vec<(u32, u32, u32)> = Vec::new();
    let mut matrices: Vec<(u32, u32)> = Vec::new();
    let mut locations: Vec<(u32, u32)> = Vec::new();
    let mut builtins: Vec<(u32, u32)> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        let operands = &words[at + 1..at + length];
        match opcode {
            OP_TYPE_POINTER if operands.len() >= 3 => pointers.push((operands[0], operands[2])),
            OP_VARIABLE if operands.len() >= 3 => {
                variables.push((operands[1], operands[0], operands[2]))
            }
            OP_TYPE_FLOAT if !operands.is_empty() => scalars.push((operands[0], "f")),
            OP_TYPE_INT if !operands.is_empty() => scalars.push((operands[0], "i")),
            OP_TYPE_VECTOR if operands.len() >= 3 => {
                vectors.push((operands[0], operands[1], operands[2]))
            }
            OP_TYPE_MATRIX if operands.len() >= 2 => matrices.push((operands[0], operands[1])),
            OP_DECORATE if operands.len() >= 3 => match operands[1] {
                DECORATION_LOCATION => locations.push((operands[0], operands[2])),
                DECORATION_BUILTIN => builtins.push((operands[0], operands[2])),
                _ => {}
            },
            _ => {}
        }
        at += length;
    }

    let type_name = |ty: u32| -> String {
        if let Some((_, component, count)) = vectors.iter().find(|(id, _, _)| *id == ty) {
            let base = scalars
                .iter()
                .find(|(id, _)| id == component)
                .map_or("?", |(_, base)| *base);
            return format!("{base}{count}");
        }
        if let Some((_, count)) = matrices.iter().find(|(id, _)| *id == ty) {
            return format!("mat{count}");
        }
        if let Some((_, base)) = scalars.iter().find(|(id, _)| *id == ty) {
            return (*base).to_owned();
        }
        format!("type{ty}")
    };
    let builtin_name = |value: u32| -> &'static str {
        match value {
            0 => "Position",
            1 => "PointSize",
            3 => "ClipDistance",
            4 => "CullDistance",
            5 => "VertexId",
            6 => "InstanceId",
            7 => "PrimitiveId",
            9 => "Layer",
            11 => "ViewportIndex",
            41 => "SubgroupLocalInvocationId",
            36 => "SubgroupSize",
            _ => "builtin",
        }
    };
    let storage_name = |class: u32| -> &'static str {
        match class {
            1 => "in",
            3 => "out",
            0 => "const",
            2 => "uniform",
            _ => "other",
        }
    };

    let mut entries: Vec<String> = Vec::new();
    for (variable, pointer, class) in &variables {
        let Some((_, pointee)) = pointers.iter().find(|(id, _)| id == pointer) else {
            continue;
        };
        let mut entry = format!("{}:{}", storage_name(*class), type_name(*pointee));
        if let Some((_, location)) = locations.iter().find(|(id, _)| id == variable) {
            entry.push_str(&format!("@loc{location}"));
        } else if let Some((_, value)) = builtins.iter().find(|(id, _)| id == variable) {
            entry.push_str(&format!("@{}", builtin_name(*value)));
        }
        entries.push(entry);
    }
    entries.join(",")
}
