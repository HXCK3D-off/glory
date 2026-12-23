//! The console's screen transform, inserted into a title vertex module on our own tick.
//!
//! The title's own vertex stages do not transform the position: they export it unchanged with `w = 1.0`, and on
//! the console the transform that turned pixels into clip space lived in a wrapper our translation replaced. This
//! pass puts it back — `x' = x*2/W - 1`, `y' = 1 - y*2/H`, `z' = z`, `w' = w` — by editing the module itself,
//! immediately before the store into the `BuiltIn Position` variable, and nothing else. The entry point, the
//! varyings and the fragment stage are untouched: the module is the title's with one operation added.
//!
//! The same pass exists in Python at `handoffs/xbox51-modules/screen_edit.py`, where it was gated by evaluation:
//! the edited module's position was compared against the transform of the unedited module's own output over three
//! vertices, bit-exact under an identity transform and within six ULP under the real one. The test below pins this
//! port to those gated artefacts, so the two implementations cannot drift apart without a failure.

/// Why an edit was refused. Each names the condition, because a pass that silently did nothing would look exactly
/// like a pass that worked.
#[derive(Debug, PartialEq, Eq)]
pub enum ScreenEditError {
    NoPosition,
    NoStore,
    NoVarying,
    SeveralStores(usize),
    UnnamedValue,
    NotVector(String),
    NotFloat(String),
    NoFloatType,
    NoFunction,
    NoInitialiser,
    NoArray,
}

/// What the pass did, for the line that has to be printed beside every state it touches.
pub struct ScreenEdit {
    pub word_count: usize,
    pub bound: u32,
}

/// Where a module's `BuiltIn Position` value comes from.
///
/// The console's transform is only correct for a position that arrives as a vertex attribute: the stream is then
/// the position, and pixels to clip is exactly what the transform does. A position fetched from a descriptor has a
/// space no window has measured, and a position that is a constant has no space at all — transforming either is how
/// a working pass gets broken by a fix.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum PositionSource {
    Attribute,
    Descriptor,
    VertexId,
    Constant,
    Unknown,
}

impl PositionSource {
    pub fn name(self) -> &'static str {
        match self {
            PositionSource::Attribute => "attribute",
            PositionSource::Descriptor => "descriptor",
            PositionSource::VertexId => "vertexid",
            PositionSource::Constant => "constant",
            PositionSource::Unknown => "unknown",
        }
    }
}

const OP_CONSTANT: u16 = 43;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_F_MUL: u16 = 133;
const OP_F_SUB: u16 = 131;
const OP_F_ADD: u16 = 129;
const OP_VARIABLE: u16 = 59;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_ARRAY: u16 = 28;
const OP_LABEL: u16 = 248;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_STORE: u16 = 62;
const OP_DECORATE: u16 = 71;
const OP_FUNCTION: u16 = 54;
const DECORATION_BUILTIN: u32 = 11;
const BUILTIN_POSITION: u32 = 0;

fn instructions(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut at = 5usize;
    while at < words.len() {
        let word = words[at];
        let opcode = (word & 0xFFFF) as u16;
        let length = (word >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        out.push((opcode, words[at + 1..at + length].to_vec()));
        at += length;
    }
    out
}

fn assemble(header: &[u32], bound: u32, list: &[(u16, Vec<u32>)]) -> Vec<u32> {
    let mut out: Vec<u32> = header.to_vec();
    while out.len() < 5 {
        out.push(0);
    }
    out[3] = bound;
    for (opcode, operands) in list {
        out.push((((1 + operands.len()) as u32) << 16) | u32::from(*opcode));
        out.extend_from_slice(operands);
    }
    out
}

/// Edit `words` so the value stored into `BuiltIn Position` becomes the console's screen transform of it.
pub fn screen_transform(words: &[u32], extent: (u32, u32)) -> Result<Vec<u32>, ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let mut bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);

    let mut position: Option<u32> = None;
    let mut float_type: Option<u32> = None;
    let mut variables: Vec<(u32, u32)> = Vec::new();
    let mut pointers: Vec<(u32, u32)> = Vec::new();
    let mut vectors: Vec<(u32, u32)> = Vec::new();
    for (opcode, operands) in &list {
        match *opcode {
            OP_DECORATE if operands.len() >= 3
                && operands[1] == DECORATION_BUILTIN
                && operands[2] == BUILTIN_POSITION =>
            {
                position = Some(operands[0]);
            }
            OP_TYPE_FLOAT if operands.len() >= 2 && operands[1] == 32 => float_type = Some(operands[0]),
            OP_VARIABLE if operands.len() >= 3 => variables.push((operands[1], operands[0])),
            OP_TYPE_POINTER if operands.len() >= 3 => pointers.push((operands[0], operands[2])),
            OP_TYPE_VECTOR if operands.len() >= 3 => vectors.push((operands[0], operands[2])),
            _ => {}
        }
    }
    let position = position.ok_or(ScreenEditError::NoPosition)?;
    let float_type = float_type.ok_or(ScreenEditError::NoFloatType)?;

    let mut rooted: Vec<u32> = vec![position];
    let mut changed = true;
    while changed {
        changed = false;
        for (opcode, operands) in &list {
            if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 3 {
                if rooted.contains(&operands[2]) && !rooted.contains(&operands[1]) {
                    rooted.push(operands[1]);
                    changed = true;
                }
            }
        }
    }
    let stores: Vec<usize> = list
        .iter()
        .enumerate()
        .filter(|(_, (opcode, operands))| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .map(|(index, _)| index)
        .collect();
    if stores.is_empty() {
        return Err(ScreenEditError::NoStore);
    }
    if stores.len() == 4 {
        return screen_transform_scalars(header, bound, list, float_type, &rooted, &stores, extent);
    }
    if stores.len() > 1 {
        return Err(ScreenEditError::SeveralStores(stores.len()));
    }
    let store = stores[0];
    let value = list[store].1[1];

    // The stored value's type, named from its producer rather than assumed.
    let mut value_type: Option<u32> = None;
    for (opcode, operands) in &list {
        let writes = matches!(*opcode,
            OP_COMPOSITE_CONSTRUCT | OP_COMPOSITE_EXTRACT | OP_F_MUL | OP_F_SUB | OP_F_ADD | 79 | 83 | 61 | 169 | 124);
        if writes && operands.len() > 1 && operands[1] == value {
            value_type = Some(operands[0]);
            break;
        }
    }
    let value_type = value_type.ok_or(ScreenEditError::UnnamedValue)?;
    let components = vectors
        .iter()
        .find(|(ident, _)| *ident == value_type)
        .map(|(_, count)| *count)
        .ok_or_else(|| ScreenEditError::NotVector(String::from("not a vector type")))?;
    if components != 4 {
        return Err(ScreenEditError::NotVector(format!("{components} components")));
    }
    let component = list
        .iter()
        .find(|(opcode, operands)| *opcode == OP_TYPE_VECTOR && operands.len() >= 3 && operands[0] == value_type)
        .map(|(_, operands)| operands[1])
        .ok_or_else(|| ScreenEditError::NotVector(String::from("no vector type for the stored value")))?;
    if component != float_type {
        return Err(ScreenEditError::NotFloat(String::from("components are not f32")));
    }

    let ids: Vec<u32> = (bound..bound + 13).collect();
    let (c_scale_x, c_scale_y, c_one, c_zero, e_x, e_y, e_z, e_w, t_x, t_y, v_x, v_y, built) = (
        ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6], ids[7], ids[8], ids[9], ids[10], ids[11],
        ids[12],
    );
    bound += 13;

    let scale_x = (2.0f32 / extent.0 as f32).to_bits();
    let scale_y = (2.0f32 / extent.1 as f32).to_bits();
    let one = 1.0f32.to_bits();
    // Zero is emitted although this path never uses it: the identity form of the transform multiplies by one and
    // adds zero, and the gated artefact this port is pinned to was produced with the same four constants. Emitting
    // it keeps the two implementations byte-identical, which is what the test checks.
    let constants = vec![
        (OP_CONSTANT, vec![float_type, c_scale_x, scale_x]),
        (OP_CONSTANT, vec![float_type, c_scale_y, scale_y]),
        (OP_CONSTANT, vec![float_type, c_one, one]),
        (OP_CONSTANT, vec![float_type, c_zero, 0u32]),
    ];
    let insert_at = list
        .iter()
        .position(|(opcode, _)| *opcode == OP_FUNCTION)
        .ok_or(ScreenEditError::NoFunction)?;
    for (offset, entry) in constants.into_iter().enumerate() {
        list.insert(insert_at + offset, entry);
    }
    let store = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .ok_or(ScreenEditError::NoStore)?;

    let body = vec![
        (OP_COMPOSITE_EXTRACT, vec![float_type, e_x, value, 0]),
        (OP_COMPOSITE_EXTRACT, vec![float_type, e_y, value, 1]),
        (OP_COMPOSITE_EXTRACT, vec![float_type, e_z, value, 2]),
        (OP_COMPOSITE_EXTRACT, vec![float_type, e_w, value, 3]),
        (OP_F_MUL, vec![float_type, t_x, e_x, c_scale_x]),
        (OP_F_SUB, vec![float_type, v_x, t_x, c_one]),
        (OP_F_MUL, vec![float_type, t_y, e_y, c_scale_y]),
        (OP_F_SUB, vec![float_type, v_y, c_one, t_y]),
        (OP_COMPOSITE_CONSTRUCT, vec![value_type, built, v_x, v_y, e_z, e_w]),
    ];
    for (offset, entry) in body.into_iter().enumerate() {
        list.insert(store + offset, entry);
    }
    let store = store + 9;
    list[store].1[1] = built;

    let _ = (variables, c_zero);
    Ok(assemble(&header, bound, &list))
}

/// The four-scalar-store form of the same transform: the translator emits one store per component into the
/// position variable (`SV_Position[0..3]`), so the transform is inserted on the x and y stores alone and z and
/// w are left as they are. The arithmetic is the vec4 form's: `x' = x*2/W - 1`, `y' = 1 - y*2/H`.
fn screen_transform_scalars(
    header: Vec<u32>,
    bound: u32,
    mut list: Vec<(u16, Vec<u32>)>,
    float_type: u32,
    rooted: &[u32],
    stores: &[usize],
    extent: (u32, u32),
) -> Result<Vec<u32>, ScreenEditError> {
    let mut constants: Vec<(u32, u32)> = Vec::new();
    for (opcode, operands) in &list {
        if *opcode == OP_CONSTANT && operands.len() >= 3 {
            constants.push((operands[1], operands[2]));
        }
    }
    let mut component: [Option<(usize, u32)>; 4] = [None; 4];
    for &store in stores {
        let pointer = list[store].1[0];
        let value = *list[store].1.get(1).ok_or(ScreenEditError::NoStore)?;
        let chain = list.iter().find(|(opcode, operands)| {
            (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN)
                && operands.len() >= 4
                && operands[1] == pointer
                && rooted.contains(&operands[2])
        });
        let Some((_, operands)) = chain else { continue };
        let Some(&(_, index)) = constants.iter().find(|(id, _)| *id == operands[3]) else { continue };
        if index < 4 {
            component[index as usize] = Some((store, value));
        }
    }
    let (sx, x_value) = component[0].ok_or(ScreenEditError::NoStore)?;
    let (sy, y_value) = component[1].ok_or(ScreenEditError::NoStore)?;
    let value_type = |id: u32| -> Option<u32> {
        list.iter()
            .find(|(opcode, operands)| produces_value(*opcode) && operands.len() >= 2 && operands[1] == id)
            .map(|(_, operands)| operands[0])
    };
    let (x_type, y_type) = (value_type(x_value), value_type(y_value));
    if x_type != Some(float_type) || y_type != Some(float_type) {
        return Err(ScreenEditError::NotFloat(String::from("the stored components are not f32")));
    }
    let ids: Vec<u32> = (bound..bound + 7).collect();
    let (c_scale_x, c_scale_y, c_one, t_x, v_x, t_y, v_y) =
        (ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6]);
    let scale_x = (2.0f32 / extent.0 as f32).to_bits();
    let scale_y = (2.0f32 / extent.1 as f32).to_bits();
    let one = 1.0f32.to_bits();
    let insert_at = list
        .iter()
        .position(|(opcode, _)| *opcode == OP_FUNCTION)
        .ok_or(ScreenEditError::NoFunction)?;
    let constants_list = vec![
        (OP_CONSTANT, vec![float_type, c_scale_x, scale_x]),
        (OP_CONSTANT, vec![float_type, c_scale_y, scale_y]),
        (OP_CONSTANT, vec![float_type, c_one, one]),
    ];
    for (offset, entry) in constants_list.into_iter().enumerate() {
        list.insert(insert_at + offset, entry);
    }
    let (sx, sy) = (sx + 3, sy + 3);
    list[sx].1[1] = v_x;
    list[sy].1[1] = v_y;
    let x_body = vec![
        (OP_F_MUL, vec![float_type, t_x, x_value, c_scale_x]),
        (OP_F_SUB, vec![float_type, v_x, t_x, c_one]),
    ];
    let y_body = vec![
        (OP_F_MUL, vec![float_type, t_y, y_value, c_scale_y]),
        (OP_F_SUB, vec![float_type, v_y, c_one, t_y]),
    ];
    // The later store's instructions go in first so the earlier store's index stays valid.
    let (first, second) = if sx < sy { ((sx, x_body), (sy, y_body)) } else { ((sy, y_body), (sx, x_body)) };
    for (offset, entry) in second.1.into_iter().enumerate() {
        list.insert(second.0 + offset, entry);
    }
    for (offset, entry) in first.1.into_iter().enumerate() {
        list.insert(first.0 + offset, entry);
    }
    Ok(assemble(&header, bound + 7, &list))
}

/// Remove the initialiser from every `Function`-storage variable, and change nothing else.
///
/// A labelled control, not a measurement. The title's module declares its scratch arrays as
/// `OpVariable %ptr Function <initialiser>` — `OpConstantNull` of a 256- and a 128-element `u32` array —
/// and every position slot is written before it is read, so the initialiser carries no value the module
/// needs. A compiler that folds an initialised local array to its initialiser returns zeros from every
/// load of it, which is exactly a position of `(0,0,0,0)` and `w = 0`. Stripping it separates that from
/// "the stores into the array never land".
pub fn strip_initialisers(words: &[u32]) -> Result<(Vec<u32>, usize), ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);
    let mut stripped = 0usize;
    for (opcode, operands) in list.iter_mut() {
        if *opcode == OP_VARIABLE && operands.len() >= 4 && operands[2] == STORAGE_FUNCTION {
            operands.truncate(3);
            stripped += 1;
        }
    }
    if stripped == 0 {
        return Err(ScreenEditError::NoInitialiser);
    }
    Ok((assemble(&header, bound, &list), stripped))
}

/// Replace the value stored into `BuiltIn Position` with the true arm of the `OpSelect` that computes it.
///
/// A labelled control, not a measurement. The title's module builds its position as
/// `OpSelect(OpConstantTrue, attribute-composite, OpLoad(Position))` — the false arm reads an output that
/// has not been written yet. A driver that folds the select gives the attribute; one that does not gives
/// an undefined value, and both look identical in the image. This control removes the select from the
/// chain and changes nothing else, so the two are separable: run it with the screen transform after it,
/// and a frame that covers says the select was the fault.
pub fn select_transform(words: &[u32]) -> Result<Vec<u32>, ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);

    let mut position: Option<u32> = None;
    for (opcode, operands) in &list {
        if *opcode == OP_DECORATE
            && operands.len() >= 3
            && operands[1] == DECORATION_BUILTIN
            && operands[2] == BUILTIN_POSITION
        {
            position = Some(operands[0]);
        }
    }
    let position = position.ok_or(ScreenEditError::NoPosition)?;

    let mut rooted: Vec<u32> = vec![position];
    let mut changed = true;
    while changed {
        changed = false;
        for (opcode, operands) in &list {
            if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 3 {
                if rooted.contains(&operands[2]) && !rooted.contains(&operands[1]) {
                    rooted.push(operands[1]);
                    changed = true;
                }
            }
        }
    }
    let store = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .ok_or(ScreenEditError::NoStore)?;
    let value = list[store].1[1];

    let select = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_SELECT && operands.len() >= 5 && operands[1] == value)
        .ok_or(ScreenEditError::UnnamedValue)?;
    let condition = list[select].1[2];
    let true_arm = list[select].1[3];
    let constant_true = list
        .iter()
        .any(|(opcode, operands)| *opcode == OP_CONSTANT_TRUE && operands.len() >= 2 && operands[1] == condition);
    if !constant_true {
        return Err(ScreenEditError::UnnamedValue);
    }
    list[store].1[1] = true_arm;
    Ok(assemble(&header, bound, &list))
}

/// Duplicate the position's four stores into a fresh array and read the position from there.
///
/// A labelled control, not a measurement. The title's own stores stay where they are; the same values are
/// also written into a second array of the same type, and the position's four loads read that one. A frame
/// that covers says the values and the read path are sound and the title's own array is where the round trip
/// fails; a frame that does not says the values never arrive.
pub fn duplicate_transform(words: &[u32]) -> Result<Vec<u32>, ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let mut bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);

    let mut position: Option<u32> = None;
    let mut entry_label: Option<usize> = None;
    for (index, (opcode, operands)) in list.iter().enumerate() {
        if *opcode == OP_DECORATE && operands.len() >= 3 && operands[1] == DECORATION_BUILTIN && operands[2] == BUILTIN_POSITION {
            position = Some(operands[0]);
        }
        if *opcode == OP_LABEL && entry_label.is_none() {
            entry_label = Some(index);
        }
    }
    let position = position.ok_or(ScreenEditError::NoPosition)?;
    let entry_label = entry_label.ok_or(ScreenEditError::NoFunction)?;

    let mut rooted: Vec<u32> = vec![position];
    let mut changed = true;
    while changed {
        changed = false;
        for (opcode, operands) in &list {
            if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 3 {
                if rooted.contains(&operands[2]) && !rooted.contains(&operands[1]) {
                    rooted.push(operands[1]);
                    changed = true;
                }
            }
        }
    }
    let store = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .ok_or(ScreenEditError::NoStore)?;

    let mut value = list[store].1[1];
    for _ in 0..8 {
        let producer = list.iter().find(|(_, operands)| operands.len() >= 2 && operands[1] == value);
        let Some((opcode, operands)) = producer else { break };
        match *opcode {
            OP_SELECT if operands.len() >= 5 => value = operands[3],
            OP_COMPOSITE_CONSTRUCT if operands.len() >= 6 => break,
            OP_BITCAST if operands.len() >= 3 => value = operands[2],
            _ => break,
        }
    }
    let construct = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_COMPOSITE_CONSTRUCT && operands.len() >= 6 && operands[1] == value)
        .ok_or(ScreenEditError::UnnamedValue)?;
    let components: Vec<u32> = list[construct].1[2..6].to_vec();

    let mut chains: Vec<usize> = Vec::new();
    let mut slots: Vec<u32> = Vec::new();
    let mut base: Option<u32> = None;
    for component in components {
        let bitcast = list
            .iter()
            .position(|(opcode, operands)| *opcode == OP_BITCAST && operands.len() >= 3 && operands[1] == component)
            .ok_or(ScreenEditError::UnnamedValue)?;
        let load = list
            .iter()
            .position(|(opcode, operands)| *opcode == OP_LOAD && operands.len() >= 3 && operands[1] == list[bitcast].1[2])
            .ok_or(ScreenEditError::UnnamedValue)?;
        let pointer = list[load].1[2];
        let chain = list
            .iter()
            .position(|(opcode, operands)| *opcode == OP_ACCESS_CHAIN && operands.len() >= 4 && operands[1] == pointer)
            .ok_or(ScreenEditError::UnnamedValue)?;
        chains.push(chain);
        slots.push(list[chain].1[3]);
        base = Some(list[chain].1[2]);
    }
    let base = base.ok_or(ScreenEditError::UnnamedValue)?;
    // The new variable holds the array, so it takes the base variable's own type. The chains into it need a
    // pointer to one element: the pointee of a pointer-to-array is the array, so the element type has to come
    // from the array's own declaration, not from the pointer's pointee.
    let array_pointer = list
        .iter()
        .find(|(opcode, operands)| *opcode == OP_VARIABLE && operands.len() >= 3 && operands[1] == base)
        .map(|(_, operands)| operands[0])
        .ok_or(ScreenEditError::UnnamedValue)?;
    let array_type = list
        .iter()
        .find(|(opcode, operands)| *opcode == OP_TYPE_POINTER && operands.len() >= 3 && operands[0] == array_pointer)
        .map(|(_, operands)| operands[2])
        .ok_or(ScreenEditError::UnnamedValue)?;
    let element_type = list
        .iter()
        .find(|(opcode, operands)| *opcode == OP_TYPE_ARRAY && operands.len() >= 3 && operands[0] == array_type)
        .map(|(_, operands)| operands[1])
        .ok_or(ScreenEditError::UnnamedValue)?;
    let pointer_type = list
        .iter()
        .find(|(opcode, operands)| *opcode == OP_TYPE_POINTER && operands.len() >= 3 && operands[1] == STORAGE_FUNCTION && operands[2] == element_type)
        .map(|(_, operands)| operands[0])
        .ok_or(ScreenEditError::UnnamedValue)?;
    let mut writes: Vec<(usize, u32, u32)> = Vec::new();
    for (index, (opcode, operands)) in list.iter().enumerate() {
        if *opcode != OP_STORE || operands.len() < 2 {
            continue;
        }
        let pointer = operands[0];
        let Some((_, chain_operands)) = list
            .iter()
            .find(|(op, o)| *op == OP_ACCESS_CHAIN && o.len() >= 4 && o[1] == pointer)
        else {
            continue;
        };
        if chain_operands[2] == base && slots.contains(&chain_operands[3]) {
            writes.push((index, operands[1], chain_operands[3]));
        }
    }
    if writes.is_empty() {
        return Err(ScreenEditError::NoStore);
    }

    let variable = bound;
    bound += 1;
    let mut extra: Vec<(usize, (u16, Vec<u32>))> = Vec::new();
    for (index, written, slot) in &writes {
        let chain = bound;
        bound += 1;
        extra.push((*index, (OP_ACCESS_CHAIN, vec![pointer_type, chain, variable, *slot])));
        extra.push((*index, (OP_STORE, vec![chain, *written])));
    }
    // Insert from the highest store down, so an earlier insertion never shifts a later index.
    let mut ordered: Vec<(usize, usize, (u16, Vec<u32>))> = Vec::new();
    let mut seen: Vec<usize> = Vec::new();
    for (index, entry) in extra {
        let rank = seen.iter().filter(|other| **other == index).count();
        seen.push(index);
        ordered.push((index, rank, entry));
    }
    ordered.sort_by(|left, right| right.0.cmp(&left.0).then(right.1.cmp(&left.1)));
    for (index, rank, entry) in ordered {
        list.insert(index + 1 + rank, entry);
    }
    let inserted = writes.len() * 2;
    for chain in chains.iter() {
        let before = writes.iter().filter(|(index, _, _)| *index < *chain).count() * 2;
        let shifted = *chain + before;
        list[shifted].1[2] = variable;
    }
    let _ = inserted;
    list.insert(entry_label + 1, (OP_VARIABLE, vec![array_pointer, variable, STORAGE_FUNCTION]));
    Ok(assemble(&header, bound, &list))
}

/// Retarget every access into the position's array that is not one of the position's own slots.
///
/// A labelled control, not a measurement. The title's `arr85` carries 48 stores across 47 slots and 12
/// loads across 11, and only four of each are the position. This keeps the position's four stores and four
/// loads in the title's own array, at the title's own slots, and moves every other access to a second array
/// of the same type - so the only thing removed is the other traffic through that array.
pub fn redirect_transform(words: &[u32]) -> Result<Vec<u32>, ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let mut bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);

    let mut position: Option<u32> = None;
    let mut entry_label: Option<usize> = None;
    for (index, (opcode, operands)) in list.iter().enumerate() {
        if *opcode == OP_DECORATE && operands.len() >= 3 && operands[1] == DECORATION_BUILTIN && operands[2] == BUILTIN_POSITION {
            position = Some(operands[0]);
        }
        if *opcode == OP_LABEL && entry_label.is_none() {
            entry_label = Some(index);
        }
    }
    let position = position.ok_or(ScreenEditError::NoPosition)?;
    let entry_label = entry_label.ok_or(ScreenEditError::NoFunction)?;

    let mut rooted: Vec<u32> = vec![position];
    let mut changed = true;
    while changed {
        changed = false;
        for (opcode, operands) in &list {
            if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 3 {
                if rooted.contains(&operands[2]) && !rooted.contains(&operands[1]) {
                    rooted.push(operands[1]);
                    changed = true;
                }
            }
        }
    }
    let store = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .ok_or(ScreenEditError::NoStore)?;

    let mut value = list[store].1[1];
    for _ in 0..8 {
        let producer = list.iter().find(|(_, operands)| operands.len() >= 2 && operands[1] == value);
        let Some((opcode, operands)) = producer else { break };
        match *opcode {
            OP_SELECT if operands.len() >= 5 => value = operands[3],
            OP_COMPOSITE_CONSTRUCT if operands.len() >= 6 => break,
            OP_BITCAST if operands.len() >= 3 => value = operands[2],
            _ => break,
        }
    }
    let construct = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_COMPOSITE_CONSTRUCT && operands.len() >= 6 && operands[1] == value)
        .ok_or(ScreenEditError::UnnamedValue)?;
    let components: Vec<u32> = list[construct].1[2..6].to_vec();

    let mut slots: Vec<u32> = Vec::new();
    let mut base: Option<u32> = None;
    for component in components {
        let bitcast = list
            .iter()
            .position(|(opcode, operands)| *opcode == OP_BITCAST && operands.len() >= 3 && operands[1] == component)
            .ok_or(ScreenEditError::UnnamedValue)?;
        let load = list
            .iter()
            .position(|(opcode, operands)| *opcode == OP_LOAD && operands.len() >= 3 && operands[1] == list[bitcast].1[2])
            .ok_or(ScreenEditError::UnnamedValue)?;
        let pointer = list[load].1[2];
        let chain = list
            .iter()
            .position(|(opcode, operands)| *opcode == OP_ACCESS_CHAIN && operands.len() >= 4 && operands[1] == pointer)
            .ok_or(ScreenEditError::UnnamedValue)?;
        slots.push(list[chain].1[3]);
        base = Some(list[chain].1[2]);
    }
    let base = base.ok_or(ScreenEditError::UnnamedValue)?;
    // The new variable needs the array's pointer type, which is the base variable's own type - not the
    // access chain's result type, which is a pointer to one element.
    let pointer_type = list
        .iter()
        .find(|(opcode, operands)| *opcode == OP_VARIABLE && operands.len() >= 3 && operands[1] == base)
        .map(|(_, operands)| operands[0])
        .ok_or(ScreenEditError::UnnamedValue)?;

    let variable = bound;
    bound += 1;
    let mut moved = 0usize;
    for (opcode, operands) in list.iter_mut() {
        if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 4 {
            if operands[2] == base && !slots.contains(&operands[3]) {
                operands[2] = variable;
                moved += 1;
            }
        }
    }
    if moved == 0 {
        return Err(ScreenEditError::NoArray);
    }
    list.insert(entry_label + 1, (OP_VARIABLE, vec![pointer_type, variable, STORAGE_FUNCTION]));
    Ok(assemble(&header, bound, &list))
}

/// Replace the title's read of its own `Position` output with a direct store of the constructed value.
///
/// A labelled control, not a measurement. The title loads the `Position` output variable before it has ever
/// been written and feeds that load to an `OpSelect` whose condition is `OpConstantTrue`; the constructed
/// value wins, but a driver that does not fold the constant still evaluates a read of an unwritten output.
/// This removes the load and the select and stores the constructed value directly.
pub fn no_read_transform(words: &[u32]) -> Result<Vec<u32>, ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);

    let mut position: Option<u32> = None;
    for (opcode, operands) in &list {
        if *opcode == OP_DECORATE && operands.len() >= 3 && operands[1] == DECORATION_BUILTIN && operands[2] == BUILTIN_POSITION {
            position = Some(operands[0]);
        }
    }
    let position = position.ok_or(ScreenEditError::NoPosition)?;

    let mut rooted: Vec<u32> = vec![position];
    let mut changed = true;
    while changed {
        changed = false;
        for (opcode, operands) in &list {
            if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 3 {
                if rooted.contains(&operands[2]) && !rooted.contains(&operands[1]) {
                    rooted.push(operands[1]);
                    changed = true;
                }
            }
        }
    }
    let store = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .ok_or(ScreenEditError::NoStore)?;
    let value = list[store].1[1];
    let select = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_SELECT && operands.len() >= 5 && operands[1] == value)
        .ok_or(ScreenEditError::UnnamedValue)?;
    let true_arm = list[select].1[3];
    let false_arm = list[select].1[4];
    let load = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_LOAD && operands.len() >= 3 && operands[1] == false_arm)
        .ok_or(ScreenEditError::UnnamedValue)?;
    list[store].1[1] = true_arm;
    let mut remove = vec![select, load];
    remove.sort_unstable();
    for index in remove.iter().rev() {
        list.remove(*index);
    }
    Ok(assemble(&header, bound, &list))
}

/// Replace the title's array round trip with a fresh 256-element array read at a non-constant index.
///
/// A labelled control, not a measurement. The index is `gl_VertexIndex` loaded from the module's own input,
/// so no compiler can fold it and the array has to live in memory. A frame that does not cover says the
/// scratch path is broken in vertex shaders and the access count is irrelevant; a frame that covers says the
/// scratch path is fine and the title's array is failing for some other reason.
pub fn dynamic_array_transform(words: &[u32]) -> Result<Vec<u32>, ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let mut bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);

    let mut position: Option<u32> = None;
    let mut location0: Option<u32> = None;
    let mut vertex_index: Option<u32> = None;
    let mut float_type: Option<u32> = None;
    let mut int_type: Option<u32> = None;
    let mut index_type: Option<u32> = None;
    let mut entry_label: Option<usize> = None;
    let mut function_at: Option<usize> = None;
    for (index, (opcode, operands)) in list.iter().enumerate() {
        match *opcode {
            OP_DECORATE if operands.len() >= 3 => {
                if operands[1] == DECORATION_BUILTIN && operands[2] == BUILTIN_POSITION {
                    position = Some(operands[0]);
                }
                if operands[1] == DECORATION_BUILTIN && operands[2] == BUILTIN_VERTEX_INDEX {
                    vertex_index = Some(operands[0]);
                }
                if operands[1] == DECORATION_LOCATION && operands[2] == 0 {
                    location0 = Some(operands[0]);
                }
            }
            OP_TYPE_FLOAT if operands.len() >= 2 && operands[1] == 32 => float_type = Some(operands[0]),
            OP_TYPE_INT if operands.len() >= 3 && operands[1] == 32 && operands[2] == 0 => int_type = Some(operands[0]),
            OP_TYPE_INT if operands.len() >= 3 && operands[1] == 32 && operands[2] == 1 => index_type = Some(operands[0]),
            OP_LABEL if entry_label.is_none() => entry_label = Some(index),
            OP_FUNCTION if function_at.is_none() => function_at = Some(index),
            _ => {}
        }
    }
    let position = position.ok_or(ScreenEditError::NoPosition)?;
    let location0 = location0.ok_or(ScreenEditError::NoPosition)?;
    let vertex_index = vertex_index.ok_or(ScreenEditError::NoPosition)?;
    let float_type = float_type.ok_or(ScreenEditError::NoFloatType)?;
    let int_type = int_type.ok_or(ScreenEditError::NoFloatType)?;
    let index_type = index_type.ok_or(ScreenEditError::NoFloatType)?;
    let entry_label = entry_label.ok_or(ScreenEditError::NoFunction)?;
    let function_at = function_at.ok_or(ScreenEditError::NoFunction)?;

    let mut rooted: Vec<u32> = vec![position];
    let mut changed = true;
    while changed {
        changed = false;
        for (opcode, operands) in &list {
            if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 3 {
                if rooted.contains(&operands[2]) && !rooted.contains(&operands[1]) {
                    rooted.push(operands[1]);
                    changed = true;
                }
            }
        }
    }
    let store = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .ok_or(ScreenEditError::NoStore)?;

    let mut loaded: Option<(usize, u32, u32)> = None;
    for (index, (opcode, operands)) in list.iter().enumerate() {
        if *opcode != OP_LOAD || operands.len() < 3 {
            continue;
        }
        let pointer = operands[2];
        let root = if pointer == location0 {
            Some(pointer)
        } else {
            list.iter()
                .find(|(op, o)| *op == OP_ACCESS_CHAIN && o.len() >= 3 && o[1] == pointer)
                .map(|(_, o)| o[2])
        };
        if root == Some(location0) {
            loaded = Some((index, operands[1], operands[0]));
            break;
        }
    }
    let (load_at, loaded_id, loaded_type) = loaded.ok_or(ScreenEditError::UnnamedValue)?;
    if load_at > store {
        return Err(ScreenEditError::UnnamedValue);
    }

    let ids: Vec<u32> = (bound..bound + 27).collect();
    bound += 27;
    let length = ids[0];
    let array_type = ids[1];
    let pointer_type = ids[2];
    let variable = ids[3];
    let index_value = ids[4];
    let lane_ids = &ids[5..25];
    let built = ids[25];
    // The variable holds the array, so its type is a pointer to the array - not the access chain's result
    // type, which is a pointer to one element. Getting this wrong produces a module that `spirv-val` refuses.
    let array_pointer = ids[26];

    let mut body: Vec<(u16, Vec<u32>)> = Vec::new();
    body.push((OP_LOAD, vec![index_type, index_value, vertex_index]));
    for lane in 0..4usize {
        let base = lane * 5;
        let extract = lane_ids[base];
        let to_int = lane_ids[base + 1];
        let chain = lane_ids[base + 2];
        let load = lane_ids[base + 3];
        let to_float = lane_ids[base + 4];
        body.push((OP_COMPOSITE_EXTRACT, vec![float_type, extract, loaded_id, lane as u32]));
        body.push((OP_BITCAST, vec![int_type, to_int, extract]));
        body.push((OP_ACCESS_CHAIN, vec![pointer_type, chain, variable, index_value]));
        body.push((OP_STORE, vec![chain, to_int]));
        body.push((OP_LOAD, vec![int_type, load, chain]));
        body.push((OP_BITCAST, vec![float_type, to_float, load]));
    }
    let components: Vec<u32> = (0..4).map(|lane| lane_ids[lane * 5 + 4]).collect();
    body.push((OP_COMPOSITE_CONSTRUCT, vec![loaded_type, built, components[0], components[1], components[2], components[3]]));

    for (offset, entry) in body.into_iter().enumerate() {
        list.insert(load_at + 1 + offset, entry);
    }
    list[store + 26].1[1] = built;
    list.insert(function_at, (OP_CONSTANT, vec![int_type, length, 256]));
    list.insert(function_at + 1, (OP_TYPE_ARRAY, vec![array_type, int_type, length]));
    list.insert(function_at + 2, (OP_TYPE_POINTER, vec![array_pointer, STORAGE_FUNCTION, array_type]));
    list.insert(function_at + 3, (OP_TYPE_POINTER, vec![pointer_type, STORAGE_FUNCTION, int_type]));
    list.insert(entry_label + 5, (OP_VARIABLE, vec![array_pointer, variable, STORAGE_FUNCTION]));
    Ok(assemble(&header, bound, &list))
}

/// Move the position's four loads to immediately after the stores that write them.
///
/// A labelled control, not a measurement. The title writes the position's four slots, then writes 44 other
/// slots, then reads the four back. A compiler that forwards a store to its load only scans a bounded
/// distance, so this control keeps every instruction and only shortens the gap: a frame that covers says
/// the fault is the separation between the stores and the loads, not the array.
pub fn hoist_transform(words: &[u32]) -> Result<Vec<u32>, ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);

    let mut position: Option<u32> = None;
    for (opcode, operands) in &list {
        if *opcode == OP_DECORATE && operands.len() >= 3 && operands[1] == DECORATION_BUILTIN && operands[2] == BUILTIN_POSITION {
            position = Some(operands[0]);
        }
    }
    let position = position.ok_or(ScreenEditError::NoPosition)?;

    let mut rooted: Vec<u32> = vec![position];
    let mut changed = true;
    while changed {
        changed = false;
        for (opcode, operands) in &list {
            if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 3 {
                if rooted.contains(&operands[2]) && !rooted.contains(&operands[1]) {
                    rooted.push(operands[1]);
                    changed = true;
                }
            }
        }
    }
    let store = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .ok_or(ScreenEditError::NoStore)?;

    let mut value = list[store].1[1];
    let mut guard = 0;
    while guard < 8 {
        guard += 1;
        let producer = list.iter().find(|(_, operands)| operands.len() >= 2 && operands[1] == value);
        let Some((opcode, operands)) = producer else { break };
        match *opcode {
            OP_SELECT if operands.len() >= 5 => value = operands[3],
            OP_COMPOSITE_CONSTRUCT if operands.len() >= 6 => break,
            OP_BITCAST if operands.len() >= 3 => value = operands[2],
            _ => break,
        }
    }
    let construct = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_COMPOSITE_CONSTRUCT && operands.len() >= 6 && operands[1] == value)
        .ok_or(ScreenEditError::UnnamedValue)?;
    let components: Vec<u32> = list[construct].1[2..6].to_vec();

    let mut moved: Vec<usize> = Vec::new();
    let mut pointers: Vec<u32> = Vec::new();
    for component in components {
        let bitcast = list
            .iter()
            .position(|(opcode, operands)| *opcode == OP_BITCAST && operands.len() >= 3 && operands[1] == component)
            .ok_or(ScreenEditError::UnnamedValue)?;
        let load = list
            .iter()
            .position(|(opcode, operands)| *opcode == OP_LOAD && operands.len() >= 3 && operands[1] == list[bitcast].1[2])
            .ok_or(ScreenEditError::UnnamedValue)?;
        pointers.push(list[load].1[2]);
        moved.push(load);
        moved.push(bitcast);
    }
    moved.sort_unstable();

    let last_store = list
        .iter()
        .enumerate()
        .filter(|(_, (opcode, operands))| *opcode == OP_STORE && !operands.is_empty() && pointers.contains(&operands[0]))
        .map(|(index, _)| index)
        .max()
        .ok_or(ScreenEditError::NoStore)?;
    if moved.first().map(|first| *first > last_store).unwrap_or(true) {
        return Err(ScreenEditError::UnnamedValue);
    }

    let taken: Vec<(u16, Vec<u32>)> = moved.iter().map(|index| list[*index].clone()).collect();
    for index in moved.iter().rev() {
        list.remove(*index);
    }
    let insert_at = last_store + 1 - moved.iter().filter(|index| **index < last_store).count();
    for (offset, entry) in taken.into_iter().enumerate() {
        list.insert(insert_at + offset, entry);
    }
    Ok(assemble(&header, bound, &list))
}

/// Replace the title's array round trip with a fresh `OpTypeArray` of `length` elements at `index`.
///
/// A labelled control, not a measurement. Same storage class, same bitcast, same store and load; only the
/// array's length and the index change. A frame that covers says the fault is the length or the index
/// value, and a frame that does not says it is the array type or the access chain itself.
pub fn array_transform(words: &[u32], length: u32, index: u32, storage: u32) -> Result<Vec<u32>, ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let mut bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);

    let mut position: Option<u32> = None;
    let mut location0: Option<u32> = None;
    let mut float_type: Option<u32> = None;
    let mut int_type: Option<u32> = None;
    let mut entry_label: Option<usize> = None;
    let mut function_at: Option<usize> = None;
    for (index, (opcode, operands)) in list.iter().enumerate() {
        match *opcode {
            OP_DECORATE if operands.len() >= 3 => {
                if operands[1] == DECORATION_BUILTIN && operands[2] == BUILTIN_POSITION {
                    position = Some(operands[0]);
                }
                if operands[1] == DECORATION_LOCATION && operands[2] == 0 {
                    location0 = Some(operands[0]);
                }
            }
            OP_TYPE_FLOAT if operands.len() >= 2 && operands[1] == 32 => float_type = Some(operands[0]),
            OP_TYPE_INT if operands.len() >= 3 && operands[1] == 32 && operands[2] == 0 => int_type = Some(operands[0]),
            OP_LABEL if entry_label.is_none() => entry_label = Some(index),
            OP_FUNCTION if function_at.is_none() => function_at = Some(index),
            _ => {}
        }
    }
    let position = position.ok_or(ScreenEditError::NoPosition)?;
    let location0 = location0.ok_or(ScreenEditError::NoPosition)?;
    let float_type = float_type.ok_or(ScreenEditError::NoFloatType)?;
    let int_type = int_type.ok_or(ScreenEditError::NoFloatType)?;
    let entry_label = entry_label.ok_or(ScreenEditError::NoFunction)?;
    let function_at = function_at.ok_or(ScreenEditError::NoFunction)?;

    let mut rooted: Vec<u32> = vec![position];
    let mut changed = true;
    while changed {
        changed = false;
        for (opcode, operands) in &list {
            if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 3 {
                if rooted.contains(&operands[2]) && !rooted.contains(&operands[1]) {
                    rooted.push(operands[1]);
                    changed = true;
                }
            }
        }
    }
    let store = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .ok_or(ScreenEditError::NoStore)?;

    let mut loaded: Option<(usize, u32, u32)> = None;
    for (index, (opcode, operands)) in list.iter().enumerate() {
        if *opcode != OP_LOAD || operands.len() < 3 {
            continue;
        }
        let pointer = operands[2];
        let root = if pointer == location0 {
            Some(pointer)
        } else {
            list.iter()
                .find(|(op, o)| *op == OP_ACCESS_CHAIN && o.len() >= 3 && o[1] == pointer)
                .map(|(_, o)| o[2])
        };
        if root == Some(location0) {
            loaded = Some((index, operands[1], operands[0]));
            break;
        }
    }
    let (load_at, loaded_id, loaded_type) = loaded.ok_or(ScreenEditError::UnnamedValue)?;
    if load_at > store {
        return Err(ScreenEditError::UnnamedValue);
    }

    let ids: Vec<u32> = (bound..bound + 27).collect();
    bound += 27;
    let length_value = length;
    let length = ids[0];
    let zero = ids[1];
    let array_type = ids[2];
    let pointer_type = ids[3];
    let variable = ids[4];
    let lane_ids = &ids[5..25];
    let built = ids[25];
    // The variable holds the array, so its type is a pointer to the array - not the access chain's result
    // type, which is a pointer to one element. Getting this wrong produces a module `spirv-val` refuses.
    let array_pointer = ids[26];

    let mut body: Vec<(u16, Vec<u32>)> = Vec::new();
    for lane in 0..4usize {
        let base = lane * 5;
        let extract = lane_ids[base];
        let to_int = lane_ids[base + 1];
        let chain = lane_ids[base + 2];
        let load = lane_ids[base + 3];
        let to_float = lane_ids[base + 4];
        body.push((OP_COMPOSITE_EXTRACT, vec![float_type, extract, loaded_id, lane as u32]));
        body.push((OP_BITCAST, vec![int_type, to_int, extract]));
        body.push((OP_ACCESS_CHAIN, vec![pointer_type, chain, variable, zero]));
        body.push((OP_STORE, vec![chain, to_int]));
        body.push((OP_LOAD, vec![int_type, load, chain]));
        body.push((OP_BITCAST, vec![float_type, to_float, load]));
    }
    let components: Vec<u32> = (0..4).map(|lane| lane_ids[lane * 5 + 4]).collect();
    body.push((OP_COMPOSITE_CONSTRUCT, vec![loaded_type, built, components[0], components[1], components[2], components[3]]));

    for (offset, entry) in body.into_iter().enumerate() {
        list.insert(load_at + 1 + offset, entry);
    }
    list[store + 25].1[1] = built;
    list.insert(function_at, (OP_CONSTANT, vec![int_type, zero, index]));
    list.insert(function_at + 1, (OP_CONSTANT, vec![int_type, length, length_value]));
    list.insert(function_at + 2, (OP_TYPE_ARRAY, vec![array_type, int_type, length]));
    list.insert(function_at + 3, (OP_TYPE_POINTER, vec![array_pointer, storage, array_type]));
    list.insert(function_at + 4, (OP_TYPE_POINTER, vec![pointer_type, storage, int_type]));
    // A `Function` variable lives in the entry block; a `Private` one lives in the module's global
    // section, beside the types it is built from.
    let variable_at = if storage == STORAGE_FUNCTION { entry_label + 6 } else { function_at + 5 };
    list.insert(variable_at, (OP_VARIABLE, vec![array_pointer, variable, storage]));
    Ok(assemble(&header, bound, &list))
}

/// Replace the title's `Function`-storage array round trip with four scalar `Function` variables.
///
/// A labelled control, not a measurement. The array is replaced by one `u32` variable per position
/// component - same storage class, same bitcast, no index and no access chain - so a frame that covers says
/// the fault is specific to arrays, and a frame that does not says it is `Function` storage itself.
pub fn scalar_transform(words: &[u32]) -> Result<Vec<u32>, ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let mut bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);

    let mut position: Option<u32> = None;
    let mut location0: Option<u32> = None;
    let mut float_type: Option<u32> = None;
    let mut int_type: Option<u32> = None;
    let mut entry_label: Option<usize> = None;
    for (index, (opcode, operands)) in list.iter().enumerate() {
        match *opcode {
            OP_DECORATE if operands.len() >= 3 => {
                if operands[1] == DECORATION_BUILTIN && operands[2] == BUILTIN_POSITION {
                    position = Some(operands[0]);
                }
                if operands[1] == DECORATION_LOCATION && operands[2] == 0 {
                    location0 = Some(operands[0]);
                }
            }
            OP_TYPE_FLOAT if operands.len() >= 2 && operands[1] == 32 => float_type = Some(operands[0]),
            OP_TYPE_INT if operands.len() >= 3 && operands[1] == 32 && operands[2] == 0 => int_type = Some(operands[0]),
            OP_LABEL if entry_label.is_none() => entry_label = Some(index),
            _ => {}
        }
    }
    let position = position.ok_or(ScreenEditError::NoPosition)?;
    let location0 = location0.ok_or(ScreenEditError::NoPosition)?;
    let float_type = float_type.ok_or(ScreenEditError::NoFloatType)?;
    let int_type = int_type.ok_or(ScreenEditError::NoFloatType)?;
    let entry_label = entry_label.ok_or(ScreenEditError::NoFunction)?;

    let mut rooted: Vec<u32> = vec![position];
    let mut changed = true;
    while changed {
        changed = false;
        for (opcode, operands) in &list {
            if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 3 {
                if rooted.contains(&operands[2]) && !rooted.contains(&operands[1]) {
                    rooted.push(operands[1]);
                    changed = true;
                }
            }
        }
    }
    let store = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .ok_or(ScreenEditError::NoStore)?;

    let mut loaded: Option<(usize, u32, u32)> = None;
    for (index, (opcode, operands)) in list.iter().enumerate() {
        if *opcode != OP_LOAD || operands.len() < 3 {
            continue;
        }
        let pointer = operands[2];
        let root = if pointer == location0 {
            Some(pointer)
        } else {
            list.iter()
                .find(|(op, o)| *op == OP_ACCESS_CHAIN && o.len() >= 3 && o[1] == pointer)
                .map(|(_, o)| o[2])
        };
        if root == Some(location0) {
            loaded = Some((index, operands[1], operands[0]));
            break;
        }
    }
    let (load_at, loaded_id, loaded_type) = loaded.ok_or(ScreenEditError::UnnamedValue)?;
    if load_at > store {
        return Err(ScreenEditError::UnnamedValue);
    }

    let pointer_type = list
        .iter()
        .find(|(opcode, operands)| *opcode == OP_TYPE_POINTER && operands.len() >= 3 && operands[1] == STORAGE_FUNCTION && operands[2] == int_type)
        .map(|(_, operands)| operands[0])
        .ok_or(ScreenEditError::NoFloatType)?;

    let ids: Vec<u32> = (bound..bound + 25).collect();
    bound += 25;
    let variables = &ids[0..4];
    let extracts = &ids[4..8];
    let to_int = &ids[8..12];
    let loads = &ids[12..16];
    let to_float = &ids[16..20];
    let built = ids[24];

    let mut body: Vec<(u16, Vec<u32>)> = Vec::new();
    for lane in 0..4usize {
        body.push((OP_COMPOSITE_EXTRACT, vec![float_type, extracts[lane], loaded_id, lane as u32]));
        body.push((OP_BITCAST, vec![int_type, to_int[lane], extracts[lane]]));
        body.push((OP_STORE, vec![variables[lane], to_int[lane]]));
        body.push((OP_LOAD, vec![int_type, loads[lane], variables[lane]]));
        body.push((OP_BITCAST, vec![float_type, to_float[lane], loads[lane]]));
    }
    body.push((OP_COMPOSITE_CONSTRUCT, vec![loaded_type, built, to_float[0], to_float[1], to_float[2], to_float[3]]));

    for (offset, entry) in body.into_iter().enumerate() {
        list.insert(load_at + 1 + offset, entry);
    }
    list[store + 21].1[1] = built;
    for (lane, variable) in variables.iter().enumerate() {
        list.insert(entry_label + 1 + lane, (OP_VARIABLE, vec![pointer_type, *variable, STORAGE_FUNCTION]));
    }
    Ok(assemble(&header, bound, &list))
}

/// Shrink the title's `Function`-storage spill arrays to 64 elements, and nothing else.
///
/// A labelled control, not a measurement. The two arrays are 1 024 and 512 bytes of `Function` storage per
/// invocation and the highest index the module uses is 59, so 64 keeps every access in range while cutting
/// the private memory to a quarter. A frame that covers after this says the round trip fails on size.
pub fn shrink_arrays(words: &[u32]) -> Result<(Vec<u32>, usize), ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);
    let mut lengths: Vec<u32> = Vec::new();
    for (opcode, operands) in &list {
        if *opcode == OP_TYPE_ARRAY && operands.len() >= 3 {
            lengths.push(operands[2]);
        }
    }
    // Every index the module uses has to stay inside the new length, or the shrink measures an
    // out-of-range read instead of the size of the array.
    let mut constants: Vec<(u32, u32)> = Vec::new();
    let mut pointers: Vec<(u32, u32)> = Vec::new();
    let mut variables: Vec<(u32, u32)> = Vec::new();
    for (opcode, operands) in &list {
        match *opcode {
            OP_CONSTANT if operands.len() >= 3 => constants.push((operands[1], operands[2])),
            OP_TYPE_POINTER if operands.len() >= 3 => pointers.push((operands[0], operands[2])),
            OP_VARIABLE if operands.len() >= 3 => variables.push((operands[1], operands[0])),
            _ => {}
        }
    }
    let mut highest = 0u32;
    for (opcode, operands) in &list {
        if (*opcode != OP_ACCESS_CHAIN && *opcode != OP_IN_BOUNDS_ACCESS_CHAIN) || operands.len() < 4 {
            continue;
        }
        let base = operands[2];
        let variable_type = variables.iter().find(|(id, _)| *id == base).map(|(_, kind)| *kind).unwrap_or(base);
        let pointee = pointers.iter().find(|(id, _)| *id == variable_type).map(|(_, kind)| *kind);
        if !pointee.map(|kind| lengths.contains(&kind)).unwrap_or(false) {
            continue;
        }
        let index = constants.iter().find(|(id, _)| *id == operands[3]).map(|(_, value)| *value);
        match index {
            Some(value) => highest = highest.max(value),
            None => return Err(ScreenEditError::NoArray),
        }
    }
    if highest >= 64 {
        return Err(ScreenEditError::NoArray);
    }
    let mut shrunk = 0usize;
    for (opcode, operands) in list.iter_mut() {
        if *opcode == OP_CONSTANT && operands.len() >= 3 && lengths.contains(&operands[1]) && operands[2] > 64 {
            operands[2] = 64;
            shrunk += 1;
        }
    }
    if shrunk == 0 {
        return Err(ScreenEditError::NoArray);
    }
    Ok((assemble(&header, bound, &list), shrunk))
}

/// Build the position from the attribute load's components, with a `f32` → `u32` → `f32` round trip.
///
/// A labelled control, not a measurement. `attribute_transform` covers without any bitcast; this inserts the
/// same bitcast the title's stores use, on `lanes` of the four components, so a frame that stops covering
/// says the bitcast is the fault and a frame that covers but is wrong in one axis says it corrupts rather
/// than zeroes.
pub fn bitcast_transform(words: &[u32], lanes: usize) -> Result<Vec<u32>, ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let mut bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);

    let mut position: Option<u32> = None;
    let mut location0: Option<u32> = None;
    let mut float_type: Option<u32> = None;
    let mut int_type: Option<u32> = None;
    for (opcode, operands) in &list {
        if *opcode == OP_DECORATE && operands.len() >= 3 {
            if operands[1] == DECORATION_BUILTIN && operands[2] == BUILTIN_POSITION {
                position = Some(operands[0]);
            }
            if operands[1] == DECORATION_LOCATION && operands[2] == 0 {
                location0 = Some(operands[0]);
            }
        }
        if *opcode == OP_TYPE_FLOAT && operands.len() >= 2 && operands[1] == 32 {
            float_type = Some(operands[0]);
        }
        if *opcode == OP_TYPE_INT && operands.len() >= 3 && operands[1] == 32 && operands[2] == 0 {
            int_type = Some(operands[0]);
        }
    }
    let position = position.ok_or(ScreenEditError::NoPosition)?;
    let location0 = location0.ok_or(ScreenEditError::NoPosition)?;
    let float_type = float_type.ok_or(ScreenEditError::NoFloatType)?;
    let int_type = int_type.ok_or(ScreenEditError::NoFloatType)?;

    let mut rooted: Vec<u32> = vec![position];
    let mut changed = true;
    while changed {
        changed = false;
        for (opcode, operands) in &list {
            if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 3 {
                if rooted.contains(&operands[2]) && !rooted.contains(&operands[1]) {
                    rooted.push(operands[1]);
                    changed = true;
                }
            }
        }
    }
    let store = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .ok_or(ScreenEditError::NoStore)?;

    let mut loaded: Option<(usize, u32, u32)> = None;
    for (index, (opcode, operands)) in list.iter().enumerate() {
        if *opcode != OP_LOAD || operands.len() < 3 {
            continue;
        }
        let pointer = operands[2];
        let root = if pointer == location0 {
            Some(pointer)
        } else {
            list.iter()
                .find(|(op, o)| *op == OP_ACCESS_CHAIN && o.len() >= 3 && o[1] == pointer)
                .map(|(_, o)| o[2])
        };
        if root == Some(location0) {
            loaded = Some((index, operands[1], operands[0]));
            break;
        }
    }
    let (load_at, loaded_id, loaded_type) = loaded.ok_or(ScreenEditError::UnnamedValue)?;
    if load_at > store {
        return Err(ScreenEditError::UnnamedValue);
    }

    let ids: Vec<u32> = (bound..bound + 13).collect();
    bound += 13;
    let extracts = &ids[0..4];
    let to_int = &ids[4..8];
    let to_float = &ids[8..12];
    let built = ids[12];

    let mut body: Vec<(u16, Vec<u32>)> = Vec::new();
    for lane in 0..4usize {
        body.push((OP_COMPOSITE_EXTRACT, vec![float_type, extracts[lane], loaded_id, lane as u32]));
        if lane < lanes {
            body.push((OP_BITCAST, vec![int_type, to_int[lane], extracts[lane]]));
            body.push((OP_BITCAST, vec![float_type, to_float[lane], to_int[lane]]));
        } else {
            body.push((OP_BITCAST, vec![float_type, to_float[lane], extracts[lane]]));
        }
    }
    body.push((OP_COMPOSITE_CONSTRUCT, vec![loaded_type, built, to_float[0], to_float[1], to_float[2], to_float[3]]));

    let body_len = body.len();
    for (offset, entry) in body.into_iter().enumerate() {
        list.insert(load_at + 1 + offset, entry);
    }
    list[store + body_len].1[1] = built;
    Ok(assemble(&header, bound, &list))
}

/// Replace the value stored into `BuiltIn Position` with a composite built directly from the vertex
/// attribute at `Location 0`, and nothing else.
///
/// A labelled control, not a measurement. The title's module carries the attribute through a
/// `Function`-storage array and back before it becomes a position; this control removes that round trip
/// and keeps everything else, so a frame that covers says the attribute load works in this module and
/// the array is the fault. A frame that does not cover says the load is the fault for this module.
pub fn attribute_transform(words: &[u32]) -> Result<Vec<u32>, ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let mut bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);

    let mut position: Option<u32> = None;
    let mut location0: Option<u32> = None;
    let mut float_type: Option<u32> = None;
    for (opcode, operands) in &list {
        if *opcode == OP_DECORATE && operands.len() >= 3 {
            if operands[1] == DECORATION_BUILTIN && operands[2] == BUILTIN_POSITION {
                position = Some(operands[0]);
            }
            if operands[1] == DECORATION_LOCATION && operands[2] == 0 {
                location0 = Some(operands[0]);
            }
        }
        if *opcode == OP_TYPE_FLOAT && operands.len() >= 2 && operands[1] == 32 {
            float_type = Some(operands[0]);
        }
    }
    let position = position.ok_or(ScreenEditError::NoPosition)?;
    let location0 = location0.ok_or(ScreenEditError::NoPosition)?;
    let float_type = float_type.ok_or(ScreenEditError::NoFloatType)?;

    let mut rooted: Vec<u32> = vec![position];
    let mut changed = true;
    while changed {
        changed = false;
        for (opcode, operands) in &list {
            if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 3 {
                if rooted.contains(&operands[2]) && !rooted.contains(&operands[1]) {
                    rooted.push(operands[1]);
                    changed = true;
                }
            }
        }
    }
    let store = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .ok_or(ScreenEditError::NoStore)?;

    let mut loaded: Option<(usize, u32, u32)> = None;
    for (index, (opcode, operands)) in list.iter().enumerate() {
        if *opcode != OP_LOAD || operands.len() < 3 {
            continue;
        }
        let pointer = operands[2];
        let root = if pointer == location0 {
            Some(pointer)
        } else {
            list.iter()
                .find(|(op, o)| *op == OP_ACCESS_CHAIN && o.len() >= 3 && o[1] == pointer)
                .map(|(_, o)| o[2])
        };
        if root == Some(location0) {
            loaded = Some((index, operands[1], operands[0]));
            break;
        }
    }
    let (load_at, loaded_id, loaded_type) = loaded.ok_or(ScreenEditError::UnnamedValue)?;
    // The composite has to be built where the load's value exists. A module whose attribute load comes
    // after the position store is a module whose position does not come from the attribute, and inserting
    // there produces a module that reads an id before its producer - which the driver's compiler faults on
    // rather than refusing.
    if load_at > store {
        return Err(ScreenEditError::UnnamedValue);
    }

    let ids: Vec<u32> = (bound..bound + 5).collect();
    bound += 5;
    let (e0, e1, e2, e3, built) = (ids[0], ids[1], ids[2], ids[3], ids[4]);
    let body = vec![
        (OP_COMPOSITE_EXTRACT, vec![float_type, e0, loaded_id, 0]),
        (OP_COMPOSITE_EXTRACT, vec![float_type, e1, loaded_id, 1]),
        (OP_COMPOSITE_EXTRACT, vec![float_type, e2, loaded_id, 2]),
        (OP_COMPOSITE_EXTRACT, vec![float_type, e3, loaded_id, 3]),
        (OP_COMPOSITE_CONSTRUCT, vec![loaded_type, built, e0, e1, e2, e3]),
    ];
    for (offset, entry) in body.into_iter().enumerate() {
        list.insert(load_at + 1 + offset, entry);
    }
    list[store + 5].1[1] = built;
    Ok(assemble(&header, bound, &list))
}

/// Replace the value stored into `BuiltIn Position` with a triangle computed from `gl_VertexIndex`.
///
/// A labelled control, not a measurement. The title's own module keeps its entry point, its varyings, its
/// spill array, its pipeline and its fragment stage; the only thing that changes is where the position
/// comes from. If this paints, the module's structure and its pipeline are sound and the attribute path
/// is the fault. If it does not paint, the module or its pipeline is the fault whatever it computes.
/// Neither outcome is ambiguous, which is what makes it worth a window.
pub fn index_transform(words: &[u32]) -> Result<Vec<u32>, ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let mut bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);

    let mut position: Option<u32> = None;
    let mut vertex_index: Option<u32> = None;
    let mut float_type: Option<u32> = None;
    let mut bool_type: Option<u32> = None;
    let mut int_type: Option<u32> = None;
    let mut variables: Vec<(u32, u32)> = Vec::new();
    let mut pointers: Vec<(u32, u32)> = Vec::new();
    let mut vectors: Vec<(u32, u32)> = Vec::new();
    for (opcode, operands) in &list {
        match *opcode {
            OP_DECORATE if operands.len() >= 3 && operands[1] == DECORATION_BUILTIN => {
                if operands[2] == BUILTIN_POSITION {
                    position = Some(operands[0]);
                }
                if operands[2] == BUILTIN_VERTEX_INDEX {
                    vertex_index = Some(operands[0]);
                }
            }
            OP_TYPE_FLOAT if operands.len() >= 2 && operands[1] == 32 => float_type = Some(operands[0]),
            OP_TYPE_BOOL if !operands.is_empty() => bool_type = Some(operands[0]),
            OP_TYPE_INT if operands.len() >= 3 && operands[1] == 32 => int_type = Some(operands[0]),
            OP_VARIABLE if operands.len() >= 3 => variables.push((operands[1], operands[0])),
            OP_TYPE_POINTER if operands.len() >= 3 => pointers.push((operands[0], operands[2])),
            OP_TYPE_VECTOR if operands.len() >= 3 => vectors.push((operands[0], operands[2])),
            _ => {}
        }
    }
    let position = position.ok_or(ScreenEditError::NoPosition)?;
    let vertex_index = vertex_index.ok_or(ScreenEditError::NoPosition)?;
    let float_type = float_type.ok_or(ScreenEditError::NoFloatType)?;
    let bool_type = bool_type.ok_or(ScreenEditError::NoFloatType)?;
    let int_type = int_type.ok_or(ScreenEditError::NoFloatType)?;

    let mut rooted: Vec<u32> = vec![position];
    let mut changed = true;
    while changed {
        changed = false;
        for (opcode, operands) in &list {
            if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 3 {
                if rooted.contains(&operands[2]) && !rooted.contains(&operands[1]) {
                    rooted.push(operands[1]);
                    changed = true;
                }
            }
        }
    }
    let stores: Vec<usize> = list
        .iter()
        .enumerate()
        .filter(|(_, (opcode, operands))| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .map(|(index, _)| index)
        .collect();
    if stores.is_empty() {
        return Err(ScreenEditError::NoStore);
    }
    if stores.len() > 1 {
        return Err(ScreenEditError::SeveralStores(stores.len()));
    }
    let store = stores[0];
    let value = list[store].1[1];

    let mut value_type: Option<u32> = None;
    for (opcode, operands) in &list {
        let writes = matches!(*opcode,
            OP_COMPOSITE_CONSTRUCT | OP_COMPOSITE_EXTRACT | OP_F_MUL | OP_F_SUB | OP_F_ADD | 79 | 83 | 61 | 169 | 124);
        if writes && operands.len() > 1 && operands[1] == value {
            value_type = Some(operands[0]);
            break;
        }
    }
    let value_type = value_type.ok_or(ScreenEditError::UnnamedValue)?;
    let components = vectors
        .iter()
        .find(|(ident, _)| *ident == value_type)
        .map(|(_, count)| *count)
        .ok_or_else(|| ScreenEditError::NotVector(String::from("not a vector type")))?;
    if components != 4 {
        return Err(ScreenEditError::NotVector(format!("{components} components")));
    }

    // The vertex index arrives through a pointer to an integer; the load's result type is that pointee,
    // named from the module rather than assumed.
    let index_pointer = variables
        .iter()
        .find(|(ident, _)| *ident == vertex_index)
        .map(|(_, pointer)| *pointer)
        .ok_or(ScreenEditError::NoPosition)?;
    let index_type = pointers
        .iter()
        .find(|(ident, _)| *ident == index_pointer)
        .map(|(_, pointee)| *pointee)
        .ok_or(ScreenEditError::NoPosition)?;

    let ids: Vec<u32> = (bound..bound + 12).collect();
    let (c_zero_i, c_one_i, c_two_i, c_neg, c_pos, c_zero_f, loaded, is_two, is_zero, x, y, built) = (
        ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6], ids[7], ids[8], ids[9], ids[10], ids[11],
    );
    bound += 12;

    let constants = vec![
        (OP_CONSTANT, vec![index_type, c_zero_i, 0u32]),
        (OP_CONSTANT, vec![index_type, c_one_i, 1u32]),
        (OP_CONSTANT, vec![index_type, c_two_i, 2u32]),
        (OP_CONSTANT, vec![float_type, c_neg, (-1.0f32).to_bits()]),
        (OP_CONSTANT, vec![float_type, c_pos, 1.0f32.to_bits()]),
        (OP_CONSTANT, vec![float_type, c_zero_f, 0u32]),
    ];
    let insert_at = list
        .iter()
        .position(|(opcode, _)| *opcode == OP_FUNCTION)
        .ok_or(ScreenEditError::NoFunction)?;
    for (offset, entry) in constants.into_iter().enumerate() {
        list.insert(insert_at + offset, entry);
    }
    let store = list
        .iter()
        .position(|(opcode, operands)| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
        .ok_or(ScreenEditError::NoStore)?;

    let body = vec![
        (OP_LOAD, vec![index_type, loaded, vertex_index]),
        (OP_I_EQUAL, vec![bool_type, is_two, loaded, c_two_i]),
        (OP_I_EQUAL, vec![bool_type, is_zero, loaded, c_zero_i]),
        (OP_SELECT, vec![float_type, x, is_two, c_pos, c_neg]),
        (OP_SELECT, vec![float_type, y, is_zero, c_pos, c_neg]),
        (OP_COMPOSITE_CONSTRUCT, vec![value_type, built, x, y, c_zero_f, c_pos]),
    ];
    for (offset, entry) in body.into_iter().enumerate() {
        list.insert(store + offset, entry);
    }
    let store = store + 6;
    list[store].1[1] = built;

    let _ = (c_one_i, variables);
    Ok(assemble(&header, bound, &list))
}

const OP_LOAD: u16 = 61;
const OP_I_EQUAL: u16 = 170;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_FUNCTION_END: u16 = 56;
const OP_RETURN_VALUE: u16 = 254;
const OP_CONSTANT_NULL: u16 = 46;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_UNDEF: u16 = 1;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_INSERT: u16 = 83;
const OP_BITCAST: u16 = 124;
const OP_S_NEGATE: u16 = 126;
const OP_I_ADD: u16 = 128;
const OP_F_DIV: u16 = 132;
const OP_F_REM: u16 = 134;
const OP_F_NEGATE: u16 = 127;
const OP_SELECT: u16 = 169;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_U_TO_F: u16 = 111;
const OP_CONVERT_S_TO_F: u16 = 112;
const STORAGE_INPUT: u32 = 1;
const STORAGE_OUTPUT: u32 = 3;
const STORAGE_FUNCTION: u32 = 7;
const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_STORAGE_BUFFER: u32 = 12;
const DECORATION_LOCATION: u32 = 30;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const OP_CONSTANT_COMPOSITE: u16 = 44;

/// Replace the value stored into the vertex stage's `Location 1` output with a constant `(0.5, 0.5, 0, 1)`.
///
/// A labelled control, not a measurement. The port binds layout element index to shader `Location`, so the
/// title's colour at `+12` lands on `Location 1` and is forwarded as the varying the fragment samples with.
/// This writes a known UV into that output whatever the module computed: a frame that changes says the varying
/// reaches the fragment and the mapping is the fault; a frame that does not says the fragment is not sampling
/// at all, and the wall is somewhere else.
pub fn varying_transform(words: &[u32]) -> Result<Vec<u32>, ScreenEditError> {
    let header: Vec<u32> = words.iter().take(5).copied().collect();
    let mut bound = *words.get(3).ok_or(ScreenEditError::NoFunction)?;
    let mut list = instructions(words);

    let mut output: Option<u32> = None;
    for (opcode, operands) in &list {
        if *opcode == OP_DECORATE
            && operands.len() >= 3
            && operands[1] == DECORATION_LOCATION
            && operands[2] == 1
        {
            // Both the input and the output carry `Location 1`; only the output is the varying the fragment
            // samples with, and taking the last decoration by id picks the input.
            let candidate = operands[0];
            let is_output = list.iter().any(|(op, operands)| {
                *op == OP_VARIABLE && operands.len() >= 3 && operands[1] == candidate && operands[2] == STORAGE_OUTPUT
            });
            if is_output {
                output = Some(candidate);
            }
        }
    }
    let output = output.ok_or(ScreenEditError::NoVarying)?;

    let pointer = list
        .iter()
        .find(|(opcode, operands)| *opcode == OP_VARIABLE && operands.len() >= 2 && operands[1] == output)
        .map(|(_, operands)| operands[0])
        .ok_or(ScreenEditError::NoVarying)?;
    let vector = list
        .iter()
        .find(|(opcode, operands)| *opcode == OP_TYPE_POINTER && operands.len() >= 3 && operands[0] == pointer)
        .map(|(_, operands)| operands[2])
        .ok_or(ScreenEditError::NoVarying)?;
    let (lanes, float) = list
        .iter()
        .find(|(opcode, operands)| *opcode == OP_TYPE_VECTOR && operands.len() >= 3 && operands[0] == vector)
        .map(|(_, operands)| (operands[2], operands[1]))
        .ok_or_else(|| ScreenEditError::NotVector("Location 1 is not a vector".to_owned()))?;
    if lanes != 4 {
        return Err(ScreenEditError::NotVector(format!("Location 1 has {lanes} lanes")));
    }
    let width = list
        .iter()
        .find(|(opcode, operands)| *opcode == OP_TYPE_FLOAT && operands.len() >= 2 && operands[0] == float)
        .map(|(_, operands)| operands[1])
        .ok_or(ScreenEditError::NoFloatType)?;
    if width != 32 {
        return Err(ScreenEditError::NotFloat(format!("Location 1's components are {width}-bit")));
    }

    let half = bound;
    let zero = bound + 1;
    let one = bound + 2;
    let composite = bound + 3;
    bound += 4;

    let mut stores = 0usize;
    for (opcode, operands) in list.iter_mut() {
        if *opcode == OP_STORE && operands.len() >= 2 && operands[0] == output {
            operands[1] = composite;
            stores += 1;
        }
    }
    if stores == 0 {
        return Err(ScreenEditError::NoStore);
    }

    let at = list
        .iter()
        .position(|(opcode, _)| *opcode == OP_VARIABLE)
        .ok_or(ScreenEditError::NoFunction)?;
    let inserted: Vec<(u16, Vec<u32>)> = vec![
        (OP_CONSTANT, vec![float, half, 0x3F00_0000]),
        (OP_CONSTANT, vec![float, zero, 0x0000_0000]),
        (OP_CONSTANT, vec![float, one, 0x3F80_0000]),
        (OP_CONSTANT_COMPOSITE, vec![vector, composite, half, half, zero, one]),
    ];
    for (offset, instruction) in inserted.into_iter().enumerate() {
        list.insert(at + offset, instruction);
    }
    Ok(assemble(&header, bound, &list))
}

/// The opcodes whose result id is their second operand. Only these are indexed as producers: a type's result id is
/// its *first* operand, and indexing types as values would let a walk follow a type id as if it were data.
fn produces_value(opcode: u16) -> bool {
    matches!(
        opcode,
        OP_UNDEF
            | OP_CONSTANT
            | OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_FUNCTION_PARAMETER
            | OP_CONSTANT_NULL
            | OP_FUNCTION_CALL
            | OP_LOAD
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_VECTOR_SHUFFLE
            | OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_COMPOSITE_INSERT
            | OP_CONVERT_F_TO_U
            | OP_CONVERT_F_TO_S
            | OP_CONVERT_U_TO_F
            | OP_CONVERT_S_TO_F
            | OP_BITCAST
            | OP_S_NEGATE
            | OP_I_ADD
            | OP_F_ADD
            | OP_F_SUB
            | OP_F_MUL
            | OP_F_DIV
            | OP_F_REM
            | OP_F_NEGATE
            | OP_SELECT
            | 95
            | 113
            | 128
            | 130
            | 132
            | 194
            | 151
            | 166
            | 167
            | 170
            | 171
            | 174
            | 176
            | 178
            | 180
            | 184
            | 196
            | 197
            | 199
            | 203
            | 245
    )
}

/// The opcodes that carry no value result, so a module containing one is not a gap in the producer table. Everything
/// else must be indexed, and a module containing an opcode in neither list is refused rather than walked: a table is
/// only as good as the check that it covers the input.
fn carries_no_result(opcode: u16) -> bool {
    matches!(
        opcode,
        5 | 6 | 7 | 10 | 11 | 12 | 14 | 15 | 16 | 17 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30
            | 31 | 32 | 33 | 54 | 56 | 59 | 62 | 71 | 72 | 246 | 247 | 248 | 249 | 250 | 251 | 252 | 253
            | 254
    )
}

/// Classify what feeds the module's `BuiltIn Position` store, and record every edge the walk took.
///
/// The trace is not decoration: a verdict without its chain cannot be checked, and a walk that follows the wrong
/// edge gives a confident answer that is worse than `Unknown`. Each line names an id, the opcode that produced it,
/// and — for a load — the variable it read, that variable's storage class and its decoration.
pub fn position_chain(words: &[u32]) -> (PositionSource, Vec<String>) {
    let list = instructions(words);
    let mut trace: Vec<String> = Vec::new();
    // Completeness before the walk: a table is only as good as the check that it covers the input. An opcode the
    // module contains and neither table names is refused here, by number, rather than silently ending a chain.
    let mut unindexed: Vec<u16> = Vec::new();
    for (opcode, _) in &list {
        if !produces_value(*opcode) && !carries_no_result(*opcode) && !unindexed.contains(opcode) {
            unindexed.push(*opcode);
        }
    }
    if !unindexed.is_empty() {
        trace.push(format!("unindexed-opcodes={unindexed:?}"));
        return (PositionSource::Unknown, trace);
    }
    let mut position: Option<u32> = None;
    let mut producers: Vec<(u32, u16, Vec<u32>)> = Vec::new();
    let mut variables: Vec<(u32, u32)> = Vec::new();
    let mut decorations: Vec<(u32, u32, u32)> = Vec::new();
    for (opcode, operands) in &list {
        match *opcode {
            OP_DECORATE if operands.len() >= 3 => {
                decorations.push((operands[0], operands[1], operands[2]));
                if operands[1] == DECORATION_BUILTIN && operands[2] == BUILTIN_POSITION {
                    position = Some(operands[0]);
                }
            }
            OP_VARIABLE if operands.len() >= 3 => variables.push((operands[1], operands[2])),
            opcode if produces_value(opcode) && operands.len() >= 2 && operands[1] != 0 => {
                producers.push((operands[1], opcode, operands.clone()));
            }
            _ => {}
        }
    }
    let Some(position) = position else {
        trace.push(String::from("no BuiltIn Position decoration"));
        return (PositionSource::Unknown, trace);
    };
    trace.push(format!("position=var{position}"));

    let mut rooted: Vec<u32> = vec![position];
    let mut changed = true;
    while changed {
        changed = false;
        for (opcode, operands) in &list {
            if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && operands.len() >= 3 {
                if rooted.contains(&operands[2]) && !rooted.contains(&operands[1]) {
                    rooted.push(operands[1]);
                    changed = true;
                }
            }
        }
    }
    let Some(store) = list
        .iter()
        .find(|(opcode, operands)| *opcode == OP_STORE && !operands.is_empty() && rooted.contains(&operands[0]))
    else {
        trace.push(String::from("no store into the position variable"));
        return (PositionSource::Unknown, trace);
    };
    let Some(value) = store.1.get(1).copied() else {
        trace.push(String::from("the position store carries no value"));
        return (PositionSource::Unknown, trace);
    };
    trace.push(format!("store value={value}"));

    let producer = |id: u32| producers.iter().find(|(result, _, _)| *result == id);
    let root_of = |id: u32| {
        let mut current = id;
        for _ in 0..16 {
            match producer(current) {
                Some((_, opcode, operands))
                    if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN)
                        && operands.len() >= 3 =>
                {
                    current = operands[2];
                }
                _ => break,
            }
        }
        current
    };
    // The slot, not the variable: every store to a scratch array goes through an `OpAccessChain`, so a walk that
    // keys stores by their root variable sees forty-one stores to one name and picks the wrong one. The path is the
    // root variable plus the index operands, outermost first.
    let path_of = |id: u32| -> (u32, Vec<u32>) {
        let mut indices: Vec<u32> = Vec::new();
        let mut current = id;
        for _ in 0..16 {
            match producer(current) {
                Some((_, opcode, operands))
                    if (*opcode == OP_ACCESS_CHAIN || *opcode == OP_IN_BOUNDS_ACCESS_CHAIN)
                        && operands.len() >= 3 =>
                {
                    let mut here: Vec<u32> = operands[3..].to_vec();
                    here.extend(indices);
                    indices = here;
                    current = operands[2];
                }
                _ => break,
            }
        }
        (current, indices)
    };
    let storage_name = |class: u32| match class {
        STORAGE_UNIFORM_CONSTANT => "uniform-constant",
        STORAGE_INPUT => "input",
        STORAGE_UNIFORM => "uniform",
        STORAGE_OUTPUT => "output",
        STORAGE_FUNCTION => "function",
        STORAGE_STORAGE_BUFFER => "storage-buffer",
        _ => "other",
    };
    // The position variable's own storage and decoration, and every load that reads it. A vertex stage that loads
    // the position it is about to store is reading an output that has not been written, and that is a fact about
    // the module worth printing before any verdict about where the value came from.
    let position_storage = variables.iter().find(|(id, _)| *id == position).map(|(_, class)| *class);
    trace.push(format!(
        "position=var{position} storage={} builtin=Position",
        position_storage
            .map(|class| format!("{}({class})", storage_name(class)))
            .unwrap_or_else(|| String::from("not-a-variable"))
    ));
    let mut offset = 5usize;
    while offset < words.len() {
        let word = words[offset];
        let opcode = (word & 0xFFFF) as u16;
        let length = (word >> 16) as usize;
        if length == 0 || offset + length > words.len() {
            break;
        }
        let operands = &words[offset + 1..offset + length];
        if opcode == OP_LOAD && operands.len() >= 3 && root_of(operands[2]) == position {
            trace.push(format!(
                "load-of-position word={offset} result={} pointer={}",
                operands[1], operands[2]
            ));
        }
        offset += length;
    }

    let mut attribute = false;
    let mut descriptor = false;
    let mut vertex_id = false;
    let mut constant = false;
    // A call's arguments are not the source of its result: the callee's `OpReturnValue` is. The ranges below are
    // what lets the walk descend into a callee instead of following its arguments.
    let mut functions: Vec<(u32, usize, usize)> = Vec::new();
    let mut open: Option<(u32, usize)> = None;
    for (index, (opcode, operands)) in list.iter().enumerate() {
        match *opcode {
            OP_FUNCTION if operands.len() >= 2 => open = Some((operands[1], index)),
            OP_FUNCTION_END => {
                if let Some((id, start)) = open.take() {
                    functions.push((id, start, index));
                }
            }
            _ => {}
        }
    }
    let returned = |callee: u32| {
        let (_, start, end) = *functions.iter().find(|(id, _, _)| *id == callee)?;
        list[start..end]
            .iter()
            .find(|(opcode, operands)| *opcode == OP_RETURN_VALUE && !operands.is_empty())
            .map(|(_, operands)| operands[0])
    };
    let mut terminal: Option<(u32, u16, &'static str)> = None;
    let mut descents = 0usize;
    let mut seen: Vec<u32> = vec![value];
    let mut at = 0usize;
    while at < seen.len() && at < 4096 {
        let id = seen[at];
        at += 1;
        let Some((_, opcode, operands)) = producer(id) else {
            trace.push(format!("id{id} has no producer in this module"));
            terminal.get_or_insert((id, 0, "no-producer"));
            continue;
        };
        trace.push(format!("id{id} op{opcode}"));
        match *opcode {
            OP_CONSTANT | OP_CONSTANT_NULL | OP_UNDEF => constant = true,
            OP_FUNCTION_CALL => {
                let callee = operands.get(2).copied().unwrap_or(0);
                if descents >= 8 {
                    trace.push(format!("call id{id} callee=fn{callee} depth-cap"));
                    terminal.get_or_insert((id, OP_FUNCTION_CALL, "call-depth-cap"));
                    continue;
                }
                match returned(callee) {
                    Some(result) => {
                        descents += 1;
                        trace.push(format!("call id{id} callee=fn{callee} returns={result}"));
                        if !seen.contains(&result) {
                            seen.push(result);
                        }
                    }
                    None => {
                        trace.push(format!("call id{id} callee=fn{callee} no-return-value"));
                        terminal.get_or_insert((id, OP_FUNCTION_CALL, "callee-has-no-return-value"));
                    }
                }
            }
            OP_LOAD => {
                let Some(pointer) = operands.get(2).copied() else { continue };
                let root = root_of(pointer);
                let storage = variables.iter().find(|(result, _)| *result == root).map(|(_, class)| *class);
                let decorated = |decoration: u32, argument: Option<u32>| {
                    decorations.iter().any(|(target, kind, value)| {
                        *target == root && *kind == decoration && argument.map(|a| a == *value).unwrap_or(true)
                    })
                };
                let decoration = if decorated(DECORATION_LOCATION, None) {
                    "location"
                } else if decorated(DECORATION_BUILTIN, Some(BUILTIN_VERTEX_INDEX)) {
                    "vertex-index"
                } else if decorated(DECORATION_BUILTIN, None) {
                    "builtin"
                } else {
                    "none"
                };
                trace.push(format!(
                    "load ptr{pointer} root=var{root} storage={} decoration={decoration}",
                    storage
                        .map(|class| format!("{}({class})", storage_name(class)))
                        .unwrap_or_else(|| String::from("not-a-variable"))
                ));
                match storage {
                    Some(STORAGE_INPUT) => {
                        if decoration == "location" {
                            attribute = true;
                        } else if decoration == "vertex-index" {
                            vertex_id = true;
                        }
                    }
                    // A `Function` variable is the translator's own scratch: the fetched value is stored into it and
                    // loaded back. Following the stores is the difference between naming the source and answering
                    // `unknown` for a module that has one.
                    Some(STORAGE_FUNCTION) => {
                        // The reaching store to this slot, not to the variable: a scratch array is written through
                        // access chains, and matching on the root alone picks whichever store came last anywhere in
                        // the array. The last store to the same path before the load is the reaching definition for
                        // straight-line code, and a slot with none holds its initialiser, which is a constant.
                        let load_at = list.iter().position(|(opcode, operands)| {
                            *opcode == OP_LOAD && operands.len() >= 2 && operands[1] == id
                        });
                        let want = path_of(pointer);
                        let mut reaching: Option<(usize, u32)> = None;
                        let mut same_root = 0usize;
                        for (index, (opcode, operands)) in list.iter().enumerate() {
                            if *opcode != OP_STORE || operands.len() < 2 {
                                continue;
                            }
                            let (store_root, store_path) = path_of(operands[0]);
                            if store_root != root {
                                continue;
                            }
                            same_root += 1;
                            if store_path != want.1 {
                                continue;
                            }
                            if load_at.map(|at| index < at).unwrap_or(true) {
                                reaching = Some((index, operands[1]));
                            }
                        }
                        match reaching {
                            Some((index, stored)) => {
                                trace.push(format!(
                                    "scratch root=var{root} slot={:?} reaching store at {index} value={stored} of {same_root} stores to the variable",
                                    want.1
                                ));
                                if !seen.contains(&stored) {
                                    seen.push(stored);
                                }
                            }
                            None => {
                                trace.push(format!(
                                    "scratch root=var{root} slot={:?} has no reaching store of {same_root} stores to the variable",
                                    want.1
                                ));
                                constant = true;
                            }
                        }
                    }
                    Some(STORAGE_UNIFORM_CONSTANT) | Some(STORAGE_UNIFORM) | Some(STORAGE_STORAGE_BUFFER) => {
                        descriptor = true;
                    }
                    _ => {}
                }
            }
            _ => {
                let mut followed = 0usize;
                for operand in operands.iter().skip(2) {
                    if *operand != 0 && !seen.contains(operand) {
                        seen.push(*operand);
                        followed += 1;
                    }
                }
                if followed == 0 {
                    terminal.get_or_insert((id, *opcode, "leaf-not-a-source"));
                }
            }
        }
    }

    let source = if attribute {
        PositionSource::Attribute
    } else if descriptor {
        PositionSource::Descriptor
    } else if vertex_id {
        PositionSource::VertexId
    } else if constant {
        PositionSource::Constant
    } else {
        PositionSource::Unknown
    };
    trace.push(format!("source={}", source.name()));
    if source == PositionSource::Unknown {
        match terminal {
            Some((id, opcode, why)) => trace.push(format!("terminal id{id} op{opcode} why={why}")),
            None => trace.push(String::from("terminal none: the walk reached no leaf")),
        }
    }
    (source, trace)
}

/// The verdict alone, for the gate that only needs to know whether the transform is correct here.
pub fn position_source(words: &[u32]) -> PositionSource {
    position_chain(words).0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three modules the Python pass was gated on, and the files that gate produced. Bit-for-bit equality
    /// with a numerically-gated artefact is the strongest check available without a second evaluator in Rust: if
    /// this port ever disagrees with the pass whose numbers were checked by evaluation, this test fails.
    const PAIRS: [(&str, &str); 3] = [
        ("vertex-fnv-0x023bb6812ac4334e.vert.spv", "screen-023bb6812ac4334e.vert.spv"),
        ("vertex-fnv-0x506e5cf56232f0a7.vert.spv", "screen-506e5cf56232f0a7.vert.spv"),
        ("vertex-fnv-0xd30e02745bf8da45.vert.spv", "screen-d30e02745bf8da45.vert.spv"),
    ];

    fn read(path: &str) -> Option<Vec<u32>> {
        let bytes = std::fs::read(path).ok()?;
        Some(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    #[test]
    fn reproduces_the_gated_edit() {
        let root = std::env::var("XBOX51_MODULES").unwrap_or_else(|_| "I:/tmp/gate".to_owned());
        let mut checked = 0;
        for (source, gated) in PAIRS {
            let Some(words) = read(&format!("{root}/{source}")) else { continue };
            let Some(expected) = read(&format!("{root}/{gated}")) else { continue };
            let edited = screen_transform(&words, (3840, 2160)).expect("the pass refused a module it was gated on");
            assert_eq!(edited.len(), expected.len(), "{source}: word count differs from the gated file");
            if edited != expected {
                let at = edited.iter().zip(expected.iter()).position(|(a, b)| a != b).unwrap_or(0);
                panic!(
                    "{source}: first difference at word {at}: port={:#010x} gated={:#010x} (bound port={} gated={})",
                    edited[at], expected[at], edited[3], expected[3]
                );
            }
            checked += 1;
        }
        assert!(checked > 0, "no module pair was available to check");
    }

    #[test]
    fn refuses_a_module_with_no_position() {
        let words: Vec<u32> = vec![0x0723_0203, 0x0001_0000, 0, 10, 0, (1 << 16) | u32::from(OP_FUNCTION)];
        assert_eq!(screen_transform(&words, (1920, 1080)), Err(ScreenEditError::NoPosition));
        assert_eq!(index_transform(&words), Err(ScreenEditError::NoPosition));
    }

    /// The index control, run on the module the transform was gated on: the position must come from
    /// `gl_VertexIndex` and nothing else may change. The edited words are written beside the gated files so the
    /// Python evaluator can be pointed at them, and the structural properties are asserted here so a broken edit
    /// fails before a window is spent on it.
    #[test]
    fn the_index_control_replaces_only_the_position() {
        let root = std::env::var("XBOX51_MODULES").unwrap_or_else(|_| "I:/tmp/gate".to_owned());
        let source = format!("{root}/vertex-fnv-0x506e5cf56232f0a7.vert.spv");
        let Some(words) = read(&source) else { return };
        let edited = index_transform(&words).expect("the index control refused the gated module");
        assert_eq!(
            instructions(&edited).len(),
            instructions(&words).len() + 12,
            "the edit did not add exactly twelve instructions"
        );
        assert_eq!(edited[3], words[3] + 12, "the bound does not cover the twelve new ids");
        let before = instructions(&words);
        let after = instructions(&edited);
        let stores = |list: &[(u16, Vec<u32>)]| {
            list.iter()
                .filter(|(opcode, operands)| *opcode == OP_STORE && operands.len() >= 2)
                .map(|(_, operands)| (operands[0], operands[1]))
                .collect::<Vec<_>>()
        };
        let (was, now) = (stores(&before), stores(&after));
        assert_eq!(was.len(), now.len(), "the edit changed the number of stores");
        let changed = was.iter().zip(now.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(changed, 1, "the edit changed {changed} stores, and it must change exactly one");
        // The new value is the composite the edit built, and it is the last id the edit added.
        let built = words[3] + 11;
        assert!(now.iter().any(|(_, value)| *value == built), "the store does not take the built composite");
        let path = format!("{root}/index-506e5cf56232f0a7.vert.spv");
        let bytes: Vec<u8> = edited.iter().flat_map(|word| word.to_le_bytes()).collect();
        let _ = std::fs::write(&path, bytes);
    }

    /// A module whose position store reads one value, built so the classifier's walk has exactly one path to
    /// follow. The three variants differ only in where that value is loaded from, which is the whole question the
    /// classifier answers.
    fn module_with_position_from(source: &str) -> Vec<u32> {
        let mut list: Vec<(u16, Vec<u32>)> = vec![
            (OP_TYPE_FLOAT, vec![1, 32]),
            (OP_TYPE_VECTOR, vec![2, 1, 4]),
            (OP_TYPE_POINTER, vec![3, 7, 2]),
            (OP_VARIABLE, vec![3, 5, 7]),
            (OP_DECORATE, vec![5, DECORATION_BUILTIN, BUILTIN_POSITION]),
        ];
        match source {
            "attribute" => {
                list.push((OP_TYPE_POINTER, vec![4, STORAGE_INPUT, 2]));
                list.push((OP_VARIABLE, vec![4, 6, STORAGE_INPUT]));
                list.push((OP_DECORATE, vec![6, DECORATION_LOCATION, 0]));
                list.push((OP_LOAD, vec![2, 7, 6]));
            }
            "descriptor" => {
                list.push((OP_TYPE_POINTER, vec![4, STORAGE_STORAGE_BUFFER, 2]));
                list.push((OP_VARIABLE, vec![4, 6, STORAGE_STORAGE_BUFFER]));
                list.push((OP_LOAD, vec![2, 7, 6]));
            }
            "vertexid" => {
                list.push((OP_TYPE_POINTER, vec![4, STORAGE_INPUT, 2]));
                list.push((OP_VARIABLE, vec![4, 6, STORAGE_INPUT]));
                list.push((OP_DECORATE, vec![6, DECORATION_BUILTIN, BUILTIN_VERTEX_INDEX]));
                list.push((OP_LOAD, vec![2, 7, 6]));
            }
            _ => list.push((OP_CONSTANT_NULL, vec![2, 7])),
        }
        list.push((OP_STORE, vec![5, 7]));
        assemble(&[0x0723_0203, 0x0001_0000, 0, 16, 0], 16, &list)
    }

    #[test]
    fn names_the_source_of_the_three_gated_modules() {
        let root = std::env::var("XBOX51_MODULES").unwrap_or_else(|_| "I:/tmp/gate".to_owned());
        for (source, _) in PAIRS {
            let Some(words) = read(&format!("{root}/{source}")) else { continue };
            let (verdict, trace) = position_chain(&words);
            println!("{source}: {}", verdict.name());
            for line in trace {
                println!("    {line}");
            }
        }
    }

    /// The false-positive shape: a module that loads an `Input` — as nearly every vertex module does — but whose
    /// position store takes a constant. A walk that asks "does this module read an input" answers `attribute` here,
    /// and that answer would transform a constant position and call it a fix.
    #[test]
    fn an_input_that_does_not_reach_the_position_is_not_the_source() {
        let mut list: Vec<(u16, Vec<u32>)> = vec![
            (OP_TYPE_FLOAT, vec![1, 32]),
            (OP_TYPE_VECTOR, vec![2, 1, 4]),
            (OP_TYPE_POINTER, vec![3, 7, 2]),
            (OP_VARIABLE, vec![3, 5, 7]),
            (OP_DECORATE, vec![5, DECORATION_BUILTIN, BUILTIN_POSITION]),
            (OP_TYPE_POINTER, vec![4, STORAGE_INPUT, 2]),
            (OP_VARIABLE, vec![4, 6, STORAGE_INPUT]),
            (OP_DECORATE, vec![6, DECORATION_LOCATION, 0]),
            (OP_LOAD, vec![2, 7, 6]),
            (OP_CONSTANT_NULL, vec![2, 8]),
            (OP_STORE, vec![5, 8]),
        ];
        let words = assemble(&[0x0723_0203, 0x0001_0000, 0, 16, 0], 16, &list);
        assert_eq!(position_source(&words), PositionSource::Constant);
        // And the same module with the constant replaced by the input load must read `attribute`, so the test above
        // is not passing because the walk never looks at anything.
        list.pop();
        list.push((OP_STORE, vec![5, 7]));
        let words = assemble(&[0x0723_0203, 0x0001_0000, 0, 16, 0], 16, &list);
        assert_eq!(position_source(&words), PositionSource::Attribute);
    }

    /// The four-scalar-store form the translator emits for the title's own vertex stages: one store per
    /// component into `SV_Position[0..3]`. The transform must land on the x and y stores, leave z and w
    /// alone, and the module must still walk to its position source.
    #[test]
    fn the_scalar_store_form_is_transformed() {
        let root = std::env::var("XBOX51_MODULES").unwrap_or_else(|_| "C:/Users/felix/.capy/work/xbox30".to_owned());
        let mut checked = 0;
        for (name, expected) in [
            ("own-vs.spv", PositionSource::Descriptor),
            ("blit-vs.spv", PositionSource::Attribute),
        ] {
            let Some(words) = read(&format!("{root}/{name}")) else { continue };
            assert_eq!(position_source(&words), expected, "{name}: the position source");
            let edited = screen_transform(&words, (3840, 2160)).expect("the scalar form was refused");
            assert_eq!(edited[3], words[3] + 7, "{name}: the bound does not cover the seven new ids");
            let before = instructions(&words);
            let after = instructions(&edited);
            assert_eq!(after.len(), before.len() + 7, "{name}: the edit did not add seven instructions");
            let stores = |list: &[(u16, Vec<u32>)]| {
                list.iter()
                    .filter(|(opcode, operands)| *opcode == OP_STORE && operands.len() >= 2)
                    .map(|(_, operands)| (operands[0], operands[1]))
                    .collect::<Vec<_>>()
            };
            let (was, now) = (stores(&before), stores(&after));
            assert_eq!(was.len(), now.len(), "{name}: the edit changed the number of stores");
            let changed: Vec<usize> = was
                .iter()
                .zip(now.iter())
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(index, _)| index)
                .collect();
            assert_eq!(changed.len(), 2, "{name}: the edit must change exactly the x and y stores");
            checked += 1;
        }
        assert!(checked > 0, "no scalar-store module was available to check");
    }

    #[test]
    fn names_the_position_source_it_reads() {
        for (source, expected) in [
            ("attribute", PositionSource::Attribute),
            ("descriptor", PositionSource::Descriptor),
            ("vertexid", PositionSource::VertexId),
            ("constant", PositionSource::Constant),
        ] {
            let words = module_with_position_from(source);
            let found = position_source(&words);
            assert_eq!(found, expected, "a module whose position comes from {source} was named {}", found.name());
        }
        // The same module with the store removed must answer `Unknown`, not the last thing it looked at.
        let mut words = module_with_position_from("attribute");
        words.truncate(words.len() - 3);
        assert_eq!(position_source(&words), PositionSource::Unknown);
    }
}
