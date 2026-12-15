//! Hollowed and simplified copies of a module, for naming the construct a driver refuses.
//!
//! A pipeline can be refused for one shader construct on an otherwise valid module, and comparing
//! fields cannot find it: every field agrees with a pipeline that builds. The way to name it is to
//! feed the driver progressively simpler programs with the same interface and see which one gets
//! through.
//!
//! Every transform here keeps the module's *declarations* — its interface, its bindings, its push
//! constants — and changes only bodies or single instructions. That is the point: a variant that
//! creates and a variant that does not differ in one construct, and nothing else.
//!
//! **A variant that creates is not a correct program.** These produce garbage or nothing on
//! screen; they exist to be compiled, and any conclusion drawn from one is about compilation only.

/// One transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// The entry point's body replaced by a store of a constant to its only output: `gl_Position`
    /// for a vertex stage, the colour at location zero for a fragment stage.
    HollowBody,
    /// Every `OpGroupNonUniform*` result replaced by `OpConstantNull` of its own type.
    SubgroupToNull,
    /// Every instruction whose result is a 64-bit integer replaced by `OpConstantNull` of its type.
    Int64ToNull,
    /// Only the pack-building sites: the `OpUConvert` into 64 bits, its shift and its or.
    Int64PacksToNull,
    /// Only the 64-bit additions: the `%pack + offset` sums.
    Int64AddsToNull,
    /// Only the 64-bit multiplies.
    Int64MulsToNull,
    /// Only the shift-right recoveries from 64 bits back to 32.
    Int64RecoveriesToNull,
    /// Only the `OpCompositeInsert` sites that put a 64-bit value into an aggregate.
    Int64InsertsToNull,
    /// Only the `OpSelect` instructions whose operands and result are 64-bit.
    Int64SelectsToNull,
    /// Only the comparisons whose operands are 64-bit integers.
    Int64ComparesToNull,
    /// Every `OpUMulExtended` result replaced by `OpConstantNull`: the one instruction the
    /// multiply lowering adds, and the one the driver has never been shown in isolation.
    ExtendedMultiplyToNull,
    /// Every non-constant index into a descriptor array replaced by a constant zero.
    StaticIndexZero,
}

impl Variant {
    pub fn name(self) -> &'static str {
        match self {
            Variant::HollowBody => "hollow-body",
            Variant::SubgroupToNull => "subgroup-null",
            Variant::Int64ToNull => "int64-null",
            Variant::Int64PacksToNull => "int64-packs",
            Variant::Int64AddsToNull => "int64-adds",
            Variant::Int64MulsToNull => "int64-muls",
            Variant::Int64RecoveriesToNull => "int64-recoveries",
            Variant::Int64InsertsToNull => "int64-inserts",
            Variant::Int64SelectsToNull => "int64-selects",
            Variant::Int64ComparesToNull => "int64-compares",
            Variant::ExtendedMultiplyToNull => "post-null-umul",
            Variant::StaticIndexZero => "static-index",
        }
    }
}

const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_CONSTANT_NULL: u32 = 46;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_DECORATE: u32 = 71;
const OP_LABEL: u32 = 248;
const OP_RETURN: u32 = 253;
const OP_ENTRY_POINT: u32 = 15;
const DECORATION_BUILTIN: u32 = 11;
const DECORATION_LOCATION: u32 = 30;
const BUILTIN_POSITION: u32 = 0;
const STORAGE_OUTPUT: u32 = 3;
const FIRST_GROUP_OP: u32 = 337;
const LAST_GROUP_OP: u32 = 374;

/// Apply `variant` to `words`. Returns one line describing what changed, or why nothing did.
pub fn apply(words: &mut Vec<u32>, variant: Variant) -> String {
    match variant {
        Variant::HollowBody => hollow_body(words),
        Variant::SubgroupToNull => replace_with_nulls(words, |opcode, _, _, _| {
            (FIRST_GROUP_OP..=LAST_GROUP_OP).contains(&opcode)
        }),
        Variant::Int64ToNull => replace_with_nulls(words, |opcode, result_type, _, types| {
            let produces_value = matches!(
                opcode,
                OP_LOAD | OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | 80..=99 | 124..=205
            );
            produces_value && types.is_int64(result_type)
        }),
        Variant::Int64PacksToNull => int64_class(words, Int64Class::Packs),
        Variant::Int64AddsToNull => int64_class(words, Int64Class::Adds),
        Variant::Int64MulsToNull => int64_class(words, Int64Class::Muls),
        Variant::Int64RecoveriesToNull => int64_class(words, Int64Class::Recoveries),
        Variant::Int64InsertsToNull => int64_class(words, Int64Class::Inserts),
        Variant::Int64SelectsToNull => int64_class(words, Int64Class::Selects),
        Variant::Int64ComparesToNull => int64_class(words, Int64Class::Compares),
        Variant::ExtendedMultiplyToNull => replace_with_nulls(words, |opcode, _, _, _| opcode == 151),
        Variant::StaticIndexZero => static_index(words),
    }
}

/// The type facts these transforms need.
struct Types {
    /// `OpTypeInt`: result, width.
    ints: Vec<(u32, u32)>,
    /// `OpTypeFloat`: result, width.
    floats: Vec<(u32, u32)>,
    /// `OpTypeVector`: result, component, count.
    vectors: Vec<(u32, u32, u32)>,
    /// `OpTypePointer`: result, storage class, pointee.
    pointers: Vec<(u32, u32, u32)>,
    /// `OpConstant`: result, type, value.
    constants: Vec<(u32, u32, u32)>,
}

impl Types {
    fn read(words: &[u32]) -> Self {
        let mut types = Types {
            ints: Vec::new(),
            floats: Vec::new(),
            vectors: Vec::new(),
            pointers: Vec::new(),
            constants: Vec::new(),
        };
        let mut at = 5;
        while at < words.len() {
            let opcode = words[at] & 0xFFFF;
            let length = (words[at] >> 16) as usize;
            if length == 0 || at + length > words.len() {
                break;
            }
            let operands = &words[at + 1..at + length];
            match opcode {
                OP_TYPE_INT if operands.len() >= 2 => types.ints.push((operands[0], operands[1])),
                OP_TYPE_FLOAT if operands.len() >= 2 => types.floats.push((operands[0], operands[1])),
                OP_TYPE_VECTOR if operands.len() >= 3 => {
                    types.vectors.push((operands[0], operands[1], operands[2]))
                }
                OP_TYPE_POINTER if operands.len() >= 3 => {
                    types.pointers.push((operands[0], operands[1], operands[2]))
                }
                OP_CONSTANT if operands.len() >= 3 => {
                    types.constants.push((operands[0], operands[1], operands[2]))
                }
                _ => {}
            }
            at += length;
        }
        types
    }

    fn is_int64(&self, ty: u32) -> bool {
        self.ints.iter().any(|(id, width)| *id == ty && *width == 64)
    }

    fn float_of(&self, ty: u32) -> Option<u32> {
        self.floats.iter().find(|(id, _)| *id == ty).map(|(id, _)| *id)
    }

    fn float_constant(&self, ty: u32, value: u32) -> Option<u32> {
        self.constants
            .iter()
            .find(|(_, constant_type, constant)| *constant_type == ty && *constant == value)
            .map(|(id, _, _)| *id)
    }
}

/// Replaces matching instructions with `OpConstantNull` of their own result type.
///
/// The null constant cannot sit inside a function body, so it is added to the module's constant
/// section and keeps the replaced instruction's result id: every use stays valid without a single
/// operand changing, and the body loses only the instruction that is being questioned.
fn replace_with_nulls(
    words: &mut Vec<u32>,
    mut should: impl FnMut(u32, u32, &[u32], &Types) -> bool,
) -> String {
    let types = Types::read(words);
    let mut matched: Vec<(usize, usize, u32, u32)> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        if length >= 3 && should(opcode, words[at + 1], &words[at + 3..at + length], &types) {
            matched.push((at, length, words[at + 1], words[at + 2]));
        }
        at += length;
    }
    if matched.is_empty() {
        return "nothing to replace".to_owned();
    }
    // One null per replaced instruction, sharing its id, appended to the constant section.
    let mut hoisted: Vec<u32> = Vec::new();
    for (_, _, result_type, result) in &matched {
        hoisted.push((3 << 16) | OP_CONSTANT_NULL);
        hoisted.push(*result_type);
        hoisted.push(*result);
    }
    let insert_at = constant_section_end(words);
    // The originals go first, highest position first: the constant section sits before every
    // function body, so inserting first would move the positions this recorded.
    for (at, length, _, _) in matched.iter().rev() {
        words.drain(*at..*at + *length);
    }
    words.splice(insert_at..insert_at, hoisted);
    format!("{} instruction(s) replaced by OpConstantNull", matched.len())
}


/// One class of a module's 64-bit population, for naming which of them a driver refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Int64Class {
    Packs,
    Adds,
    Muls,
    Recoveries,
    Inserts,
    Selects,
    Compares,
}

/// Replaces one class of 64-bit instructions with `OpConstantNull` of the type each produced, and
/// leaves every other 64-bit instruction as it was: one variant per class says which class is
/// refused, where `Int64ToNull` only says that the stage as a whole is.
fn int64_class(words: &mut Vec<u32>, class: Int64Class) -> String {
    // The ids a 64-bit type produced, which the insert sites are recognised by.
    let mut long_ids: Vec<u32> = Vec::new();
    {
        let types = Types::read(words);
        let mut at = 5;
        while at < words.len() {
            let length = (words[at] >> 16) as usize;
            if length == 0 || at + length > words.len() {
                break;
            }
            if length >= 2 && types.is_int64(words[at + 1]) {
                long_ids.push(words[at + 2]);
            }
            at += length;
        }
    }
    let plain = |opcode: u32, result_type: u32, types: &Types, wanted: u32| {
        opcode == wanted && types.is_int64(result_type)
    };
    replace_with_nulls(words, |opcode, result_type, operands, types| match class {
        Int64Class::Packs => {
            plain(opcode, result_type, types, 113)
                || plain(opcode, result_type, types, 196)
                || plain(opcode, result_type, types, 197)
        }
        Int64Class::Adds => plain(opcode, result_type, types, 128),
        Int64Class::Muls => plain(opcode, result_type, types, 132),
        Int64Class::Recoveries => plain(opcode, result_type, types, 194),
        Int64Class::Inserts => {
            opcode == 82 && operands.first().is_some_and(|object| long_ids.contains(object))
        }
        Int64Class::Selects => {
            opcode == 169
                && ((types.is_int64(result_type))
                    || operands.first().is_some_and(|value| long_ids.contains(value)))
        }
        // A comparison's result is a bool, so the class is recognised by its operands, and the
        // null that replaces it is a bool constant: the loop structure stays, the comparison does
        // not.
        Int64Class::Compares => {
            matches!(opcode, 172..=179)
                && operands.iter().any(|operand| long_ids.contains(operand))
        }
    })
}

/// Replaces a non-constant index into a descriptor array with a constant zero.
fn static_index(words: &mut Vec<u32>) -> String {
    let types = Types::read(words);
    // The zero constants this can use, by type.
    let zeros: Vec<(u32, u32)> = types
        .constants
        .iter()
        .filter(|(_, _, value)| *value == 0)
        .map(|(id, ty, _)| (*ty, *id))
        .collect();
    let mut replaced = 0u32;
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        if (opcode == OP_ACCESS_CHAIN || opcode == OP_IN_BOUNDS_ACCESS_CHAIN) && length >= 5 {
            // `[result type, result, base, index...]`: only the first index is touched, and only
            // when it names a value rather than a constant this could keep.
            let index = words[at + 4];
            let is_constant = types.constants.iter().any(|(id, _, _)| *id == index);
            if !is_constant {
                // The index's type is the type of whatever produced it; the zero of that type is
                // what the shader will read at index zero.
                let index_type = producer_type(words, index);
                if let Some(zero) = index_type.and_then(|ty| {
                    zeros
                        .iter()
                        .find(|(constant_type, _)| *constant_type == ty)
                        .map(|(_, id)| *id)
                }) {
                    words[at + 4] = zero;
                    replaced += 1;
                }
            }
        }
        at += length;
    }
    if replaced == 0 {
        "no non-constant index with a zero of its own type".to_owned()
    } else {
        format!("{replaced} dynamic index(es) replaced by zero")
    }
}

/// The result type of the instruction that produced `id`.
fn producer_type(words: &[u32], id: u32) -> Option<u32> {
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        let _ = opcode;
        if length >= 3 && words[at + 2] == id {
            return Some(words[at + 1]);
        }
        at += length;
    }
    None
}

/// Replaces the entry point function's body with a store of a constant to its output.
///
/// Declarations are untouched, so the interface, the bindings and the push-constant block the
/// pipeline is created with are exactly the real module's; only the instructions that compute are
/// gone.
fn hollow_body(words: &mut Vec<u32>) -> String {
    let types = Types::read(words);
    // The entry point's function id and model.
    let mut entry_function = None;
    let mut model = None;
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        if opcode == OP_ENTRY_POINT && length >= 4 {
            model = Some(words[at + 1]);
            entry_function = Some(words[at + 2]);
            break;
        }
        at += length;
    }
    let (Some(entry_function), Some(model)) = (entry_function, model) else {
        return "no entry point".to_owned();
    };
    // An Output variable this can store to: `gl_Position` for a vertex stage, location 0 otherwise.
    let mut outputs: Vec<(u32, u32, Option<u32>, Option<u32>)> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        if opcode == OP_VARIABLE && length >= 4 && words[at + 3] == STORAGE_OUTPUT {
            outputs.push((words[at + 2], words[at + 1], None, None));
        }
        at += length;
    }
    let mut builtins: Vec<(u32, u32)> = Vec::new();
    let mut locations: Vec<(u32, u32)> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        if opcode == OP_DECORATE && length >= 4 {
            if words[at + 2] == DECORATION_BUILTIN {
                builtins.push((words[at + 1], words[at + 3]));
            }
            if words[at + 2] == DECORATION_LOCATION {
                locations.push((words[at + 1], words[at + 3]));
            }
        }
        at += length;
    }
    let wanted = outputs
        .iter()
        .find(|(id, _, _, _)| {
            (model == 0 && builtins.iter().any(|(target, value)| target == id && *value == BUILTIN_POSITION))
                || (model != 0 && locations.iter().any(|(target, value)| target == id && *value == 0))
        })
        .map(|(id, pointer, _, _)| (*id, *pointer));
    let Some((variable, pointer)) = wanted else {
        return "no output variable at position or location 0".to_owned();
    };
    let Some((_, _, pointee)) = types.pointers.iter().find(|(id, _, _)| *id == pointer).copied()
    else {
        return "no pointee for the output pointer".to_owned();
    };
    // A constant of the output's type: a vector of zeros with a one in w for a position, all
    // zeros otherwise — a colour of zero is as good as any for a compile test.
    let Some((_, component, count)) = types.vectors.iter().find(|(id, _, _)| *id == pointee).copied()
    else {
        return "the output is not a vector".to_owned();
    };
    if types.float_of(component).is_none() {
        return "the output is not a float vector".to_owned();
    }
    let mut bound = words[3];
    // The constants this needs, added to the module's constant section when it has none: a module
    // that never writes a constant colour carries no 0.0/1.0 float constants, and refusing here
    // would leave the hollow variant with nothing to store.
    let constant = |ty: u32, value: u32, words: &mut Vec<u32>, bound: &mut u32| -> u32 {
        if let Some(id) = types.float_constant(ty, value) {
            return id;
        }
        let id = *bound;
        *bound += 1;
        let insert_at = constant_section_end(words);
        words.splice(insert_at..insert_at, [(4 << 16) | OP_CONSTANT, ty, id, value]);
        id
    };
    let zero = constant(component, 0, words, &mut bound);
    let one = constant(component, 0x3f80_0000, words, &mut bound);
    let mut components = Vec::new();
    for index in 0..count {
        components.push(if model == 0 && index + 1 == count { one } else { zero });
    }
    let composite = bound;
    bound += 1;
    let mut inserted: Vec<u32> = Vec::new();
    let total = components.len() as u32;
    inserted.push(((3 + total) << 16) | OP_CONSTANT_COMPOSITE);
    inserted.push(pointee);
    inserted.push(composite);
    inserted.extend_from_slice(&components);
    // The composite belongs in the constant section too, before the function that stores it.
    let insert_at = constant_section_end(words);
    words.splice(insert_at..insert_at, inserted.clone());

    // Replace the entry function's body between its first label and its FunctionEnd.
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        if opcode == OP_FUNCTION && length >= 5 && words[at + 2] == entry_function {
            // The function id is operand 1 of OpFunction: [result type, result id, control, type].
            let mut body_start = None;
            let mut body_end = None;
            let mut cursor = at + length;
            while cursor < words.len() {
                let inner = words[cursor] & 0xFFFF;
                let inner_length = (words[cursor] >> 16) as usize;
                if inner_length == 0 || cursor + inner_length > words.len() {
                    break;
                }
                if inner == OP_LABEL && body_start.is_none() {
                    body_start = Some(cursor);
                }
                if inner == OP_FUNCTION_END {
                    body_end = Some(cursor);
                    break;
                }
                cursor += inner_length;
            }
            let (Some(label), Some(end)) = (body_start, body_end) else {
                return "the entry function has no label or no end".to_owned();
            };
            let label_id = words[label + 1];
            let mut ordered: Vec<u32> = Vec::new();
            ordered.push((2 << 16) | OP_LABEL);
            ordered.push(label_id);
            ordered.push((3 << 16) | OP_STORE);
            ordered.push(variable);
            ordered.push(composite);
            ordered.push((1 << 16) | OP_RETURN);
            words.splice(label..end, ordered);
            words[3] = bound;
            sanitize(words);
            return "entry body hollowed to a constant store".to_owned();
        }
        at += length;
    }
    "the entry function was not found".to_owned()
}

/// The position just after the last type or constant declaration, which is where a constant this
/// pass adds belongs.
fn constant_section_end(words: &[u32]) -> usize {
    const FIRST_TYPE: u32 = 19;
    const LAST_TYPE: u32 = 39;
    const FIRST_CONSTANT: u32 = 41;
    const LAST_CONSTANT: u32 = 46;
    let mut at = 5;
    let mut end = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        if (FIRST_TYPE..=LAST_TYPE).contains(&opcode)
            || (FIRST_CONSTANT..=LAST_CONSTANT).contains(&opcode)
        {
            end = at + length;
        }
        at += length;
    }
    end
}

/// Drops the decorations, names and entry-point interface entries whose target no longer exists.
///
/// Replacing a function body removes every id it defined, and `OpName`/`OpDecorate` for those ids
/// would then name nothing — invalid SPIR-V for the sake of a report nobody needs.
fn sanitize(words: &mut Vec<u32>) {
    const OP_NAME: u32 = 5;
    const OP_MEMBER_NAME: u32 = 6;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_ENTRY_POINT: u32 = 15;
    let mut defined: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        // Instructions that define a result id: everything with a result in the operand layout the
        // grammar gives it. For this use it is enough to treat every operand after the first as a *
        // possible* id and accept a generous set: a decoration for an id that is defined anywhere is
        // kept, and only decorations naming nothing at all are dropped.
        let _ = opcode;
        // Which instructions define a result, by the operand layout the grammar gives them: a type
        // or a label carries its result first, everything else carries its result type first. Only
        // these count, or a store's object operand would keep a decoration alive for an id that no
        // longer exists.
        match opcode {
            19..=39 => defined.insert(words[at + 1]),
            41..=46 => defined.insert(words[at + 2]),
            54..=55 | 59 => defined.insert(words[at + 2]),
            248 => defined.insert(words[at + 1]),
            80..=244 if length >= 3 => defined.insert(words[at + 2]),
            _ => false,
        };
        at += length;
    }
    let mut kept: Vec<u32> = Vec::with_capacity(words.len());
    kept.extend_from_slice(&words[..5]);
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        let instruction = &words[at..at + length];
        let drop = match opcode {
            OP_NAME | OP_DECORATE | OP_MEMBER_NAME | OP_MEMBER_DECORATE => {
                length >= 2 && !defined.contains(&instruction[1])
            }
            _ => false,
        };
        if !drop {
            if opcode == OP_ENTRY_POINT {
                // Filter the interface: everything after the name literal must still exist.
                let mut kept_instruction: Vec<u32> = instruction[..3].to_vec();
                let mut interface = false;
                for (index, word) in instruction.iter().enumerate().skip(3) {
                    if !interface {
                        kept_instruction.push(*word);
                        if word.to_le_bytes().contains(&0) {
                            interface = true;
                        }
                        continue;
                    }
                    if defined.contains(word) {
                        kept_instruction.push(*word);
                    }
                    let _ = index;
                }
                kept.push(((kept_instruction.len() as u32) << 16) | opcode);
                kept.extend_from_slice(&kept_instruction[1..]);
            } else {
                kept.extend_from_slice(instruction);
            }
        }
        at += length;
    }
    *words = kept;
}
