//! The fragment shader's 64-bit address chain, lowered to 32-bit arithmetic.
//!
//! The shape, as XBOX-26 read it off the module and as the disassembly shows:
//!
//! ```text
//! A = (a_hi << 32) | a_lo          B = (b_hi << 32) | b_lo
//! index = ((A + (B + 32)) >> 2) truncated to u32
//! ```
//!
//! The value is computed in 64 bits and every use of it recovers 32 bits: it is added to the other
//! pack, shifted right by two, converted to `u32`, and used as a storage-buffer word index. The
//! result is `((A + B + 32) >> 2) mod 2^32`, and the carry out of the low sum lands in bits 30 and
//! 31 — so the halves are added in 32 bits with the carry tracked explicitly, and the shift-or
//! pair at the end reproduces the answer exactly. **Dropping the high halves** and computing
//! `(a_lo + b_lo + 32) >> 2` would be wrong whenever the low sum wraps, and nothing in the module
//! proves that it cannot.
//!
//! Every other shape is refused, with one line naming what did not match: this is a rewrite of
//! arithmetic that reaches memory, and a wrong answer here is silent.

use tracing::warn;

const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_CONSTANT: u32 = 43;
const OP_CAPABILITY: u32 = 17;
const OP_U_CONVERT: u32 = 113;
const OP_I_ADD: u32 = 128;
const OP_SELECT: u32 = 169;
const OP_U_LESS_THAN: u32 = 176;
const OP_UMUL_EXTENDED: u32 = 151;
const OP_LOGICAL_OR: u32 = 166;
const OP_LOGICAL_AND: u32 = 167;
const OP_INOT_EQUAL: u32 = 171;
const OP_I_EQUAL: u32 = 170;
const OP_U_GREATER_THAN: u32 = 172;
const OP_U_GREATER_THAN_EQUAL: u32 = 174;
const OP_U_LESS_THAN_EQUAL: u32 = 178;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_TYPE_STRUCT: u32 = 30;
const OP_IMUL: u32 = 132;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_OR: u32 = 197;
const OP_S_CONVERT: u32 = 114;
const OP_BITCAST: u32 = 124;
const OP_ISUB: u32 = 130;
const OP_BITWISE_AND: u32 = 199;

const CAPABILITY_INT64: u32 = 11;

/// One instruction: where it sits, how long it is, and its opcode.
#[derive(Clone, Copy)]
struct At {
    start: usize,
    length: usize,
    opcode: u32,
}

fn scan(words: &[u32]) -> Vec<At> {
    let mut found = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        found.push(At {
            start: at,
            length,
            opcode,
        });
        at += length;
    }
    found
}

/// Lowers the chain, or refuses with a line naming the first thing that did not match.
pub fn lower_address_chain(words: &mut Vec<u32>) -> Result<String, String> {
    ensure_u32_constants(words, &[32, 2, 30, 1, 0]);
    let instructions = scan(words);
    let mut longs = Vec::new();
    let mut unsigned_longs = Vec::new();
    let mut uints = Vec::new();
    let mut bool_type = None;
    let mut constants: Vec<(u32, u32, u32)> = Vec::new();
    let mut has_int64 = false;
    for instruction in &instructions {
        let operands = &words[instruction.start + 1..instruction.start + instruction.length];
        match instruction.opcode {
            OP_TYPE_INT if operands.len() >= 3 => {
                if operands[1] == 64 {
                    longs.push(operands[0]);
                    if operands[2] == 0 {
                        unsigned_longs.push(operands[0]);
                    }
                }
                if operands[1] == 32 && operands[2] == 0 {
                    uints.push(operands[0]);
                }
            }
            OP_TYPE_BOOL if !operands.is_empty() => bool_type = Some(operands[0]),
            OP_CONSTANT if operands.len() >= 3 => {
                // `OpConstant <result type> <result id> <value>`: the type comes first.
                constants.push((operands[1], operands[0], operands[2]))
            }
            OP_CAPABILITY if operands.first() == Some(&CAPABILITY_INT64) => has_int64 = true,
            _ => {}
        }
    }
    let (Some(long), Some(uint), Some(bool_type)) =
        (unsigned_longs.first().copied(), uints.first().copied(), bool_type)
    else {
        return Err("not an int64/int32/bool mix this understands".to_owned());
    };
    // A zero is often an `OpConstantNull` rather than an `OpConstant`, and the recipe needs one:
    // the module this was written for carries only 256 and 128 as `u32` constants.
    let nulls: Vec<(u32, u32)> = {
        let mut found = Vec::new();
        for instruction in &instructions {
            if instruction.opcode == 46 && instruction.length >= 3 {
                found.push((words[instruction.start + 1], words[instruction.start + 2]));
            }
        }
        found
    };
    let constant = |ty: u32, value: u32| -> Option<u32> {
        constants
            .iter()
            .find(|(_, constant_type, constant_value)| {
                *constant_type == ty && *constant_value == value
            })
            .map(|(id, _, _)| *id)
            .or_else(|| {
                if value == 0 {
                    nulls
                        .iter()
                        .find(|(constant_type, _)| *constant_type == ty)
                        .map(|(_, id)| *id)
                } else {
                    None
                }
            })
    };
    let (Some(c32), Some(c2), Some(c30), Some(c1), Some(c0)) = (
        constant(uint, 32),
        constant(uint, 2),
        constant(uint, 30),
        constant(uint, 1),
        constant(uint, 0),
    ) else {
        return Err("missing one of the u32 constants 32/2/30/1/0".to_owned());
    };
    // The pack is built and shifted in 64 bits, so the shift amounts and the `+ 32` name `ulong`
    // constants, and the same value can have more than one id.
    let long_values = |value: u32| -> Vec<u32> {
        constants
            .iter()
            .filter(|(_, constant_type, constant_value)| {
                *constant_type == long && *constant_value == value
            })
            .map(|(id, _, _)| *id)
            .collect()
    };
    let long_32 = long_values(32);
    let long_2 = long_values(2);
    if long_32.is_empty() || long_2.is_empty() {
        return Err("missing the 64-bit 32/2 constants".to_owned());
    }
    let is_long_32 = |id: u32| long_32.contains(&id);
    let is_long_2 = |id: u32| long_2.contains(&id);
    // A producer is an instruction that computes a value: a type, constant or decoration has no
    // result id in that position, and its literal could otherwise be mistaken for one.
    let producer = |id: u32| -> Option<At> {
        instructions
            .iter()
            .find(|instruction| {
                instruction.opcode > 46
                    && instruction.length >= 3
                    && words[instruction.start + 2] == id
            })
            .copied()
    };
    let result_of = |instruction: &At| words[instruction.start + 2];

    // A pack: `%or = OpBitwiseOr %long (hi << 32) lo`.
    let halves = |pack: &At| -> Option<(u32, u32)> {
        if pack.opcode != OP_BITWISE_OR || pack.length < 5 {
            return None;
        }
        let mut lo = None;
        let mut hi = None;
        for index in [3usize, 4] {
            let operand = words[pack.start + index];
            let Some(inner) = producer(operand) else { continue };
            if inner.opcode == OP_U_CONVERT && inner.length >= 4 {
                lo = Some(words[inner.start + 3]);
            } else if inner.opcode == OP_SHIFT_LEFT_LOGICAL
                && inner.length >= 5
                && is_long_32(words[inner.start + 4])
            {
            {
                // The shifted operand is normally itself the `u32` widened: take the `u32`.
                let operand = words[inner.start + 3];
                hi = Some(match producer(operand) {
                    Some(widened) if widened.opcode == OP_U_CONVERT && widened.length >= 4 => {
                        words[widened.start + 3]
                    }
                    _ => operand,
                });
            }
            }
        }
        match (lo, hi) {
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => None,
        }
    };

    // The chain: shift right by two whose operand is `OpIAdd A (OpIAdd B 32)`, converted to u32.
    let mut found = None;
    for instruction in &instructions {
        if instruction.opcode != OP_U_CONVERT || instruction.length < 4 {
            continue;
        }
        let Some(total) = producer(words[instruction.start + 3]) else { continue };
        if total.opcode != OP_SHIFT_RIGHT_LOGICAL
            || total.length < 5
            || !is_long_2(words[total.start + 4])
        {
            continue;
        }
        let Some(sum) = producer(words[total.start + 3]) else { continue };
        if sum.opcode != OP_I_ADD || sum.length < 5 {
            continue;
        }
        for index in [3usize, 4] {
            let outer = words[sum.start + index];
            let Some(pack_a) = producer(outer) else { continue };
            let other = words[sum.start + if index == 3 { 4 } else { 3 }];
            let paired = match producer(other) {
                Some(add) if add.opcode == OP_I_ADD && add.length >= 5 => {
                    let (one, two) = (words[add.start + 3], words[add.start + 4]);
                    if is_long_32(two) {
                        Some((one, add))
                    } else if is_long_32(one) {
                        Some((two, add))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let Some((b_pack, b_add)) = paired else { continue };
            let Some(pack_b) = producer(b_pack) else { continue };
            let (Some((a_lo, a_hi)), Some((b_lo, b_hi))) = (halves(&pack_a), halves(&pack_b)) else {
                continue;
            };
            found = Some((*instruction, total, sum, b_add, pack_a, pack_b, a_lo, a_hi, b_lo, b_hi));
            break;
        }
        if found.is_some() {
            break;
        }
    }
    let Some((convert, total, sum, b_add, pack_a, pack_b, a_lo, a_hi, b_lo, b_hi)) = found else {
        return Err("no (A + (B + 32)) >> 2 chain in this module".to_owned());
    };

    // Every other use of the chain's 64-bit results must be inside the chain itself.
    let chain = [convert, total, sum, b_add, pack_a, pack_b];
    // The 64-bit results must not escape the chain; the `u32` the chain ends in is the value the
    // rewrite supplies, so its uses are the ones rewritten below.
    let chain_results: Vec<u32> = [total, sum, b_add, pack_a, pack_b]
        .iter()
        .map(|instruction| result_of(instruction))
        .collect();
    let chain_starts: Vec<usize> = chain.iter().map(|instruction| instruction.start).collect();
    for instruction in &instructions {
        for index in 1..instruction.length {
            let operand = words[instruction.start + index];
            if chain_results.contains(&operand) && !chain_starts.contains(&instruction.start) {
                return Err(format!(
                    "the chain's value still reaches %{operand} at word {}",
                    instruction.start
                ));
            }
        }
    }

    // The replacement.
    let convert_result = result_of(&convert);
    let mut bound = words[3];
    let mut next = || {
        let id = bound;
        bound += 1;
        id
    };
    let (t, carry_b, u, carry_a, pick_b, pick_a) = (next(), next(), next(), next(), next(), next());
    let (h1, h2, hi, shifted, shifted_lo, out) = (next(), next(), next(), next(), next(), next());
    let emit = |opcode: u32, operands: &[u32]| {
        let mut words = vec![((operands.len() as u32 + 1) << 16) | opcode];
        words.extend_from_slice(operands);
        words
    };
    let mut replacement: Vec<u32> = Vec::new();
    replacement.extend(emit(OP_I_ADD, &[uint, t, b_lo, c32]));
    replacement.extend(emit(OP_U_LESS_THAN, &[bool_type, carry_b, t, b_lo]));
    replacement.extend(emit(OP_I_ADD, &[uint, u, a_lo, t]));
    replacement.extend(emit(OP_U_LESS_THAN, &[bool_type, carry_a, u, a_lo]));
    replacement.extend(emit(OP_SELECT, &[uint, pick_b, carry_b, c1, c0]));
    replacement.extend(emit(OP_SELECT, &[uint, pick_a, carry_a, c1, c0]));
    replacement.extend(emit(OP_I_ADD, &[uint, h1, a_hi, b_hi]));
    replacement.extend(emit(OP_I_ADD, &[uint, h2, h1, pick_b]));
    replacement.extend(emit(OP_I_ADD, &[uint, hi, h2, pick_a]));
    replacement.extend(emit(OP_SHIFT_LEFT_LOGICAL, &[uint, shifted, hi, c30]));
    replacement.extend(emit(OP_SHIFT_RIGHT_LOGICAL, &[uint, shifted_lo, u, c2]));
    replacement.extend(emit(OP_BITWISE_OR, &[uint, out, shifted, shifted_lo]));
    let replaced_words = replacement.len();

    // Uses of the old final value become the new one; then the chain's instructions go and the
    // replacement takes the place of the first.
    let mut rewritten = words.clone();
    let mut at = 5;
    while at < rewritten.len() {
        let length = (rewritten[at] >> 16) as usize;
        if length == 0 || at + length > rewritten.len() {
            break;
        }
        for index in 1..length {
            if rewritten[at + index] == convert_result {
                rewritten[at + index] = out;
            }
        }
        at += length;
    }
    // The two packs sit far apart, and the later one's operands are defined between them, so the
    // replacement goes where the last of the chain stood: after every operand, before every use.
    let insert_at = chain_starts.iter().copied().max().unwrap_or(convert.start);
    let mut rebuilt: Vec<u32> = Vec::with_capacity(rewritten.len() + replacement.len());
    rebuilt.extend_from_slice(&rewritten[..5]);
    let mut at = 5;
    while at < rewritten.len() {
        let length = (rewritten[at] >> 16) as usize;
        if length == 0 || at + length > rewritten.len() {
            rebuilt.extend_from_slice(&rewritten[at..]);
            break;
        }
        if at == insert_at {
            rebuilt.extend_from_slice(&replacement);
        }
        // The chain's instructions go wherever they stand; the earlier pack is far from the later.
        if !chain_starts.contains(&at) {
            rebuilt.extend_from_slice(&rewritten[at..at + length]);
        }
        at += length;
    }
    rebuilt[3] = bound;
    *words = rebuilt;

    // The pack-building instructions are now unreferenced, and while they stand the module still
    // carries 64-bit arithmetic, which is what the driver was refusing. Take them out, then the
    // 64-bit constants and type and the capability with them: a module that declares `Int64` and
    // does not use it is one more thing a validator can hold against it.
    sweep_dead(words);
    if has_int64 && longs.iter().all(|long| remaining_long_users(words, *long) == 0) {
        drop_long(words, &longs);
    }
    let line = format!(
        "lowered the 64-bit address chain: {replaced_words} words of 32-bit arithmetic replace it"
    );
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        warn!(%line, "lower-i64: the fragment address chain is computed in 32 bits");
    }
    Ok(line)
}


/// Opcodes whose results can be taken out when nothing reads them: the arithmetic and conversion
/// this rewrite works in, where losing an instruction loses no store and no image access.
fn is_removable(opcode: u32) -> bool {
    matches!(
        opcode,
        OP_U_CONVERT
            | OP_S_CONVERT
            | OP_BITCAST
            | OP_I_ADD
            | OP_ISUB
            | OP_SHIFT_LEFT_LOGICAL
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_BITWISE_OR
            | OP_BITWISE_AND
            | OP_U_LESS_THAN
            | OP_SELECT
    )
}

/// Whether an instruction names ids rather than carries a result: names and decorations do, but
/// they do not keep a value alive.
fn is_debug(opcode: u32) -> bool {
    matches!(opcode, 5 | 6 | 71 | 72)
}


/// Whether an instruction's second word is a result id rather than an operand.
fn has_result(opcode: u32) -> bool {
    !matches!(
        opcode,
        99   // OpImageWrite
            | 246 // OpLoopMerge
            | 247 // OpSelectionMerge
            | 249 // OpBranch
            | 250 // OpBranchConditional
            | 252 // OpKill
            | 253 // OpReturn
            | 254 // OpReturnValue
            | 62 // OpStore
    )
}

/// Removes unreferenced values from the removable set, and the debug lines that name them, until
/// nothing more can go.
fn sweep_dead(words: &mut Vec<u32>) {
    loop {
        let instructions = scan(words);
        let mut referenced: Vec<u32> = Vec::new();
        let mut targets: Vec<u32> = Vec::new();
        for instruction in &instructions {
            if is_debug(instruction.opcode) {
                if instruction.length >= 2 {
                    targets.push(words[instruction.start + 1]);
                }
                continue;
            }
            // The second word of an instruction is its result id when it has one, and an operand
            // when it does not; a value must not count itself as a reader.
            let result_slot = has_result(instruction.opcode);
            for index in 1..instruction.length {
                if index == 2 && result_slot {
                    continue;
                }
                referenced.push(words[instruction.start + index]);
            }
        }
        let dead: Vec<usize> = instructions
            .iter()
            .filter(|instruction| {
                is_removable(instruction.opcode)
                    && instruction.length >= 3
                    && !referenced.contains(&words[instruction.start + 2])
            })
            .map(|instruction| instruction.start)
            .collect();
        if dead.is_empty() {
            return;
        }
        let dead_ids: Vec<u32> = dead.iter().map(|start| words[*start + 2]).collect();
        let mut kept: Vec<u32> = Vec::with_capacity(words.len());
        kept.extend_from_slice(&words[..5]);
        for instruction in &instructions {
            let keep = !dead.contains(&instruction.start)
                && !(is_debug(instruction.opcode)
                    && instruction.length >= 2
                    && dead_ids.contains(&words[instruction.start + 1]));
            if keep {
                kept.extend_from_slice(&words[instruction.start..instruction.start + instruction.length]);
            }
        }
        *words = kept;
    }
}

/// Drops the 64-bit type, its constants and the capability, with the debug lines that name them.
fn drop_long(words: &mut Vec<u32>, longs: &[u32]) {
    let instructions = scan(words);
    let mut gone: Vec<u32> = longs.to_vec();
    for instruction in &instructions {
        if instruction.opcode == OP_CONSTANT
            && instruction.length >= 4
            && longs.contains(&words[instruction.start + 1])
        {
            gone.push(words[instruction.start + 2]);
        }
    }
    let mut kept: Vec<u32> = Vec::with_capacity(words.len());
    kept.extend_from_slice(&words[..5]);
    for instruction in &instructions {
        let opcode = instruction.opcode;
        let remove = (opcode == OP_CAPABILITY
            && instruction.length >= 2
            && words[instruction.start + 1] == CAPABILITY_INT64)
            || (opcode == OP_TYPE_INT
                && instruction.length >= 4
                && longs.contains(&words[instruction.start + 1]))
            || (opcode == OP_CONSTANT
                && instruction.length >= 4
                && longs.contains(&words[instruction.start + 1]))
            || (is_debug(opcode) && instruction.length >= 2 && gone.contains(&words[instruction.start + 1]));
        if !remove {
            kept.extend_from_slice(&words[instruction.start..instruction.start + instruction.length]);
        }
    }
    *words = kept;
}

/// How many instructions still name a 64-bit type.
fn remaining_long_users(words: &[u32], long: u32) -> usize {
    let mut users = 0;
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        // The type declaration and its constants are not users of a 64-bit value; anything that
        // names the type as a result type or as an operand is.
        let declaration =
            opcode == OP_TYPE_INT || (opcode == OP_CONSTANT && length >= 4 && words[at + 1] == long);
        if length >= 3 && !declaration && words[at + 1] == long {
            users += 1;
        }
        at += length;
    }
    users
}

/// Adds the `u32` constants a module does not already carry, in its constant section.
///
/// A shader that never writes `30` or `1` has no constant for it, and the rewrite needs them; adding
/// a constant is legal anywhere in that section and changes no id.
fn ensure_u32_constants(words: &mut Vec<u32>, values: &[u32]) {
    let instructions = scan(words);
    let mut uint = None;
    let mut present: Vec<(u32, u32)> = Vec::new();
    for instruction in &instructions {
        let operands = &words[instruction.start + 1..instruction.start + instruction.length];
        match instruction.opcode {
            OP_TYPE_INT if operands.len() >= 3 && operands[1] == 32 && operands[2] == 0 => {
                uint = Some(operands[0])
            }
            OP_CONSTANT if operands.len() >= 3 => present.push((operands[0], operands[2])),
            _ => {}
        }
    }
    let Some(uint) = uint else { return };
    let mut bound = words[3];
    let mut added: Vec<u32> = Vec::new();
    for value in values {
        if present.iter().any(|(ty, seen)| *ty == uint && seen == value) {
            continue;
        }
        if *value == 0 && nulls_present(words, uint) {
            continue;
        }
        added.push((4 << 16) | OP_CONSTANT);
        added.push(uint);
        added.push(bound);
        added.push(*value);
        bound += 1;
    }
    if added.is_empty() {
        return;
    }
    // The constant section: after the last type or constant declaration.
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
    words.splice(end..end, added);
    words[3] = bound;
}

/// What the analysis decided about a module's 64-bit packs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// No 64-bit pack at all.
    Nothing,
    /// The packs and the uses that recover 32 bits.
    Lowered { pack: u32, uses: u32 },
    /// A use consumes the value as 64 bits, naming the instruction.
    Refused {
        pack: u32,
        use_instruction: u32,
        use_site: String,
    },
}

/// Analyses a module without changing it: which 64-bit packs it has, and whether every use of one
/// recovers 32 bits. The chain this crate can lower is reported as `Lowered`; anything else that
/// consumes a 64-bit value is `Refused` with the instruction named.


/// One `OpUMulExtended` struct type, or the module's existing `{uint, uint}`.
fn umul_struct_type(words: &[u32], uint: u32) -> Option<u32> {
    for instruction in scan(words) {
        if instruction.opcode == OP_TYPE_STRUCT && instruction.length == 4 {
            if words[instruction.start + 2] == uint && words[instruction.start + 3] == uint {
                return Some(words[instruction.start + 1]);
            }
        }
    }
    None
}

/// Removes the debug lines that name ids the pass deleted.
fn prune_debug_for(words: &mut Vec<u32>, gone: &[u32]) {
    let instructions = scan(words);
    let mut kept: Vec<u32> = Vec::with_capacity(words.len());
    kept.extend_from_slice(&words[..5]);
    for instruction in &instructions {
        let target = instruction.length >= 2 && is_debug(instruction.opcode);
        let names_a_deleted = target && gone.contains(&words[instruction.start + 1]);
        if !names_a_deleted {
            kept.extend_from_slice(&words[instruction.start..instruction.start + instruction.length]);
        }
    }
    *words = kept;
}

/// The vertex module's 64-bit island, in 32-bit halves: every 64-bit value becomes `(hi, lo)`, and
/// each class of instruction is rewritten to its exact 32-bit form.
///
/// The pass refuses rather than guesses: a 64-bit instruction it does not know, a use of a 64-bit
/// value outside the island, or a comparison against a constant whose high half is not zero all
/// stop it with a line naming the site.
pub fn lower_i64_island(words: &mut Vec<u32>) -> Result<String, String> {
    let before = words.len();
    let instructions = scan(words);
    let (mut uint, mut bool_type) = (None, None);
    let mut longs: Vec<u32> = Vec::new();
    let mut constants: Vec<(u32, u32, u32)> = Vec::new();
    for instruction in &instructions {
        let operands = &words[instruction.start + 1..instruction.start + instruction.length];
        match instruction.opcode {
            OP_TYPE_INT if operands.len() >= 3 => {
                if operands[1] == 64 {
                    longs.push(operands[0]);
                }
                if operands[1] == 32 && operands[2] == 0 {
                    uint = Some(operands[0]);
                }
            }
            OP_TYPE_BOOL if !operands.is_empty() => bool_type = Some(operands[0]),
            // `OpConstant <type> <result id> <value>`: the type comes first.
            OP_CONSTANT if operands.len() >= 3 => {
                constants.push((operands[0], operands[1], operands[2]))
            }
            _ => {}
        }
    }
    let (Some(uint), Some(bool_type)) = (uint, bool_type) else {
        return Err("no u32 or bool type in this module".to_owned());
    };
    let long = *longs
        .last()
        .ok_or_else(|| "no 64-bit type in this module".to_owned())?;

    // Every u32 constant the rewrite needs: shift amounts and their complements, the low halves of
    // the comparison constants, a zero and a one.
    // The value a `ulong` id names, from the constants the module arrived with.
    let value_of = |ty: u32, id: u32| -> Option<u32> {
        constants
            .iter()
            .find(|(seen_type, seen_id, _)| *seen_type == ty && *seen_id == id)
            .map(|(_, _, value)| *value)
    };
    // Every 64-bit constant, halves and all. `OpConstant` writes the low word first.
    let mut wide64: Vec<(u32, u32, u32)> = Vec::new();
    for instruction in &instructions {
        if instruction.opcode == OP_CONSTANT
            && instruction.length >= 4
            && longs.contains(&words[instruction.start + 1])
        {
            let low = words[instruction.start + 3];
            let high = if instruction.length >= 5 {
                words[instruction.start + 4]
            } else {
                0
            };
            wide64.push((words[instruction.start + 2], low, high));
        }
    }
    let preliminary: Vec<At> = instructions
        .iter()
        .filter(|instruction| {
            instruction.opcode > 46
                && instruction.length >= 3
                && longs.contains(&words[instruction.start + 1])
        })
        .copied()
        .collect();
    // Comparisons are written as 32-bit tests against the constant's low half, so they belong in
    // the list the constants are gathered from.
    let preliminary_values: Vec<u32> = preliminary
        .iter()
        .map(|instruction| words[instruction.start + 2])
        .collect();
    let mut preliminary = preliminary;
    for instruction in &instructions {
        let compares = matches!(
            instruction.opcode,
            OP_U_GREATER_THAN_EQUAL
                | OP_U_GREATER_THAN
                | OP_U_LESS_THAN
                | OP_U_LESS_THAN_EQUAL
                | OP_I_EQUAL
                | OP_INOT_EQUAL
        );
        if compares
            && instruction.length >= 4
            && (2..instruction.length)
                .any(|index| preliminary_values.contains(&words[instruction.start + index]))
            && !preliminary.iter().any(|seen| seen.start == instruction.start)
        {
            preliminary.push(*instruction);
        }
    }
    let mut wanted: Vec<u32> = vec![0, 1, 32];
    for instruction in &preliminary {
        let operands = &words[instruction.start + 3..instruction.start + instruction.length];
        match words[instruction.start] & 0xFFFF {
            OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL if !operands.is_empty() => {
                let mut amount = None;
                for ty in &longs {
                    if let Some(value) = value_of(*ty, operands[operands.len() - 1]) {
                        amount = Some(value);
                    }
                }
                if let Some(amount) = amount {
                    wanted.push(amount);
                    wanted.push(32u32.saturating_sub(amount));
                    // A shift of 32 + m needs m and 32 - m, and `32 - amount` clamps those away above
                    // 32: without them the branch below has no constant to shift by and declines.
                    if amount > 32 && amount < 64 {
                        let m = amount - 32;
                        wanted.push(m);
                        wanted.push(32 - m);
                    }
                }
            }
            _ => {}
        }
        // Every 64-bit constant an island instruction names needs its two halves as `u32`s.
        for operand in operands {
            if let Some((_, low, high)) = wide64.iter().find(|(id, _, _)| id == operand) {
                wanted.push(*low);
                wanted.push(*high);
            }
        }
        match 0u32 {
            _ => {}
        }
    }
    ensure_u32_constants(words, &wanted);
    // The struct type `OpUMulExtended` writes into, added after the constants.
    let struct_type = match umul_struct_type(words, uint) {
        Some(id) => id,
        None => {
            let id = words[3];
            let at = constant_section_end(words);
            // Four words: the header, the result id and two member types. A declared length of
            // three makes the second member type the next instruction's header.
            words.splice(at..at, vec![(4 << 16) | OP_TYPE_STRUCT, id, uint, uint]);
            words[3] = id + 1;
            id
        }
    };
    let instructions = scan(words);
    let mut constants: Vec<(u32, u32, u32)> = Vec::new();
    for instruction in &instructions {
        if instruction.opcode == OP_CONSTANT && instruction.length >= 4 {
            constants.push((
                words[instruction.start + 1],
                words[instruction.start + 2],
                words[instruction.start + 3],
            ));
        }
    }
    let u32_of = |value: u32| -> Option<u32> {
        constants
            .iter()
            .find(|(ty, _, seen)| *ty == uint && *seen == value)
            .map(|(_, id, _)| *id)
    };
    // The island: every instruction whose result is a 64-bit value, and every comparison whose
    // operands are one — a comparison's result is a `bool`, and it is still inside the island.
    let mut island: Vec<At> = instructions
        .iter()
        .filter(|instruction| {
            // A `ulong` constant is part of the island's inputs, not a use of it: it is read by its
            // value, not rewritten.
            instruction.opcode > 46
                && instruction.length >= 3
                && longs.contains(&words[instruction.start + 1])
        })
        .copied()
        .collect();
    let values: Vec<u32> = island.iter().map(|instruction| words[instruction.start + 2]).collect();
    for instruction in &instructions {
        let opcode = instruction.opcode;
        let compares = matches!(
            opcode,
            OP_U_GREATER_THAN_EQUAL
                | OP_U_GREATER_THAN
                | OP_U_LESS_THAN
                | OP_U_LESS_THAN_EQUAL
                | OP_I_EQUAL
                | OP_INOT_EQUAL
        );
        if compares
            && instruction.length >= 4
            && !island.iter().any(|seen| seen.start == instruction.start)
            && (2..instruction.length)
                .any(|index| values.contains(&words[instruction.start + index]))
        {
            island.push(*instruction);
        }
    }
    island.sort_by_key(|instruction| instruction.start);
    if island.is_empty() {
        return Err("no 64-bit island in this module".to_owned());
    }
    let island_starts: Vec<usize> = island.iter().map(|instruction| instruction.start).collect();
    let island_results: Vec<u32> = island
        .iter()
        .filter(|instruction| instruction.length >= 3 && longs.contains(&words[instruction.start + 1]))
        .map(|instruction| words[instruction.start + 2])
        .collect();
    let value_of = |ty: u32, id: u32| -> Option<u32> {
        constants
            .iter()
            .find(|(seen_type, seen_id, _)| *seen_type == ty && *seen_id == id)
            .map(|(_, _, value)| *value)
    };
    // The island must be closed: a 64-bit value may only feed another island instruction, or be
    // truncated to `u32`. Anything else is a use this pass does not rewrite.
    for instruction in &instructions {
        if island_starts.contains(&instruction.start) {
            continue;
        }
        // A constant's words are a value, not an operand: a constant whose literal happens to equal
        // an id is not a use of it.
        if instruction.opcode <= 46 || is_debug(instruction.opcode) {
            continue;
        }
        for index in 1..instruction.length {
            let operand = words[instruction.start + index];
            // Only 64-bit *values* matter here; a comparison's result is a `bool` its branch uses.
            if !values.contains(&operand) {
                continue;
            }
            let truncation = instruction.opcode == OP_U_CONVERT
                && instruction.length >= 4
                && words[instruction.start + 1] == uint;
            if !truncation {
                return Err(format!(
                    "a 64-bit value reaches %{operand} outside the island at word {}",
                    instruction.start
                ));
            }
        }
    }
    let zero = u32_of(0).ok_or_else(|| "no u32 zero".to_owned())?;
    let one = u32_of(1).ok_or_else(|| "no u32 one".to_owned())?;
    let mut bound = words[3];
    let mut next = || {
        let id = bound;
        bound += 1;
        id
    };
    let emit = |opcode: u32, operands: &[u32]| -> Vec<u32> {
        let mut emitted = vec![((operands.len() as u32 + 1) << 16) | opcode];
        emitted.extend_from_slice(operands);
        emitted
    };
    let mut halves: Vec<(u32, u32, u32)> = Vec::new();
    let mut alias: Vec<(u32, u32)> = Vec::new();
    let mut out: Vec<u32> = Vec::with_capacity(words.len() + 2048);
    out.extend_from_slice(&words[..5]);
    let pair_of = |halves: &Vec<(u32, u32, u32)>, id: u32| -> Option<(u32, u32)> {
        halves
            .iter()
            .find(|(value, _, _)| *value == id)
            .map(|(_, hi, lo)| (*hi, *lo))
    };
    let resolve = |alias: &Vec<(u32, u32)>, id: u32| -> u32 {
        alias
            .iter()
            .find(|(old, _)| *old == id)
            .map(|(_, new)| *new)
            .unwrap_or(id)
    };
    let mut comparisons = 0usize;
    for instruction in &instructions {
        let (start, length) = (instruction.start, instruction.length);
        if start < 5 {
            continue;
        }
        if !island_starts.contains(&start) {
            // A truncation aliases its result to the low half; every other instruction's operands
            // are substituted where they name an aliased id.
            if instruction.opcode == OP_U_CONVERT && length == 4 {
                let source = words[start + 3];
                if let Some((_, lo)) = pair_of(&halves, source) {
                    alias.push((words[start + 2], lo));
                    continue;
                }
            }
            let mut emitted: Vec<u32> = words[start..start + length].to_vec();
            for index in 1..length {
                emitted[index] = resolve(&alias, words[start + index]);
            }
            out.extend_from_slice(&emitted);
            continue;
        }
        let result = words[start + 2];
        let operands = &words[start + 3..start + length];
        let opcode = words[start] & 0xFFFF;
        let pair = |halves: &Vec<(u32, u32, u32)>, id: u32| -> Result<(u32, u32), String> {
            if let Some(pair) = pair_of(halves, id) {
                return Ok(pair);
            }
            // A 64-bit constant is two `u32` constants, and in this module its high half is zero.
            if let Some((_, low, high)) = wide64.iter().find(|(constant, _, _)| *constant == id) {
                let high = u32_of(*high)
                    .ok_or_else(|| format!("no u32 constant {high} for word {start}"))?;
                let low = u32_of(*low)
                    .ok_or_else(|| format!("no u32 constant {low} for word {start}"))?;
                return Ok((high, low));
            }
            Err(format!(
                "a 64-bit operand %{id} at word {start} was not lowered; this pass does not guess"
            ))
        };
        match opcode {
            OP_U_CONVERT => {
                let source = resolve(&alias, operands[0]);
                halves.push((result, zero, source));
            }
            OP_SHIFT_LEFT_LOGICAL => {
                let (hi, lo) = pair(&halves, operands[0])?;
                let Some(amount) = longs
                    .iter()
                    .find_map(|ty| value_of(*ty, *operands.last().unwrap()))
                else {
                    return Err(format!("a shift by a non-constant at word {start}"));
                };
                if amount == 0 {
                    halves.push((result, hi, lo));
                } else if amount >= 64 {
                    // Everything left shifts out.
                    halves.push((result, zero, zero));
                } else if amount >= 32 && amount == 32 {
                    halves.push((result, lo, zero));
                } else if amount > 32 {
                    // A left shift of 32 + m: every bit of the low word has left it, so the low word
                    // is zero, and the high word is the low word shifted by m. The high word's own bits
                    // land at 64 + m and are gone, so nothing of it survives.
                    let m = amount - 32;
                    let left = u32_of(m).ok_or_else(|| "no constant m".to_owned())?;
                    let high = next();
                    out.extend(emit(OP_SHIFT_LEFT_LOGICAL, &[uint, high, lo, left]));
                    halves.push((result, high, zero));
                } else {
                    let left = u32_of(amount).ok_or_else(|| "no constant k".to_owned())?;
                    let right = u32_of(32 - amount).ok_or_else(|| "no constant 32-k".to_owned())?;
                    let (carry, high_shifted, high, low) = (next(), next(), next(), next());
                    out.extend(emit(OP_SHIFT_RIGHT_LOGICAL, &[uint, carry, lo, right]));
                    out.extend(emit(OP_SHIFT_LEFT_LOGICAL, &[uint, high_shifted, hi, left]));
                    out.extend(emit(OP_BITWISE_OR, &[uint, high, high_shifted, carry]));
                    out.extend(emit(OP_SHIFT_LEFT_LOGICAL, &[uint, low, lo, left]));
                    halves.push((result, high, low));
                }
            }
            OP_SHIFT_RIGHT_LOGICAL => {
                let (hi, lo) = pair(&halves, operands[0])?;
                let Some(amount) = longs
                    .iter()
                    .find_map(|ty| value_of(*ty, *operands.last().unwrap()))
                else {
                    return Err(format!("a shift by a non-constant at word {start}"));
                };
                if amount == 0 {
                    halves.push((result, hi, lo));
                } else if amount >= 64 {
                    halves.push((result, zero, zero));
                } else if amount == 32 {
                    halves.push((result, zero, hi));
                } else if amount > 32 {
                    // A shift of 32 + m: the high half shifts down by m and the low half is that
                    // carry along with its own shift by m.
                    let m = amount - 32;
                    let right = u32_of(m).ok_or_else(|| "no constant m".to_owned())?;
                    let left = u32_of(32 - m).ok_or_else(|| "no constant 32-m".to_owned())?;
                    let (high, carry, low_shifted, low) = (next(), next(), next(), next());
                    out.extend(emit(OP_SHIFT_RIGHT_LOGICAL, &[uint, high, hi, right]));
                    out.extend(emit(OP_SHIFT_LEFT_LOGICAL, &[uint, carry, hi, left]));
                    out.extend(emit(OP_SHIFT_RIGHT_LOGICAL, &[uint, low_shifted, lo, right]));
                    out.extend(emit(OP_BITWISE_OR, &[uint, low, low_shifted, carry]));
                    halves.push((result, high, low));
                } else {
                    let right = u32_of(amount).ok_or_else(|| "no constant k".to_owned())?;
                    let left = u32_of(32 - amount).ok_or_else(|| "no constant 32-k".to_owned())?;
                    let (high, carry, low_shifted, low) = (next(), next(), next(), next());
                    out.extend(emit(OP_SHIFT_RIGHT_LOGICAL, &[uint, high, hi, right]));
                    out.extend(emit(OP_SHIFT_LEFT_LOGICAL, &[uint, carry, hi, left]));
                    out.extend(emit(OP_SHIFT_RIGHT_LOGICAL, &[uint, low_shifted, lo, right]));
                    out.extend(emit(OP_BITWISE_OR, &[uint, low, low_shifted, carry]));
                    halves.push((result, high, low));
                }
            }
            OP_BITWISE_OR | OP_BITWISE_AND => {
                let (a_hi, a_lo) = pair(&halves, operands[0])?;
                let (b_hi, b_lo) = pair(&halves, operands[1])?;
                let (high, low) = (next(), next());
                out.extend(emit(opcode, &[uint, high, a_hi, b_hi]));
                out.extend(emit(opcode, &[uint, low, a_lo, b_lo]));
                halves.push((result, high, low));
            }
            OP_I_ADD => {
                let (a_hi, a_lo) = pair(&halves, operands[0])?;
                let (b_hi, b_lo) = pair(&halves, operands[1])?;
                let (sum, carry, high1, carry32, high) = (next(), next(), next(), next(), next());
                out.extend(emit(OP_I_ADD, &[uint, sum, a_lo, b_lo]));
                out.extend(emit(OP_U_LESS_THAN, &[bool_type, carry, sum, a_lo]));
                out.extend(emit(OP_I_ADD, &[uint, high1, a_hi, b_hi]));
                out.extend(emit(OP_SELECT, &[uint, carry32, carry, one, zero]));
                out.extend(emit(OP_I_ADD, &[uint, high, high1, carry32]));
                halves.push((result, high, sum));
            }
            OP_IMUL => {
                let (a_hi, a_lo) = pair(&halves, operands[0])?;
                let (b_hi, b_lo) = pair(&halves, operands[1])?;
                let (p, p_hi, p_lo, q, q_lo, r, r_lo, high1, high) = (
                    next(), next(), next(), next(), next(), next(), next(), next(), next(),
                );
                out.extend(emit(OP_UMUL_EXTENDED, &[struct_type, p, a_lo, b_lo]));
                out.extend(emit(OP_COMPOSITE_EXTRACT, &[uint, p_hi, p, 1]));
                out.extend(emit(OP_COMPOSITE_EXTRACT, &[uint, p_lo, p, 0]));
                out.extend(emit(OP_UMUL_EXTENDED, &[struct_type, q, a_lo, b_hi]));
                out.extend(emit(OP_COMPOSITE_EXTRACT, &[uint, q_lo, q, 0]));
                out.extend(emit(OP_UMUL_EXTENDED, &[struct_type, r, a_hi, b_lo]));
                out.extend(emit(OP_COMPOSITE_EXTRACT, &[uint, r_lo, r, 0]));
                out.extend(emit(OP_I_ADD, &[uint, high1, p_hi, q_lo]));
                out.extend(emit(OP_I_ADD, &[uint, high, high1, r_lo]));
                halves.push((result, high, p_lo));
            }
            OP_SELECT => {
                let (a_hi, a_lo) = pair(&halves, operands[1])?;
                let (b_hi, b_lo) = pair(&halves, operands[2])?;
                let condition = resolve(&alias, operands[0]);
                let (high, low) = (next(), next());
                out.extend(emit(OP_SELECT, &[uint, high, condition, a_hi, b_hi]));
                out.extend(emit(OP_SELECT, &[uint, low, condition, a_lo, b_lo]));
                halves.push((result, high, low));
            }
            OP_U_GREATER_THAN_EQUAL | OP_U_GREATER_THAN | OP_U_LESS_THAN
            | OP_U_LESS_THAN_EQUAL | OP_I_EQUAL | OP_INOT_EQUAL => {
                // One side must be a constant whose high half is zero; the low comparison then
                // decides unless the high half answers it outright. Both halves are read from the
                // constant itself: a u32-shaped lookup drops the high half silently, which turns
                // `x > 0x100000000` into `x > 0`.
                let found = operands.iter().enumerate().find_map(|(position, operand)| {
                    wide64
                        .iter()
                        .find(|(id, _, _)| id == operand)
                        .map(|(_, low, high)| (position, *low, *high))
                });
                let Some((position, low, high)) = found else {
                    return Err(format!(
                        "word {start}: a 64-bit comparison against another 64-bit value, which this pass does not rewrite"
                    ));
                };
                // `high` is the word pulled from the module, so this is the value: u32_of returns an
                // id, and an id is never zero.
                if high != 0 {
                    return Err(format!(
                        "word {start}: a 64-bit comparison against a constant whose high half is not zero"
                    ));
                }
                // A constant on the left reverses the comparison: `k < x` is `x > k`.
                let opcode = if position == 0 {
                    reversed(opcode)
                } else {
                    opcode
                };
                let value = operands[if position == 0 { 1 } else { 0 }];
                let k = u32_of(low).ok_or_else(|| format!("no u32 constant {low} for word {start}"))?;
                let (hi, lo) = pair(&halves, value)?;
                let (test, low_test, answer) = (next(), next(), next());
                match opcode {
                    OP_U_GREATER_THAN_EQUAL | OP_U_GREATER_THAN => {
                        out.extend(emit(OP_INOT_EQUAL, &[bool_type, test, hi, zero]));
                        out.extend(emit(opcode, &[bool_type, low_test, lo, k]));
                        out.extend(emit(OP_LOGICAL_OR, &[bool_type, answer, test, low_test]));
                    }
                    OP_I_EQUAL => {
                        out.extend(emit(OP_I_EQUAL, &[bool_type, test, hi, zero]));
                        out.extend(emit(OP_I_EQUAL, &[bool_type, low_test, lo, k]));
                        out.extend(emit(OP_LOGICAL_AND, &[bool_type, answer, test, low_test]));
                    }
                    OP_INOT_EQUAL => {
                        out.extend(emit(OP_INOT_EQUAL, &[bool_type, test, hi, zero]));
                        out.extend(emit(OP_INOT_EQUAL, &[bool_type, low_test, lo, k]));
                        out.extend(emit(OP_LOGICAL_OR, &[bool_type, answer, test, low_test]));
                    }
                    _ => {
                        // `x < k` and `x <= k` with k < 2^32 are false when the high half is set.
                        out.extend(emit(OP_I_EQUAL, &[bool_type, test, hi, zero]));
                        out.extend(emit(opcode, &[bool_type, low_test, lo, k]));
                        out.extend(emit(OP_LOGICAL_AND, &[bool_type, answer, test, low_test]));
                    }
                }
                alias.push((result, answer));
                comparisons += 1;
            }
            other => {
                return Err(format!(
                    "a 64-bit instruction this pass does not rewrite: {} at word {start}",
                    opcode_name_of(other)
                ));
            }
        }
    }
    out[3] = bound;
    *words = out;
    // The island's ids and the truncations that aliased them are gone; so are the 64-bit type, its
    // constants and the capability, once nothing else names them.
    let mut gone: Vec<u32> = island_results.clone();
    gone.extend(alias.iter().map(|(old, _)| *old));
    prune_debug_for(words, &gone);
    sweep_dead(words);
    if longs.iter().all(|ty| remaining_long_users(words, *ty) == 0) {
        drop_long(words, &longs);
    }
    Ok(format!(
        "the 64-bit island of {} instruction(s) in {} words became 32-bit arithmetic: {} comparison site(s), {} words now",
        island.len(),
        before,
        comparisons,
        words.len()
    ))
}

/// Whether the module multiplies two 64-bit values. The Adreno vertex compiler refuses a pipeline
/// over `OpIMul %ulong` while it accepts the packing, the adds, the selects, the comparisons and the
/// truncations around it — measured one class at a time, which is why this pass is a multiply pass
/// and not a capability pass.
pub fn has_i64_multiply(words: &[u32]) -> bool {
    let instructions = scan(words);
    let mut longs: Vec<u32> = Vec::new();
    for instruction in &instructions {
        if instruction.opcode == OP_TYPE_INT
            && instruction.length >= 4
            && words[instruction.start + 2] == 64
        {
            longs.push(words[instruction.start + 1]);
        }
    }
    !longs.is_empty()
        && instructions.iter().any(|instruction| {
            instruction.opcode == OP_IMUL
                && instruction.length >= 5
                && longs.contains(&words[instruction.start + 1])
        })
}


/// The 32-bit add the island pass emits: the low sums, the carry is `sum < a_lo`, and the high
/// halves take it. Exact for every pair, which is what makes it usable in a loop bound.
pub fn add_32(a_hi: u32, a_lo: u32, b_hi: u32, b_lo: u32) -> (u32, u32) {
    let sum = a_lo.wrapping_add(b_lo);
    let carry = (sum < a_lo) as u32;
    (a_hi.wrapping_add(b_hi).wrapping_add(carry), sum)
}

/// The product of two packed values, as a pair of 32-bit halves.
pub fn multiply_32(
    a_hi: u32,
    a_lo: u32,
    b_hi: u32,
    b_lo: u32,
) -> (u32, u32) {
    let p = (a_lo as u64) * (b_lo as u64);
    let q = (a_lo as u64) * (b_hi as u64);
    let r = (a_hi as u64) * (b_lo as u64);
    // Only the low halves of the cross products reach bits 64 and below.
    let high = ((p >> 32) as u32)
        .wrapping_add(q as u32)
        .wrapping_add(r as u32);
    (high, p as u32)
}

/// Replaces every 64-bit `OpIMul` with 32-bit partial products and a re-pack, which is the same
/// product modulo 2^64 and uses no 64-bit multiply: `p = UMulExtended(lo, lo)`, `q =
/// UMulExtended(lo, hi)`, `r = UMulExtended(hi, lo)`, the high half is `p_hi + q_lo + r_lo`, and
/// `hi*hi` is dropped because it starts at bit 64.
pub fn lower_i64_multiplies(words: &mut Vec<u32>) -> Result<String, String> {
    let instructions = scan(words);
    let mut uint = None;
    let mut longs: Vec<u32> = Vec::new();

    for instruction in &instructions {
        let operands = &words[instruction.start + 1..instruction.start + instruction.length];
        match instruction.opcode {
            OP_TYPE_INT if operands.len() >= 3 => {
                if operands[1] == 64 {
                    longs.push(operands[0]);
                }
                if operands[1] == 32 && operands[2] == 0 {
                    uint = Some(operands[0]);
                }
            }
            _ => {}
        }
    }
    let (Some(long), Some(uint)) = (longs.iter().find(|ty| unsigned_of(words, **ty)).copied(), uint)
    else {
        return Err("not an int64/int32 module this understands".to_owned());
    };
    let mut sites: Vec<At> = Vec::new();
    for instruction in &instructions {
        if instruction.opcode == OP_IMUL
            && instruction.length >= 5
            && words[instruction.start + 1] == long
        {
            sites.push(*instruction);
        }
    }
    if sites.is_empty() {
        return Err("no 64-bit multiply in this module".to_owned());
    }
    // A 64-bit `32` to shift by, and the two-member struct `OpUMulExtended` writes into.
    let long_32 = {
        let mut found = None;
        for instruction in &instructions {
            if instruction.opcode == OP_CONSTANT
                && instruction.length >= 4
                && words[instruction.start + 1] == long
                && words[instruction.start + 3] == 32
            {
                found = Some(words[instruction.start + 2]);
            }
        }
        found.ok_or_else(|| "missing the 64-bit constant 32".to_owned())?
    };
    let mut struct_type = None;
    for instruction in &instructions {
        if instruction.opcode == OP_TYPE_STRUCT && instruction.length == 4 {
            let (first, second) = (words[instruction.start + 2], words[instruction.start + 3]);
            if first == uint && second == uint {
                struct_type = Some(words[instruction.start + 1]);
            }
        }
    }
    let mut bound = words[3];
    let mut next = || {
        let id = bound;
        bound += 1;
        id
    };
    let (struct_type, inserted) = match struct_type {
        Some(id) => (id, false),
        None => {
            let id = next();
            // Four words, the same count the island's declaration carries.
            let declaration = vec![(4 << 16) | OP_TYPE_STRUCT, id, uint, uint];
            let at = constant_section_end(words);
            words.splice(at..at, declaration);
            (id, true)
        }
    };
    // The declaration lands above the functions, so every site recorded before it moved by
    // its length: read at the old offset it takes another instruction's operands.
    if inserted {
        for site in &mut sites {
            site.start += 4;
        }
    }
    let emit = |opcode: u32, operands: &[u32]| -> Vec<u32> {
        let mut words = vec![((operands.len() as u32 + 1) << 16) | opcode];
        words.extend_from_slice(operands);
        words
    };
    // One replacement per site, built before the module is cut: positions are recorded, then the
    // sites are replaced from the highest down so the earlier positions stay true.
    let mut replacements: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    for site in &sites {
        let (a, b) = (words[site.start + 3], words[site.start + 4]);
        let result = words[site.start + 2];
        let (a_lo, a_hi_shifted, a_hi, b_lo, b_hi_shifted, b_hi) = (
            next(),
            next(),
            next(),
            next(),
            next(),
            next(),
        );
        let (p, p_lo, p_hi, q, q_lo, r, r_lo) = (
            next(),
            next(),
            next(),
            next(),
            next(),
            next(),
            next(),
        );
        let (high1, high, high_wide, high_shifted, low_wide) = (next(), next(), next(), next(), next());
        let mut out: Vec<u32> = Vec::new();
        out.extend(emit(OP_U_CONVERT, &[uint, a_lo, a]));
        out.extend(emit(OP_SHIFT_RIGHT_LOGICAL, &[long, a_hi_shifted, a, long_32]));
        out.extend(emit(OP_U_CONVERT, &[uint, a_hi, a_hi_shifted]));
        out.extend(emit(OP_U_CONVERT, &[uint, b_lo, b]));
        out.extend(emit(OP_SHIFT_RIGHT_LOGICAL, &[long, b_hi_shifted, b, long_32]));
        out.extend(emit(OP_U_CONVERT, &[uint, b_hi, b_hi_shifted]));
        out.extend(emit(OP_UMUL_EXTENDED, &[struct_type, p, a_lo, b_lo]));
        out.extend(emit(OP_COMPOSITE_EXTRACT, &[uint, p_lo, p, 0]));
        out.extend(emit(OP_COMPOSITE_EXTRACT, &[uint, p_hi, p, 1]));
        out.extend(emit(OP_UMUL_EXTENDED, &[struct_type, q, a_lo, b_hi]));
        out.extend(emit(OP_COMPOSITE_EXTRACT, &[uint, q_lo, q, 0]));
        out.extend(emit(OP_UMUL_EXTENDED, &[struct_type, r, a_hi, b_lo]));
        out.extend(emit(OP_COMPOSITE_EXTRACT, &[uint, r_lo, r, 0]));
        out.extend(emit(OP_I_ADD, &[uint, high1, p_hi, q_lo]));
        out.extend(emit(OP_I_ADD, &[uint, high, high1, r_lo]));
        out.extend(emit(OP_U_CONVERT, &[long, high_wide, high]));
        out.extend(emit(OP_SHIFT_LEFT_LOGICAL, &[long, high_shifted, high_wide, long_32]));
        // The low 64 bits are (a_lo * b_lo) in the low half and the two cross terms in the
        // high one: widening a_lo here returns the operand rather than the product.
        out.extend(emit(OP_U_CONVERT, &[long, low_wide, p_lo]));
        // The multiply's own result id is defined by the re-pack, so no use has to be rewritten.
        out.extend(emit(OP_BITWISE_OR, &[long, result, high_shifted, low_wide]));
        replacements.push((site.start, site.length, out));
    }
    replacements.sort_by(|left, right| right.0.cmp(&left.0));
    for (start, length, replacement) in &replacements {
        words.splice(*start..*start + *length, replacement.iter().copied());
    }
    // Ids are handed out in the order the replacements were built, and the module's bound is the
    // one that has to cover them.
    words[3] = words[3].max(bound);
    Ok(format!(
        "{} 64-bit multiply(s) replaced by 32-bit partial products",
        sites.len()
    ))
}

/// The comparison that means the same thing with its operands the other way round.
fn reversed(opcode: u32) -> u32 {
    match opcode {
        OP_U_GREATER_THAN => OP_U_LESS_THAN,
        OP_U_LESS_THAN => OP_U_GREATER_THAN,
        OP_U_GREATER_THAN_EQUAL => OP_U_LESS_THAN_EQUAL,
        OP_U_LESS_THAN_EQUAL => OP_U_GREATER_THAN_EQUAL,
        other => other,
    }
}

/// Whether a 64-bit integer type is unsigned.
fn unsigned_of(words: &[u32], ty: u32) -> bool {
    scan(words).iter().any(|instruction| {
        instruction.opcode == OP_TYPE_INT
            && instruction.length >= 4
            && words[instruction.start + 1] == ty
            && words[instruction.start + 2] == 64
            && words[instruction.start + 3] == 0
    })
}


/// The word just past the last type or constant declaration: where a new constant or type goes.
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

/// Whether the module declares a 64-bit integer type at all: the cheap question to ask before
/// cloning a module for the rewrite.
pub fn has_i64(words: &[u32]) -> bool {
    scan(words).iter().any(|instruction| {
        instruction.opcode == OP_TYPE_INT
            && instruction.length >= 4
            && words[instruction.start + 2] == 64
    })
}

pub fn analyse_i64_packs(words: &[u32]) -> Verdict {
    const OP_TYPE_INT: u32 = 21;
    const OP_U_CONVERT: u32 = 113;
    const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
    const OP_BITWISE_OR: u32 = 197;
    let instructions = scan(words);
    let mut longs: Vec<u32> = Vec::new();
    for instruction in &instructions {
        let operands = &words[instruction.start + 1..instruction.start + instruction.length];
        if instruction.opcode == OP_TYPE_INT && operands.len() >= 3 && operands[1] == 64 {
            longs.push(operands[0]);
        }
    }
    if longs.is_empty() {
        return Verdict::Nothing;
    }
    let is_long = |ty: u32| longs.contains(&ty);
    let mut packs: Vec<u32> = Vec::new();
    for instruction in &instructions {
        if instruction.opcode == OP_BITWISE_OR
            && instruction.length >= 5
            && is_long(words[instruction.start + 1])
        {
            packs.push(words[instruction.start + 2]);
        }
    }
    if packs.is_empty() {
        return Verdict::Nothing;
    }
    // The chain's own instructions are the only consumers a lowering can absorb; anything else is
    // a use this crate does not rewrite.
    let absorbed: Vec<u32> = instructions
        .iter()
        .filter(|instruction| {
            matches!(
                instruction.opcode,
                OP_U_CONVERT | OP_SHIFT_RIGHT_LOGICAL | 128 | 196
            ) && is_long(words[instruction.start + 1])
        })
        .map(|instruction| words[instruction.start + 2])
        .collect();
    let mut uses = 0u32;
    for instruction in &instructions {
        if absorbed.contains(&words[instruction.start + 2]) {
            continue;
        }
        for index in 1..instruction.length {
            let operand = words[instruction.start + index];
            if packs.contains(&operand) {
                uses += 1;
                return Verdict::Refused {
                    pack: operand,
                    use_instruction: instruction.opcode,
                    use_site: format!(
                        "%{} = {}(...) consumes the pack",
                        words[instruction.start + 2],
                        opcode_name_of(instruction.opcode)
                    ),
                };
            }
        }
    }
    Verdict::Lowered {
        pack: packs[0],
        uses,
    }
}

/// The name of an opcode, for the line that refuses a rewrite.
pub fn opcode_name_of(opcode: u32) -> &'static str {
    match opcode {
        61 => "OpLoad",
        62 => "OpStore",
        65 => "OpAccessChain",
        113 => "OpUConvert",
        128 => "OpIAdd",
        196 => "OpShiftLeftLogical",
        194 => "OpShiftRightLogical",
        197 => "OpBitwiseOr",
        248 => "OpLabel",
        _ => "instruction",
    }
}

/// Whether the module already carries a null constant of `ty`, which is where a zero comes from.
fn nulls_present(words: &[u32], ty: u32) -> bool {
    for instruction in scan(words) {
        if instruction.opcode == 46 && instruction.length >= 3 && words[instruction.start + 1] == ty {
            return true;
        }
    }
    false
}

/// The 32-bit recipe, as arithmetic, for the test below and as the definition the emitted words
/// implement: add the low halves, carry into the high sum, and reproduce
/// `((A + B + 32) >> 2) mod 2^32` with a shift-or of the high half and the shifted low one.
pub fn packed_index_32(a_hi: u32, a_lo: u32, b_hi: u32, b_lo: u32) -> u32 {
    let t = b_lo.wrapping_add(32);
    let carry_b = (t < b_lo) as u32;
    let u = a_lo.wrapping_add(t);
    let carry_a = (u < a_lo) as u32;
    let high = a_hi.wrapping_add(b_hi).wrapping_add(carry_b).wrapping_add(carry_a);
    (high << 30) | (u >> 2)
}

/// The same expression in 64 bits, which is what the shader computed before the rewrite.
pub fn packed_index_64(a_hi: u32, a_lo: u32, b_hi: u32, b_lo: u32) -> u32 {
    let a = ((a_hi as u64) << 32) | a_lo as u64;
    let b = ((b_hi as u64) << 32) | b_lo as u64;
    (a.wrapping_add(b).wrapping_add(32) >> 2) as u32
}

#[cfg(test)]
mod tests {
    use super::{add_32, multiply_32, packed_index_32, packed_index_64};

    /// The 32-bit partial products must give the 64-bit product, halves and all, or the rewrite
    /// changes what the shader computes rather than only how it computes it.

    /// The composed chain, not its pieces: the vertex's index expression is `((A + B + 32) * M) >> 2`
    /// truncated to 32 bits, and the rewritten module computes it from halves. Every case the
    /// pieces were proved on, and the composition itself, has to agree or the pass is wrong.
    #[test]
    fn the_composed_index_chain_agrees_with_the_64_bit_expression() {
        let chain_64 = |a_hi: u32, a_lo: u32, b_hi: u32, b_lo: u32, m: u64| -> u32 {
            let a = ((a_hi as u64) << 32) | a_lo as u64;
            let b = ((b_hi as u64) << 32) | b_lo as u64;
            let sum = a.wrapping_add(b).wrapping_add(32);
            let product = sum.wrapping_mul(m);
            (product >> 2) as u32
        };
        let chain_32 = |a_hi: u32, a_lo: u32, b_hi: u32, b_lo: u32, m: u64| -> u32 {
            let (sum_hi, sum_lo) = add_32(a_hi, a_lo, b_hi, b_lo);
            let (sum_hi, sum_lo) = add_32(sum_hi, sum_lo, 0, 32);
            let (product_hi, product_lo) =
                multiply_32(sum_hi, sum_lo, (m >> 32) as u32, m as u32);
            // The recovery the module writes: `(lo >> 2) | (hi << 30)`.
            (product_lo >> 2) | (product_hi << 30)
        };
        let m = 0x0000_0001_0000_0004u64;
        let cases: [(u32, u32, u32, u32, &str); 8] = [
            (0, 0, 0, 0, "all zeros"),
            (u32::MAX, u32::MAX, u32::MAX, u32::MAX, "all ones"),
            (0, u32::MAX, 0, u32::MAX, "low halves all ones"),
            (0, u32::MAX - 31, 0, 0, "the low sum plus 32 wraps"),
            (0, u32::MAX, 1, 0, "the carry reaches the high halves"),
            (u32::MAX, 0, u32::MAX, 0, "the high sum wraps and is discarded"),
            (1, 0, 1, 0, "the high halves are everything"),
            (0xFFFF_FFFF, 0xFFFF_FFE0, 0, 0x20, "a product whose low half carries"),
        ];
        for (a_hi, a_lo, b_hi, b_lo, what) in cases {
            assert_eq!(
                chain_32(a_hi, a_lo, b_hi, b_lo, m),
                chain_64(a_hi, a_lo, b_hi, b_lo, m),
                "{what}: a_hi {a_hi:#x} a_lo {a_lo:#x} b_hi {b_hi:#x} b_lo {b_lo:#x}"
            );
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u32
        };
        for _ in 0..20_000 {
            let (a_hi, a_lo, b_hi, b_lo) = (next(), next(), next(), next());
            let m = 0x0000_0001_0000_0000u64 | (next() as u64 & 0xFFFF_FFFF_0000_0000 >> 32);
            assert_eq!(
                chain_32(a_hi, a_lo, b_hi, b_lo, m),
                chain_64(a_hi, a_lo, b_hi, b_lo, m),
                "a_hi {a_hi:#x} a_lo {a_lo:#x} b_hi {b_hi:#x} b_lo {b_lo:#x} m {m:#x}"
            );
        }
    }

    #[test]
    fn the_32_bit_multiply_equals_the_64_bit_one() {
        let cases: [(u32, u32, u32, u32, &str); 7] = [
            (0, 0, 0, 0, "all zeros"),
            (0, 1, 0, 1, "one by one"),
            (u32::MAX, u32::MAX, u32::MAX, u32::MAX, "all ones"),
            (0, u32::MAX, 0, u32::MAX, "the square of the largest word"),
            (1, 0, 1, 0, "2^32 by 2^32, which is zero mod 2^64"),
            (1, 0, 0, 1, "2^32 by 1, which lands in the high half"),
            (0, 3, 0, 1 << 31, "a product whose low half carries"),
        ];
        for (a_hi, a_lo, b_hi, b_lo, what) in cases {
            let a = ((a_hi as u64) << 32) | a_lo as u64;
            let b = ((b_hi as u64) << 32) | b_lo as u64;
            let product = a.wrapping_mul(b);
            assert_eq!(
                multiply_32(a_hi, a_lo, b_hi, b_lo),
                ((product >> 32) as u32, product as u32),
                "{what}: a_hi {a_hi:#x} a_lo {a_lo:#x} b_hi {b_hi:#x} b_lo {b_lo:#x}"
            );
        }
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u32
        };
        for _ in 0..20_000 {
            let (a_hi, a_lo, b_hi, b_lo) = (next(), next(), next(), next());
            let a = ((a_hi as u64) << 32) | a_lo as u64;
            let b = ((b_hi as u64) << 32) | b_lo as u64;
            let product = a.wrapping_mul(b);
            assert_eq!(
                multiply_32(a_hi, a_lo, b_hi, b_lo),
                ((product >> 32) as u32, product as u32),
                "a_hi {a_hi:#x} a_lo {a_lo:#x} b_hi {b_hi:#x} b_lo {b_lo:#x}"
            );
        }
    }

    /// The rewrite is only sound if the two expressions agree on every case, including the ones
    /// where the low sum wraps and the ones where the high sum does.
    #[test]
    fn the_32_bit_recipe_equals_the_64_bit_expression() {
        let cases: [(u32, u32, u32, u32, &str); 8] = [
            (1, 2, 3, 4, "neither sum wraps"),
            (0, 0, 0, 0, "all zeros"),
            (u32::MAX, u32::MAX, u32::MAX, u32::MAX, "all ones"),
            (0, u32::MAX - 10, 0, 32, "low sum wraps exactly at 32"),
            (0, u32::MAX - 31, 0, 0, "low sum plus 32 wraps"),
            (0, u32::MAX, 1, 0, "carry into the high halves"),
            (u32::MAX, 0, u32::MAX, 0, "high sum wraps and is discarded"),
            (u32::MAX, u32::MAX - 1, u32::MAX, u32::MAX - 1, "everything wraps"),
        ];
        for (a_hi, a_lo, b_hi, b_lo, what) in cases {
            assert_eq!(
                packed_index_32(a_hi, a_lo, b_hi, b_lo),
                packed_index_64(a_hi, a_lo, b_hi, b_lo),
                "{what}: a_hi {a_hi:#x} a_lo {a_lo:#x} b_hi {b_hi:#x} b_lo {b_lo:#x}"
            );
        }
        // A spread of random pairs, plus every boundary of the low sum around 2^32.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u32
        };
        for _ in 0..20_000 {
            let (a_hi, a_lo, b_hi, b_lo) = (next(), next(), next(), next());
            assert_eq!(
                packed_index_32(a_hi, a_lo, b_hi, b_lo),
                packed_index_64(a_hi, a_lo, b_hi, b_lo),
                "a_hi {a_hi:#x} a_lo {a_lo:#x} b_hi {b_hi:#x} b_lo {b_lo:#x}"
            );
        }
        for boundary in [u32::MAX, u32::MAX - 1, u32::MAX - 31, u32::MAX - 32, 0, 1, 31, 32] {
            for b in [0u32, 1, 31, 32] {
                assert_eq!(
                    packed_index_32(0, boundary, 0, b),
                    packed_index_64(0, boundary, 0, b),
                    "boundary a_lo {boundary:#x} b_lo {b:#x}"
                );
            }
        }
    }
}
