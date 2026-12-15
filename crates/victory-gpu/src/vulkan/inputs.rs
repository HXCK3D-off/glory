//! A shader input read wider than the record supplies.
//!
//! D3D12 lets a three- or two-component input element feed a `float4` shader register: the input
//! assembler fills what the element does not carry — zero in x, y and z, and **one in w**. Vulkan
//! has no such rule: a vertex attribute must supply at least as many components as the shader
//! input declares, and a pipeline that breaks it is invalid usage, answered by the driver with the
//! same generic "unknown error" as everything else.
//!
//! This pass makes the defaulting explicit where the record is narrower than the module: it
//! narrows the module's input variable to the components the record carries and constructs the
//! vector the shader reads immediately after the load. A location the record feeds at least as
//! wide as the module reads is left alone.
//!
//! It refuses, leaving the module byte-identical and saying why in one line, when the input is not
//! a float vector or when a loaded value reaches a `phi` node — a value that crosses a label
//! boundary cannot be replaced by a construct sitting after the load without rewriting control
//! flow. Everything else it needs (the narrower vector type, its pointer, the 0.0 and 1.0
//! constants) it adds to the module's type and constant section when the converter never declared
//! them.

use tracing::warn;

/// Narrow every vertex input whose record width is smaller than the module's declared components.
/// Returns one line per location looked at, rewritten or declined.
pub fn narrow_inputs(words: &mut Vec<u32>, widths: &[(u32, u32)]) -> Vec<String> {
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_CONSTANT: u32 = 43;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_PHI: u32 = 245;
    const OP_DECORATE: u32 = 71;
    const DECORATION_LOCATION: u32 = 30;
    const STORAGE_INPUT: u32 = 1;

    let mut pointers: Vec<(u32, u32, u32)> = Vec::new();
    let mut vectors: Vec<(u32, u32, u32)> = Vec::new();
    let mut floats: Vec<u32> = Vec::new();
    let mut constants: Vec<(u32, u32, u32)> = Vec::new();
    let mut variables: Vec<(u32, u32, u32)> = Vec::new();
    let mut locations: Vec<(u32, u32)> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        let operands = &words[at + 1..at + length];
        match opcode {
            OP_TYPE_POINTER if operands.len() >= 3 => {
                pointers.push((operands[0], operands[1], operands[2]))
            }
            OP_TYPE_VECTOR if operands.len() >= 3 => {
                vectors.push((operands[0], operands[1], operands[2]))
            }
            OP_TYPE_FLOAT if !operands.is_empty() => floats.push(operands[0]),
            OP_CONSTANT if operands.len() >= 3 => {
                constants.push((operands[0], operands[1], operands[2]))
            }
            OP_VARIABLE if operands.len() >= 3 => {
                variables.push((operands[1], operands[0], operands[2]))
            }
            OP_DECORATE if operands.len() >= 3 && operands[1] == DECORATION_LOCATION => {
                locations.push((operands[0], operands[2]))
            }
            _ => {}
        }
        at += length;
    }

    let mut bound = words[3];
    let mut notes: Vec<String> = Vec::new();
    for (location, width) in widths {
        let Some((variable, pointer, _)) = variables
            .iter()
            .find(|(variable, _, class)| {
                *class == STORAGE_INPUT
                    && locations
                        .iter()
                        .any(|(id, at)| id == variable && *at == *location)
            })
            .copied()
        else {
            continue;
        };
        let Some((_, _, pointee)) = pointers.iter().find(|(id, _, _)| *id == pointer).copied()
        else {
            continue;
        };
        let Some((vector, component, count)) =
            vectors.iter().find(|(id, _, _)| *id == pointee).copied()
        else {
            notes.push(format!("loc{location}: left alone, the input is not a vector"));
            continue;
        };
        if count <= *width {
            continue;
        }
        if !floats.contains(&component) {
            notes.push(format!(
                "loc{location}: declined, module input is not a float vector"
            ));
            continue;
        }

        // The loads of this variable, and a refusal if any of them crosses a label boundary.
        let mut loads: Vec<(usize, u32)> = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let opcode = words[at] & 0xFFFF;
            let length = (words[at] >> 16) as usize;
            if length == 0 || at + length > words.len() {
                break;
            }
            if opcode == OP_LOAD
                && length >= 4
                && words[at + 1] == pointee
                && words[at + 3] == variable
            {
                loads.push((at, words[at + 2]));
            }
            at += length;
        }
        if loads.is_empty() {
            continue;
        }
        let mut reaches_phi = false;
        let mut at = 5;
        while at < words.len() {
            let opcode = words[at] & 0xFFFF;
            let length = (words[at] >> 16) as usize;
            if length == 0 || at + length > words.len() {
                break;
            }
            if opcode == OP_PHI && length > 2 {
                for operand in &words[at + 2..at + length] {
                    if loads.iter().any(|(_, result)| result == operand) {
                        reaches_phi = true;
                    }
                }
            }
            at += length;
        }
        if reaches_phi {
            notes.push(format!(
                "loc{location}: declined, a loaded value reaches a phi node"
            ));
            continue;
        }

        // From here the module changes: everything below succeeds or leaves it as it arrived.
        let snapshot = words.len();
        let narrowed = match vectors
            .iter()
            .find(|(_, comp, n)| *comp == component && *n == *width)
            .map(|(id, _, _)| *id)
        {
            Some(id) => id,
            None if *width == 1 => component,
            None => {
                let id = bound;
                bound += 1;
                let insert_at = type_section_end(words);
                words.splice(
                    insert_at..insert_at,
                    [(4 << 16) | OP_TYPE_VECTOR, id, component, *width],
                );
                vectors.push((id, component, *width));
                id
            }
        };
        let narrowed_pointer = match pointers
            .iter()
            .find(|(_, class, target)| *class == STORAGE_INPUT && *target == narrowed)
            .map(|(id, _, _)| *id)
        {
            Some(id) => id,
            None => {
                let id = bound;
                bound += 1;
                let insert_at = type_section_end(words);
                words.splice(
                    insert_at..insert_at,
                    [(4 << 16) | OP_TYPE_POINTER, id, STORAGE_INPUT, narrowed],
                );
                pointers.push((id, STORAGE_INPUT, narrowed));
                id
            }
        };
        let mut constant = |value: u32, words: &mut Vec<u32>, bound: &mut u32| -> u32 {
            if let Some((id, _, _)) = constants
                .iter()
                .find(|(_, ty, seen)| *ty == component && *seen == value)
            {
                return *id;
            }
            let id = *bound;
            *bound += 1;
            let insert_at = type_section_end(words);
            words.splice(insert_at..insert_at, [(4 << 16) | OP_CONSTANT, component, id, value]);
            constants.push((id, component, value));
            id
        };
        let zero = constant(0, words, &mut bound);
        let one = constant(0x3f80_0000, words, &mut bound);
        let _ = snapshot;

        // The variable declares the narrowed type, or the interface would still say vec4.
        let mut at = 5;
        while at < words.len() {
            let opcode = words[at] & 0xFFFF;
            let length = (words[at] >> 16) as usize;
            if length == 0 || at + length > words.len() {
                break;
            }
            if opcode == OP_VARIABLE && length >= 3 && words[at + 2] == variable {
                words[at + 1] = narrowed_pointer;
                break;
            }
            at += length;
        }

        // The type and constant insertions moved everything after them, so the loads are found
        // again here rather than carried over from before those insertions.
        let mut loads: Vec<(usize, u32)> = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let opcode = words[at] & 0xFFFF;
            let length = (words[at] >> 16) as usize;
            if length == 0 || at + length > words.len() {
                break;
            }
            if opcode == OP_LOAD
                && length >= 4
                && words[at + 1] == pointee
                && words[at + 3] == variable
            {
                loads.push((at, words[at + 2]));
            }
            at += length;
        }
        // Newest first, so each splice leaves the earlier positions valid.
        for (load_at, result) in loads.iter().rev() {
            let length = (words[*load_at] >> 16) as usize;
            words[*load_at + 1] = narrowed;
            let mut inserted: Vec<u32> = Vec::new();
            let mut components: Vec<u32> = Vec::new();
            if *width == 1 {
                // A one-component attribute loads the scalar itself: SPIR-V has no composite to
                // extract from, and an OpCompositeExtract on a scalar is an invalid module.
                components.push(*result);
            } else {
                for index in 0..*width {
                    let id = bound;
                    bound += 1;
                    components.push(id);
                    inserted.push((5 << 16) | OP_COMPOSITE_EXTRACT);
                    inserted.push(component);
                    inserted.push(id);
                    inserted.push(*result);
                    inserted.push(index);
                }
            }
            for index in *width..count {
                // D3D12's default for a vertex attribute is (0, 0, 0, 1): only the fourth component
                // is one, whatever width the shader's input declares, so a float3 fed by two
                // components takes zero in z.
                components.push(if index == 3 { one } else { zero });
            }
            let constructed = bound;
            bound += 1;
            let total = components.len() as u32;
            inserted.push(((3 + total) << 16) | OP_COMPOSITE_CONSTRUCT);
            inserted.push(vector);
            inserted.push(constructed);
            inserted.extend_from_slice(&components);
            let after = load_at + length;
            let inserted_len = inserted.len();
            words.splice(after..after, inserted);
            let mut at = after + inserted_len;
            while at < words.len() {
                let header = (words[at] >> 16) as usize;
                if header == 0 || at + header > words.len() {
                    break;
                }
                for offset in 1..header {
                    if words[at + offset] == *result {
                        words[at + offset] = constructed;
                    }
                }
                at += header;
            }
        }
        words[3] = bound;
        notes.push(format!(
            "loc{location}: module read vec{count}, record supplies {width}, constructed with 0,0,0,1 fill"
        ));
    }
    if !notes.is_empty() {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
            for note in &notes {
                warn!(rewrite = %note, "vertex input narrowed to the record's components");
            }
        }
    }
    notes
}

/// The position just after the last type or constant declaration in the module, which is where a
/// type or constant this pass adds belongs: inside that section, before anything that uses one.
fn type_section_end(words: &[u32]) -> usize {
    const FIRST_TYPE: u32 = 19;
    const LAST_TYPE: u32 = 39;
    const FIRST_CONSTANT: u32 = 41;
    const LAST_CONSTANT: u32 = 45;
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
