//! Offline probe for the containers `console_pieces` synthesizes from a console graphics
//! description. Point it at a dump from `VICTORY_DUMP_PIECES` and it prints the inferred layout
//! and what the translator says, so a refusal can be worked on without a window.

#[test]
fn probe_console_pixel() {
    for path in [
        "C:/Users/felix/.capy/work/xbox30/pieces/pieces-000-vertex.bin",
        "C:/Users/felix/.capy/work/xbox30/pieces/pieces-000-pixel.bin",
    ] {
        let bytes = std::fs::read(path).expect("the console container is readable");
        let c = victory_shader::Container::parse(&bytes).expect("parses");
        let dxil = c
            .part(victory_shader::FourCC::DXIL)
            .or(c.part(victory_shader::FourCC::ACCC))
            .expect("has a DXIL part");
        let programs = victory_shader::native_programs(dxil.data).expect("native programs");
        for p in &programs {
            eprintln!(
                "PROBE {path} stage={:?} wave64={} vgprs={} code={}",
                p.stage,
                p.wave64,
                p.vgprs,
                p.code.len()
            );
            for r in &p.layout {
                eprintln!(
                    "  layout root={:?} slot={} user_data={} sgprs={} base_register={} table_offset_dwords={}",
                    r.root, r.slot, r.user_data, r.sgprs, r.base_register, r.table_offset_dwords
                );
            }
            for u in &p.used {
                eprintln!(
                    "  used kind={:?} root={:?} slot={} user_data={} lower_bound={} stride={} dwords={} table_offset_dwords={}",
                    u.kind, u.root, u.slot, u.user_data, u.lower_bound, u.stride, u.dwords, u.table_offset_dwords
                );
            }
        }
        if std::env::var_os("PROBE_CODE").is_some() {
            for p in &programs {
                let list = victory_shader::gfx10::decode(&p.code).expect("decodes");
                for i in &list {
                    if i.offset <= 0x140 {
                        eprintln!("  {:04x} {:?} {:?}", i.offset, i.name(), i.fields(true));
                    }
                }
            }
        }
        if std::env::var_os("PROBE_TRACK").is_some() {
            for p in &programs {
                match victory_shader::spill::build(p) {
                    Ok(program) => {
                        let live: Vec<String> = program
                            .inputs
                            .iter()
                            .map(|(reg, _)| format!("{reg:?}"))
                            .collect();
                        eprintln!("  live-ins: {}", live.join(" "));
                        let structured = victory_shader::structure::structure(&program).ok();
                        match victory_shader::resource::track(&program, &p.layout, p.stage, structured.as_ref()) {
                            Ok(r) => eprintln!(
                                "  track ok descriptors={} scalar={} memory_inputs={:?}",
                                r.descriptors.len(),
                                r.scalar.len(),
                                r.memory_inputs
                            ),
                            Err(e) => eprintln!("  track err {e:#}"),
                        }
                    }
                    Err(e) => eprintln!("  spill err {e:#}"),
                }
            }
        }
        match victory_shader::emit::translate(&bytes) {
            Ok(host) => {
                eprintln!("PROBE {path} emit ok stage={:?} user_data={}", host.stage, host.user_data.len());
                // `PROBE_DXIL=<path>`: the lowered module, so it can be translated to SPIR-V and
                // disassembled — the only way to read the input locations the driver will see.
                if let Some(path) = std::env::var_os("PROBE_DXIL")
                    && host.stage == victory_shader::HwStage::Vs
                {
                    let _ = std::fs::write(path, &host.dxil);
                }
                for (name, index, row) in &host.inputs {
                    eprintln!(
                        "  input {name} index=0x{index:08x} slot={} offset={} row={row:?}",
                        index >> 16,
                        index & 0xFFFF
                    );
                }
            }
            Err(error) => eprintln!("PROBE {path} emit err {error:#}"),
        }
    }
}
