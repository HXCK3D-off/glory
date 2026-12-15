//! A dumped module, read by a validator that is not the driver. `VICTORY_SPV` names the
//! file; every module in `VICTORY_SPV_DIR` is read when the first is not set. Nothing is
//! asserted about the answer: the point is the answer itself, printed.
use std::path::PathBuf;

fn validate(path: &PathBuf) {
    let bytes = std::fs::read(path).expect("the dumped module reads");
    println!("\n=== {}", path.display());
    println!("{} bytes, first words {:?}", bytes.len(), &bytes[..8.min(bytes.len())]);
    match naga::front::spv::parse_u8_slice(&bytes, &naga::front::spv::Options::default()) {
        Err(error) => println!("PARSING REFUSED: {error}"),
        Ok(module) => {
            println!("parsed: {} functions, entry points {:?}", module.functions.len(),
                module.entry_points.iter().map(|entry| (&entry.name, entry.stage)).collect::<Vec<_>>());
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            match validator.validate(&module) {
                Err(error) => println!("VALIDATION REFUSED: {error:?}"),
                Ok(info) => {
                    println!("VALID: {} global variables", module.global_variables.len());
                    let _ = info;
                    let mut words = Vec::new();
                    let options = naga::back::spv::Options::default();
                    match naga::back::spv::write_vec(&module, &info, &options, None) {
                        Ok(out) => {
                            words = out;
                            println!("round trip: {} words out, {} in", words.len(), bytes.len() / 4);
                        }
                        Err(error) => println!("WRITING REFUSED: {error:?}"),
                    }
                }
            }
        }
    }
}

#[test]
fn the_dumped_modules_read() {
    let mut paths: Vec<PathBuf> = Vec::new();
    if let Ok(one) = std::env::var("VICTORY_SPV") {
        paths.push(PathBuf::from(one));
    }
    if let Ok(dir) = std::env::var("VICTORY_SPV_DIR") {
        for entry in std::fs::read_dir(dir).expect("the dump directory reads").flatten() {
            if entry.path().extension().is_some_and(|ext| ext == "spv") {
                paths.push(entry.path());
            }
        }
    }
    if paths.is_empty() {
        println!("no dump named: set VICTORY_SPV or VICTORY_SPV_DIR");
        return;
    }
    paths.sort();
    for path in paths {
        validate(&path);
    }
}
