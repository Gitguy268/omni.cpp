//! cargo run --example chat -- model.gguf "Your question"
use std::io::Write;

fn main() -> Result<(), omni::Error> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: chat <model> [question]");
    let question = args.get(2).map(String::as_str).unwrap_or("Say hello.");
    let model = omni::Model::load(path, &omni::json!({}))?;
    model.chat(&[omni::Message::user(question)], &omni::json!({}), |piece| {
        print!("{piece}");
        std::io::stdout().flush().ok();
        true
    })?;
    println!();
    Ok(())
}
