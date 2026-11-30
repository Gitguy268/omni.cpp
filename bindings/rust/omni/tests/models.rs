//! Needs libomni and the test models (OMNI_MODELS, default ../omni-models next to the checkout).
//! Missing models skip their test.
use omni::{json, Event, Input, Message, Model};
use std::path::PathBuf;
use std::sync::Arc;

fn model(rel: &str) -> Option<PathBuf> {
    let root = std::env::var("OMNI_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../omni-models"));
    let p = root.join(rel);
    if p.exists() { Some(p) } else { eprintln!("skip: {} missing", p.display()); None }
}

#[test]
fn version_and_inspect() {
    assert!(!omni::version().is_empty());
    if let Some(p) = model("whisper/ggml-tiny.en.bin") {
        assert_eq!(omni::inspect(p).unwrap()["engine"], "whisper");
    }
}

#[test]
fn chat_streams_tokens() {
    let Some(p) = model("bench/gguf/Qwen3-0.6B-Q4_K_M.gguf") else { return };
    let m = Model::load(p, &json!({})).unwrap();
    let mut pieces = 0;
    let reply = m
        .chat(&[Message::user("What is 2 + 3? Answer with the number only.")], &json!({"temperature": 0, "max_tokens": 8}), |_| {
            pieces += 1;
            true
        })
        .unwrap();
    assert!(reply.contains('5'), "{reply}");
    assert!(pieces > 0);
}

#[test]
fn stop_from_callback_and_cancel_from_thread() {
    let Some(p) = model("bench/gguf/Qwen3-0.6B-Q4_K_M.gguf") else { return };
    let m = Arc::new(Model::load(p, &json!({})).unwrap());
    let mut n = 0;
    let err = m.chat(&[Message::user("Write a long story.")], &json!({"max_tokens": 500}), |_| {
        n += 1;
        n < 3
    });
    assert_eq!(err.unwrap_err().kind, omni::ErrorKind::Cancelled);
    let m2 = m.clone();
    let t = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(300));
        m2.cancel();
    });
    let err = m.complete("Once upon a time", &json!({"max_tokens": 4000, "ignore_eos": true}));
    t.join().unwrap();
    assert_eq!(err.unwrap_err().kind, omni::ErrorKind::Cancelled);
}

#[test]
fn transcribe() {
    let (Some(w), Some(a)) = (model("whisper/ggml-tiny.en.bin"), model("samples/speech.wav")) else { return };
    let m = Model::load(w, &json!({})).unwrap();
    assert!(m.transcribe(a, &json!({})).unwrap().split_whitespace().count() > 3);
}

#[test]
fn onnx_tensor() {
    let Some(p) = model("onnx/mobilenet/mobilenetv2-12.onnx") else { return };
    let m = Model::load(p, &json!({})).unwrap();
    let x = vec![0f32; 3 * 224 * 224];
    let out = m.run(Some("tensor"), &[Input::f32_tensor("input", &[1, 3, 224, 224], &x)], &json!({}), |_: Event| true).unwrap();
    assert_eq!(out.outputs[0].shape, vec![1, 1000]);
}

#[test]
fn errors() {
    let e = Model::load("/nonexistent/model.gguf", &json!({})).err().unwrap();
    assert_eq!(e.kind, omni::ErrorKind::Io);
}
