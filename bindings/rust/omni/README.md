# omni (Rust)

Rust bindings for [omni.cpp](https://github.com/Gitguy268/omni.cpp). They run GGUF chat, vision,
speech and image models, ONNX models, and MLX folders on Apple silicon, through omni's C API.

Build the shared library first, then depend on the crate by path or git:

```sh
cmake -B build -DOMNI_SHARED=ON && cmake --build build --target omni_shared
```

```toml
[dependencies]
omni = { git = "https://github.com/Gitguy268/omni.cpp" }
```

```rust
let model = omni::Model::load("Qwen3-0.6B-Q4_K_M.gguf", &omni::json!({}))?;
let reply = model.chat(&[omni::Message::user("Name three rivers.")], &omni::json!({"temperature": 0}), |piece| {
    print!("{piece}");
    true // false stops the reply
})?;
```

`omni-sys` finds `libomni` in `OMNI_LIB_DIR`, then the checkout's `build/` folder, then
`/opt/homebrew/lib`, `/usr/local/lib` and `/usr/lib`. A `Model` is `Send + Sync`: runs on one
model take turns, and `cancel()` works from any thread.
