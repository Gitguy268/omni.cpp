//! Run GGUF, ONNX and MLX models from Rust with omni.cpp.
//!
//! ```no_run
//! let model = omni::Model::load("Qwen3-0.6B-Q4_K_M.gguf", &serde_json::json!({}))?;
//! let reply = model.chat(&[omni::Message::user("Name three rivers.")], &serde_json::json!({"temperature": 0}),
//!                        |piece| { print!("{piece}"); true })?;
//! # Ok::<(), omni::Error>(())
//! ```
//!
//! A [`Model`] can be shared between threads: runs on one model take turns, and
//! [`Model::cancel`] may be called from any thread while a run is going.
use std::ffi::{CStr, CString};
use std::fmt;
use std::os::raw::{c_int, c_void};
use std::path::Path;
use std::ptr;

use omni_sys as sys;
pub use serde_json::{json, Value as Json};

/// What went wrong, with omni's message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    Argument,
    Io,
    Format,
    Unsupported,
    Load,
    Run,
    Cancelled,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}
impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn check(status: sys::omni_status) -> Result<()> {
    if status == sys::OMNI_OK {
        return Ok(());
    }
    let kind = match status {
        sys::OMNI_ERR_ARGUMENT => ErrorKind::Argument,
        sys::OMNI_ERR_IO => ErrorKind::Io,
        sys::OMNI_ERR_FORMAT => ErrorKind::Format,
        sys::OMNI_ERR_UNSUPPORTED => ErrorKind::Unsupported,
        sys::OMNI_ERR_LOAD => ErrorKind::Load,
        sys::OMNI_ERR_CANCELLED => ErrorKind::Cancelled,
        _ => ErrorKind::Run,
    };
    let message = unsafe {
        let p = sys::omni_last_error();
        if p.is_null() { String::new() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
    };
    Err(Error { kind, message })
}

fn cstring(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error { kind: ErrorKind::Argument, message: "text contains a NUL byte".into() })
}

/// The library version.
pub fn version() -> String {
    unsafe { CStr::from_ptr(sys::omni_version()).to_string_lossy().into_owned() }
}

/// What omni makes of a file or folder, without loading it.
pub fn inspect(path: impl AsRef<Path>) -> Result<Json> {
    let p = cstring(&path.as_ref().to_string_lossy())?;
    unsafe {
        let s = sys::omni_inspect(p.as_ptr());
        let out = CStr::from_ptr(s).to_string_lossy().into_owned();
        sys::omni_string_free(s);
        serde_json::from_str(&out).map_err(|e| Error { kind: ErrorKind::Format, message: e.to_string() })
    }
}

/// One input of a run.
#[derive(Debug, Clone)]
pub enum Input {
    Text(String),
    Json(Json),
    /// The bytes of a media file (PNG, JPEG, WAV, MP3, FLAC...).
    File(Vec<u8>),
    /// A raw tensor: dtype numbered as in ONNX (1 = f32, 7 = i64...), little-endian data.
    Tensor { name: String, dtype: i32, shape: Vec<i64>, data: Vec<u8> },
}

impl Input {
    pub fn file(path: impl AsRef<Path>) -> Result<Input> {
        std::fs::read(path.as_ref())
            .map(Input::File)
            .map_err(|e| Error { kind: ErrorKind::Io, message: format!("{}: {e}", path.as_ref().display()) })
    }
    pub fn f32_tensor(name: &str, shape: &[i64], values: &[f32]) -> Input {
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Input::Tensor { name: name.into(), dtype: 1, shape: shape.to_vec(), data }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Text,
    Json,
    File,
    Image,
    Audio,
    Video,
    Tensor,
}

/// One output, copied out of omni.
#[derive(Debug, Clone)]
pub struct Output {
    pub kind: Kind,
    pub name: String,
    pub data: Vec<u8>,
    pub width: i32,
    pub height: i32,
    pub channels: i32,
    pub frames: i32,
    pub sample_rate: i32,
    pub fps: f32,
    pub dtype: i32,
    pub shape: Vec<i64>,
}

impl Output {
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.data).into_owned()
    }
    /// f32 tensors, embeddings and audio samples.
    pub fn f32s(&self) -> Vec<f32> {
        self.data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }
    unsafe fn copy(v: &sys::omni_value) -> Output {
        let kind = match v.kind {
            sys::OMNI_JSON => Kind::Json,
            sys::OMNI_FILE => Kind::File,
            sys::OMNI_IMAGE => Kind::Image,
            sys::OMNI_AUDIO => Kind::Audio,
            sys::OMNI_VIDEO => Kind::Video,
            sys::OMNI_TENSOR => Kind::Tensor,
            _ => Kind::Text,
        };
        let data = if v.size == 0 || v.data.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(v.data as *const u8, v.size).to_vec()
        };
        let shape = if v.ndim > 0 && !v.shape.is_null() {
            std::slice::from_raw_parts(v.shape, v.ndim as usize).to_vec()
        } else {
            Vec::new()
        };
        let name = if v.name.is_null() { String::new() } else { CStr::from_ptr(v.name).to_string_lossy().into_owned() };
        Output {
            kind,
            name,
            data,
            width: v.width,
            height: v.height,
            channels: v.channels,
            frames: v.frames,
            sample_rate: v.sample_rate,
            fps: v.fps,
            dtype: v.dtype,
            shape,
        }
    }
}

/// The outputs of a run, and its details (timings, token counts) as JSON.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub outputs: Vec<Output>,
    pub meta: Json,
}

impl Outcome {
    /// The first text output, or "".
    pub fn text(&self) -> String {
        self.outputs.iter().find(|o| o.kind == Kind::Text).map(|o| o.text()).unwrap_or_default()
    }
}

/// Something that happened during a run. Return false from the callback to cancel.
pub enum Event<'a> {
    Token(&'a str),
    Progress { done: i64, total: i64, stage: &'a str },
    Audio(Output),
}

/// A chat message.
#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Message {
        Message { role: role.into(), content: content.into() }
    }
    pub fn user(content: &str) -> Message {
        Message::new("user", content)
    }
    pub fn system(content: &str) -> Message {
        Message::new("system", content)
    }
    pub fn assistant(content: &str) -> Message {
        Message::new("assistant", content)
    }
}

/// A loaded model.
pub struct Model {
    raw: *mut sys::omni_model,
    info: Json,
}

// omni serialises runs on one model with a mutex and allows omni_cancel from any thread.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Model {
    /// Loads a model file or folder. `options` are the CLI's options, e.g. `{"ctx": 8192, "backend": "llama"}`.
    pub fn load(path: impl AsRef<Path>, options: &Json) -> Result<Model> {
        let p = cstring(&path.as_ref().to_string_lossy())?;
        let o = cstring(&options.to_string())?;
        let mut raw = ptr::null_mut();
        check(unsafe { sys::omni_model_load(p.as_ptr(), o.as_ptr(), &mut raw) })?;
        let info = unsafe { CStr::from_ptr(sys::omni_model_info(raw)).to_string_lossy().into_owned() };
        Ok(Model { raw, info: serde_json::from_str(&info).unwrap_or(Json::Null) })
    }

    /// Engine, backend, tasks and other details.
    pub fn info(&self) -> &Json {
        &self.info
    }

    /// Stops the run in progress; it returns an error of kind `Cancelled`.
    pub fn cancel(&self) {
        unsafe { sys::omni_cancel(self.raw) }
    }

    /// Runs a task (`None` lets omni choose from the model and inputs).
    pub fn run(
        &self,
        task: Option<&str>,
        inputs: &[Input],
        options: &Json,
        mut on_event: impl FnMut(Event<'_>) -> bool,
    ) -> Result<Outcome> {
        let task_c = task.map(cstring).transpose()?;
        let opts = cstring(&options.to_string())?;
        // Keep every buffer alive until omni_run returns.
        let mut texts: Vec<Vec<u8>> = Vec::new();
        let mut names: Vec<CString> = Vec::new();
        let mut values: Vec<sys::omni_value> = Vec::new();
        for input in inputs {
            let mut v: sys::omni_value = unsafe { std::mem::zeroed() };
            match input {
                Input::Text(s) => {
                    texts.push(s.as_bytes().to_vec());
                    v.kind = sys::OMNI_TEXT;
                }
                Input::Json(j) => {
                    texts.push(j.to_string().into_bytes());
                    v.kind = sys::OMNI_JSON;
                }
                Input::File(b) => {
                    texts.push(b.clone());
                    v.kind = sys::OMNI_FILE;
                }
                Input::Tensor { name, dtype, shape, data } => {
                    texts.push(data.clone());
                    v.kind = sys::OMNI_TENSOR;
                    v.dtype = *dtype;
                    v.ndim = shape.len() as c_int;
                    v.shape = shape.as_ptr();
                    names.push(cstring(name)?);
                    v.name = names.last().unwrap().as_ptr();
                }
            }
            let buf = texts.last().unwrap();
            v.data = buf.as_ptr() as *const c_void;
            v.size = buf.len();
            values.push(v);
        }

        struct State<'f> {
            f: &'f mut dyn FnMut(Event<'_>) -> bool,
        }
        unsafe extern "C" fn trampoline(ev: *const sys::omni_event, user: *mut c_void) -> c_int {
            let state = &mut *(user as *mut State);
            let e = &*ev;
            let keep_going = match e.type_ {
                sys::OMNI_EVENT_TOKEN => {
                    let bytes = std::slice::from_raw_parts(e.value.data as *const u8, e.value.size);
                    (state.f)(Event::Token(&String::from_utf8_lossy(bytes)))
                }
                sys::OMNI_EVENT_PROGRESS => {
                    let stage = if e.stage.is_null() { "".into() } else { CStr::from_ptr(e.stage).to_string_lossy() };
                    (state.f)(Event::Progress { done: e.done, total: e.total, stage: &stage })
                }
                sys::OMNI_EVENT_AUDIO => (state.f)(Event::Audio(Output::copy(&e.value))),
                _ => true,
            };
            if keep_going { 0 } else { 1 }
        }
        let mut state = State { f: &mut on_event };
        let req = sys::omni_request {
            task: task_c.as_ref().map_or(ptr::null(), |t| t.as_ptr()),
            inputs: values.as_ptr(),
            n_inputs: values.len(),
            options_json: opts.as_ptr(),
            on_event: Some(trampoline),
            user: &mut state as *mut State as *mut c_void,
        };
        let mut res = ptr::null_mut();
        check(unsafe { sys::omni_run(self.raw, &req, &mut res) })?;
        unsafe {
            let n = sys::omni_result_count(res);
            let outputs = (0..n).map(|i| Output::copy(&*sys::omni_result_get(res, i))).collect();
            let meta = CStr::from_ptr(sys::omni_result_json(res)).to_string_lossy().into_owned();
            sys::omni_result_free(res);
            Ok(Outcome { outputs, meta: serde_json::from_str(&meta).unwrap_or(Json::Null) })
        }
    }

    /// Chat; `on_token` gets each piece of the reply and returns false to stop.
    pub fn chat(&self, messages: &[Message], options: &Json, mut on_token: impl FnMut(&str) -> bool) -> Result<String> {
        let msgs: Vec<Json> = messages.iter().map(|m| json!({"role": m.role, "content": m.content})).collect();
        let out = self.run(Some("chat"), &[Input::Json(Json::Array(msgs))], options, |e| match e {
            Event::Token(t) => on_token(t),
            _ => true,
        })?;
        Ok(out.text())
    }

    /// Plain text completion.
    pub fn complete(&self, prompt: &str, options: &Json) -> Result<String> {
        Ok(self.run(Some("complete"), &[Input::Text(prompt.into())], options, |_| true)?.text())
    }

    /// Speech to text from a WAV, MP3 or FLAC file.
    pub fn transcribe(&self, audio: impl AsRef<Path>, options: &Json) -> Result<String> {
        Ok(self.run(Some("transcribe"), &[Input::file(audio)?], options, |_| true)?.text())
    }

    /// One normalised embedding per text.
    pub fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let inputs: Vec<Input> = texts.iter().map(|t| Input::Text((*t).into())).collect();
        let out = self.run(Some("embed"), &inputs, &json!({}), |_| true)?;
        let o = out.outputs.first().ok_or(Error { kind: ErrorKind::Run, message: "no embeddings".into() })?;
        let dim = *o.shape.last().unwrap_or(&0) as usize;
        Ok(o.f32s().chunks(dim.max(1)).map(|c| c.to_vec()).collect())
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { sys::omni_model_free(self.raw) }
    }
}
