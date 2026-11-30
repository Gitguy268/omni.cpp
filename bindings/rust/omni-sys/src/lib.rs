//! Raw bindings to `include/omni.h`. Use the `omni` crate for a safe interface.
#![allow(non_camel_case_types)]
use std::os::raw::{c_char, c_float, c_int, c_void};

#[repr(C)]
pub struct omni_model {
    _p: [u8; 0],
}
#[repr(C)]
pub struct omni_result {
    _p: [u8; 0],
}

pub type omni_status = c_int;
pub const OMNI_OK: omni_status = 0;
pub const OMNI_ERR_ARGUMENT: omni_status = 1;
pub const OMNI_ERR_IO: omni_status = 2;
pub const OMNI_ERR_FORMAT: omni_status = 3;
pub const OMNI_ERR_UNSUPPORTED: omni_status = 4;
pub const OMNI_ERR_LOAD: omni_status = 5;
pub const OMNI_ERR_RUN: omni_status = 6;
pub const OMNI_ERR_CANCELLED: omni_status = 7;

pub const OMNI_TEXT: c_int = 1;
pub const OMNI_JSON: c_int = 2;
pub const OMNI_FILE: c_int = 3;
pub const OMNI_IMAGE: c_int = 4;
pub const OMNI_AUDIO: c_int = 5;
pub const OMNI_VIDEO: c_int = 6;
pub const OMNI_TENSOR: c_int = 7;

pub const OMNI_EVENT_TOKEN: c_int = 1;
pub const OMNI_EVENT_PROGRESS: c_int = 2;
pub const OMNI_EVENT_AUDIO: c_int = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct omni_value {
    pub kind: c_int,
    pub name: *const c_char,
    pub data: *const c_void,
    pub size: usize,
    pub width: c_int,
    pub height: c_int,
    pub channels: c_int,
    pub frames: c_int,
    pub sample_rate: c_int,
    pub fps: c_float,
    pub dtype: c_int,
    pub ndim: c_int,
    pub shape: *const i64,
}

#[repr(C)]
pub struct omni_event {
    pub type_: c_int,
    pub value: omni_value,
    pub done: i64,
    pub total: i64,
    pub stage: *const c_char,
}

pub type omni_event_fn = Option<unsafe extern "C" fn(event: *const omni_event, user: *mut c_void) -> c_int>;
pub type omni_log_fn = Option<unsafe extern "C" fn(level: c_int, text: *const c_char, user: *mut c_void)>;

#[repr(C)]
pub struct omni_request {
    pub task: *const c_char,
    pub inputs: *const omni_value,
    pub n_inputs: usize,
    pub options_json: *const c_char,
    pub on_event: omni_event_fn,
    pub user: *mut c_void,
}

extern "C" {
    pub fn omni_inspect(path: *const c_char) -> *mut c_char;
    pub fn omni_string_free(s: *mut c_char);
    pub fn omni_model_load(path: *const c_char, options_json: *const c_char, out: *mut *mut omni_model) -> omni_status;
    pub fn omni_model_info(model: *const omni_model) -> *const c_char;
    pub fn omni_run(model: *mut omni_model, request: *const omni_request, out: *mut *mut omni_result) -> omni_status;
    pub fn omni_cancel(model: *mut omni_model);
    pub fn omni_model_free(model: *mut omni_model);
    pub fn omni_result_count(result: *const omni_result) -> usize;
    pub fn omni_result_get(result: *const omni_result, index: usize) -> *const omni_value;
    pub fn omni_result_json(result: *const omni_result) -> *const c_char;
    pub fn omni_result_free(result: *mut omni_result);
    pub fn omni_last_error() -> *const c_char;
    pub fn omni_set_log(max_level: c_int, f: omni_log_fn, user: *mut c_void);
    pub fn omni_version() -> *const c_char;
}
