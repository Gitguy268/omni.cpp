// omni.cpp public API: one C interface for generative models (GGUF) and static graphs (ONNX).
// SPDX-License-Identifier: MIT
#ifndef OMNI_H
#define OMNI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct omni_model  omni_model;
typedef struct omni_result omni_result;

typedef enum omni_status {
    OMNI_OK = 0,
    OMNI_ERR_ARGUMENT,    // bad input or option
    OMNI_ERR_IO,          // file missing or unreadable
    OMNI_ERR_FORMAT,      // not a model, or a format that is not run
    OMNI_ERR_UNSUPPORTED, // the model cannot do this task, or needs something unimplemented
    OMNI_ERR_LOAD,
    OMNI_ERR_RUN,
    OMNI_ERR_CANCELLED,
} omni_status;

typedef enum omni_kind {
    OMNI_TEXT = 1, // data: UTF-8
    OMNI_JSON,     // data: UTF-8 JSON
    OMNI_FILE,     // data: an encoded media file (PNG, JPEG, BMP, WAV, MP3, FLAC), as read from disk
    OMNI_IMAGE,    // data: 8-bit RGB, height rows of width pixels
    OMNI_AUDIO,    // data: float PCM, channels interleaved
    OMNI_VIDEO,    // data: frames x height x width x RGB, 8-bit
    OMNI_TENSOR,   // data: raw little-endian elements; strings are NUL-terminated, one after another
} omni_kind;

// Element types, numbered as in ONNX TensorProto.
typedef enum omni_dtype {
    OMNI_F32 = 1, OMNI_U8 = 2, OMNI_I8 = 3, OMNI_U16 = 4, OMNI_I16 = 5, OMNI_I32 = 6, OMNI_I64 = 7,
    OMNI_STRING = 8, OMNI_BOOL = 9, OMNI_F16 = 10, OMNI_F64 = 11, OMNI_U32 = 12, OMNI_U64 = 13,
} omni_dtype;

typedef struct omni_value {
    int             kind;     // omni_kind
    const char *    name;     // tensor or output name, may be NULL
    const void *    data;
    size_t          size;     // bytes
    int             width, height, channels, frames;
    int             sample_rate; // audio
    float           fps;         // video
    int             dtype;       // tensors: omni_dtype
    int             ndim;
    const int64_t * shape;
} omni_value;

typedef enum omni_event_type {
    OMNI_EVENT_TOKEN = 1, // value: OMNI_TEXT, the next piece of generated text
    OMNI_EVENT_PROGRESS,  // done of total (total 0 if unknown), stage names the phase
    OMNI_EVENT_AUDIO,     // value: OMNI_AUDIO, the next chunk of generated audio
} omni_event_type;

typedef struct omni_event {
    int          type;
    omni_value   value;
    int64_t      done, total;
    const char * stage;
} omni_event;

// Return non-zero to cancel the run.
typedef int (*omni_event_fn)(const omni_event * event, void * user);

typedef struct omni_request {
    const char *       task;         // NULL: chosen from the model and the inputs
    const omni_value * inputs;
    size_t             n_inputs;
    const char *       options_json; // NULL or a JSON object, see docs/OPTIONS.md
    omni_event_fn      on_event;     // may be NULL
    void *             user;
} omni_request;

// Describe a model file or folder without loading it. Returns JSON, free with omni_string_free().
char * omni_inspect(const char * path);
void   omni_string_free(char * s);

// options_json may be NULL.
omni_status  omni_model_load(const char * path, const char * options_json, omni_model ** out);
const char * omni_model_info(const omni_model * model); // JSON: engine, tasks, details
omni_status  omni_run(omni_model * model, const omni_request * request, omni_result ** out);
void         omni_cancel(omni_model * model); // safe to call from another thread
void         omni_model_free(omni_model * model);

size_t             omni_result_count(const omni_result * result);
const omni_value * omni_result_get(const omni_result * result, size_t index);
const char *       omni_result_json(const omni_result * result); // timings and other details
void               omni_result_free(omni_result * result);

// Message for the last error on this thread.
const char * omni_last_error(void);

// level: 0 error, 1 warning, 2 info, 3 debug. The default handler prints warnings and errors.
typedef void (*omni_log_fn)(int level, const char * text, void * user);
void omni_set_log(int max_level, omni_log_fn fn, void * user);

const char * omni_version(void);

#ifdef __cplusplus
}
#endif

#endif
