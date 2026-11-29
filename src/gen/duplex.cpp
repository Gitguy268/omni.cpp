// Full-duplex speech-to-speech (Moshi family, e.g. Hibiki) on a recorded file: one backbone row per
// audio frame, the model speaks while it listens. The frame loop follows llama.cpp's
// tools/server/server-realtime.cpp (MIT), which only offers it over a websocket.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <cstring>

#include "common.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "sampling.h"

#include "../core/media.h"
#include "llama_engine.h"

namespace omni {

static constexpr int32_t duplex_n_keep      = 3; // first rows of the stream stay in the window
static constexpr int32_t duplex_discard_div = 6; // share of the window dropped when it fills

void run_duplex(llama_model * model, llama_context * lctx, mtmd_context * mctx, const Request & req,
                Response & res, Sink & sink) {
    const int rate_in = mtmd_get_audio_sample_rate(mctx);
    std::vector<float> input;
    for (const auto & v : req.inputs) {
        if (media::type_of(v) == media::Type::audio) {
            const Value pcm = media::to_pcm(v, 1, rate_in);
            const float * p = reinterpret_cast<const float *>(pcm.data.data());
            input.insert(input.end(), p, p + pcm.data.size() / sizeof(float));
        }
    }
    if (input.empty()) {
        fail(OMNI_ERR_ARGUMENT, "\"talk\" needs an audio file to answer");
    }
    // The answer lags the input, so keep listening to silence for a while after it ends.
    const size_t speech = input.size();
    const double tail_seconds = req.opt("tail", 5.0);
    input.insert(input.end(), size_t(std::max(0.0, std::min(tail_seconds, 60.0)) * rate_in), 0.0f);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_embd_inp = llama_model_n_embd_inp(model);
    const int32_t n_ctx      = int32_t(llama_n_ctx(lctx));
    const int32_t n_swa      = llama_model_n_swa(model);
    if (n_ctx < n_swa) {
        fail(OMNI_ERR_ARGUMENT, "\"ctx\" must be at least " + std::to_string(n_swa) + " for this model");
    }

    llama_memory_t mem = llama_get_memory(lctx);
    llama_memory_clear(mem, true);
    llama_set_embeddings(lctx, true);

    std::unique_ptr<mtmd_audio_stream, void (*)(mtmd_audio_stream *)> stream(
        mtmd_audio_stream_init(mctx, mtmd_audio_stream_params_default()), mtmd_audio_stream_free);
    std::unique_ptr<mtmd_helper_gen_audio, void (*)(mtmd_helper_gen_audio *)> gen(
        mtmd_helper_gen_audio_init(lctx, mctx), mtmd_helper_gen_audio_free);
    if (!stream || !gen) {
        fail(OMNI_ERR_LOAD, "cannot start the duplex audio pipeline");
    }

    mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
    inp.seq_id   = 0;
    inp.seed     = req.opt<uint32_t>("seed", inp.seed);
    inp.temp     = req.opt("temperature", -1.0f);
    inp.stream   = true;
    inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
    if (mtmd_helper_gen_audio_set_input(gen.get(), &inp) != 0 ||
        mtmd_helper_gen_audio_step_prompt(gen.get(), llama_n_batch(lctx)) < 0) {
        fail(OMNI_ERR_RUN, "cannot start the duplex response");
    }

    common_params_sampling sp;
    sp.temp  = req.opt("temperature", 0.8f);
    sp.top_k = req.opt("top_k", 50);
    sp.seed  = req.opt<uint32_t>("seed", sp.seed);
    std::unique_ptr<common_sampler, void (*)(common_sampler *)> smpl(common_sampler_init(model, sp), common_sampler_free);

    std::vector<float> feedback(n_embd_inp, 0.0f), audio, row(n_embd_inp);
    std::string text;
    llama_token sampled = LLAMA_TOKEN_NULL;
    llama_pos n_past = 0;
    int32_t rate_out = 0;
    int channels = std::max(mtmd_gen_audio_get_info(mctx).n_channels, 1);

    auto collect = [&]() {
        const char * data = nullptr;
        size_t len = 0;
        if (mtmd_helper_gen_audio_get_output(gen.get(), &rate_out, &data, &len, nullptr) == 0 && len > 0) {
            const size_t old = audio.size();
            audio.resize(old + len / sizeof(float));
            memcpy(audio.data() + old, data, len / sizeof(float) * sizeof(float));
            sink.audio(audio.data() + old, (audio.size() - old) / channels, channels, rate_out);
        }
    };

    common_batch batch(lctx);

    const size_t chunk = std::max<size_t>(1, size_t(rate_in) * 80 / 1000);
    size_t pushed = 0;
    bool flushed = false;
    int frames = 0;
    for (;;) {
        sink.check();
        const int32_t n = mtmd_audio_stream_step(stream.get(), sampled);
        if (n == -2) {
            fail(OMNI_ERR_RUN, "audio stream error");
        }
        if (n == -1) {
            break;
        }
        if (n == 0) {
            if (pushed < input.size()) {
                const size_t take = std::min(chunk, input.size() - pushed);
                mtmd_audio_stream_push(stream.get(), input.data() + pushed, take);
                pushed += take;
                sink.progress(int64_t(pushed), int64_t(input.size()), "listening");
            } else if (!flushed) {
                mtmd_audio_stream_flush(stream.get(), true);
                flushed = true;
            } else {
                break;
            }
            continue;
        }
        if (n != 1) {
            fail(OMNI_ERR_RUN, "unexpected number of audio rows");
        }

        // Past the window: the first rows stay, the oldest after them are dropped (as in StreamingLLM).
        if (n_swa > 0 && n_past >= n_swa && llama_memory_can_shift(mem)) {
            const int32_t n_discard = n_swa / duplex_discard_div;
            llama_memory_seq_rm(mem, 0, duplex_n_keep, duplex_n_keep + n_discard);
            llama_memory_seq_add(mem, 0, duplex_n_keep + n_discard, -1, -n_discard);
            n_past -= n_discard;
        }
        if (n_past >= n_ctx) {
            fail(OMNI_ERR_RUN, "the audio no longer fits the context; raise \"ctx\"");
        }

        const float * stream_row = mtmd_audio_stream_get_output_embd(stream.get());
        for (int32_t i = 0; i < n_embd_inp; i++) {
            row[i] = stream_row[i] + feedback[i];
        }
        batch.clear();
        batch.add_embd(llama_embd{row.data(), 1, size_t(n_embd_inp)}, &n_past, 0, true);
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            fail(OMNI_ERR_RUN, "llama_decode failed on an audio frame");
        }
        n_past++;

        sampled = common_sampler_sample(smpl.get(), lctx, -1);
        common_sampler_accept(smpl.get(), sampled, true);

        const float * h = llama_get_embeddings_ith(lctx, -1);
        const std::vector<float> hidden(h, h + llama_model_n_embd(model));
        const float * fb = nullptr;
        bool stop = false;
        if (mtmd_helper_gen_audio_step_gen(gen.get(), sampled, hidden.data(), &fb, &stop) != 0 || !fb) {
            fail(OMNI_ERR_RUN, "audio generation failed");
        }
        std::copy(fb, fb + n_embd_inp, feedback.begin());
        frames++;

        const std::string piece = common_token_to_piece(vocab, sampled, false);
        if (!piece.empty()) {
            text += piece;
            sink.token(piece);
        }
        collect();
    }
    mtmd_helper_gen_audio_flush(gen.get());
    collect();
    llama_memory_clear(mem, true);

    if (audio.empty()) {
        fail(OMNI_ERR_RUN, "the model produced no audio");
    }
    res.outputs.push_back(Value::text(text, "text"));
    res.outputs.push_back(media::make_audio(audio.data(), audio.size() / channels, channels, rate_out));
    res.meta["frames"]        = frames;
    res.meta["input_seconds"] = double(speech) / rate_in;
    res.meta["audio_seconds"] = rate_out > 0 ? double(audio.size() / channels) / rate_out : 0.0;
}

} // namespace omni
