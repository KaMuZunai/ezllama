// tools/vision/strata_vision.cpp - the image half of Strata's multimodal path.
//
// Turns an image into the embeddings the text model reads in place of its <|image_pad|> tokens, with llama.cpp's
// mtmd library and the model's mmproj file (vision encoder + projector).  The engine does the rest: it places the
// rows at the image's pad tokens and gives them their 2-D M-RoPE positions (see --serve GENI in generate.cpp).
//
//   strata-vision --mmproj <mmproj.gguf> --model <text model .gguf, first split> [--gpu] [--threads N]
//                 [--max-tokens N] [--min-tokens N] [--scale-up F [--scale-up-from N]]
//                 [--flash-attn on|off|auto]
//
// --scale-up F (F > 1): a picture is enlarged F times (bicubic) before the model's own preprocessing, but not past
// --max-tokens; with --scale-up-from N only a picture of at least N tokens (a screenshot, not a small photo).
// Small print in screenshots is read more reliably that way (DeepSeek-V4.1, half-size game screenshots, F = 1.25:
// 48 of 48 prices right, 47.5 without).  Small pictures are better left alone: a 436-token painting enlarged to
// 660 or to 1,900 tokens was described less exactly (its tree became "an abstract orange shape").
//
// Resident: prints "READY <n_embd>", then per stdin line
//   ENC <image path> <output path>   ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//   QUIT
// The output file is  int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd}  then float32 [n_tokens][n_embd],
// row i at grid position (x = i % nx, y = i / nx).  The text model is opened vocab-only (no weights).
//
// Audio (an mmproj with an audio encoder, e.g. MiMo-V2.6's): ENC with an audio file (WAV, MP3 or FLAC; mtmd tells
// the kinds apart by their bytes) writes the clip's rows the same way, as one row of n (nx = n, ny = 1).  mtmd may
// cut a long clip into several chunks: their rows follow each other in the file.
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

void quiet_log(ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

// "ENC <image> <out>": paths may contain spaces, so the image path ends at the last " " before the output path;
// the server always writes paths without spaces, but a user calling the tool by hand might not
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

// Enlarges an RGB picture with the cubic kernel PIL calls bicubic (Keys, a = -0.5), one pass per direction, edges
// clamped.  For enlarging only: no low-pass, which shrinking would need.
float cubic_w(float x) {
    x = std::fabs(x);
    const float a = -0.5f;
    if (x < 1.f) return ((a + 2.f) * x - (a + 3.f)) * x * x + 1.f;
    if (x < 2.f) return (((x - 5.f) * x + 8.f) * x - 4.f) * a;
    return 0.f;
}

struct Tap { int i[4]; float w[4]; };

std::vector<Tap> cubic_taps(int n_in, int n_out) {
    std::vector<Tap> t((size_t) n_out);
    const double s = (double) n_in / n_out;
    for (int o = 0; o < n_out; ++o) {
        const double c = (o + 0.5) * s - 0.5;
        const int b = (int) std::floor(c);
        float sum = 0.f;
        for (int k = 0; k < 4; ++k) {
            const int i = b - 1 + k;
            t[o].w[k] = cubic_w((float) (c - i));
            t[o].i[k] = std::min(std::max(i, 0), n_in - 1);
            sum += t[o].w[k];
        }
        for (int k = 0; k < 4; ++k) t[o].w[k] /= sum;
    }
    return t;
}

std::vector<unsigned char> enlarge_rgb(const unsigned char* src, int w, int h, int W, int H) {
    const std::vector<Tap> tx = cubic_taps(w, W), ty = cubic_taps(h, H);
    std::vector<float> tmp((size_t) h * W * 3);
    for (int y = 0; y < h; ++y)
        for (int X = 0; X < W; ++X)
            for (int c = 0; c < 3; ++c) {
                float v = 0.f;
                for (int k = 0; k < 4; ++k) v += tx[X].w[k] * (float) src[((size_t) y * w + tx[X].i[k]) * 3 + c];
                tmp[((size_t) y * W + X) * 3 + c] = v;
            }
    std::vector<unsigned char> out((size_t) H * W * 3);
    for (int Y = 0; Y < H; ++Y)
        for (int X = 0; X < W; ++X)
            for (int c = 0; c < 3; ++c) {
                float v = 0.f;
                for (int k = 0; k < 4; ++k) v += ty[Y].w[k] * tmp[((size_t) ty[Y].i[k] * W + X) * 3 + c];
                out[((size_t) Y * W + X) * 3 + c] = (unsigned char) std::min(255.f, std::max(0.f, std::round(v)));
            }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj, model;
    bool gpu = false;
    int threads = 0, max_tokens = 0, min_tokens = 0;
    double scale_up = 0.0;
    int scale_up_from = 0;
    llama_flash_attn_type fa = LLAMA_FLASH_ATTN_TYPE_AUTO;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--min-tokens") min_tokens = std::atoi(next().c_str());   // glados: small images upscaled to this
        else if (a == "--scale-up") scale_up = std::atof(next().c_str());
        else if (a == "--scale-up-from") scale_up_from = std::atoi(next().c_str());
        else if (a == "--flash-attn") {   // FA keeps K and V in FP16; off = the attention in FP32
            const std::string v = next();
            fa = v == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : v == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                                                        : LLAMA_FLASH_ATTN_TYPE_AUTO;
        }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (mmproj.empty() || model.empty()) {
        std::fprintf(stderr, "usage: strata-vision --mmproj <mmproj.gguf> --model <model.gguf> [--gpu] [--threads N] "
                             "[--max-tokens N] [--min-tokens N] [--scale-up F [--scale-up-from N]] [--flash-attn on|off|auto]\n");
        return 2;
    }
    // On the CPU the GPU stays unseen: a CUDA build otherwise opens a context there (measured: 0.4-0.7 GB of VRAM,
    // 150-260 expert slots less for the engine beside it).  Before anything reaches the CUDA runtime.
    if (!gpu) {
#ifdef _WIN32
        _putenv_s("CUDA_VISIBLE_DEVICES", "-1");
#else
        setenv("CUDA_VISIBLE_DEVICES", "-1", 1);
#endif
    }
    llama_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* text = llama_model_load_from_file(model.c_str(), mp);
    if (!text) { std::printf("ERR cannot open the text model %s\n", model.c_str()); std::fflush(stdout); return 1; }

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu;
    cp.print_timings = false;
    cp.warmup = false;
    cp.flash_attn_type = fa;
    // on the CPU without --threads: one per core (mtmd's own default is 4 threads)
    if (threads <= 0 && !gpu) threads = std::max(1u, std::thread::hardware_concurrency() / 2);
    if (threads > 0) cp.n_threads = threads;
    if (max_tokens > 0) cp.image_max_tokens = max_tokens;
    if (min_tokens > 0) cp.image_min_tokens = max_tokens > 0 && min_tokens > max_tokens ? max_tokens : min_tokens;
    mtmd_context* ctx = mtmd_init_from_file(mmproj.c_str(), text, cp);
    if (!ctx || !(mtmd_support_vision(ctx) || mtmd_support_audio(ctx))) {
        std::printf("ERR cannot load the vision encoder %s\n", mmproj.c_str());
        std::fflush(stdout);
        return 1;
    }
    // a vocab-only model reports no hparams, so the width comes from the projector: its output is the model's input
    int n_embd = 0;
    {
        gguf_init_params gp{true, nullptr};
        gguf_context* gg = gguf_init_from_file(mmproj.c_str(), gp);
        for (const char* key : {"clip.vision.projection_dim", "clip.audio.projection_dim"}) {
            const int64_t k = gg && n_embd <= 0 ? gguf_find_key(gg, key) : -1;
            if (k >= 0) n_embd = (int) gguf_get_val_u32(gg, k);
        }
        if (gg) gguf_free(gg);
    }
    if (n_embd <= 0) { std::printf("ERR the vision encoder has no projection_dim\n"); std::fflush(stdout); return 1; }
    // Warm up at the LARGEST picture before READY: the encoder's GPU work buffers are allocated now, not at the first
    // real picture.  The server starts this process before the engine, so the engine sizes its expert cache from
    // what is really left; allocating ~1 GB later, on a GPU the engine has filled, made Windows page GPU memory and
    // the engine crawl to a standstill.  (A square image well above any cap; mtmd scales it to the token limit.)
    // On the CPU there is no VRAM to reserve, and the warm-up would only delay the engine's start by one encode
    // (~6 s at 1,024 tokens).
    if (!gpu) std::fprintf(stderr, "strata-vision: on the CPU, %d threads, no warm-up\n", threads);
    else if (mtmd_support_vision(ctx)) {
        const uint32_t side = 2048;
        std::vector<unsigned char> rgb((size_t) side * side * 3, 128);
        mtmd_bitmap* bm = mtmd_bitmap_init(side, side, rgb.data());
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const std::string marker = mtmd_default_marker();
        mtmd_input_text txt{marker.c_str(), marker.size(), false, true};
        const mtmd_bitmap* bms[1] = {bm};
        int warm_tokens = 0;
        if (bm && mtmd_tokenize(ctx, chunks, &txt, bms, 1) == 0) {
            for (size_t c = 0; c < mtmd_input_chunks_size(chunks); ++c) {
                const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
                if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE && mtmd_encode_chunk(ctx, ch) == 0)
                    warm_tokens = (int) mtmd_input_chunk_get_n_tokens(ch);
            }
        }
        std::fprintf(stderr, "strata-vision: warmed up at %d image tokens\n", warm_tokens);
        mtmd_input_chunks_free(chunks);
        if (bm) mtmd_bitmap_free(bm);
    }
    std::fprintf(stderr, "strata-vision: images %s, audio %s\n", mtmd_support_vision(ctx) ? "yes" : "no",
                 mtmd_support_audio(ctx) ? "yes" : "no");
    std::printf("READY %d\n", n_embd);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string img, out;
        if (!parse_enc(line, img, out)) { std::printf("ERR expected: ENC <image> <output>\n"); std::fflush(stdout); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(ctx, img.c_str(), false,
                                                                            mtmd_helper_init_opt_default());
        if (!bw.bitmap) { std::printf("ERR cannot read the file %s\n", img.c_str()); std::fflush(stdout); continue; }
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const std::string prompt = mtmd_default_marker();
        mtmd_input_text txt{prompt.c_str(), prompt.size(), false, true};
        const mtmd_bitmap* bm[1] = {bw.bitmap};
        std::string err;
        const mtmd_input_chunk* ichunk = nullptr;
        const bool audio = mtmd_bitmap_is_audio(bw.bitmap);
        if (audio && !mtmd_support_audio(ctx)) err = "this model's encoder file has no audio encoder";
        else if (!audio && !mtmd_support_vision(ctx)) err = "this model's encoder file has no image encoder";
        else if (mtmd_tokenize(ctx, chunks, &txt, bm, 1) != 0)
            err = audio ? "the audio could not be preprocessed" : "the image could not be preprocessed";
        if (err.empty() && audio) {
            // every audio chunk in order (the template's own start / end markers stay in the prompt)
            std::vector<float> rows;
            int n = 0;
            for (size_t c = 0; err.empty() && c < mtmd_input_chunks_size(chunks); ++c) {
                const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
                if (mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_AUDIO) continue;
                if (mtmd_encode_chunk(ctx, ch) != 0) { err = "the audio encoder failed"; break; }
                const int nt = (int) mtmd_input_chunk_get_n_tokens(ch);
                const float* e = mtmd_get_output_embd(ctx);
                rows.insert(rows.end(), e, e + (size_t) nt * n_embd);
                n += nt;
            }
            if (err.empty() && n == 0) err = "no audio chunk (the clip is too short?)";
            FILE* f = err.empty() ? std::fopen(out.c_str(), "wb") : nullptr;
            if (err.empty() && !f) err = "cannot write " + out;
            if (f) {
                const int32_t hdr[5] = {0x31455653, n, n, 1, n_embd};
                const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                                std::fwrite(rows.data(), sizeof(float), rows.size(), f) == rows.size();
                std::fclose(f);
                if (!ok) err = "short write to " + out;
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (ok) std::printf("OK %d %d 1 %.0f\n", n, n, ms);
            }
            if (!err.empty()) std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bw.bitmap);
            if (bw.video_ctx) mtmd_helper_video_free(bw.video_ctx);
            continue;
        }
        for (size_t c = 0; err.empty() && c < mtmd_input_chunks_size(chunks); ++c) {
            const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) ichunk = ch;
        }
        if (err.empty() && !ichunk) err = "no image chunk";
        // --scale-up: the picture again, enlarged - by less than F when F would pass --max-tokens (the count grows
        // with the area), not at all for under 3 % (a picture already at the limit) or under --scale-up-from tokens
        mtmd_bitmap* big = nullptr;
        if (err.empty() && scale_up > 1.0 && (int) mtmd_input_chunk_get_n_tokens(ichunk) >= scale_up_from) {
            const double n0 = (double) mtmd_input_chunk_get_n_tokens(ichunk);
            double f = scale_up;
            if (max_tokens > 0 && n0 * f * f > max_tokens) f = std::sqrt(max_tokens / n0);
            const int w = (int) mtmd_bitmap_get_nx(bw.bitmap), h = (int) mtmd_bitmap_get_ny(bw.bitmap);
            const int W = (int) std::lround(w * f), H = (int) std::lround(h * f);
            if (f >= 1.03 && mtmd_bitmap_get_n_bytes(bw.bitmap) == (size_t) w * h * 3) {
                const std::vector<unsigned char> rgb = enlarge_rgb(mtmd_bitmap_get_data(bw.bitmap), w, h, W, H);
                big = mtmd_bitmap_init((uint32_t) W, (uint32_t) H, rgb.data());
                mtmd_input_chunks* chunks2 = big ? mtmd_input_chunks_init() : nullptr;
                const mtmd_bitmap* bm2[1] = {big};
                const mtmd_input_chunk* ic2 = nullptr;
                if (chunks2 && mtmd_tokenize(ctx, chunks2, &txt, bm2, 1) == 0)
                    for (size_t c = 0; c < mtmd_input_chunks_size(chunks2); ++c) {
                        const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks2, c);
                        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) ic2 = ch;
                    }
                if (ic2) {                       // the enlarged picture takes the place of the original
                    mtmd_input_chunks_free(chunks);
                    chunks = chunks2;
                    ichunk = ic2;
                } else if (chunks2) mtmd_input_chunks_free(chunks2);
            }
        }
        if (err.empty() && mtmd_encode_chunk(ctx, ichunk) != 0) err = "the vision encoder failed";
        if (err.empty()) {
            const mtmd_image_tokens* it = mtmd_input_chunk_get_tokens_image(ichunk);
            const int n = (int) mtmd_input_chunk_get_n_tokens(ichunk);
            // the grid from the decoder positions (nx/ny getters are deprecated): x and y of the last token
            const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) n - 1);
            int nx = (int) last.x + 1, ny = (int) last.y + 1;
            // a model without 2-D positions (GLM-5.3-Flash: an image is a plain run of tokens) counts x = y = i:
            // written as one row of n
            if (nx * ny != n && nx == n && ny == n) ny = 1;
            if (nx * ny != n) err = "the image grid is not rectangular (" + std::to_string(n) + " tokens)";
            const float* embd = mtmd_get_output_embd(ctx);
            FILE* f = err.empty() ? std::fopen(out.c_str(), "wb") : nullptr;
            if (err.empty() && !f) err = "cannot write " + out;
            if (f) {
                const int32_t hdr[5] = {0x31455653, n, nx, ny, n_embd};
                const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                                std::fwrite(embd, sizeof(float) * (size_t) n_embd, (size_t) n, f) == (size_t) n;
                std::fclose(f);
                if (!ok) err = "short write to " + out;
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (ok) std::printf("OK %d %d %d %.0f\n", n, nx, ny, ms);
            }
        }
        if (!err.empty()) std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
        mtmd_input_chunks_free(chunks);
        if (big) mtmd_bitmap_free(big);
        mtmd_bitmap_free(bw.bitmap);
        if (bw.video_ctx) mtmd_helper_video_free(bw.video_ctx);
    }
    mtmd_free(ctx);
    llama_model_free(text);
    llama_backend_free();
    return 0;
}
