#pragma once

// NVTX annotations of the server decode loop, for Nsight Systems
//
// built with -DLLAMA_SERVER_NVTX=ON, otherwise everything here is a no-op
//
// each iteration of update_slots() is annotated with a range in the default domain:
//   "decode_step" - all busy slots are generating (token generation, incl. speculative verification)
//   "prompt_step" - at least one slot is processing a prompt
//
// a range "decode" spans a window of consecutive decode steps, to use as the nsys capture range:
//   nsys profile -c nvtx -p decode --capture-range-end=stop ...
// env:
//   LLAMA_NVTX_DECODE_SKIP  - decode steps to skip after a prompt, before the window starts (default: 16)
//   LLAMA_NVTX_DECODE_STEPS - decode steps in the window (default: 64)
// the window ends early when a prompt step starts, so it only contains decode steps
// it is re-armed after each prompt step, use --capture-range-end=repeat[:N] to capture several windows
//
// the strings are registered, nsys only matches registered strings by default for -p

#ifdef LLAMA_SERVER_NVTX

#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

struct server_nvtx {
    nvtxStringHandle_t s_decode      = nullptr;
    nvtxStringHandle_t s_decode_step = nullptr;
    nvtxStringHandle_t s_prompt_step = nullptr;

    int64_t n_skip  = 16;
    int64_t n_steps = 64;

    int64_t n_decode = 0;     // consecutive decode steps since the last prompt step
    bool    window   = false; // the "decode" range is open
    bool    step     = false; // a step range is open

    nvtxRangeId_t id_window = 0;

    server_nvtx() {
        s_decode      = nvtxDomainRegisterStringA(nullptr, "decode");
        s_decode_step = nvtxDomainRegisterStringA(nullptr, "decode_step");
        s_prompt_step = nvtxDomainRegisterStringA(nullptr, "prompt_step");

        if (const char * env = getenv("LLAMA_NVTX_DECODE_SKIP")) {
            n_skip = std::max<int64_t>(0, atoll(env));
        }
        if (const char * env = getenv("LLAMA_NVTX_DECODE_STEPS")) {
            n_steps = std::max<int64_t>(1, atoll(env));
        }
    }

    static nvtxEventAttributes_t attr(nvtxStringHandle_t s, uint32_t color) {
        nvtxEventAttributes_t a = {};
        a.version               = NVTX_VERSION;
        a.size                  = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
        a.colorType             = NVTX_COLOR_ARGB;
        a.color                 = color;
        a.messageType           = NVTX_MESSAGE_TYPE_REGISTERED;
        a.message.registered    = s;
        return a;
    }

    // sync: waits for the queued device work, so that the window covers it
    template <typename F>
    void step_begin(bool is_decode, F && sync) {
        if (!is_decode) {
            if (window) {
                sync();
                nvtxDomainRangeEnd(nullptr, id_window);
                window = false;
            }
            n_decode = 0;
        } else {
            if (!window && n_decode == n_skip) {
                const auto a = attr(s_decode, 0xff76b900);
                id_window = nvtxDomainRangeStartEx(nullptr, &a);
                window = true;
            }
            n_decode++;
        }

        const auto a = attr(is_decode ? s_decode_step : s_prompt_step, is_decode ? 0xff4a90d9 : 0xffd9894a);
        nvtxDomainRangePushEx(nullptr, &a);
        step = true;
    }

    template <typename F>
    void step_end(F && sync) {
        if (step) {
            nvtxDomainRangePop(nullptr);
            step = false;
        }
        if (window && n_decode >= n_skip + n_steps) {
            sync();
            nvtxDomainRangeEnd(nullptr, id_window);
            window = false;
        }
    }
};

#else

struct server_nvtx {
    template <typename F> void step_begin(bool, F &&) {}
    template <typename F> void step_end(F &&) {}
};

#endif
