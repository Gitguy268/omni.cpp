// Link check: every engine in one binary, on one ggml.
#include <cstdio>

#include "llama.h"
#include "mtmd.h"
#include "stable-diffusion.h"
#include "whisper.h"

int main() {
    llama_backend_init();
    printf("llama:   %s\n", llama_print_system_info());
    printf("mtmd:    %s\n", mtmd_default_marker());
    printf("sd:      %s\n", sd_get_last_error());
    printf("whisper: %s\n", whisper_print_system_info());
    llama_backend_free();
    return 0;
}
