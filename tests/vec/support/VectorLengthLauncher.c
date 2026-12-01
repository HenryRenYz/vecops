// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <stdio.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <unistd.h>

// Older Linux sysroots can omit the SME definitions even on hosts with SME.
#ifndef PR_SME_SET_VL
#define PR_SME_SET_VL 63
#define PR_SME_SET_VL_ONEXEC (1UL << 18)
#define PR_SME_VL_LEN_MASK 0xffff
#endif

static int request_length(const char *argument, int operation,
                          unsigned long on_exec, int length_mask,
                          const char *mode) {
    char *end;
    const long length = strtol(argument, &end, 10);
    if (end == argument || *end != '\0' || length < 0 || length > 256 ||
        length % 16 != 0) {
        fprintf(stderr, "Invalid %s vector length: %s\n", mode, argument);
        return 1;
    }
    if (length == 0) {
        return 0;
    }

    const int selected =
        prctl(operation, (unsigned long)length | on_exec, 0UL, 0UL, 0UL);
    if (selected < 0) {
        perror(mode);
        return 1;
    }
    if ((selected & length_mask) != length) {
        fprintf(stderr, "%s requested %ld bytes, kernel selected %d\n",
                mode, length, selected & length_mask);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s SVE_BYTES SME_BYTES PROGRAM [ARGS...]\n",
                argv[0]);
        return 1;
    }
    if (request_length(argv[1], PR_SVE_SET_VL, PR_SVE_SET_VL_ONEXEC,
                       PR_SVE_VL_LEN_MASK, "SVE") ||
        request_length(argv[2], PR_SME_SET_VL, PR_SME_SET_VL_ONEXEC,
                       PR_SME_VL_LEN_MASK, "SME")) {
        return 1;
    }
    execvp(argv[3], &argv[3]);
    perror(argv[3]);
    return 1;
}
