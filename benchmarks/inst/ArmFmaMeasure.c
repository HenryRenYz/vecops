// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#define _GNU_SOURCE

#include <errno.h>
#include <inttypes.h>
#include <linux/perf_event.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef void (*kernel)(uint64_t);
struct fma_case {
  const char *mode, *type, *op, *form, *instruction;
  kernel run[5];
};
#include "arm-fma.inc"
_Static_assert(sizeof(cases[0].run) / sizeof(kernel) == FMA_CHAIN_COUNT,
               "generated chain count must match the case table");

static uint64_t now_ns(void) {
  struct timespec time;
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &time) != 0) {
    perror("clock_gettime");
    exit(2);
  }
  return (uint64_t)time.tv_sec * 1000000000 + time.tv_nsec;
}

static int open_cycles(void) {
  struct perf_event_attr attr = {
      .type = PERF_TYPE_HARDWARE,
      .size = sizeof(attr),
      .config = PERF_COUNT_HW_CPU_CYCLES,
      .exclude_kernel = 1,
      .exclude_hv = 1,
  };
  return syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0);
}

static uint64_t read_cycles(int fd) {
  uint64_t cycles;
  if (read(fd, &cycles, sizeof(cycles)) != sizeof(cycles)) {
    perror("read hardware cycles");
    exit(2);
  }
  return cycles;
}

static void measure(const struct fma_case *test, uint64_t loops, int repeats,
                    int has_cycles) {
  int fd = has_cycles ? open_cycles() : -1;
  if (has_cycles && fd < 0) {
    perror("open hardware cycles");
    exit(2);
  }

  // Try every kernel before producing samples for this instruction.
  // The parent records SIGILL for unavailable opcodes or execution modes.
  for (int i = 0; i < FMA_CHAIN_COUNT; ++i)
    test->run[i](256);

  int variants = strcmp(test->mode, "control") == 0 ? 1 : FMA_CHAIN_COUNT;
  uint64_t operations = variants == 1 ? loops : loops * FMA_UNROLL;
  for (int rep = 0; rep < repeats; ++rep) {
    for (int j = 0; j < variants; ++j) {
      int i = (j + rep) % variants;
      int cpu = sched_getcpu();
      uint64_t cycles_start = fd >= 0 ? read_cycles(fd) : 0;
      uint64_t start = now_ns();
      test->run[i](loops);
      uint64_t elapsed = now_ns() - start;
      uint64_t cycles = fd >= 0 ? read_cycles(fd) - cycles_start : 0;
      if (cpu != sched_getcpu()) {
        fputs("CPU migration during benchmark\n", stderr);
        exit(2);
      }
      printf("%s,%s,%s,%s,%d,%d,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",ok,\"%s\"\n",
             test->mode, test->type, test->op, test->form, chain_counts[i], rep,
             operations, elapsed, cycles, test->instruction);
    }
  }
  if (fd >= 0)
    close(fd);
}

int main(int argc, char **argv) {
  uint64_t loops = argc > 1 ? strtoull(argv[1], NULL, 10) : 12000;
  int repeats = argc > 2 ? atoi(argv[2]) : 5;
  if (loops == 0 || loops > UINT64_MAX / FMA_UNROLL || repeats <= 0)
    return 2;

  cpu_set_t affinity;
  if (sched_getaffinity(0, sizeof(affinity), &affinity) < 0 ||
      CPU_COUNT(&affinity) != 1) {
    fputs("Run on exactly one bound CPU\n", stderr);
    return 2;
  }
  struct rlimit core_limit = {0, 0};
  if (setrlimit(RLIMIT_CORE, &core_limit) != 0) {
    perror("setrlimit");
    return 2;
  }
  unsigned long hwcap = getauxval(AT_HWCAP), hwcap2 = getauxval(AT_HWCAP2);
  fprintf(stderr, "cpu=%d hwcap=%#lx hwcap2=%#lx sve_vl=%d sme_vl=%d\n",
          sched_getcpu(), hwcap, hwcap2, prctl(PR_SVE_GET_VL, 0L, 0L, 0L, 0L),
          prctl(PR_SME_GET_VL, 0L, 0L, 0L, 0L));
  int fd = open_cycles();
  if (fd >= 0) {
    uint64_t cycles_start = read_cycles(fd);
    cases[0].run[0](10000);
    if (read_cycles(fd) <= cycles_start) {
      fputs("Hardware cycle counter did not advance\n", stderr);
      return 2;
    }
    close(fd);
    fputs("Hardware cycles available (per-thread user-space PMU)\n", stderr);
  } else {
    fprintf(stderr, "Hardware cycles unavailable: %s\n", strerror(errno));
  }

  setvbuf(stdout, NULL, _IOLBF, 0);
  puts("mode,type,op,form,chains,repeat,operations,elapsed_ns,cycles,status,instruction");
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    const struct fma_case *test = &cases[i];
    pid_t child = fork();
    if (child == 0) {
      measure(test, loops, repeats, fd >= 0);
      _exit(0);
    }
    int status;
    if (child < 0 || waitpid(child, &status, 0) < 0) {
      perror("fork or waitpid");
      return 2;
    }
    if (WIFSIGNALED(status) && WTERMSIG(status) == SIGILL) {
      printf("%s,%s,%s,%s,0,0,0,0,0,sigill,\"%s\"\n", test->mode,
             test->type, test->op, test->form, test->instruction);
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      fprintf(stderr, "%s child failed with wait status %#x\n", test->instruction, status);
      return 2;
    }
  }
}
