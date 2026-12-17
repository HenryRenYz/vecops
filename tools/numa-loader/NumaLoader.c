// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/* Optional glibc audit module. Only object search/open callbacks are exported;
 * no symbol bindings, page policy changes, dlopen, or replay interception.
 * All returned strings live until process exit (the loader retains them).
 */
#define _GNU_SOURCE
#include <link.h>
#include <elf.h>
#include <sched.h>
#include <regex.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <time.h>
#include "Sha256.h"

#define EXPORT __attribute__((visibility("default")))
#define MAX_NODES 4096
#define MAX_GROUPS 128
#define MAX_RULES 128
#define MAX_CPUS 262144
#define WORDS (MAX_NODES / 64)
typedef struct {
  uint64_t w[WORDS];
} Nodes;
typedef struct {
  Nodes nodes;
  int valid;
} Group;
typedef struct {
  regex_t rx;
  int match_path;
  char* group; /* NULL means use the original object. */
} Rule;
typedef struct Object {
  char original[PATH_MAX], copy[PATH_MAX], tree[PATH_MAX];
  struct stat identity;
  struct Object* next;
} Object;
static Rule rules[MAX_RULES];
static size_t nrules;
static char root[PATH_MAX], host[128];
static int enabled, verbose;
static unsigned warnings;
static Object* objects;

static void warn_once(unsigned bit, const char* reason) {
  if (!(warnings & bit)) {
    warnings |= bit;
    dprintf(2, "[vecops-numa-loader] warning: %s; using original where affected\n", reason);
  }
}
static int has(const Nodes* s, unsigned n) {
  return (s->w[n / 64] >> (n % 64)) & 1;
}
static void put(Nodes* s, unsigned n) {
  s->w[n / 64] |= UINT64_C(1) << (n % 64);
}
static int equal(const Nodes* a, const Nodes* b) {
  return !memcmp(a, b, sizeof(*a));
}
static int intersects(const Nodes* a, const Nodes* b) {
  for (int i = 0; i < WORDS; i++)
    if (a->w[i] & b->w[i])
      return 1;
  return 0;
}
static int subset(const Nodes* a, const Nodes* b) {
  for (int i = 0; i < WORDS; i++)
    if (a->w[i] & ~b->w[i])
      return 0;
  return 1;
}
static int nonempty(const Nodes* s) {
  for (int i = 0; i < WORDS; i++)
    if (s->w[i])
      return 1;
  return 0;
}
static void space(const char** p) {
  while (isspace((unsigned char)**p))
    ++*p;
}
static int number(const char** p, unsigned bound, unsigned* v) {
  if (!isdigit((unsigned char)**p))
    return 0;
  unsigned x = 0;
  do {
    unsigned d = *(*p)++ - '0';
    if (x > (bound - 1 - d) / 10)
      return 0;
    x = x * 10 + d;
  } while (isdigit((unsigned char)**p));
  if (x >= bound)
    return 0;
  *v = x;
  return 1;
}
/* Bounded before iterating: neither huge intervals nor integers allocate memory. */
static int parse_nodes(const char* p, Nodes* s) {
  memset(s, 0, sizeof(*s));
  space(&p);
  if (!*p)
    return 0;
  while (*p) {
    unsigned a, b;
    if (!number(&p, MAX_NODES, &a))
      return 0;
    space(&p);
    b = a;
    if (*p == '-') {
      ++p;
      space(&p);
      if (!number(&p, MAX_NODES, &b) || b < a)
        return 0;
      space(&p);
    }
    for (unsigned i = a; i <= b; i++)
      put(s, i);
    if (!*p)
      return 1;
    if (*p++ != ',')
      return 0;
    space(&p);
    if (!*p)
      return 0;
  }
  return 0;
}
static int read_text(const char* path, char* out, size_t n) {
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0)
    return 0;
  ssize_t r = read(fd, out, n - 1);
  close(fd);
  if (r < 0 || (size_t)r == n - 1)
    return 0;
  out[r] = 0;
  return 1;
}
static int node_cpus(unsigned node, const cpu_set_t* aff, size_t bytes, unsigned* count) {
  char path[128], text[32768];
  snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpulist", node);
  if (!read_text(path, text, sizeof(text)))
    return 0;
  const char* p = text;
  space(&p);
  int any = 0;
  while (*p) {
    unsigned a, b;
    if (!number(&p, MAX_CPUS, &a))
      return 0;
    space(&p);
    b = a;
    if (*p == '-') {
      ++p;
      if (!number(&p, MAX_CPUS, &b) || b < a)
        return 0;
      space(&p);
    }
    any = 1;
    if (aff)
      for (unsigned c = a; c <= b; c++)
        *count += !!CPU_ISSET_S(c, bytes, aff);
    if (!*p)
      break;
    if (*p++ != ',')
      return 0;
    space(&p);
  }
  return any;
}
static int discover_cpu_nodes(Nodes* cpu_nodes) {
  char text[32768];
  Nodes online;
  if (!read_text("/sys/devices/system/node/online", text, sizeof(text)) || !parse_nodes(text, &online))
    return 0;
  for (unsigned n = 0; n < MAX_NODES; n++)
    if (has(&online, n) && node_cpus(n, NULL, 0, NULL))
      put(cpu_nodes, n);
  return nonempty(cpu_nodes);
}
static int initial_nodes(const Nodes* cpu_nodes, Nodes* requested) {
  const size_t bytes = CPU_ALLOC_SIZE(MAX_CPUS);
  cpu_set_t* aff = CPU_ALLOC(MAX_CPUS);
  if (!aff)
    return 0;
  CPU_ZERO_S(bytes, aff);
  if (sched_getaffinity(0, bytes, aff)) {
    CPU_FREE(aff);
    return 0;
  }
  unsigned counted = 0;
  for (unsigned n = 0; n < MAX_NODES; n++)
    if (has(cpu_nodes, n)) {
      unsigned count = 0;
      if (node_cpus(n, aff, bytes, &count) && count) {
        put(requested, n);
        counted += count;
      }
    }
  const unsigned allowed = CPU_COUNT_S(bytes, aff);
  CPU_FREE(aff);
  return counted == allowed && nonempty(requested);
}
static int choose_group(char* placement, const Nodes* cpu_nodes, const Nodes* requested,
                        char group_name[MAX_NODES * 5]) {
  Group groups[MAX_GROUPS];
  unsigned ngroups = 0;
  for (const char* start; (start = strsep(&placement, ";"));) {
    space(&start);
    if (!*start)
      continue;
    Nodes set;
    if (!parse_nodes(start, &set) || !subset(&set, cpu_nodes)) {
      warn_once(1, "invalid or non-CPU NUMA group");
      continue;
    }
    unsigned i = 0;
    while (i < ngroups && !equal(&groups[i].nodes, &set))
      ++i;
    if (i < ngroups)
      continue;
    if (ngroups == MAX_GROUPS) {
      warn_once(1, "too many NUMA groups");
      return 0;
    }
    groups[ngroups++] = (Group){.nodes = set, .valid = 1};
  }
  /* Compare all pairs, including already-conflicting groups; no order priority. */
  for (unsigned i = 0; i < ngroups; i++)
    for (unsigned j = i + 1; j < ngroups; j++)
      if (intersects(&groups[i].nodes, &groups[j].nodes)) {
        groups[i].valid = groups[j].valid = 0;
        warn_once(2, "overlapping NUMA groups");
      }
  for (unsigned i = 0; i < ngroups; i++) {
    const Nodes* nodes = &groups[i].nodes;
    if (!groups[i].valid || !subset(requested, nodes))
      continue;
    size_t at = 0;
    for (unsigned n = 0; n < MAX_NODES; n++)
      if (has(nodes, n))
        at += (size_t)snprintf(group_name + at, MAX_NODES * 5 - at, "%s%u", at ? "," : "", n);
    return 1;
  }
  return 0;
}
static int setup_rules(const char* text, const Nodes* cpu_nodes, const Nodes* requested) {
  if (strlen(text) > 65536) {
    warn_once(512, "placement rules too long");
    return 0;
  }
  char* copy = strdup(text);
  if (!copy)
    return 0;
  int active = 0;
  char* save;
  for (char* scope = strtok_r(copy, "\n", &save); scope; scope = strtok_r(NULL, "\n", &save)) {
    if (nrules == MAX_RULES)
      goto invalid;
    char* pattern = strchr(scope, '\t');
    if (!pattern)
      goto invalid;
    *pattern++ = '\0';
    char* placement = strchr(pattern, '\t');
    if (!placement)
      goto invalid;
    *placement++ = '\0';
    if (!*pattern || !*placement || strchr(placement, '\t') ||
        (strcmp(scope, "basename") && strcmp(scope, "path")))
      goto invalid;
    Rule* rule = &rules[nrules];
    if (regcomp(&rule->rx, pattern, REG_EXTENDED | REG_NOSUB))
      goto invalid;
    ++nrules;
    rule->match_path = !strcmp(scope, "path");
    char group_name[MAX_NODES * 5];
    if (strcmp(placement, "-") && choose_group(placement, cpu_nodes, requested, group_name)) {
      rule->group = strdup(group_name);
      if (!rule->group)
        goto invalid;
      active = 1;
    }
  }
  free(copy);
  if (active)
    return 1;
  goto clear;
invalid:
  free(copy);
  warn_once(512, "invalid placement rule; redirection disabled");
clear:
  while (nrules) {
    Rule* rule = &rules[--nrules];
    regfree(&rule->rx);
    free(rule->group);
    rule->group = NULL;
  }
  return 0;
}
static const char* object_group(const char* path, const char* base) {
  for (size_t i = 0; i < nrules; i++)
    if (!regexec(&rules[i].rx, rules[i].match_path ? path : base, 0, NULL, 0))
      return rules[i].group;
  return NULL;
}
static const char* prepare_private_dir(const char* path) {
  struct stat s;
  if (lstat(path, &s)) {
    if (errno != ENOENT)
      return "cannot inspect directory";
    if (mkdir(path, 0700) && errno != EEXIST)
      return "cannot create directory";
    if (lstat(path, &s))
      return "cannot inspect directory";
  }
  if (S_ISLNK(s.st_mode))
    return "directory path is a symbolic link";
  if (!S_ISDIR(s.st_mode))
    return "path is not a directory";
  if (s.st_uid != geteuid() || (s.st_mode & 0077))
    return "directory must be owned by the effective user with no group or other access";
  return NULL;
}
/* Root ancestors may be the user's existing home. Every loader-owned descendant
 * must be a real, user-private directory; no symlinks to shared source files. */
static const char* prepare_root_dirs(char* path) {
  for (char* p = path + 1; *p; p++)
    if (*p == '/') {
      *p = 0;
      if (mkdir(path, 0700) && errno != EEXIST) {
        *p = '/';
        return "cannot create parent directory";
      }
      *p = '/';
    }
  return prepare_private_dir(path);
}
static int descendants(const char* path) {
  size_t r = strlen(root);
  if (strncmp(root, path, r) || path[r] != '/')
    return 0;
  char buf[PATH_MAX];
  if (strlen(path) >= sizeof(buf))
    return 0;
  strcpy(buf, path);
  for (char* p = buf + r + 1;; p++)
    if (*p == '/' || !*p) {
      char saved = *p;
      *p = 0;
      const char* error = prepare_private_dir(buf);
      *p = saved;
      if (error)
        return 0;
      if (!saved)
        break;
    }
  return 1;
}
static const char* setup_root(char path[PATH_MAX]) {
  const char* v = getenv("VECOPS_NUMA_CACHE_DIR");
  int n;
  if (v)
    n = snprintf(path, PATH_MAX, "%s", v);
  else if ((v = getenv("XDG_CACHE_HOME")) && v[0] == '/')
    n = snprintf(path, PATH_MAX, "%s/vecops/numa-loader", v);
  else if ((v = getenv("HOME")) && v[0] == '/')
    n = snprintf(path, PATH_MAX, "%s/.cache/vecops/numa-loader", v);
  else
    return "no absolute cache directory configured";
  if (n < 0 || n >= PATH_MAX || path[0] != '/')
    return "cache path must be absolute and fit in PATH_MAX";
  const char* error = prepare_root_dirs(path);
  if (error)
    return error;
  if (!realpath(path, root))
    return "cannot resolve directory";
  struct statvfs fs;
  if (statvfs(root, &fs))
    return "cannot inspect directory mount";
  if (fs.f_flag & ST_NOEXEC)
    return "directory mount is noexec";
  /* machine-id alone can be cloned; include the kernel hostname as well. */
  char id[256] = "", name[256] = "";
  read_text("/etc/machine-id", id, sizeof(id));
  gethostname(name, sizeof(name) - 1);
  Sha256 sha;
  sha_init(&sha);
  sha_add(&sha, id, strlen(id));
  sha_add(&sha, name, strlen(name));
  sha_end(&sha, host);
  return NULL;
}
EXPORT unsigned int la_version(unsigned int version) {
  if (version == 0)
    return 0;
  verbose = getenv("VECOPS_NUMA_VERBOSE") && !strcmp(getenv("VECOPS_NUMA_VERBOSE"), "1");
  const char* policy = getenv("VECOPS_NUMA_RULES");
  if (!policy || !*policy)
    return 0;
#if defined(__aarch64__)
  /* glibc BZ#26643: old AArch64 audit trampolines corrupt the indirect
   * result register x8, even with no PLT callbacks. Eager binding bypasses
   * that trampoline. Never leave an unsafe auditor active on fallback. */
  const char* bind_now = getenv("LD_BIND_NOW");
  if ((version < 2 || LAV_CURRENT < 2) && (!bind_now || !*bind_now)) {
    warn_once(256, "AArch64 audit ABI v1 needs LD_BIND_NOW=1 (glibc BZ#26643); auditor disabled");
    return 0;
  }
#endif
  Nodes cpu_nodes = {0}, requested = {0};
  if (!discover_cpu_nodes(&cpu_nodes) || !initial_nodes(&cpu_nodes, &requested) ||
      !setup_rules(policy, &cpu_nodes, &requested))
    return 0;
  char cache_path[PATH_MAX] = "";
  const char* error = setup_root(cache_path);
  if (error) {
    char reason[PATH_MAX + 160];
    snprintf(reason, sizeof(reason), "cache root '%s': %s", cache_path, error);
    warn_once(16, reason);
    return 0;
  }
  enabled = 1;
  if (verbose)
    dprintf(2, "[vecops-numa-loader] rules=%zu selection=initial-affinity cache=%s\n", nrules, root);
  return version < LAV_CURRENT ? version : LAV_CURRENT;
}
static int same_version(const struct stat* a, const struct stat* b) {
  return a->st_dev == b->st_dev && a->st_ino == b->st_ino && a->st_size == b->st_size &&
         a->st_mtim.tv_sec == b->st_mtim.tv_sec && a->st_mtim.tv_nsec == b->st_mtim.tv_nsec &&
         a->st_ctim.tv_sec == b->st_ctim.tv_sec && a->st_ctim.tv_nsec == b->st_ctim.tv_nsec;
}
static int file_hash(int fd, char out[65]) {
  unsigned char buf[65536];
  off_t at = 0;
  Sha256 s;
  sha_init(&s);
  for (;;) {
    ssize_t n = pread(fd, buf, sizeof(buf), at);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      return 0;
    }
    if (!n)
      break;
    sha_add(&s, buf, (size_t)n);
    at += n;
  }
  sha_end(&s, out);
  return 1;
}
/* Parse only a native ELF DSO. PT_INTERP marks a PIE executable, not a library.
 * Relative slash-containing DT_NEEDED bypasses the loader's search paths and
 * cannot safely be relocated. $ORIGIN search candidates are handled below.
 */
static int elf_candidate(int fd, off_t size, uint64_t* text_bytes) {
  ElfW(Ehdr) h;
  if (pread(fd, &h, sizeof(h), 0) != sizeof(h) || memcmp(h.e_ident, ELFMAG, SELFMAG) ||
      h.e_ident[EI_CLASS] != (sizeof(void*) == 8 ? ELFCLASS64 : ELFCLASS32) || h.e_ident[EI_DATA] != ELFDATA2LSB ||
      h.e_type != ET_DYN || h.e_phentsize != sizeof(ElfW(Phdr)) || h.e_phnum > 4096)
    return 0;
  if (h.e_phoff > (uint64_t)size || (uint64_t)h.e_phnum * sizeof(ElfW(Phdr)) > (uint64_t)size - h.e_phoff)
    return 0;
  ElfW(Phdr)* p = malloc((size_t)h.e_phnum * sizeof(*p));
  if (!p)
    return 0;
  if (pread(fd, p, (size_t)h.e_phnum * sizeof(*p), h.e_phoff) != (ssize_t)((size_t)h.e_phnum * sizeof(*p))) {
    free(p);
    return 0;
  }
  uint64_t dynoff = 0, dynsize = 0, straddr = 0, strsize = 0, stroff = 0;
  int ok = 1;
  for (unsigned i = 0; i < h.e_phnum; i++) {
    if (p[i].p_type == PT_INTERP)
      ok = 0;
    if (p[i].p_type == PT_LOAD && (p[i].p_flags & PF_X))
      *text_bytes += p[i].p_filesz;
    if (p[i].p_type == PT_DYNAMIC) {
      dynoff = p[i].p_offset;
      dynsize = p[i].p_filesz;
    }
  }
  if (!ok || !dynsize || dynsize > 16 * 1024 * 1024 || dynoff > (uint64_t)size || dynsize > (uint64_t)size - dynoff) {
    free(p);
    return 0;
  }
  ElfW(Dyn)* d = malloc(dynsize);
  if (!d) {
    free(p);
    return 0;
  }
  if (pread(fd, d, dynsize, dynoff) != (ssize_t)dynsize) {
    free(d);
    free(p);
    return 0;
  }
  size_t count = dynsize / sizeof(*d);
  for (size_t i = 0; i < count && d[i].d_tag != DT_NULL; i++) {
    if (d[i].d_tag == DT_STRTAB)
      straddr = d[i].d_un.d_ptr;
    if (d[i].d_tag == DT_STRSZ)
      strsize = d[i].d_un.d_val;
  }
  for (unsigned i = 0; i < h.e_phnum; i++)
    if (p[i].p_type == PT_LOAD && straddr >= p[i].p_vaddr && straddr - p[i].p_vaddr < p[i].p_filesz)
      stroff = p[i].p_offset + (straddr - p[i].p_vaddr);
  free(p);
  if (!stroff || strsize > 64 * 1024 * 1024 || stroff > (uint64_t)size || strsize > (uint64_t)size - stroff) {
    free(d);
    return 0;
  }
  char* str = malloc(strsize);
  if (!str) {
    free(d);
    return 0;
  }
  if (pread(fd, str, strsize, stroff) != (ssize_t)strsize)
    ok = 0;
  for (size_t i = 0; ok && i < count && d[i].d_tag != DT_NULL; i++)
    if (d[i].d_tag == DT_NEEDED) {
      uint64_t off = d[i].d_un.d_val;
      if (off >= strsize || !memchr(str + off, 0, strsize - off)) {
        ok = 0;
        break;
      }
      if (str[off] != '/' && strchr(str + off, '/'))
        ok = 0;
      /* These early runtime objects remain in their original namespace/path. */
    }
  free(str);
  free(d);
  return ok;
}
static uint64_t nanos(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
static int bounded_lock(int fd) {
  uint64_t until = nanos() + UINT64_C(30000000000);
  while (flock(fd, LOCK_EX | LOCK_NB)) {
    if (errno != EWOULDBLOCK && errno != EINTR)
      return 0;
    if (nanos() >= until)
      return 0;
    struct timespec t = {0, 1000000};
    nanosleep(&t, NULL);
  }
  return 1;
}
static int copy_bytes(int in, int out) {
  char buf[65536];
  off_t at = 0;
  for (;;) {
    ssize_t n = pread(in, buf, sizeof(buf), at);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      return 0;
    }
    if (!n)
      return 1;
    ssize_t done = 0;
    while (done < n) {
      ssize_t w = write(out, buf + done, (size_t)(n - done));
      if (w < 0 && errno == EINTR)
        continue;
      if (w <= 0)
        return 0;
      done += w;
    }
    at += n;
  }
}
static int open_copy(const char* path, const struct stat* source, struct stat* placed) {
  int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
  if (fd >= 0 && (fstat(fd, placed) || !S_ISREG(placed->st_mode) || placed->st_uid != geteuid() ||
                 (placed->st_mode & 0777) != 0500 || placed->st_nlink != 1 || placed->st_size != source->st_size ||
                 (placed->st_dev == source->st_dev && placed->st_ino == source->st_ino))) {
    close(fd);
    return -1;
  }
  return fd;
}
static int valid_copy(const char* path, const struct stat* source, const char* digest, struct stat* placed) {
  int fd = open_copy(path, source, placed);
  if (fd < 0)
    return 0;
  struct stat st;
  char sum[65];
  int ok = file_hash(fd, sum) && !strcmp(sum, digest) && !fstat(fd, &st) && same_version(placed, &st);
  close(fd);
  return ok;
}
typedef struct {
  uint64_t dev, ino, size, mtime_sec, mtime_nsec, ctime_sec, ctime_nsec;
} FileVersion;
typedef struct {
  FileVersion placed;
  char digest[65];
} Receipt;
static FileVersion file_version(const struct stat* st) {
  return (FileVersion){st->st_dev, st->st_ino, st->st_size, st->st_mtim.tv_sec, st->st_mtim.tv_nsec,
                       st->st_ctim.tv_sec, st->st_ctim.tv_nsec};
}
static int receipt_hit(const char* receipt_path, const char* copy, const struct stat* source, Receipt* receipt) {
  int fd = open(receipt_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0)
    return 0;
  struct stat st;
  int ok = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == geteuid() && (st.st_mode & 0777) == 0400 &&
           st.st_nlink == 1 && st.st_size == (off_t)sizeof(*receipt) &&
           read(fd, receipt, sizeof(*receipt)) == sizeof(*receipt);
  close(fd);
  if (!ok || receipt->digest[64] || strspn(receipt->digest, "0123456789abcdef") != 64)
    return 0;
  fd = open_copy(copy, source, &st);
  if (fd < 0)
    return 0;
  close(fd);
  FileVersion current = file_version(&st);
  return !memcmp(&receipt->placed, &current, sizeof(current));
}
static void publish_receipt(const char* path, const Receipt* receipt) {
  char temp[PATH_MAX];
  int n = snprintf(temp, sizeof(temp), "%s.XXXXXX", path);
  int fd = n >= 0 && (size_t)n < sizeof(temp) ? mkostemp(temp, O_CLOEXEC) : -1;
  if (fd < 0)
    return;
  int ok = write(fd, receipt, sizeof(*receipt)) == sizeof(*receipt) && !fchmod(fd, 0400) && !fsync(fd);
  if (close(fd))
    ok = 0;
  if (!ok || rename(temp, path))
    unlink(temp);
}
static Object* prepare(const char* path, const char* group_name) {
  int source = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (source < 0)
    return NULL;
  struct stat before, after;
  uint64_t exec_bytes = 0;
  if (fstat(source, &before) || !S_ISREG(before.st_mode)) {
    close(source);
    return NULL;
  }
  for (Object* o = objects; o; o = o->next)
    if (!strcmp(o->original, path) && same_version(&o->identity, &before)) {
      close(source);
      return o;
    }
  if (!elf_candidate(source, before.st_size, &exec_bytes)) {
    close(source);
    return NULL;
  }
  uint64_t begin = nanos();
  Object* o = calloc(1, sizeof(*o));
  if (!o) {
    close(source);
    return NULL;
  }
  strcpy(o->original, path);
  o->identity = before;
  char version[PATH_MAX], dir[PATH_MAX], lockpath[PATH_MAX], receipt_path[PATH_MAX], temp[PATH_MAX];
  int n = snprintf(version, sizeof(version), "%s/v2/%s/%s/%jx-%jx-%jx-%jx.%jx-%jx.%jx", root, host, group_name,
                   (uintmax_t)before.st_dev, (uintmax_t)before.st_ino, (uintmax_t)before.st_size,
                   (uintmax_t)before.st_mtim.tv_sec, (uintmax_t)before.st_mtim.tv_nsec,
                   (uintmax_t)before.st_ctim.tv_sec, (uintmax_t)before.st_ctim.tv_nsec);
  if (n < 0 || (size_t)n >= sizeof(version))
    goto fail;
  n = snprintf(o->tree, sizeof(o->tree), "%s/root", version);
  if (n < 0 || (size_t)n >= sizeof(o->tree))
    goto fail;
  n = snprintf(o->copy, sizeof(o->copy), "%s%s", o->tree, path);
  if (n < 0 || (size_t)n >= sizeof(o->copy))
    goto fail;
  strcpy(dir, o->copy);
  *strrchr(dir, '/') = 0;
  if (!descendants(dir))
    goto fail;
  /* Multiple hard-linked source paths can share a version directory. Publish
   * one receipt for each original path, outside the mirrored ORIGIN tree. */
  Sha256 name_sha;
  char path_key[65];
  sha_init(&name_sha);
  sha_add(&name_sha, path, strlen(path));
  sha_end(&name_sha, path_key);
  n = snprintf(receipt_path, sizeof(receipt_path), "%s/.verified-%s", version, path_key);
  if (n < 0 || (size_t)n >= sizeof(receipt_path))
    goto fail;
  Receipt receipt = {0};
  const char* action = "hit";
  if (receipt_hit(receipt_path, o->copy, &before, &receipt))
    goto ready;

  n = snprintf(lockpath, sizeof(lockpath), "%s/.lock", version);
  if (n < 0 || (size_t)n >= sizeof(lockpath))
    goto fail;
  int lock = open(lockpath, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
  struct stat ls;
  if (lock < 0)
    goto fail;
  if (fstat(lock, &ls) || !S_ISREG(ls.st_mode) || ls.st_uid != geteuid() || ls.st_nlink != 1 || (ls.st_mode & 0077) ||
      !bounded_lock(lock)) {
    close(lock);
    warn_once(64, "cache lock unavailable or timed out");
    goto fail;
  }
  /* A peer can have published the verified copy while this rank waited. */
  if (receipt_hit(receipt_path, o->copy, &before, &receipt)) {
    close(lock);
    goto ready;
  }
  if (!file_hash(source, receipt.digest) || fstat(source, &after) || !same_version(&before, &after)) {
    close(lock);
    warn_once(32, "source changed while hashing");
    goto fail;
  }
  struct stat placed;
  int ok = valid_copy(o->copy, &before, receipt.digest, &placed);
  action = ok ? "verify" : "publish";
  if (!ok) {
    n = snprintf(temp, sizeof(temp), "%s/.copy-%ld-XXXXXX", dir, (long)getpid());
    int out = (n >= 0 && (size_t)n < sizeof(temp)) ? mkostemp(temp, O_CLOEXEC) : -1;
    if (out >= 0) {
      char copied[65];
      struct stat named;
      ok = copy_bytes(source, out) && !fchmod(out, 0500) && file_hash(out, copied) && !strcmp(copied, receipt.digest) &&
           !fstat(source, &after) && same_version(&before, &after) && !stat(path, &named) &&
           same_version(&before, &named) && !fsync(out);
      /* Record the identity from the verified descriptor after rename, which
       * can update ctime. Never stamp a different inode found at the name. */
      if (ok)
        ok = !rename(temp, o->copy) && !fstat(out, &placed);
      if (close(out))
        ok = 0;
      if (!ok)
        unlink(temp);
    }
  }
  if (ok) {
    receipt.placed = file_version(&placed);
    publish_receipt(receipt_path, &receipt);
  }
  close(lock);
  if (!ok)
    goto fail;
ready:
  ;
  /* A changed source is not redirected to an old image. */
  struct stat named_final;
  if (fstat(source, &after) || !same_version(&before, &after) || stat(path, &named_final) ||
      !same_version(&before, &named_final))
    goto fail;
  close(source);
  o->next = objects;
  objects = o;
  if (verbose)
    dprintf(2,
            "[vecops-numa-loader] %s source=%s copy=%s sha256=%s file_bytes=%jd executable_bytes=%ju elapsed_ms=%.3f\n",
            action, path, o->copy, receipt.digest, (intmax_t)before.st_size, (uintmax_t)exec_bytes,
            (nanos() - begin) / 1e6);
  return o;
fail:
  close(source);
  free(o);
  warn_once(128, "cache preparation failed (permissions, space, integrity, or path length)");
  return NULL;
}
static char* stable_or_original(const char* path, const char* original) {
  char* p = strdup(path);
  return p ? p : (char*)original;
}
static int bootstrap(const char* base) {
  return !strcmp(base, "libvecops_numa_loader.so") || !strcmp(base, "libc.so.6") || !strncmp(base, "ld-linux", 8) ||
         !strncmp(base, "ld-musl", 7) || !strcmp(base, "linux-vdso.so.1");
}
EXPORT char* la_objsearch(const char* name, uintptr_t* cookie, unsigned int flag) {
  if (!enabled || !strchr(name, '/'))
    return (char*)name;
  /* A direct reopen of an immutable cache image pins THAT version, even if
   * its original source has since been replaced. Only dependency-search
   * candidates (RPATH/RUNPATH etc.) need ORIGIN translation below. */
  size_t r = strlen(root);
  if (flag == LA_SER_ORIG && !strncmp(name, root, r) && name[r] == '/')
    return (char*)name;
  char original[PATH_MAX], translated[PATH_MAX];
  const char* candidate = name;
  int translated_path = 0;
  /* The referencing object's ORIGIN is now its cache directory. Translate
   * candidates back to the original absolute tree BEFORE resolving symlinks,
   * even if an excluded dependency has no cache copy. Never implement our own
   * SONAME/RPATH search. glibc still chooses the search order/candidates. */
  (void)cookie;
  /* DT_RPATH is inherited: a child's search can use an ancestor's ORIGIN.
   * The search cookie need not own the cache prefix in that candidate. */
  for (Object* owner = objects; owner; owner = owner->next) {
    size_t len = strlen(owner->tree);
    if (!strncmp(name, owner->tree, len) && name[len] == '/') {
      if (strlen(name + len) >= sizeof(translated))
        return (char*)name;
      strcpy(translated, name + len);
      candidate = translated;
      translated_path = 1;
      break;
    }
  }
  if (!translated_path && !strncmp(name, root, r) && name[r] == '/')
    return (char*)name;
  if (!realpath(candidate, original)) {
    /* Return a stable translated search candidate even if it does not exist;
     * otherwise glibc could search the wrong cached directory. */
    return translated_path ? stable_or_original(translated, name) : (char*)name;
  }
  const char* base = strrchr(original, '/');
  base = base ? base + 1 : original;
  const char* group = bootstrap(base) ? NULL : object_group(original, base);
  if (!group)
    return translated_path ? stable_or_original(original, name) : (char*)name;
  Object* o = prepare(original, group);
  if (o)
    return o->copy;
  return translated_path ? stable_or_original(original, name) : (char*)name;
}
EXPORT unsigned int la_objopen(struct link_map* map, Lmid_t lmid, uintptr_t* cookie) {
  (void)lmid;
  *cookie = 0;
  for (Object* o = objects; o; o = o->next)
    if (!strcmp(o->copy, map->l_name)) {
      *cookie = (uintptr_t)o;
      break;
    }
  return 0; /* No per-function/PLT auditing. */
}
