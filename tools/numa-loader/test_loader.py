# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Standalone integration tests: python tools/numa-loader/test_loader.py [-v].

Only a C compiler and Python stdlib are needed. Fixtures stay under ~/tmp,
including on shared ARM hosts. An installed module can be selected with
VECOPS_TEST_NUMA_LOADER; otherwise compile the production source with gcc.
"""
import concurrent.futures
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class LoaderTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    home_tmp = Path.home() / 'tmp'
    home_tmp.mkdir(exist_ok=True)
    cls.tmp = tempfile.TemporaryDirectory(prefix='vecops-numa-loader-test-', dir=home_tmp)
    cls.root = Path(cls.tmp.name)
    cls.cc = os.environ.get('CC', 'gcc')
    cls.module = Path(os.environ.get('VECOPS_TEST_NUMA_LOADER', cls.root / 'libvecops_numa_loader.so'))
    if 'VECOPS_TEST_NUMA_LOADER' not in os.environ:
      subprocess.run([cls.cc, '-O2', '-shared', '-fPIC', '-Wall', '-Wextra', '-Werror',
                      '-fvisibility=hidden', str(Path(__file__).with_name('NumaLoader.c')),
                      '-o', str(cls.module)], check=True)
    cls.nodes = [int(p.name[4:]) for p in Path('/sys/devices/system/node').glob('node[0-9]*')
                 if (p / 'cpulist').read_text().strip()]
    cls.nodes.sort()
    if not cls.nodes:
      raise unittest.SkipTest('no CPU NUMA topology')
    cls.group = ','.join(map(str, cls.nodes))
    cls.lib = cls.root / 'libprobe.so'
    cls.build_library(cls.lib, 'int value(void) { return 42; }')
    src = cls.root / 'probe.c'
    src.write_text(r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
static const char *path;
static void *worker(void *unused) {
  (void)unused;
  for (int i=0;i<50;i++) { void *h=dlopen(path,RTLD_NOW|RTLD_LOCAL); if(!h)abort();
    int (*f)(void)=dlsym(h,"value"); if(!f||f()!=42)abort();dlclose(h); }
  return NULL;
}
int main(int argc,char **argv) {
  path=argv[1];void *h=dlopen(path,RTLD_NOW|RTLD_LOCAL);
  if(!h){fprintf(stderr,"%s\n",dlerror());return 2;}
  int (*f)(void)=dlsym(h,"value");if(!f)return 3;
  Dl_info info;if(!dladdr((void*)f,&info))return 4;
  printf("%s\n%d\n",info.dli_fname,f());fflush(stdout);
  void *h2=dlopen(path,RTLD_NOW|RTLD_LOCAL);if(h2!=h)return 5;
  if(argc>3 && !strcmp(argv[2],"replace")) {
    char saved[4096];snprintf(saved,sizeof(saved),"%s",info.dli_fname);
    dlclose(h2);dlclose(h);
    if(rename(argv[3],path))return 6;
    void *pinned=dlopen(saved,RTLD_NOW|RTLD_LOCAL);
    if(!pinned)return 7;
    int (*old_value)(void)=dlsym(pinned,"value");
    if(!old_value||old_value()!=42)return 8;
    dlclose(pinned);return 0;
  }
  if(argc>2 && !strcmp(argv[2],"threads")) { pthread_t t[8];for(int i=0;i<8;i++)pthread_create(&t[i],NULL,worker,NULL);
    for(int i=0;i<8;i++)pthread_join(t[i],NULL); }
  dlclose(h2);dlclose(h);return 0;
}''')
    cls.probe = cls.root / 'probe'
    subprocess.run([cls.cc, str(src), '-o', str(cls.probe), '-ldl', '-pthread'], check=True)

    # A real PLT call returning 24 bytes exercises AArch64's x8 ABI. dlsym
    # calls alone do not traverse the broken old-glibc audit trampoline.
    cls.build_library(cls.root / 'libprobe_abi.so',
        'struct triple { unsigned long a,b,c; }; '
        'struct triple make_triple(unsigned long x) { return (struct triple){x,x+1,x+2}; }')
    src = cls.root / 'abi.c'
    src.write_text("""
#include <stdio.h>
struct triple { unsigned long a,b,c; };
extern struct triple make_triple(unsigned long);
int main(void) {struct triple v=make_triple(42);printf("%lu %lu %lu\\n",v.a,v.b,v.c);
return v.a!=42||v.b!=43||v.c!=44;}
""")
    cls.abi_probe = cls.root / 'abi'
    subprocess.run([cls.cc, str(src), '-L'+str(cls.root), '-lprobe_abi',
                    '-Wl,-rpath,'+str(cls.root), '-o', str(cls.abi_probe)], check=True)

  @classmethod
  def tearDownClass(cls):
    cls.tmp.cleanup()

  @classmethod
  def build_library(cls, path, source, extra=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    src = path.with_suffix('.c')
    src.write_text(source)
    subprocess.run([cls.cc, '-shared', '-fPIC', str(src), '-o', str(path), *extra], check=True)

  def setUp(self):
    self.cache = self.root / self.id().split('.')[-1]

  def rule(self, pattern='^libprobe', *, groups=None, scope='basename'):
    return f'{scope}\t{pattern}\t{self.group if groups is None else groups}'

  def run_probe(self, extra=None, lib=None, threads=False, affinity=None, replace=None):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith('VECOPS_NUMA_') and k != 'LD_AUDIT'}
    env.update(LD_AUDIT=str(self.module), LD_BIND_NOW='1', VECOPS_NUMA_RULES=self.rule(),
               VECOPS_NUMA_CACHE_DIR=str(self.cache), VECOPS_NUMA_VERBOSE='1')
    for k, v in (extra or {}).items():
      if v is None:
        env.pop(k, None)
      else:
        env[k] = v
    cmd = [str(self.probe), str(lib or self.lib), *(['threads'] if threads else [])]
    if replace is not None:
      cmd += ['replace', str(replace)]
    if affinity is not None:
      cmd = ['taskset', '-c', affinity, *cmd]
    p = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=90)
    self.assertEqual(p.returncode, 0, p.stderr)
    lines = p.stdout.splitlines()
    self.assertEqual(lines[1], '42', p.stderr)
    return Path(lines[0]), p.stderr

  def assert_copy(self, path, source=None):
    source = source or self.lib
    self.assertNotEqual(path, source)
    a, b = source.stat(), path.stat()
    self.assertNotEqual((a.st_dev, a.st_ino), (b.st_dev, b.st_ino))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
    self.assertEqual(b.st_mode & 0o777, 0o500)

  def test_struct_return_plt_and_old_audit_fallback(self):
    for eager in (False, True):
      env = {key: value for key, value in os.environ.items()
             if not key.startswith('VECOPS_NUMA_') and key not in ('LD_AUDIT', 'LD_BIND_NOW')}
      env.update(LD_AUDIT=str(self.module), VECOPS_NUMA_RULES=self.rule('^libprobe_abi'),
                 VECOPS_NUMA_CACHE_DIR=str(self.cache))
      if eager:
        env['LD_BIND_NOW'] = '1'
      p = subprocess.run([str(self.abi_probe)], env=env, text=True, capture_output=True, timeout=90)
      self.assertEqual(p.returncode, 0, p.stderr)
      self.assertEqual(p.stdout.strip(), '42 43 44')

  def test_copy_and_cache_hit(self):
    path, _ = self.run_probe()
    self.assert_copy(path)
    other, log = self.run_probe()
    self.assertEqual(path, other)
    self.assertIn('hit source=', log)
    self.assertIn('sha256=' + hashlib.sha256(self.lib.read_bytes()).hexdigest(), log)

  def test_group_normalization(self):
    reordered = ', '.join(map(str, reversed(self.nodes)))
    groups = f' ; {reordered}, {self.nodes[0]}; {self.group}; '
    path, _ = self.run_probe({'VECOPS_NUMA_RULES': self.rule(groups=groups)})
    self.assert_copy(path)
    other, _ = self.run_probe()
    self.assertEqual(path, other)

  def test_bad_groups(self):
    for placement in ('', ';;', '9-2', '99999999999999999999999999', '0-9999999999999999',
                      f'{self.group},4095', f'{self.group},', '-1', '0x1'):
      with self.subTest(placement=placement):
        path, _ = self.run_probe({'VECOPS_NUMA_RULES': self.rule(groups=placement)})
        self.assertEqual(path, self.lib)

  def test_invalid_neighbor_group_keeps_valid(self):
    path, _ = self.run_probe({'VECOPS_NUMA_RULES': self.rule(groups=f'{self.group},4095;{self.group}')})
    self.assert_copy(path)

  def test_concurrent_first_load(self):
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
      paths = list(pool.map(lambda _: self.run_probe()[0], range(16)))
    self.assertEqual(len(set(paths)), 1)
    self.assert_copy(paths[0])
    self.assertFalse(list(self.cache.rglob('.copy-*')))

  def test_multithreaded_dlopen_identity(self):
    path, _ = self.run_probe(threads=True)
    self.assert_copy(path)

  def test_alias_identity(self):
    alias = self.root / 'alias.so'
    alias.symlink_to(self.lib)
    path, _ = self.run_probe(lib=alias)
    self.assert_copy(path)

  def test_source_update(self):
    lib = self.root / 'updated' / 'libprobe.so'
    self.build_library(lib, 'int value(void) { return 42; }')
    path, _ = self.run_probe(lib=lib)
    before = path.read_bytes()
    lib.unlink()
    self.build_library(lib, 'int value(void) { return 42; } int added(void) { return 7; }')
    other, _ = self.run_probe(lib=lib)
    self.assertNotEqual(path, other)
    self.assertEqual(path.read_bytes(), before)
    self.assert_copy(other, lib)

  def test_reopen_old_cache_image_keeps_version_after_source_replace(self):
    original = self.root / 'pinned' / 'libprobe.so'
    replacement = self.root / 'pinned-new' / 'libprobe.so'
    self.build_library(original, 'int value(void) { return 42; }')
    self.build_library(replacement, 'int value(void) { return 84; } int new_symbol(void) { return 84; }')
    before = original.read_bytes()
    path, _ = self.run_probe(lib=original, replace=replacement)
    self.assertNotEqual(path, original)
    self.assertEqual(path.read_bytes(), before)
    self.assertNotEqual(original.read_bytes(), before)

  def test_cache_corruption(self):
    path, _ = self.run_probe()
    original = path.stat()
    data = path.read_bytes()
    path.chmod(0o700)
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    path.chmod(0o500)
    other, log = self.run_probe()
    self.assertEqual(path, other)
    self.assertIn('publish source=', log)
    self.assert_copy(other)

  def test_missing_receipt_revalidates_existing_copy(self):
    path, _ = self.run_probe()
    before = path.stat()
    receipt, = self.cache.rglob('.verified-*')
    receipt.unlink()
    other, log = self.run_probe()
    self.assertEqual(path, other)
    self.assertEqual(before.st_ino, other.stat().st_ino)
    self.assertIn('verify source=', log)
    self.assertTrue(receipt.is_file())

  def test_cache_failures(self):
    for path in ('relative', str(self.lib), '/proc/vecops-nonexistent'):
      actual, _ = self.run_probe({'VECOPS_NUMA_CACHE_DIR': path})
      self.assertEqual(actual, self.lib)
    self.cache.mkdir()
    self.cache.chmod(0o755)
    actual, log = self.run_probe()
    self.assertEqual(actual, self.lib)
    self.assertIn(f"cache root '{self.cache}': directory must be owned", log)

  def test_cache_symlink_rejected(self):
    target = self.root / 'other-private-dir'
    target.mkdir(mode=0o700)
    self.cache.symlink_to(target, target_is_directory=True)
    path, log = self.run_probe()
    self.assertEqual(path, self.lib)
    self.assertIn(f"cache root '{self.cache}': directory path is a symbolic link", log)

  def test_origin_dependencies(self):
    dep = self.root / 'origin' / 'deps' / 'libdep.so'
    self.build_library(dep, 'int dep(void) { return 42; }')
    lib = dep.parent.parent / 'libprobe_origin.so'
    self.build_library(lib, 'extern int dep(void); int value(void) { return dep(); }',
                       ('-L'+str(dep.parent), '-ldep', '-Wl,-rpath,$ORIGIN/deps'))
    rules = self.rule(r'^libprobe_origin\.so$')
    path, log = self.run_probe({'VECOPS_NUMA_RULES': rules}, lib=lib)
    self.assert_copy(path, lib)
    self.assertNotIn(f'source={dep} copy=', log)
    dep_rule = self.rule(r'^libdep\.so$')
    path, log = self.run_probe({'VECOPS_NUMA_RULES': f'{rules}\n{dep_rule}'}, lib=lib)
    self.assert_copy(path, lib)
    self.assertIn(f'source={dep} copy=', log)

  def test_rule_scope_order_and_fallback(self):
    lib = self.root / 'libprobe_other.so'
    self.build_library(lib, 'int value(void) { return 42; }')
    alias = self.root / 'unmatched_alias.so'
    alias.symlink_to(self.lib)
    original = self.rule(f'^{self.lib}$', groups='-', scope='path')
    group = self.rule(r'^libprobe\.so$')
    path, _ = self.run_probe({'VECOPS_NUMA_RULES': f'{group}\n{original}'}, lib=alias)
    self.assert_copy(path)
    path, _ = self.run_probe({'VECOPS_NUMA_RULES': f'{original}\n{group}'})
    self.assertEqual(path, self.lib)
    path, _ = self.run_probe({'VECOPS_NUMA_RULES': self.rule(f'^{self.lib}$', scope='path')}, lib=alias)
    self.assert_copy(path)
    path, _ = self.run_probe({'VECOPS_NUMA_RULES': group}, lib=lib)
    self.assertEqual(path, lib)
    unavailable = self.rule(r'^libprobe\.so$', groups='4095')
    path, _ = self.run_probe({'VECOPS_NUMA_RULES': f'{unavailable}\n{group}'})
    self.assertEqual(path, self.lib)
    for rules in (None, '', f'{group}\n{self.rule("[bad", scope="path")}', f'{group}\ninvalid'):
      with self.subTest(rules=rules):
        path, _ = self.run_probe({'VECOPS_NUMA_RULES': rules})
        self.assertEqual(path, self.lib)

  def available_cpu_per_node(self):
    available = {}
    for node in self.nodes:
      cpus = (Path('/sys/devices/system/node') / f'node{node}' / 'cpulist').read_text().strip()
      for cpu in sorted(os.sched_getaffinity(0)):
        if any(int(r.split('-')[0]) <= cpu <= int(r.split('-')[-1]) for r in cpus.split(',')):
          available[node] = cpu
          break
    return available

  def test_rules_use_different_partitions_for_different_objects(self):
    available = self.available_cpu_per_node()
    if len(available) < 2:
      self.skipTest('requires affinity access to two CPU NUMA nodes')
    (a, ca), (b, cb) = list(available.items())[:2]
    wide = self.root / 'libprobe_wide.so'
    self.build_library(wide, 'int shared_value(void) { return 42; } int value(void) { return shared_value(); }')
    hot = self.root / 'libprobe_levels.so'
    self.build_library(hot, 'extern int shared_value(void); int value(void) { return shared_value(); }',
                       ('-L'+str(self.root), '-lprobe_wide', '-Wl,-rpath,$ORIGIN'))
    hot_rule = self.rule(r'^libprobe_levels\.so$', groups=f'{a};{b}')
    wide_rule = self.rule(r'^libprobe_wide\.so$', groups=f'{a},{b}')
    rules = f'{hot_rule}\n{wide_rule}'
    env = {'VECOPS_NUMA_RULES': rules}
    hot_a, log_a = self.run_probe(env, lib=hot, affinity=str(ca))
    hot_b, log_b = self.run_probe(env, lib=hot, affinity=str(cb))
    wide_a, _ = self.run_probe(env, lib=wide, affinity=str(ca))
    wide_b, _ = self.run_probe(env, lib=wide, affinity=str(cb))
    for path, source, node_set in ((hot_a, hot, str(a)), (hot_b, hot, str(b)),
                                   (wide_a, wide, f'{a},{b}'), (wide_b, wide, f'{a},{b}')):
      self.assert_copy(path, source)
      self.assertEqual(path.relative_to(self.cache).parts[2], node_set)
    self.assertNotEqual(hot_a.stat().st_ino, hot_b.stat().st_ino)
    self.assertEqual(wide_a.stat().st_ino, wide_b.stat().st_ino)
    self.assertIn(f'source={wide} copy={wide_a}', log_a)
    self.assertIn(f'source={wide} copy={wide_b}', log_b)
    hot_both, _ = self.run_probe(env, lib=hot, affinity=f'{ca},{cb}')
    wide_both, _ = self.run_probe(env, lib=wide, affinity=f'{ca},{cb}')
    self.assertEqual(hot_both, hot)
    self.assertEqual(wide_both, wide_a)

  def test_transitive_origin_rpath(self):
    deps = self.root / 'transitive' / 'deps'
    self.build_library(deps / 'libchild.so', 'int child(void) { return 42; }')
    self.build_library(deps / 'libdep.so',
                       'extern int child(void); int dep(void) { return child(); }',
                       ('-L'+str(deps), '-lchild'))
    lib = deps.parent / 'libprobe_transitive.so'
    self.build_library(lib, 'extern int dep(void); int value(void) { return dep(); }',
                       ('-L'+str(deps), '-ldep', '-Wl,--disable-new-dtags,-rpath,$ORIGIN/deps'))
    for pattern in ('^libprobe', '^(libprobe|libdep|libchild)'):
      path, _ = self.run_probe({'VECOPS_NUMA_RULES': self.rule(pattern)}, lib=lib)
      self.assert_copy(path, lib)

  def test_adjacent_resource_exclusion(self):
    lib = self.root / 'resource' / 'libprobe_resource.so'
    self.build_library(lib, r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
int value(void) { Dl_info i;dladdr((void*)value,&i); char p[4096];strcpy(p,i.dli_fname);
  strcpy(strrchr(p,'/')+1,"data.txt");FILE *f=fopen(p,"r");int v=0;
  if(f){fscanf(f,"%d",&v);fclose(f);}return v; }
''', ('-ldl',))
    (lib.parent / 'data.txt').write_text('42')
    rules = f'{self.rule("^libprobe_resource", groups="-")}\n{self.rule()}'
    path, _ = self.run_probe({'VECOPS_NUMA_RULES': rules}, lib=lib)
    self.assertEqual(path, lib)

  def test_affinity_selection(self):
    node, cpu = next(iter(self.available_cpu_per_node().items()))
    path, log = self.run_probe({'VECOPS_NUMA_RULES': self.rule(groups=str(node))}, affinity=str(cpu))
    self.assert_copy(path)
    self.assertIn('selection=initial-affinity', log)

  def test_overlapping_groups(self):
    if len(self.nodes) < 2:
      self.skipTest('requires two CPU NUMA nodes')
    node, cpu = next(iter(self.available_cpu_per_node().items()))
    for groups in (f'{self.group};{node}', f'{node};{self.group}'):
      path, log = self.run_probe({'VECOPS_NUMA_RULES': self.rule(groups=groups)}, affinity=str(cpu))
      self.assertEqual(path, self.lib)
      self.assertIn('overlapping NUMA groups', log)


if __name__ == '__main__':
  unittest.main()
