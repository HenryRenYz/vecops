# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Version-pinned optional Torch bridge; core itself has no Torch dependency."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import functools
import hashlib
import importlib.util
import json
import os
import platform
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sysconfig
from threading import Lock


def _resolve_memory_library(sdk, native_extension, override=None):
  """Find the runtime archive without importing Torch or creating artifacts.

  A selected SDK owns its ``lib`` first. Editable Python can select checkout
  headers while the active extension and installed SDK remain in site-packages;
  in that case use the archive adjacent to that extension. The last implicit
  candidate is restricted to the CMake ``build/python/bindings/_C`` layout.
  An explicit override, including an empty value, never falls back.
  """
  if override is not None:
    path = Path(override).expanduser()
    if not override or not path.is_file():
      raise RuntimeError('VECOPS_MEMORY_LIBRARY must name an existing runtime archive file: '
                         + repr(str(override)))
    return path.resolve()
  native = Path(native_extension).expanduser()
  candidates = [Path(sdk)/'lib/libvecops_memory.a',
                native.parent/'_sdk/lib/libvecops_memory.a']
  # Keep the original module-path adjacency above: a site extension symlink
  # must not make its installed SDK disappear when its target is resolved.
  built = native.resolve()
  if built.parent.name == 'bindings' and built.parent.parent.name == 'python':
    candidates.append(built.parent.parent.parent/'src/libvecops_memory.a')
  for path in candidates:
    if path.is_file():
      return path.resolve()
  raise RuntimeError('the communication adapter requires libvecops_memory.a from its SDK '
                     'or the active extension; searched: '
                     + ', '.join(str(path) for path in candidates)
                     + '. For a separately copied source/frozen extension, set '
                     'VECOPS_MEMORY_LIBRARY to its matching archive')


def _compile_objects(tasks, directory, *, jobs, launcher, environment):
  # Start each compiler in its own process group so cancellation also reaches
  # the compiler behind a build-budget launcher and any compiler children.
  lock = Lock()
  running = set()
  stopped = False

  def compile_object(name, argv):
    receipt = directory / f'{name}-build-command.txt'
    log = directory / f'{name}-build.log'
    with lock:
      if stopped:
        return
      receipt.write_text(shlex.join(argv) + '\n')
      with log.open('wb') as output:
        process = subprocess.Popen(launcher + argv, env=environment, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
      running.add(process)
    try:
      status = process.wait()
    finally:
      with lock:
        running.remove(process)
    if status:
      raise RuntimeError(f'VecOps communication compilation failed for {name} (exit {status}). '
                         f'Command: {receipt}; log: {log}\n'
                         + log.read_text(errors='replace'))

  with ThreadPoolExecutor(max_workers=jobs) as pool:
    futures = [pool.submit(compile_object, name, argv) for name, argv in tasks.items()]
    try:
      for future in as_completed(futures):
        future.result()
    except BaseException:
      with lock:
        stopped = True
        for process in running:
          if process.returncode is not None:
            continue
          try:
            os.killpg(process.pid, signal.SIGKILL)
          except ProcessLookupError:
            pass
      for future in futures:
        future.cancel()
      raise


@functools.cache
def load():
  import torch

  library, key = _communication_artifact(torch)
  return _load_library(library, key)


def _communication_artifact(torch):
  """Locate or build the CPU communication extension without loading it."""
  from vecops._installed_torch import installed_extension

  if installed := installed_extension('libvecops_torch_comm.so', torch):
    library, config = installed
    if wrapper := os.environ.get('VECOPS_COMM_MPI_CXX'):
      requested = shutil.which(wrapper)
      built = config['mpi_wrapper']
      if not requested or not built or Path(requested).resolve() != Path(built).resolve():
        raise RuntimeError('The installed VecOps communication extension does not match '
                           'VECOPS_COMM_MPI_CXX. Rebuild it with the selected MPI toolchain.')
    from vecops._identity import file_identity
    return library, file_identity(library)[1]

  from torch.utils.cpp_extension import include_paths, library_paths
  from vecops._compiler import _sdk, default_cache_dir
  from vecops import _C
  if _C._artifact_read_only():
    raise ImportError("cache-only execution requires the prepared communication extension")
  from vecops._build_session import build_parallelism, current_build_session
  from vecops._cache_lock import library_writer
  sdk, layout = _sdk()
  if (layout == _C.SdkLayout.source_tree and not os.environ.get('VECOPS_MEMORY_LIBRARY') and
      (Path(_C.__file__).absolute().parent / '_sdk/lib/libvecops_memory.a').is_file()):
    raise RuntimeError('Editable SDK does not match the checkout. Reinstall vecops or set '
                       'VECOPS_MEMORY_LIBRARY to the rebuilt archive.')
  checkout = Path(__file__).resolve().parents[3]
  source_root = checkout if (checkout/'src/comm/Sources.json').is_file() else sdk/'comm-native'
  include = checkout/'include' if source_root == checkout else sdk/'include'
  manifest = (source_root/'src/comm/Sources.json').read_bytes()
  sources = json.loads(manifest)
  mpi_wrapper = os.environ.get('VECOPS_COMM_MPI_CXX')
  mpi_flags = []
  if mpi_wrapper:
    wrapper = shutil.which(mpi_wrapper)
    if wrapper is None:
      raise RuntimeError('VECOPS_COMM_MPI_CXX does not name an executable MPI wrapper')
    options = shlex.split(subprocess.check_output([wrapper, '-show'], text=True))
    if len(options) < 2:
      raise RuntimeError('MPI wrapper did not report its compiler and options')
    mpi_flags = options[1:]
  mpi_sources = (*sources['mpi_core'], *sources['mpi_torch']) if mpi_wrapper else ()
  native_sources = (*sources['core'], *sources['torch'], *mpi_sources)
  copy_source, = sources['copy']
  source_files = tuple((name, (source_root/name).read_bytes())
                       for name in (*native_sources, *sources['private_headers'], copy_source))
  arch = platform.machine().lower()
  variants = [('portable', ['-DCPU_CAPABILITY_GENERIC=1'])]
  if arch in {'x86_64','amd64'}:
    variants += [('avx2',['-mavx2']),
                 ('avx512',['-mavx512f','-mavx512bw','-mavx512vl','-mavx512dq','-mavx512cd'])]
  elif arch in {'aarch64','arm64'}:
    variants += [('sve',['-march=armv8-a+sve'])]
  headers = tuple((str(p.relative_to(include)), p.read_bytes())
                  for p in sorted(include.rglob('*')) if p.is_file())
  compiler = shlex.split(os.environ.get('VECOPS_COMM_CXX') or os.environ.get('CXX') or 'g++')
  compiler[0] = shutil.which(compiler[0]) or compiler[0]
  memory_library = _resolve_memory_library(sdk, _C.__file__, os.environ.get('VECOPS_MEMORY_LIBRARY'))
  memory_archive = memory_library.read_bytes()
  core_library = sdk/'lib/libvecops.a'
  if not core_library.is_file():
    core_library = memory_library.with_name('libvecops.a')
  core_archive = core_library.read_bytes()
  compile_flags = shlex.split(os.environ.get('VECOPS_COMM_CXXFLAGS', os.environ.get('CXXFLAGS', '')))
  link_flags = shlex.split(os.environ.get('VECOPS_COMM_LDFLAGS', os.environ.get('LDFLAGS', '')))
  from vecops._identity import file_identity
  identity = (file_identity(Path(compiler[0])), manifest, source_files, headers, torch.__version__, torch.version.git_version,
              torch.compiled_with_cxx11_abi(), sysconfig.get_config_var('SOABI'),
              compiler, subprocess.check_output(compiler + ['--version']), variants, compile_flags, link_flags,
              mpi_wrapper, mpi_flags,
              hashlib.sha256(memory_archive).hexdigest(), hashlib.sha256(core_archive).hexdigest())
  key = hashlib.sha256(repr(identity).encode()).hexdigest()[:24]
  directory = default_cache_dir() / 'communication' / key
  directory.mkdir(parents=True, exist_ok=True)
  library = directory / 'libvecops_torch_comm.so'
  with library_writer(library) as temporary:
    if temporary is not None:
      frozen = directory/'include/vecops'
      for relative, contents in source_files:
        target = directory/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)
      (directory/'libvecops_memory.a').write_bytes(memory_archive)
      (directory/'libvecops.a').write_bytes(core_archive)
      for relative, contents in headers:
        target=directory/'include'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(contents)
      common = compiler + compile_flags + ['-std=c++20', '-O3', '-fPIC', '-pthread',
          '-DTORCH_EXTENSION_NAME=_vecops_comm',
          f'-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}',
          '-I'+str(directory/'include'), '-I'+str(directory/'include/vecops'), '-I'+sysconfig.get_path('include'),
          *['-I'+p for p in include_paths('cpu')]]
      objects = [str((directory/name).with_suffix('.o')) for name in native_sources]
      copies = [str(directory / f'copy-{variant}.o') for variant, _ in variants]
      defines = ['-DVECOPS_COMM_COPY_'+variant.upper()+'=1' for variant, _ in variants
                 if variant != 'portable']
      if mpi_wrapper:
        defines.append('-DVECOPS_COMM_HAS_MPI=1')
      command = common + ['-shared', *objects, '-o', str(temporary),
          *['-L'+p for p in library_paths('cpu')],
          *['-Wl,-rpath,'+p for p in library_paths('cpu')],
          str(directory/'libvecops_memory.a'), str(directory/'libvecops.a'),
          '-ltorch_python', '-ltorch_cpu', '-ltorch', '-lc10', '-lrt', '-ldl', *link_flags, *copies,
          *mpi_flags]
      tasks = {name: common + defines + (mpi_flags if name in mpi_sources else []) +
                    ['-c', str(directory/name), '-o', output]
               for name, output in zip(native_sources, objects)}
      for (variant, flags), output in zip(variants, copies):
        tasks[f'copy-{variant}'] = compiler + compile_flags + ['-std=c++20','-O3','-fPIC','-Wno-ignored-attributes',
            '-fvisibility=hidden','-fvisibility-inlines-hidden',
            f'-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}',
            '-DVECOPS_COMM_COPY_VARIANT='+variant,*flags,
            '-I'+str(directory/'include'),'-I'+str(directory/'include/vecops'),
            '-c',str(directory/copy_source),'-o',output]
      session = current_build_session()
      launcher = session.launcher_command() if session is not None and session.concurrent else []
      environment = {**os.environ, **session.compiler_environment()} if launcher else None
      cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
      jobs = min(len(tasks), cpus, build_parallelism())

      try:
        _compile_objects(tasks, directory, jobs=jobs, launcher=launcher, environment=environment)
        (directory/'build-command.txt').write_text(shlex.join(command)+'\n')
        subprocess.run(launcher + command, env=environment, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
      except subprocess.CalledProcessError as error:
        raise RuntimeError('vecops communication build failed:\n'+error.stdout) from error
      finally:
        for output in (*objects, *copies):
          Path(output).unlink(missing_ok=True)
  return library, key


def _load_library(library, key):
  spec = importlib.util.spec_from_file_location('_vecops_comm', library)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  module.build_id = key
  from . import _resident
  _resident.install(module)
  return module
