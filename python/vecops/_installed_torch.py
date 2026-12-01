# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Compatibility checks for optional CMake-built Torch extensions."""

import json
from pathlib import Path

from . import _C


def installed_extension(name, torch):
  directory = Path(_C.__file__).absolute().parent / '_sdk' / 'torch'
  manifest = directory / 'runtime.json'
  if not manifest.is_file():
    return None
  config = json.loads(manifest.read_text())
  if name == '_vecops_comm.so' and not config['communication']:
    return None
  library = directory / name
  if not library.is_file():
    raise RuntimeError(f'The installed VecOps Torch runtime is missing {library}. Reinstall the SDK.')
  installed = config['torch'], config['git'], config['cxx11_abi']
  current = str(torch.__version__), torch.version.git_version, int(torch.compiled_with_cxx11_abi())
  if installed != current:
    raise RuntimeError(
        f'{library} targets Torch {installed}, but the active Torch is {current}. '
        'Rebuild VecOps with VECOPS_BUILD_TORCH_RUNTIME=ON for this environment.')
  return library, config
