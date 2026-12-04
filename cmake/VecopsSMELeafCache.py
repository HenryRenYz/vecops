# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Share immutable SME leaf objects between generated native build projects."""

import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main(cache_root, command):
  compiler, *arguments = command
  # CMake supplies explicit object and dependency paths for Ninja and Make.
  # Unrecognized invocations, response files and debug builds use the driver.
  if (
    not all(arguments.count(flag) == 1 for flag in ("-o", "-c", "-MF", "-MT", "-MD"))
    or any(arg.startswith(("@", "-g")) and arg != "-g0" for arg in arguments)
  ):
    return subprocess.call(command)
  output_index = arguments.index("-o")
  output = Path(arguments[output_index + 1])
  preprocess = arguments[:output_index] + arguments[output_index + 2:]
  preprocess[preprocess.index("-c")] = "-E"
  result = subprocess.run([compiler, *preprocess], stdout=subprocess.PIPE)
  if result.returncode:
    return result.returncode
  normalized = list(arguments)
  for flag in ("-o", "-MF", "-MT"):
    normalized[normalized.index(flag) + 1] = "<output>"
  driver = Path(compiler).resolve()
  stamp = driver.stat()
  identity = (
    str(driver), stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns,
    subprocess.check_output([compiler, "--version"]), normalized,
    tuple(os.environ.get(key) for key in ("PATH", "GCC_EXEC_PREFIX", "COMPILER_PATH", "LD_LIBRARY_PATH")),
  )
  digest = hashlib.sha256(repr(("sme-leaf-v1", identity)).encode())
  digest.update(result.stdout)
  directory = Path(cache_root) / digest.hexdigest()
  directory.mkdir(parents=True, exist_ok=True)
  artifact = directory / "object"
  with (directory / "build.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if artifact.is_file():
      shutil.copyfile(artifact, output)
      return 0
    status = subprocess.call(command)
    if status:
      return status
    # Re-attest headers after a miss. A build racing a header update may
    # finish, but its object must not be published under the earlier digest.
    current = subprocess.run([compiler, *preprocess], stdout=subprocess.PIPE)
    if current.returncode or current.stdout != result.stdout:
      return current.returncode or 1
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as staging:
      temporary = Path(staging.name)
    try:
      shutil.copyfile(output, temporary)
      os.replace(temporary, artifact)
    finally:
      temporary.unlink(missing_ok=True)
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv[1], sys.argv[2:]))
