#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"

build_dir="${repo_root}/build"
run_ctest=1
run_python=0
run_sme=0
do_build=0
ctest_regex=""
jobs="$( (command -v nproc >/dev/null 2>&1 && nproc) || echo 4 )"

usage() {
  cat <<'EOF'
test_vec.sh — one entry point for the vec test suites.

  -B, --build-dir DIR   CTest build tree (default: <repo>/build)
      --build           Build the VecTests target before CTest
      --ctest           Run CTest (default)
      --ctest-regex R   Run CTest cases matching R
      --python          Run Vec DSL pytest cases
      --sme             Run independent SME compiler and ABI pytest cases
      --all             Run CTest, DSL pytest, and SME pytest
      --jobs N          Build and CTest parallelism (default: nproc)
  -h, --help            Show this help

Set VECOPS_TEST_PYTHON to select the Python interpreter.
Exit codes: 0 pass, 1 failure, 2 usage/setup error, 77 unavailable dependency.
EOF
}

die_usage() {
  echo "test_vec.sh: $*" >&2
  echo "Try 'test_vec.sh --help'." >&2
  exit 2
}

while [ $# -gt 0 ]; do
  case "$1" in
    -B|--build-dir)
      [ $# -ge 2 ] || die_usage "option $1 requires an argument"
      build_dir="$2"; shift 2 ;;
    --build) do_build=1; shift ;;
    --ctest) run_ctest=1; run_python=0; run_sme=0; shift ;;
    --python) run_python=1; run_ctest=0; run_sme=0; shift ;;
    --sme) run_sme=1; run_ctest=0; run_python=0; shift ;;
    --all) run_ctest=1; run_python=1; run_sme=1; shift ;;
    --ctest-regex)
      [ $# -ge 2 ] || die_usage "option $1 requires an argument"
      ctest_regex="$2"; shift 2 ;;
    --jobs)
      [ $# -ge 2 ] || die_usage "option $1 requires an argument"
      jobs="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; break ;;
    -*) die_usage "unknown option '$1'" ;;
    *) die_usage "unexpected argument '$1'" ;;
  esac
done
[ $# -eq 0 ] || die_usage "unexpected argument '$1'"

case "${jobs}" in
  ''|*[!0-9]*) die_usage "--jobs expects a positive integer (got '${jobs}')" ;;
  0) die_usage "--jobs must be greater than zero" ;;
esac

python="${VECOPS_TEST_PYTHON:-python3}"

run_ctest_suite() {
  if [ ! -f "${build_dir}/CTestTestfile.cmake" ]; then
    echo "test_vec.sh: '${build_dir}' is not a configured CTest tree" >&2
    return 2
  fi
  local manifest="${build_dir}/vec-test-binaries.txt" binary missing=0
  local -a config=()
  if [ ! -f "${manifest}" ]; then
    local selected_config="${VECOPS_TEST_CONFIG:-Debug}"
    if [ -f "${build_dir}/vec-test-binaries.${selected_config}.txt" ]; then
      manifest="${build_dir}/vec-test-binaries.${selected_config}.txt"
      config=(--config "${selected_config}")
    fi
  fi
  if [ "${do_build}" -eq 1 ]; then
    cmake --build "${build_dir}" "${config[@]}" --target VecTests -j "${jobs}" || return 1
  fi

  local -a args=(--test-dir "${build_dir}" -L '^vec$' --output-on-failure
                 -j "${jobs}" --no-tests=error)
  if [ "${#config[@]}" -gt 0 ]; then
    args+=(-C "${config[1]}")
  fi
  if [ -n "${ctest_regex}" ]; then
    args+=(-R "${ctest_regex}")
  else
    if [ ! -s "${manifest}" ]; then
      echo "test_vec.sh: Vec test binary manifest is missing: ${manifest}" >&2
      return 2
    fi
    while IFS= read -r binary; do
      if [ ! -x "${binary}" ]; then
        echo "test_vec.sh: Vec test binary is missing: ${binary}" >&2
        missing=1
      fi
    done < "${manifest}"
    [ "${missing}" -eq 0 ] || return 1
  fi
  ctest "${args[@]}" || return 1
}

vec_dsl_tests=(
  "${repo_root}/python/tests/test_dsl_ordered_f16_pair_load.py"
  "${repo_root}/python/tests/test_dsl_ordered_f16_pair_store.py"
  "${repo_root}/python/tests/test_dsl_scatter_conversion.py"
  "${repo_root}/python/tests/test_dsl_sve_conversion_predicates.py"
)
vec_sme_tests=(
  "${repo_root}/tests/vec/codegen/sme/test_sme_asm_types_cross.py"
  "${repo_root}/tests/vec/sme/native/test_sme_asm_types_native.py"
  "${repo_root}/tests/vec/sme/abi/test_sme_streaming_abi_native.py"
)

run_pytest() {
  local dependency="$1" file
  shift
  for file in "$@"; do
    if [ ! -f "${file}" ]; then
      echo "test_vec.sh: missing pytest file: ${file}" >&2
      return 2
    fi
  done
  if ! "${python}" -c "import pytest, ${dependency}" >/dev/null 2>&1; then
    echo "test_vec.sh: pytest or ${dependency} is unavailable in ${python}" >&2
    return 77
  fi
  "${python}" -m pytest -q -p no:cacheprovider "$@" || return 1
}

status=0
record_result() {
  local rc="$1"
  if [ "${rc}" -eq 1 ] || [ "${status}" -eq 0 ] ||
     { [ "${status}" -eq 77 ] && [ "${rc}" -eq 2 ]; }; then
    status="${rc}"
  fi
}

if [ "${run_ctest}" -eq 1 ]; then
  run_ctest_suite || record_result "$?"
fi
if [ "${run_python}" -eq 1 ]; then
  PYTHONPATH="${repo_root}/python${PYTHONPATH:+:${PYTHONPATH}}" \
    run_pytest vecops._C "${vec_dsl_tests[@]}" || record_result "$?"
fi
if [ "${run_sme}" -eq 1 ]; then
  run_pytest 'numpy, ml_dtypes' "${vec_sme_tests[@]}" || record_result "$?"
fi
exit "${status}"
