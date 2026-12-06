#!/usr/bin/env bash

spmm_normalize_cuda_arch() {
  local key="${1:-}"
  key="${key,,}"
  key="${key// /}"
  key="${key//-/}"
  key="${key//_/}"
  key="${key//./}"
  key="${key#sm}"
  key="${key#compute}"
  printf '%s' "$key"
}

spmm_profile_to_arch() {
  local key
  key="$(spmm_normalize_cuda_arch "${1:-auto}")"
  case "$key" in
    ""|auto)
      printf 'auto auto\n'
      ;;
    rtx3080|3080|ampere|86)
      printf '86 rtx3080\n'
      ;;
    rtx4090|4090|ada|89)
      printf '89 rtx4090\n'
      ;;
    rtx5080|5080|blackwell|120)
      printf '120 rtx5080\n'
      ;;
    ''|*[!0-9]*)
      echo "Unknown GPU profile '$1'. Use auto, rtx3080, rtx4090, rtx5080, or CUDA_ARCH=86/89/120." >&2
      return 2
      ;;
    *)
      printf '%s sm_%s\n' "$key" "$key"
      ;;
  esac
}

spmm_detect_cuda_arch() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
      awk 'NF {gsub(/\./, "", $1); print $1; exit}'
  fi
}

spmm_arch_to_torch() {
  local arch
  arch="$(spmm_normalize_cuda_arch "$1")"
  if [[ ! "$arch" =~ ^[0-9]+$ ]]; then
    return 1
  fi
  printf '%d.%d\n' "$((10#$arch / 10))" "$((10#$arch % 10))"
}

spmm_find_nvcc() {
  if [[ -n "${NVCC:-}" && -x "$NVCC" ]]; then
    printf '%s\n' "$NVCC"
    return 0
  fi
  if [[ -n "${CUDA_HOME:-}" && -x "$CUDA_HOME/bin/nvcc" ]]; then
    printf '%s\n' "$CUDA_HOME/bin/nvcc"
    return 0
  fi
  if command -v nvcc >/dev/null 2>&1; then
    command -v nvcc
    return 0
  fi
  for candidate in /usr/local/cuda-12.8/bin/nvcc /usr/local/cuda-12.7/bin/nvcc /usr/local/cuda-12.6/bin/nvcc /usr/local/cuda/bin/nvcc; do
    if [[ -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  find /usr/local -maxdepth 3 -type f -path '*/bin/nvcc' 2>/dev/null | sort -V | tail -n 1
}

spmm_nvcc_version_code() {
  local nvcc="$1"
  local version major minor
  version="$("$nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1 \2/p' | tail -n 1)"
  if [[ -z "$version" ]]; then
    return 1
  fi
  read -r major minor <<<"$version"
  printf '%d\n' "$((10#$major * 100 + 10#$minor))"
}

spmm_require_nvcc_for_arch() {
  local arch="$1"
  local nvcc="$2"
  local version_code
  if [[ ! "$arch" =~ ^[0-9]+$ || "$arch" -lt 120 ]]; then
    return 0
  fi
  version_code="$(spmm_nvcc_version_code "$nvcc" || true)"
  if [[ -z "$version_code" || "$version_code" -lt 1208 ]]; then
    echo "CUDA_ARCH=$arch targets RTX 5080/Blackwell and requires CUDA 12.8+; nvcc='$nvcc' is too old or unreadable." >&2
    return 1
  fi
}

spmm_apply_cuda_profile() {
  local requested="${1:-${SPMM_GPU_PROFILE:-${GPU_PROFILE:-auto}}}"
  local arch label detected
  read -r arch label < <(spmm_profile_to_arch "$requested")
  if [[ "$arch" == "auto" ]]; then
    if [[ -n "${CUDA_ARCH:-}" ]]; then
      arch="$(spmm_normalize_cuda_arch "$CUDA_ARCH")"
      label="env-sm_${arch}"
    else
      detected="$(spmm_detect_cuda_arch || true)"
      arch="${detected:-89}"
      label="${detected:+auto-sm_${detected}}"
      label="${label:-rtx4090-default}"
    fi
  fi

  export CUDA_ARCH="$arch"
  export SPMM_GPU_PROFILE_RESOLVED="$label"
  export TORCH_CUDA_ARCH_LIST_DEFAULT
  TORCH_CUDA_ARCH_LIST_DEFAULT="$(spmm_arch_to_torch "$arch")"
}
