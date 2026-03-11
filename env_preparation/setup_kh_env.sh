#!/usr/bin/env bash

set -euo pipefail

ENV_NAME="kh_processing_env"
TOOLS_DIR="/home/developer/tools"
ASP_TAR=""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="$REPO_ROOT/environment.yml"
CHECK_SCRIPT="$SCRIPT_DIR/check_env.sh"

usage() {
  cat <<'USAGE'
Usage: setup_kh_env.sh [options]

Automates setup for declass_stereo:
  1) Create/update conda env (default: kh_processing_env)
  2) Prompt for ASP tarball path (or use --asp-tar)
  3) Extract ASP into tools directory
  4) Configure conda activate hook to add ASP bin to PATH
  5) Make project scripts executable
  6) Run environment verification

Options:
  --asp-tar PATH     Absolute path to ASP tarball (.tar.bz2 or .tar.gz)
  --tools-dir PATH   Destination for extracted ASP (default: /home/developer/tools)
  --env-name NAME    Conda env name (default: kh_processing_env)
  -h, --help         Show this help message
USAGE
}

require_cmd() {
  local cmd="$1"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Error: required command not found: $cmd"
    exit 1
  fi
}

print_asp_download_instructions() {
  cat <<'TXT'

ASP tarball is required.
Download the Linux release tarball from:
  https://github.com/NeoGeographyToolkit/StereoPipeline/releases

Look for file names like:
  StereoPipeline-<version>-x86_64-Linux.tar.bz2

Then re-run this script with --asp-tar /absolute/path/to/file.tar.bz2
or provide that path when prompted.
TXT
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --asp-tar)
      ASP_TAR="${2:-}"
      shift 2
      ;;
    --tools-dir)
      TOOLS_DIR="${2:-}"
      shift 2
      ;;
    --env-name)
      ENV_NAME="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      usage
      exit 1
      ;;
  esac
done

require_cmd conda
require_cmd tar
require_cmd find

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Error: environment file not found: $ENV_FILE"
  exit 1
fi

echo "==> Repo root: $REPO_ROOT"
echo "==> Env name: $ENV_NAME"
echo "==> Tools dir: $TOOLS_DIR"

echo "==> Creating/updating conda environment"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda env update -n "$ENV_NAME" -f "$ENV_FILE" --prune
else
  conda env create -f "$ENV_FILE"
fi

if [[ -z "$ASP_TAR" ]]; then
  echo
  read -r -p "Enter absolute path to ASP tarball (.tar.bz2/.tar.gz): " ASP_TAR
fi

if [[ -z "$ASP_TAR" || ! -f "$ASP_TAR" ]]; then
  echo "Error: ASP tarball not found: ${ASP_TAR:-<empty>}"
  print_asp_download_instructions
  exit 1
fi

mkdir -p "$TOOLS_DIR"

echo "==> Extracting ASP tarball"
case "$ASP_TAR" in
  *.tar.bz2)
    tar -xjf "$ASP_TAR" -C "$TOOLS_DIR"
    ;;
  *.tar.gz|*.tgz)
    tar -xzf "$ASP_TAR" -C "$TOOLS_DIR"
    ;;
  *)
    echo "Error: unsupported ASP archive type: $ASP_TAR"
    echo "Expected .tar.bz2 or .tar.gz"
    exit 1
    ;;
esac

ASP_DIR="$(find "$TOOLS_DIR" -maxdepth 1 -type d -name 'StereoPipeline*' | sort | tail -n 1)"
if [[ -z "$ASP_DIR" || ! -d "$ASP_DIR/bin" ]]; then
  echo "Error: could not detect extracted ASP directory under $TOOLS_DIR"
  exit 1
fi

echo "==> Detected ASP dir: $ASP_DIR"

ENV_PREFIX="$(conda env list | awk -v n="$ENV_NAME" '$1==n {print $NF}')"
if [[ -z "$ENV_PREFIX" ]]; then
  echo "Error: failed to detect conda env prefix for $ENV_NAME"
  exit 1
fi

ACTIVATE_D="$ENV_PREFIX/etc/conda/activate.d"
mkdir -p "$ACTIVATE_D"

cat > "$ACTIVATE_D/asp_path.sh" <<EOF2
# Keep conda Python toolchain first, add ASP tools after it.
export PATH="\$PATH:$ASP_DIR/bin"
EOF2

echo "==> Wrote activate hook: $ACTIVATE_D/asp_path.sh"

chmod +x "$REPO_ROOT/scripts/check_env.sh" "$REPO_ROOT/scripts/declass_preproc.sh" "$REPO_ROOT/scripts/declass_stereo.sh"

echo "==> Verifying setup"
source /home/developer/miniconda3/etc/profile.d/conda.sh
conda activate "$ENV_NAME"
bash "$CHECK_SCRIPT"

echo
echo "Setup complete."
echo "Use this before processing: conda activate $ENV_NAME"
