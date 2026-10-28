#!/usr/bin/env bash
set -euo pipefail
usage='Usage: bash system_verilog/run_lenet_image.sh image1.png [image2.png] [--invert|--no-auto-invert]'
if [[ $# -lt 1 ]]; then
  echo "$usage" >&2
  exit 2
fi
images=()
image_options=()
for arg in "$@"; do
  case "$arg" in
    --invert|--no-auto-invert) image_options+=("$arg") ;;
    -*) echo "Unknown option: $arg" >&2; echo "$usage" >&2; exit 2 ;;
    *) images+=("$arg") ;;
  esac
done
if [[ ${#images[@]} -lt 1 || ${#images[@]} -gt 2 ]]; then
  echo "$usage" >&2
  echo "This RTL runner supports one or two images at a time." >&2
  exit 2
fi
WEIGHTS=system_verilog/mem/lenet/trained/p8_k5
if [[ ! -f "$WEIGHTS/metrics.json" ]]; then
  echo "Trained ROMs missing. Run bash system_verilog/run_train_weights.sh --download first." >&2
  exit 1
fi

# An activated virtual environment may lack the image packages even when the
# system Python has them. Use one interpreter for preparation and validation.
IMAGE_PYTHON=""
for candidate in "$(command -v python3)" /usr/bin/python3; do
  if [[ -x "$candidate" ]] && "$candidate" -c 'import PIL, numpy' >/dev/null 2>&1; then
    IMAGE_PYTHON="$candidate"
    break
  fi
done
if [[ -z "$IMAGE_PYTHON" ]]; then
  echo "Pillow and NumPy are required. Install them in your active environment: python3 -m pip install Pillow numpy" >&2
  exit 1
fi

for image_id in "${!images[@]}"; do
  "$IMAGE_PYTHON" system_verilog/python/prepare_lenet_image.py "${images[$image_id]}" \
    --out "system_verilog/mem/lenet/tb_custom_input${image_id}.hex" "${image_options[@]}"
done
iverilog -g2012 -s tb_lenet_image -Ptb_lenet_image.IMAGES="${#images[@]}" -I system_verilog/include \
  -o /tmp/tb_lenet_image.vvp system_verilog/tb/tb_lenet_image.sv system_verilog/rtl/*.sv
vvp /tmp/tb_lenet_image.vvp > /tmp/tb_lenet_image.log
"$IMAGE_PYTHON" system_verilog/python/validate_lenet_image.py /tmp/tb_lenet_image.log \
  --images "${#images[@]}"
