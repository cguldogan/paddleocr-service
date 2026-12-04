#!/bin/sh
# Install/refresh the LaunchAgent that runs the service on 127.0.0.1:8090.
set -eu
cd "$(dirname "$0")"
LABEL=com.cguldogan.paddleocr-service
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
mkdir -p "$HOME/Library/Logs/paddleocr-service"
PY="/usr/bin/arch -arm64 $PWD/.venv/bin/python"
MODELS="$HOME/.local/share/paddleocr-service/models"
if [ ! -f "$MODELS/PaddleOCR-VL-1.8-8bit/config.json" ]; then
  echo "downloading mlx-community/PaddleOCR-VL-1.8-8bit (~1.1 GB)"
  $PY -c "from huggingface_hub import snapshot_download as d; d('mlx-community/PaddleOCR-VL-1.8-8bit', local_dir='$MODELS/PaddleOCR-VL-1.8-8bit')"
fi
# Layout model for region-by-region reading of table/figure pages (optional; ~130 MB).
if [ ! -f "$MODELS/PP-DocLayoutV3-mlx/model.safetensors" ]; then
  echo "converting PaddlePaddle/PP-DocLayoutV3_safetensors to MLX"
  $PY -m mlx_vlm.models.pp_doclayout_v3.convert \
    --hf-path PaddlePaddle/PP-DocLayoutV3_safetensors --output "$MODELS/PP-DocLayoutV3-mlx" \
    || echo "layout model conversion failed; pages will be read whole" >&2
fi
sed -e "s|__PROJECT__|$PWD|g" -e "s|__HOME__|$HOME|g" launchd.plist.template > "$PLIST"
plutil -lint "$PLIST" >/dev/null
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
# bootout is asynchronous; wait until the old job is gone
i=0; while launchctl print "gui/$(id -u)/$LABEL" >/dev/null 2>&1 && [ $i -lt 30 ]; do sleep 1; i=$((i+1)); done
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "installed $PLIST"
