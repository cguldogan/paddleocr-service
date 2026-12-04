#!/bin/sh
# Install/refresh the LaunchAgent that runs the service on 127.0.0.1:8090.
set -eu
cd "$(dirname "$0")"
LABEL=com.cguldogan.paddleocr-service
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
mkdir -p "$HOME/Library/Logs/paddleocr-service"
sed -e "s|__PROJECT__|$PWD|g" -e "s|__HOME__|$HOME|g" launchd.plist.template > "$PLIST"
plutil -lint "$PLIST" >/dev/null
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
# bootout is asynchronous; wait until the old job is gone
i=0; while launchctl print "gui/$(id -u)/$LABEL" >/dev/null 2>&1 && [ $i -lt 30 ]; do sleep 1; i=$((i+1)); done
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "installed $PLIST"
