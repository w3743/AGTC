#!/usr/bin/env bash
set -euo pipefail

IMAGE="ghcr.io/openrobotics/gazebo:jetty-full"
USE_SW=0
HEADLESS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sw)
      USE_SW=1
      shift
      ;;
    --headless)
      HEADLESS=1
      shift
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "Unknown option: $1" >&2
      echo "Usage: $0 [--sw] [--headless] [gauntlet|agtc_rubicon|rubicon|cave|sensors|<world_sdf_or_uri>] [extra gz sim args...]" >&2
      exit 2
      ;;
    *)
      break
      ;;
  esac
done

WORLD_INPUT="${1:-gauntlet}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$WORLD_INPUT" in
  gauntlet)
    WORLD="/workspace/算法/gazebo仿真/worlds/agtc_rollover_gauntlet.sdf"
    ;;
  agtc_rubicon)
    WORLD="/workspace/算法/gazebo仿真/worlds/agtc_rubicon.sdf"
    ;;
  rubicon)
    WORLD="https://fuel.gazebosim.org/1.0/Penkatron/worlds/Rubicon World"
    ;;
  cave)
    WORLD="https://fuel.gazebosim.org/1.0/OpenRobotics/worlds/Cave Simple 01"
    ;;
  sensors)
    WORLD="sensors_demo.sdf"
    ;;
  *)
    WORLD="$WORLD_INPUT"
    ;;
esac

DOCKER_ARGS=(
  --rm
  --net=host
  -v /mnt/wslg/.X11-unix:/tmp/.X11-unix
  -v /mnt/wslg:/mnt/wslg
  -v /root/.gz:/root/.gz
  -v /mnt/c/pinoeer/AGTC:/workspace
  -e DISPLAY=:0
  -e WAYLAND_DISPLAY=wayland-0
  -e XDG_RUNTIME_DIR=/mnt/wslg/runtime-dir
  -e QT_X11_NO_MITSHM=1
  -e "GZ_SIM_RESOURCE_PATH=/workspace/算法/gazebo仿真/models:/workspace/算法/gazebo仿真/worlds:/root/.gz/fuel"
)

if [[ "$USE_SW" -eq 1 ]]; then
  DOCKER_ARGS+=(
    -e LIBGL_ALWAYS_SOFTWARE=1
  )
else
  DOCKER_ARGS+=(
    --device=/dev/dxg
    -v /usr/lib/wsl:/usr/lib/wsl:ro
    -e LD_LIBRARY_PATH=/usr/lib/wsl/lib
    -e GALLIUM_DRIVER=d3d12
  )
fi

GZ_ARGS=()
if [[ "$HEADLESS" -eq 1 ]]; then
  GZ_ARGS+=(-s -r)
else
  GZ_ARGS+=(-r)
fi

exec docker run "${DOCKER_ARGS[@]}" "$IMAGE" gz sim "${GZ_ARGS[@]}" "$@" "$WORLD"
