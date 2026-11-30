# Sourced by train.sh and run_relay.sh: the reward must be named, there is no default.
# Paper rewards: image (IR), code (PR), imagecode (IPR), combined (avgR); the supplementary variants are the *-look,
# -struct and -aesthetics judges (grpo/t2i/relay_look.mjs).
if [ -z "${GRPO_JUDGE:-}" ]; then
  echo "set GRPO_JUDGE (or GRPO_CONFIG=configs/grpo-*.env): image (IR), code (PR), imagecode (IPR), combined (avgR)," \
    "or imagecode-look, combined-look, imagecode-struct, combined-aesthetics, imagecode-aesthetics" >&2
  exit 1
fi
case "$GRPO_JUDGE" in code|imagecode|image|combined|imagecode-look|combined-look|imagecode-struct|combined-aesthetics|imagecode-aesthetics) ;;
  *) echo "GRPO_JUDGE must be image, code, imagecode, combined, imagecode-look, combined-look, imagecode-struct," \
       "combined-aesthetics or imagecode-aesthetics, got '$GRPO_JUDGE'" >&2; exit 1 ;;
esac
