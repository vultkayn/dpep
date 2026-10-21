#!/usr/bin/env bash
# The study's code onto RunPod, from the dev box (pod/README.md). Only commits ship: each checkout's HEAD, its
# uncommitted changes named and left out.
#     bash pod/deploy.sh image <simulator_checkout>
#         builds the image (pod/Dockerfile) from this checkout's HEAD and thunderagent-replay's, each a one-commit
#         clone, tagged <image_name>:<this commit>-<simulator commit>. Pushing it to a registry is the user's.
#     bash pod/deploy.sh update <simulator_checkout> <pod_ip> <ssh_port>
#         moves a running pod's two checkouts forward to those HEADs, without a rebuild. Refused while
#         client/run_stages.py runs (its engines import the plugins from the checkout), or when a HEAD does not
#         descend from the pod's commit.
set -euo pipefail
REPOSITORY=$(cd "$(dirname "$0")/.." && pwd)
ACTION=$1
SIMULATOR=$(cd "$2" && pwd)
config() { python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))[sys.argv[2]])' \
    "$REPOSITORY/configs/$1.yaml" "$2"; }
for CHECKOUT in "$REPOSITORY" "$SIMULATOR"; do
    git -C "$CHECKOUT" diff --quiet HEAD || echo "left out: the uncommitted changes of $CHECKOUT"
    echo "$CHECKOUT: $(git -C "$CHECKOUT" log -1 --format='%h %s')"
done

case "$ACTION" in
image)
    STAGING=$(mktemp -d)
    trap 'rm -rf "$STAGING"' EXIT
    clone_head() {   # $1 a checkout, $2 the destination: a one-commit clone of its HEAD, without the dev box's remote
        git -c advice.detachedHead=false clone --quiet --depth 1 --revision "$(git -C "$1" rev-parse HEAD)" \
            "file://$1" "$2"
        git -C "$2" remote remove origin
    }
    clone_head "$REPOSITORY" "$STAGING/interference-validation"
    clone_head "$SIMULATOR" "$STAGING/thunderagent-replay"
    TAG=$(config pod image_name):$(git -C "$REPOSITORY" rev-parse --short=12 HEAD)-$(git -C "$SIMULATOR" rev-parse --short=12 HEAD)
    SGLANG_IMAGE=$(config engine image)
    docker build -f "$STAGING/interference-validation/pod/Dockerfile" -t "$TAG" \
        --build-arg SGLANG_IMAGE="${SGLANG_IMAGE%%:*}@$(config engine image_digest_amd64)" \
        --build-arg REPOSITORY="$(config pod repository)" \
        --build-arg SIMULATOR_CHECKOUT="$(config pod simulator_checkout)" "$STAGING"
    echo "built $TAG; to publish it: docker tag $TAG <registry>/$TAG && docker push <registry>/$TAG"
    ;;
update)
    POD_IP=$3
    SSH_PORT=$4
    IDENTITY_FILE=$(config pod ssh_identity_file)
    on_pod() { ssh -p "$SSH_PORT" -i "${IDENTITY_FILE/#\~/$HOME}" -o StrictHostKeyChecking=accept-new "root@$POD_IP" "$@"; }
    # The message must not hold the pattern: pgrep -f also sees this command's own line.
    on_pod 'if pgrep -f "[c]lient\.run_stages" > /dev/null; then echo "the stages are running: update after them"; exit 1; fi'
    move_forward() {   # $1 a local checkout, $2 its path on the pod
        git -C "$1" bundle create - HEAD | on_pod "cat > /tmp/ivsg_update.bundle"
        on_pod "cd $2 && git fetch --quiet /tmp/ivsg_update.bundle HEAD \
            && { git merge-base --is-ancestor HEAD FETCH_HEAD || { echo '$2: not a descendant: build an image'; exit 1; }; } \
            && git -c advice.detachedHead=false checkout --quiet FETCH_HEAD && git log -1 --format='$2 now at %h %s'"
    }
    move_forward "$REPOSITORY" "$(config pod repository)"
    move_forward "$SIMULATOR" "$(config pod simulator_checkout)"
    on_pod "uv pip install --quiet --python $(config pod python) --no-deps -e $(config pod repository)"
    ;;
*)
    echo "unknown action '$ACTION': image or update"
    exit 2
    ;;
esac
