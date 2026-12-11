#!/usr/bin/env bash
# build-image.sh - build the one image the app, runner and jobs all run, and
# hand it to the cluster. Tagged by commit, so every deploy names exactly
# what it runs and a rollback is IMAGE=<older tag>.
#
#     bash k8s/scripts/build-image.sh                     single-node k3s
#     REGISTRY=ghcr.io/you bash k8s/scripts/build-image.sh   any cluster
#     REGISTRY=123456789012.dkr.ecr.us-east-2.amazonaws.com bash k8s/scripts/build-image.sh   EKS
#
# For an ECR registry the repository is created if missing and docker is logged
# in with the aws CLI. Registry builds target linux/amd64 (PLATFORM=linux/arm64
# for Graviton nodes), so an image built on an ARM laptop still runs on the nodes.
#
# Without REGISTRY the image is imported straight into k3s's containerd, which
# only that node can see. A second node needs a registry.
set -euo pipefail
cd "$(dirname "$0")/../.."

TAG="${TAG:-$(git rev-parse --short HEAD 2>/dev/null || echo dev)}"
# Uncommitted edits get their own tag, so the same sha never means two images.
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
    TAG="$TAG-dirty-$(date +%Y%m%d%H%M%S)"
fi
IMAGE="${REGISTRY:+$REGISTRY/}acadia:$TAG"

PLATFORM_ARGS=""
if [ -n "${REGISTRY:-}" ]; then
    PLATFORM_ARGS="--platform ${PLATFORM:-linux/amd64}"
    case "$REGISTRY" in
        *.dkr.ecr.*.amazonaws.com|*.dkr.ecr.*.amazonaws.com/*)
            ecr_host="${REGISTRY%%/*}"
            ecr_region="$(echo "$ecr_host" | cut -d. -f4)"
            ecr_prefix=""
            case "$REGISTRY" in */*) ecr_prefix="${REGISTRY#*/}/" ;; esac
            ecr_repo="${ecr_prefix}acadia"
            echo "==> ECR: $ecr_repo in $ecr_region"
            command -v aws >/dev/null || { echo "FATAL: the aws CLI is needed to push to ECR" >&2; exit 1; }
            if ! aws ecr describe-repositories --region "$ecr_region" --repository-names "$ecr_repo" >/dev/null 2>&1; then
                aws ecr create-repository --region "$ecr_region" --repository-name "$ecr_repo" \
                    --image-scanning-configuration scanOnPush=true >/dev/null
            fi
            aws ecr get-login-password --region "$ecr_region" \
                | docker login --username AWS --password-stdin "$ecr_host"
            ;;
    esac
fi

echo "==> docker build $IMAGE"
docker build $PLATFORM_ARGS -t "$IMAGE" .

if [ -n "${REGISTRY:-}" ]; then
    docker push "$IMAGE"
else
    echo "==> importing into k3s"
    # Saved to a file so a failed import can be retried without re-saving.
    # containerd sometimes fails to unmount its temporary extract mount
    # ("device or resource busy"); the same import succeeds on a retry.
    tarball="$(mktemp "${TMPDIR:-/tmp}/acadia-image.XXXXXX.tar")"
    trap 'rm -f "$tarball"' EXIT
    docker save "$IMAGE" -o "$tarball"
    imported=
    for attempt in 1 2 3 4 5; do
        if sudo k3s ctr images import "$tarball"; then
            imported=1
            break
        fi
        echo "    import attempt $attempt failed; retrying in 5s" >&2
        sleep 5
    done
    [ -n "$imported" ] || { echo "FATAL: could not import $IMAGE into k3s" >&2; exit 1; }
fi

mkdir -p k8s/secrets
echo "$IMAGE" > k8s/secrets/last-image
echo "==> built $IMAGE (deploy.sh uses it next)"
