#!/usr/bin/env bash
# install-eks.sh - what k3s ships and EKS does not, installed on an EKS
# cluster made from k8s/eks/cluster.yaml: the gp3 storage class, metrics-server
# (the autoscalers read it), cert-manager, Traefik behind a network load
# balancer, and optionally the node autoscaler. Safe to re-run.
#
#     aws eks update-kubeconfig --name acadia --region us-east-2
#     bash k8s/scripts/install-eks.sh
#
# Needs kubectl, helm and the aws CLI on the machine running it.
#     CLUSTER_AUTOSCALER=0   skip the node autoscaler
#     SKIP_NETPOL_CHECK=1    do not insist that network policies are enforced
#     CERT_MANAGER_VERSION=v1.19.1, TRAEFIK_CHART_VERSION=...   pin versions
set -euo pipefail
cd "$(dirname "$0")/../.."

fail() { echo "FATAL: $*" >&2; exit 1; }
step() { echo; echo "==> $*"; }

for tool in kubectl helm aws; do
    command -v "$tool" >/dev/null || fail "$tool is not installed"
done
if [ -z "${KUBECONFIG:-}" ] && [ -r "$HOME/.kube/config" ]; then
    export KUBECONFIG="$HOME/.kube/config"
fi

ctx="$(kubectl config current-context 2>/dev/null || true)"
case "$ctx" in
    *eks*) ;;
    *) fail "kubectl points at '$ctx', which is not an EKS cluster. Run: aws eks update-kubeconfig --name acadia --region <region>" ;;
esac
echo "cluster: $ctx"
kubectl wait --for=condition=Ready node --all --timeout=300s

step "network policy enforcement"
# The runner holds student code and is isolated only by network-policies.yaml.
# EKS accepts those objects whether or not anything enforces them.
if kubectl -n kube-system get daemonset aws-node -o yaml 2>/dev/null | grep -q 'enable-network-policy=true'; then
    echo "enforced by the VPC CNI"
elif [ "${SKIP_NETPOL_CHECK:-}" = 1 ]; then
    echo "WARNING: could not confirm enforcement; continuing because SKIP_NETPOL_CHECK=1" >&2
else
    fail "the VPC CNI is not enforcing network policies, so the runner would have network access.
    Enable it:  aws eks update-addon --cluster-name <name> --addon-name vpc-cni \
                  --configuration-values '{\"enableNetworkPolicy\":\"true\"}'
    Then re-run. (SKIP_NETPOL_CHECK=1 overrides this if you run another policy engine.)"
fi

step "gp3 storage class (default)"
kubectl apply -f k8s/cluster/eks-storageclass.yaml
if kubectl get storageclass gp2 >/dev/null 2>&1; then
    kubectl patch storageclass gp2 -p '{"metadata":{"annotations":{"storageclass.kubernetes.io/is-default-class":"false"}}}'
fi

step "metrics-server (the autoscalers read it)"
# Console-made clusters often have it already, as an EKS add-on. Applying our
# copy over that one fails on its immutable selector, so leave it alone.
if kubectl -n kube-system get deploy metrics-server >/dev/null 2>&1; then
    echo "already installed, leaving it as it is"
else
    kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
fi
kubectl -n kube-system rollout status deploy/metrics-server --timeout=300s

step "cert-manager (TLS certificates)"
helm upgrade --install cert-manager cert-manager \
    --repo https://charts.jetstack.io \
    --namespace cert-manager --create-namespace \
    ${CERT_MANAGER_VERSION:+--version "$CERT_MANAGER_VERSION"} \
    --set crds.enabled=true \
    --wait --timeout 10m

step "Traefik ingress behind a network load balancer"
helm upgrade --install traefik traefik \
    --repo https://traefik.github.io/charts \
    --namespace traefik --create-namespace \
    ${TRAEFIK_CHART_VERSION:+--version "$TRAEFIK_CHART_VERSION"} \
    -f k8s/cluster/eks-traefik-values.yaml \
    --wait --timeout 10m

if [ "${CLUSTER_AUTOSCALER:-1}" = 1 ]; then
    step "node autoscaler (adds nodes when pods cannot be placed)"
    # The service account and its AWS permissions come from cluster.yaml. The
    # image minor version must match the cluster's.
    minor="$(kubectl version -o json | sed -n 's/.*"minor": *"\([0-9]*\).*/\1/p' | tail -1)"
    cluster="$(echo "$ctx" | sed -n 's|.*cluster/||p')"
    [ -n "$cluster" ] || cluster="$(echo "$ctx" | sed -n 's|.*@\(.*\)\..*\.eksctl\.io|\1|p')"
    region="${AWS_REGION:-${AWS_DEFAULT_REGION:-$(aws configure get region 2>/dev/null || true)}}"
    [ -n "$region" ] || region="$(echo "$ctx" | cut -d: -f4)"   # from the context's ARN
    [ -n "$cluster" ] && [ -n "$region" ] && [ -n "$minor" ] \
        || fail "could not work out cluster/region/version ($cluster / $region / $minor). Set AWS_REGION, or CLUSTER_AUTOSCALER=0 to skip."
    helm upgrade --install cluster-autoscaler cluster-autoscaler \
        --repo https://kubernetes.github.io/autoscaler \
        --namespace kube-system \
        --set autoDiscovery.clusterName="$cluster" \
        --set awsRegion="$region" \
        --set rbac.serviceAccount.create=false \
        --set rbac.serviceAccount.name=cluster-autoscaler \
        --set image.tag="v1.${minor//[^0-9]/}.0" \
        --set extraArgs.balance-similar-node-groups=true \
        --set extraArgs.skip-nodes-with-system-pods=false \
        --wait --timeout 10m
fi

step "load balancer address"
lb=""
for _ in $(seq 1 40); do
    lb="$(kubectl -n traefik get svc traefik -o jsonpath='{.status.loadBalancer.ingress[0].hostname}' 2>/dev/null || true)"
    [ -n "$lb" ] && break
    sleep 10
done
[ -n "$lb" ] || fail "the load balancer has no address yet: kubectl -n traefik describe svc traefik"

cat <<EOF2

Done. The site's address is

    $lb

Next:
  1. DNS: create a CNAME (Route 53: an alias A record) from your hostname to that
     address, and put the hostname in ACADIA_HOST in k8s/secrets/deploy.env.
     Without a domain, try  <ip>.nip.io  using one of
         dig +short $lb
     (the IPs can change; fine for a test, not for students).
  2. REGISTRY=<account>.dkr.ecr.<region>.amazonaws.com bash k8s/scripts/build-image.sh
  3. OVERLAY=eks bash k8s/scripts/deploy.sh      (OVERLAY=eks-test for in-cluster Postgres)
See EKS.md.
EOF2
