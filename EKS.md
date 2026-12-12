# Running MicroTutor on Amazon EKS

Same app, runner, Redis and manifests as `KUBERNETES.md`. What changes is the
cluster underneath, which on EKS is yours to assemble. **None of this has been
run against a live cluster yet**, so expect to fix a detail or two on the first try.

```
NLB ──> Traefik ──> acadia-app x2-8 ──> acadia-runner x2-12   (no network out)
                        │    │
                        │    └──> acadia-redis  (EBS gp3 volume)
                        └──────> RDS Postgres   (or acadia-postgres in test)
```

## What differs from k3s

| Piece | k3s | EKS (this branch) |
|---|---|---|
| Cluster | `install-server.sh` | `eksctl create cluster -f k8s/eks/cluster.yaml` |
| Image | imported into the node | pushed to **ECR** (`build-image.sh` does it) |
| Ingress | Traefik built in | Traefik by Helm behind a **network** load balancer |
| Real client IPs | `externalTrafficPolicy: Local` | same, on the NLB |
| Network policies | enforced by k3s | enforced by the VPC CNI **only because** `cluster.yaml` enables it |
| Disk | `local-path` | EBS **gp3** through the CSI driver |
| Metrics for autoscaling | built in | metrics-server, installed by `install-eks.sh` |
| More nodes | none | cluster-autoscaler, installed by `install-eks.sh` |
| Database | in the cluster | **RDS** (`OVERLAY=eks`) or in the cluster (`OVERLAY=eks-test`) |
| gVisor | optional overlay | **not included**, see "Before real students" |

## 0. Tools

On the machine you run this from (your laptop, or the Ubuntu box): `aws` (logged
in with `aws configure`, as a user that can create clusters), `eksctl`,
`kubectl`, `helm`, `docker`, `git`.

## 1. Create the cluster

```bash
git clone -b feature/eks https://github.com/dakee16/CMPSC496.git acadia && cd acadia
eksctl create cluster -f k8s/eks/cluster.yaml          # ~15 minutes
aws eks update-kubeconfig --name acadia --region us-east-2
kubectl config current-context                          # must name your EKS cluster
```

If this machine also has the k3s kubeconfig, `kubectl config use-context` switches
between them. `deploy.sh` refuses an overlay that does not match the context.

## 2. Install what EKS lacks

```bash
bash k8s/scripts/install-eks.sh
```

It stops if network policies are not enforced, because the runner's isolation
depends on them. At the end it prints the load balancer's address.

## 3. A hostname

Point a CNAME (Route 53: an alias A record) from your hostname to the load
balancer address, then:

```bash
mkdir -p k8s/secrets
cp /path/to/.env k8s/secrets/app.env
cp k8s/deploy.env.example k8s/secrets/deploy.env
```

In `deploy.env`: `ACADIA_HOST=<hostname>`, `OVERLAY=eks`, `ACME_EMAIL=<you>`,
`TLS_ISSUER=letsencrypt-staging` (switch to `letsencrypt` once it issues).

No domain yet? Resolve the NLB (`dig +short <lb-address>`), use
`<one-ip>.nip.io` as `ACADIA_HOST` and `TLS_ISSUER=selfsigned`. The IPs can
change, so this is for testing only.

`app.env` rules are the same as `KUBERNETES.md`: `MICROTUTOR_ENV=production`, and
no `REDIS_URL` or `/data` paths. For `OVERLAY=eks` it **must** contain
`DATABASE_URL` (next section).

## 4. The database (OVERLAY=eks)

Create an RDS for PostgreSQL instance (16, **`db.t4g.small` or larger**, Multi-AZ
if you can) in the cluster's VPC, with automated backups on and a database named
`acadia`. Then allow the nodes in: add an inbound rule on the RDS security group,
port 5432, source = the cluster security group (`aws eks describe-cluster --name
acadia --query cluster.resourcesVpcConfig.clusterSecurityGroupId`).

```
DATABASE_URL=postgresql://acadia:<url-encoded-password>@<rds-endpoint>:5432/acadia?sslmode=require
```

Budget connections: `app pods x 2 workers x DB_POOL_MAX (5)`. At the 8-pod cap
that is 80, so a `db.t4g.micro` (about 110 allowed) is tight and a small or
larger leaves room. Or put RDS Proxy in front.

For a throwaway trial, `OVERLAY=eks-test` runs Postgres on an EBS volume instead
and needs no `DATABASE_URL`. It has no backups.

## 5. Build, push and deploy

```bash
export REGISTRY=<account-id>.dkr.ecr.us-east-2.amazonaws.com
bash k8s/scripts/build-image.sh        # creates the ECR repo, logs in, pushes
bash k8s/scripts/deploy.sh
curl https://<hostname>/ready          # {"status":"ok"}
kubectl -n acadia get pods,hpa
```

Nodes pull from ECR using their own role, which `eksctl` sets up. To bring data
from the old server, use `IMPORT_DATA=...` exactly as in `KUBERNETES.md`.

## Shipping a change

```bash
git pull && REGISTRY=... bash k8s/scripts/build-image.sh && bash k8s/scripts/deploy.sh
```

## EKS Auto Mode

A cluster made in the console with the default ("quick") settings is **Auto Mode**:
AWS runs the nodes (named `i-...`), and provides the disk driver, the load
balancer controller, network policy enforcement and node scaling. `install-eks.sh`
detects this and:

- creates the `gp3` class with Auto Mode's driver (`ebs.csi.eks.amazonaws.com`)
- gives Traefik's service `loadBalancerClass: eks.amazonaws.com/nlb` and an
  internet-facing scheme (`k8s/cluster/eks-auto-traefik-values.yaml`)
- skips the node autoscaler and the `vpc-cni` add-on, which do nothing there

Public subnets still need the tag `kubernetes.io/role/elb=1`, or the load
balancer cannot be built ("unable to resolve at least one subnet"):

```bash
SUBNETS=$(aws eks describe-cluster --name CLUSTER --query 'cluster.resourcesVpcConfig.subnetIds' --output text)
aws ec2 create-tags --resources $SUBNETS --tags Key=kubernetes.io/role/elb,Value=1
```

If an earlier attempt left a failed Traefik release, `helm uninstall traefik -n traefik` first.

## Check the runner is isolated

The runner must not reach the network, and a policy that nothing enforces looks
exactly like one that works. After deploying, this must **fail** (it should print
an error, not `connected`):

```bash
kubectl -n acadia exec deploy/acadia-runner -- python -c "import socket; socket.create_connection(('1.1.1.1', 443), 4); print('connected')"
```

If it prints `connected`, stop: student code can reach the internet. Do not open
the site to students until it does not.

## Before real students

- **Student code is not under gVisor.** EKS nodes do not ship it. The runner
  still has no network, no secrets, a read-only filesystem and no root, but
  `main/execution.py` says plainly it is not a sandbox. Until gVisor (or
  Firecracker-based nodes) is added, keep the roster closed:
  `MICROTUTOR_ALLOWED_EMAILS`, and `MICROTUTOR_ALLOWED_CIDRS` if you have ranges.
- **Instance metadata** is blocked from pods by `disablePodIMDS` in `cluster.yaml`.
  Do not remove it: the nodes' AWS credentials would be reachable from the app.
- **Cost**, in us-east-2 and roughly: EKS $73 + two nodes $140 + NLB $16 + RDS
  $30 = about **$260/month**, before traffic and OpenAI.
- **Long uploads.** The NLB drops a connection with no data for 350 s. A teacher
  upload streams progress, so it should hold, but do not put an ALB here: its
  60 s idle timeout would cut it.
- The limits in `SCALING.md` (Supabase traffic, the env-var roster, per-student
  rate limits) apply here too.

## Tearing it down

Delete the load balancer first, or VPC removal hangs on its network interfaces:

```bash
helm uninstall traefik -n traefik
eksctl delete cluster -f k8s/eks/cluster.yaml
```

Then delete the RDS instance and ECR repository, which `eksctl` did not create.

## Troubleshooting

| Symptom | Look at |
|---|---|
| `install-eks.sh` says policies are not enforced | `kubectl -n kube-system get ds aws-node -o yaml \| grep network-policy`. Update the vpc-cni addon as the message says |
| Redis pod `Pending`, PVC unbound | `kubectl get sc` shows `gp3 (default)`; `kubectl -n kube-system get pods \| grep ebs-csi` |
| `ImagePullBackOff` | The tag is in ECR (`aws ecr list-images --repository-name acadia`), and the image was built for the nodes' architecture |
| Pods `Pending`, `Insufficient cpu` | Wait a few minutes for the node autoscaler: `kubectl -n kube-system logs deploy/cluster-autoscaler-aws-cluster-autoscaler` |
| `/ready` fails with the eks overlay | RDS security group does not allow the cluster security group, or `sslmode=require` is missing |
| Allowlist blocks everyone | Traefik is not seeing real IPs: `kubectl -n traefik get svc traefik -o yaml \| grep externalTrafficPolicy` must say `Local` |
| Certificate not issued | `kubectl -n acadia describe certificate acadia-tls`. Needs the CNAME and port 80 open |
