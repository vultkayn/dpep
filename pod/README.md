# The pods

How the study's code reaches RunPod (PLAN §6.1, D11): one image, built from commits and configured by two
environment variables. The network volume keeps what a boot downloads or tunes: the weights, the tuned MoE
configs, sshd's host keys and the results. The JIT caches stay on container disk (PLAN §6.1).

## 1. Build the image (dev box)

```bash
bash pod/deploy.sh image ~/thunderagent-replay
docker tag interference-validation:<tag> docker.io/<user>/interference-validation:<tag>
docker push docker.io/<user>/interference-validation:<tag>
```

- **What ships:** the HEAD of this checkout and of thunderagent-replay's, each a one-commit clone under `/opt`.
  Uncommitted changes are named and left out. The tag is `<this commit>-<simulator commit>`, 12 characters each.
- **Public:** the image carries both repositories' code at those commits, without their history.
- **Base:** `lmsysorg/sglang` by the digest in `configs/engine.yaml`. The build fails on another SGLang version or
  commit, or when SGLang would not find the `ivsg` plugins.
- **Baked in:** ray (the MoE tuning script's) and nccl-tests for sm_80 and sm_120, from `configs/pod.yaml`.

## 2. The pod's template (RunPod)

| Field | Value |
|---|---|
| Image | `docker.io/<user>/interference-validation:<tag>`, no registry credentials |
| GPUs | bring-up: 2× RTX PRO 6000 (`bringup`) or 2× A100-SXM4-80GB (`bringup_a100`); P1: 4× RTX PRO 6000; P2: 4× A100-SXM4-80GB (`configs/platform_*.yaml`) |
| CUDA filter | 13.0 or newer: the image needs a driver ≥ 580 |
| Network volume | mounted at `/workspace`; ~100 GB *(estimate: 61 GB of weights, the tuned MoE configs, a few GB of results)* |
| Container disk | 20 GB beyond the image for the JIT caches *(estimate)*, and 61 GB more when `HF_HOME` puts the weights there |
| Expose TCP ports | 22 |
| SSH key | in the RunPod account settings; RunPod passes it as `PUBLIC_KEY`, and the boot refuses to go on without it |
| Environment | `PLATFORM`: `bringup`, `bringup_a100`, `rtx6000` or `a100`. `STAGE`: `none` (an operator starts the stages) or `stages` (unattended). Optional: any `configs/pod.yaml` key in upper case, which supersedes it (`HF_HOME`, `RESULTS_DIR`; `pod/config.sh`) |
| Start command | none: the image's command is `pod/entrypoint.sh` |

Pods can share a volume, which must then be in their datacenter: the weights carry over, the tuned MoE config
does not from the bring-up (EP 2) to P1 or P2 (EP 4).

## 3. A boot

`pod/entrypoint.sh` runs `pod/bootstrap.sh`, then `pod/stages.sh` when `STAGE=stages`, then holds the pod open,
success or failure, until it is stopped from the console. The bootstrap points every cache at its directory, starts
sshd, downloads the weights once and logs `du` of the caches. Its output is the pod's container log. The first boot
on a volume takes ~20 min, later ones ~5 min *(estimates, PLAN §6.4)*.

## 4. Operating a pod

```bash
s() { ssh -p <port> -i ~/.ssh/id_runpod root@<ip> "$@"; }      # zsh: a function, not a variable
s bash /opt/interference-validation/pod/stages.sh bringup        # with STAGE=none
s tail -F /workspace/results/bringup/stages.log                  # <RESULTS_DIR>/<platform>; a rerun resumes
s tmux kill-session -t stages-bringup                            # never `pkill -f` over ssh: it matches itself
```

Every ssh session, `ssh pod <command>` included, has the boot's environment (`~/.ssh/environment`).

**A fix**, committed first, reaches a running pod without a rebuild:

```bash
bash pod/deploy.sh update ~/thunderagent-replay <ip> <port>
```

It is refused while `client.run_stages` runs, and when a HEAD does not descend from the pod's commit. It changes
only that pod's container: a new pod needs a new image.

**The results**, back to this checkout's ignored `results/`:

```bash
scp -P <port> -i ~/.ssh/id_runpod -r root@<ip>:/workspace/results/bringup results/
```

## 5. Checked, and not

Checked locally, without a GPU, on 2026-10-21: the build, the test suite inside the image, a boot on a scratch
volume with a faked weight snapshot, the environment of ssh sessions, `update` and its refusal. Not checked: the
RunPod volume itself (it refuses chmod; the bootstrap sets modes only on container disk), and everything that needs
a GPU, which the bring-up pod is for.
