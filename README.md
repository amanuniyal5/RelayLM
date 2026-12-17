# RelayLM

Fault-tolerant pipeline-parallel LLM inference. Distributed Systems major project, Project 55 (Team 60): Rohan Agarwal, Aman Uniyal.

RelayLM splits one model (Qwen2.5-1.5B) across several GPU processes in a pipeline and keeps every request running when a stage crashes, a stage pauses and resumes, the coordinator restarts, or messages are lost. Clients get each token exactly once and in order, and with fp32 activations the output matches single-process greedy decoding.

## Design

- **Coordinator**: schedules micro-batches, tracks workers with heartbeats and leases, logs to a write-ahead log, runs recovery.
- **Stages**: each owns a range of layers and the KV cache of every running request for those layers. Our own Qwen2 layer loop, bit-exact with Hugging Face at batch size 1.
- **Standby**: holds all layers and receives KV checkpoints from every stage.
- **Fencing**: every message carries a configuration epoch; old epochs are refused everywhere, so a paused or wrongly suspected stage cannot send stale data.
- **Exactly-once output**: tokens are keyed by (request, step), written to the log before the client sees them, and a client can resume from its last step.

Recovery strategies (`[recovery] strategy` or `--strategy`):

| | Replacement | KV restored from | Cost |
| --- | --- | --- | --- |
| A | restarted stage or spare | nothing | every generated token recomputed |
| B | same stage, restarted | its own checkpoints on local disk | restart, then at most k steps |
| C | standby, layers preloaded | checkpoints in the standby's RAM | at most k steps |

## Results

Qwen2.5-1.5B on IIIT Ada (4x RTX 2080 Ti or 4x GTX 1080 Ti per node).

| | |
| --- | --- |
| Correctness | 594/594 responses identical to single-process output across 36 kill -9 trials (E1); 520/520 in E2 |
| Recovery stall | A 6.7 s, B 6.2 s, C 2.3 s on average (one request at a time) |
| Checkpointing | B beats A after about 50 generated tokens (256-token prompts); C costs 12-33% throughput depending on k and prompt length |
| Fencing | no wrong, repeated or out-of-order token under pauses, false suspicions or up to 10% message loss |
| Throughput | 3 stages with 4 micro-batches: 116 tokens/s, 2.3x one stage |
| Placement | cost-model layer split did not beat an equal split (stages are CPU-bound) |

Full tables: [results/plots/summary.md](results/plots/summary.md). Raw CSVs: `results/experiments/`.

## Setup

```bash
source ~/miniforge3/etc/profile.d/conda.sh
scripts/setup_env.sh cpu        # laptop, CPU only
scripts/setup_env.sh cu118      # Ada, CUDA 11.8
conda activate relaylm
source scripts/ada_env.sh       # on Ada, in every new shell
```

Python 3.12, PyTorch 2.4.1, gRPC 1.66, transformers 4.46.3. Model weights download on first use.

## Run

```bash
python -m pytest -q                                           # tests, tiny random model on CPU
python -m relaylm.launch --config configs/qwen1.5b.toml       # coordinator, 3 stages, standby
python -m relaylm.client --prompt "The capital of France is"  # in another shell
python -m relaylm.bench --requests 48 --max-new-tokens 64     # load test
python scripts/demo.py --kill stage1 --at 20 --kill coordinator --at 60
```

`configs/local.toml` uses Qwen2.5-0.5B, `configs/qwen1.5b.toml` uses Qwen2.5-1.5B.

Fault injection against a running cluster:

```bash
python -m relaylm.launch --config configs/local.toml --restart --log-dir logs/demo
python -m relaylm.faults --log-dir logs/demo kill stage1                # kill -9
python -m relaylm.faults --log-dir logs/demo pause stage2 --seconds 4   # SIGSTOP, SIGCONT
python -m relaylm.faults --log-dir logs/demo kill coordinator           # needs --wal
```

## Experiments on Ada

```bash
mkdir -p logs/slurm
sbatch --constraint=2080ti slurm/phase3_gate.sbatch     # strategies, coordinator kill, message loss
sbatch --constraint=2080ti slurm/experiment.sbatch e1   # e1 to e5, one per job
slurm/twonode.sh e5n --trials 3                         # two nodes
HEAD_OPTS=--nodelist=gnode017 slurm/twonode.sh e6       # GTX 1080 Ti node + RTX 2080 Ti node
sbatch --constraint=2080ti slurm/demo.sbatch            # demo
python scripts/plots.py                                 # figures and summary.md from the CSVs
```

| Experiment | Question |
| --- | --- |
| E1 | Does recovery keep the output exact? |
| E2 | When do checkpoints pay off, and what do they cost? |
| E3 | Does fencing hold under pauses, lost messages and lost heartbeats? |
| E4 | Throughput and latency vs stages, micro-batches and batching mode |
| E5, E5n | Network traffic, on one node and across two |
| E6 | Layer placement on mixed GPUs |

## Layout

| Path | Contents |
| --- | --- |
| `proto/` | gRPC protocol (`scripts/gen_proto.sh` regenerates `relaylm/rpc/`) |
| `relaylm/model/` | Qwen2 layer loop, KV cache, weight loading |
| `relaylm/stage/` | stage and standby workers, KV checkpoint stores |
| `relaylm/coordinator/` | membership and leases, scheduler, recovery, write-ahead log |
| `relaylm/launch.py`, `faults.py`, `proxy.py` | launcher with restart supervisor, kill/pause tools, delay/drop proxy |
| `relaylm/twonode.py`, `placement.py` | two-node runs, layer placement model |
| `scripts/` | phase gates, experiments, plots, demo, golden outputs |
| `slurm/` | Ada job scripts |
| `golden/`, `results/` | reference outputs, gate and experiment results |

## Limitations

- One coordinator; clients wait about 6.5 s while it restarts from its log.
- Exactness is claimed for fp32 activations only. fp16 changed 6 of 192 outputs across two nodes.
- Backpressure is the fixed micro-batch window; credit-based flow control was not built.
- Layer ranges are fixed per config. Qwen2 models only.

## Docs

- [Report](../RelayLM_final_report.pdf)
- [Presentation](../RelayLM_presentation.pdf)
